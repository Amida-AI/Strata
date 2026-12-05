// Strata CUDA Inkling-2 & Inkling-2-Loop TQ (mixed k=1/k=2 trellis + optional .tq_col) engine
// with Dynamic VRAM ExpertCache + CLOCK + Pinned Host Spill.
// Supports both standard inkling2 (594B TQ1T/TQ2T) and looped inkling2_loop (26B TQ1T/TQ2T, 594B-Looped).
#include "strata/kernels/inkling2_tq_cuda.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

// ---- Minimal zero-copy mmap multi-shard GGUF v3 reader with dynamic KV support ----
struct GgufTensor {
    std::string name;
    uint32_t rank = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
};

static size_t ggml_type_bytes(uint32_t t, uint64_t ne0, uint64_t total) {
    switch (t) {
        case 0: return total * 4;            // F32
        case 1: return total * 2;            // F16
        case 30: return total * 2;           // BF16
        case 24: return total * 1;           // I8 (TQ bytes)
        case 2: return (total / 32) * 18;    // Q4_0
        case 6: return (total / 32) * 22;    // Q5_0
        case 8: return (total / 32) * 34;    // Q8_0
        case 11: return (total / 256) * 110; // Q3_K
        case 12: return (total / 256) * 144; // Q4_K
        case 13: return (total / 256) * 176; // Q5_K
        case 14: return (total / 256) * 210; // Q6_K
        case 20: return (total / 32) * 18;   // IQ4_NL
        case 23: return (total / 256) * 136; // IQ4_XS
        default:
            fprintf(stderr, "Unsupported ggml type %u (ne0=%llu)\n", t, (unsigned long long)ne0);
            std::exit(1);
    }
}

struct MmapShard {
    int fd = -1;
    uint8_t* ptr = nullptr;
    size_t size = 0;
};

struct GgufModel {
    std::vector<MmapShard> shards;
    std::unordered_map<std::string, GgufTensor> tensors;
    std::unordered_map<std::string, int64_t> kv_i64;
    std::unordered_map<std::string, double> kv_f64;
    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, std::vector<int64_t>> kv_arr_i64;
    std::vector<std::string> vocab;
    int32_t eos_id = 200006;

    ~GgufModel() {
        for (auto& s : shards) {
            if (s.ptr && s.ptr != MAP_FAILED) { madvise(s.ptr, s.size, MADV_DONTNEED); munmap(s.ptr, s.size); }
            if (s.fd >= 0) { posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED); close(s.fd); }
        }
    }

    static uint64_t rd64(const uint8_t*& p) { uint64_t v; memcpy(&v, p, 8); p += 8; return v; }
    static uint32_t rd32(const uint8_t*& p) { uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
    static std::string rdstr(const uint8_t*& p) {
        uint64_t n = rd64(p);
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }

    static bool read_scalar_i64(const uint8_t*& p, uint32_t t, int64_t& out_i, double& out_f) {
        switch (t) {
            case 0: { uint8_t v = *p++; out_i = v; out_f = v; return true; }
            case 1: { int8_t v = (int8_t)*p++; out_i = v; out_f = v; return true; }
            case 2: { uint16_t v; memcpy(&v, p, 2); p += 2; out_i = v; out_f = v; return true; }
            case 3: { int16_t v; memcpy(&v, p, 2); p += 2; out_i = v; out_f = v; return true; }
            case 4: { uint32_t v = rd32(p); out_i = v; out_f = v; return true; }
            case 5: { int32_t v = (int32_t)rd32(p); out_i = v; out_f = v; return true; }
            case 6: { float v; memcpy(&v, p, 4); p += 4; out_i = (int64_t)v; out_f = v; return true; }
            case 7: { uint8_t v = *p++; out_i = v ? 1 : 0; out_f = v ? 1.0 : 0.0; return true; }
            case 10: { uint64_t v = rd64(p); out_i = (int64_t)v; out_f = (double)v; return true; }
            case 11: { int64_t v = (int64_t)rd64(p); out_i = v; out_f = (double)v; return true; }
            case 12: { double v; memcpy(&v, p, 8); p += 8; out_i = (int64_t)v; out_f = v; return true; }
            default: return false;
        }
    }

    void read_or_skip_val(const uint8_t*& p, uint32_t t, const std::string* key = nullptr) {
        int64_t vi = 0;
        double vf = 0.0;
        if (read_scalar_i64(p, t, vi, vf)) {
            if (key) {
                kv_i64[*key] = vi;
                kv_f64[*key] = vf;
                if (*key == "tokenizer.ggml.eos_token_id") eos_id = (int32_t)vi;
            }
            return;
        }
        if (t == 8) {
            std::string s = rdstr(p);
            if (key && key->rfind("tokenizer.", 0) != 0) kv_str[*key] = std::move(s);
            return;
        }
        if (t == 9) {
            uint32_t et = rd32(p);
            uint64_t ln = rd64(p);
            if (key && *key == "tokenizer.ggml.tokens" && et == 8 && vocab.empty()) {
                vocab.reserve(ln);
                for (uint64_t i = 0; i < ln; ++i) vocab.push_back(rdstr(p));
            } else if (key && key->rfind("tokenizer.", 0) != 0 && ln <= 512 &&
                       (et <= 7 || et == 10 || et == 11)) {
                std::vector<int64_t> arr;
                arr.reserve(ln);
                for (uint64_t i = 0; i < ln; ++i) {
                    int64_t ai = 0; double af = 0.0;
                    read_scalar_i64(p, et, ai, af);
                    arr.push_back(ai);
                }
                if (!arr.empty()) {
                    kv_i64[*key] = arr[0];
                    kv_f64[*key] = (double)arr[0];
                }
                kv_arr_i64[*key] = std::move(arr);
            } else {
                for (uint64_t i = 0; i < ln; ++i) read_or_skip_val(p, et, nullptr);
            }
            return;
        }
        fprintf(stderr, "Unknown GGUF kv type %u\n", t);
        std::exit(1);
    }

    int get_int(const std::string& k, int def_val) const {
        auto it = kv_i64.find(k);
        return it == kv_i64.end() ? def_val : (int)it->second;
    }
    float get_f32(const std::string& k, float def_val) const {
        auto it = kv_f64.find(k);
        return it == kv_f64.end() ? def_val : (float)it->second;
    }
    std::string get_str(const std::string& k, const std::string& def_val) const {
        auto it = kv_str.find(k);
        return it == kv_str.end() ? def_val : it->second;
    }

    void open_file(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror(path.c_str()); std::exit(1); }
        struct stat st;
        fstat(fd, &st);
        uint8_t* base = reinterpret_cast<uint8_t*>(mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0));
        if (base == MAP_FAILED) { perror("mmap"); std::exit(1); }
        shards.push_back({fd, base, (size_t)st.st_size});

        const uint8_t* p = base;
        if (memcmp(p, "GGUF", 4) != 0) { fprintf(stderr, "Bad GGUF magic: %s\n", path.c_str()); std::exit(1); }
        p += 4;
        uint32_t ver = rd32(p);
        uint64_t nt = rd64(p), nkv = rd64(p);
        (void)ver;
        uint64_t align = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = rdstr(p);
            uint32_t t = rd32(p);
            if (k == "general.alignment" && t == 4) { align = rd32(p); }
            else read_or_skip_val(p, t, &k);
        }
        struct RawT { GgufTensor t; uint64_t off; };
        std::vector<RawT> tmp(nt);
        for (uint64_t i = 0; i < nt; ++i) {
            auto& rt = tmp[i];
            rt.t.name = rdstr(p);
            rt.t.rank = rd32(p);
            uint64_t total = 1;
            for (uint32_t d = 0; d < rt.t.rank; ++d) { rt.t.ne[d] = rd64(p); total *= rt.t.ne[d]; }
            rt.t.type = rd32(p);
            rt.off = rd64(p);
            rt.t.nbytes = ggml_type_bytes(rt.t.type, rt.t.ne[0], total);
        }
        size_t hdr_end = (size_t)(p - base);
        size_t data_start = (hdr_end + align - 1) & ~(align - 1);
        for (auto& rt : tmp) {
            rt.t.data = base + data_start + rt.off;
            tensors[rt.t.name] = rt.t;
        }
    }

    void open_path(const std::string& path) {
        struct stat st;
        if (stat(path.c_str(), &st) != 0) { perror(path.c_str()); std::exit(1); }
        std::vector<std::string> files;
        if (S_ISDIR(st.st_mode)) {
            DIR* d = opendir(path.c_str());
            while (auto* ent = readdir(d)) {
                std::string nm = ent->d_name;
                if (nm.size() > 5 && nm.substr(nm.size() - 5) == ".gguf" &&
                    nm.find("mmproj") == std::string::npos && nm.find("DSpark") == std::string::npos &&
                    nm.find("dspark") == std::string::npos && nm.find("dflash") == std::string::npos &&
                    nm.find("draft") == std::string::npos) {
                    files.push_back(path + "/" + nm);
                }
            }
            closedir(d);
            std::sort(files.begin(), files.end());
        } else {
            files.push_back(path);
        }
        for (auto& f : files) open_file(f);
        printf("[strata-ink2] Opened %zu GGUF shard(s), %zu tensors, vocab=%zu\n",
               shards.size(), tensors.size(), vocab.size());
    }

    const GgufTensor& req(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { fprintf(stderr, "Missing GGUF tensor: %s\n", name.c_str()); std::exit(1); }
        return it->second;
    }
    const GgufTensor* opt(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

// ---- STRP v1 expert-profile.bin reader ----
struct StrpProfile {
    uint32_t n_layers = 0, n_expert = 0;
    std::vector<std::pair<uint16_t, uint16_t>> ranked;
    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4];
        uint32_t ver = 0, slots = 0, n_ranked = 0;
        f.read(magic, 4);
        if (memcmp(magic, "STRP", 4) != 0) return false;
        f.read(reinterpret_cast<char*>(&ver), 4);
        f.read(reinterpret_cast<char*>(&n_layers), 4);
        f.read(reinterpret_cast<char*>(&n_expert), 4);
        f.read(reinterpret_cast<char*>(&slots), 4);
        f.read(reinterpret_cast<char*>(&n_ranked), 4);
        if (ver != 1) return false;
        ranked.resize(n_ranked);
        f.read(reinterpret_cast<char*>(ranked.data()), n_ranked * sizeof(uint16_t) * 2);
        printf("[strata-ink2] Loaded STRP v1 profile: %s (layers=%u experts=%u ranked=%u)\n",
               path.c_str(), n_layers, n_expert, n_ranked);
        return true;
    }
};

struct DevMat {
    void* ptr = nullptr;
    int type = 0;
    int n_in = 0, n_out = 0;
};

static inline bool is_dense_type(int t) {
    return t == 0 || t == 1 || t == 30;
}

static float host_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3ffu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static void* gpu_upload(const void* src, size_t bytes, size_t& vram_acc) {
    void* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, bytes));
    CUDA_CHECK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
    vram_acc += bytes;
    return d;
}

static float* upload_f32_any(const GgufTensor& t, size_t& vram_acc) {
    uint64_t total = 1;
    for (uint32_t d = 0; d < t.rank; ++d) total *= t.ne[d];
    if (t.type == 0) {
        return (float*)gpu_upload(t.data, (size_t)total * 4, vram_acc);
    }
    std::vector<float> tmp((size_t)total);
    if (t.type == 30) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(t.data);
        for (size_t i = 0; i < (size_t)total; ++i) {
            uint32_t u = (uint32_t)s[i] << 16;
            memcpy(&tmp[i], &u, 4);
        }
    } else if (t.type == 1) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(t.data);
        for (size_t i = 0; i < (size_t)total; ++i) tmp[i] = host_f16_to_f32(s[i]);
    } else {
        fprintf(stderr, "Expected F32/BF16/F16 tensor for %s, got type=%u\n", t.name.c_str(), t.type);
        std::exit(1);
    }
    return (float*)gpu_upload(tmp.data(), tmp.size() * 4, vram_acc);
}

static DevMat upload_mat(const GgufTensor& t, size_t& vram_acc) {
    DevMat m;
    m.ptr = gpu_upload(t.data, t.nbytes, vram_acc);
    m.type = (int)t.type;
    m.n_in = (int)t.ne[0];
    m.n_out = (int)t.ne[1];
    return m;
}

// ---- Dynamic VRAM ExpertCache with CLOCK Promotion + Mapped Pinned Host Spill ----
struct ExpHostRecord {
    int layer = 0, e = 0;
    int d_ff = 0, kb = 2, kb_dn = 2;
    size_t gu_bytes = 0, dn_bytes = 0, total_bytes = 0;
    uint8_t* h_gate = nullptr;
    uint8_t* h_up = nullptr;
    uint8_t* h_down = nullptr;
    const uint8_t* d_gate = nullptr;
    const uint8_t* d_up = nullptr;
    const uint8_t* d_down = nullptr;
    bool resident = false;
    int clock_slot = -1;
};

struct ClockSlot {
    uint8_t* d_buf = nullptr;
    size_t cap = 0;
    int layer = -1, e = -1;
    bool ref_bit = false;
};

struct LoopCtrl {
    DevMat down, forget, gain;
};

struct LayerWeights {
    bool global = false;
    bool is_core = false;
    DevMat wq, wk, wv, wr, wgate, wsink, wo;
    DevMat k_conv_proj, v_conv_proj;
    float *q_clip = nullptr, *r_clip = nullptr, *rel_bias = nullptr;
    float *k_conv = nullptr, *v_conv = nullptr;
    float *attn_norm[3] = {nullptr, nullptr, nullptr};
    float *attn_post_conv = nullptr, *ffn_post_conv = nullptr;
    float *ffn_norm = nullptr, *attn_res_q = nullptr, *ffn_res_q = nullptr;
    float *loop_msg_q = nullptr; // [4, H]
    LoopCtrl ctrl[4];            // 0=q, 1=k, 2=v, 3=ffn
    float *router_w = nullptr, *router_b = nullptr;
    int n_kept = 0, max_d_ff = 0, has_col = 0;

    const uint8_t** d_w_gate = nullptr;
    const uint8_t** d_w_up = nullptr;
    const uint8_t** d_w_down = nullptr;
    const half**    d_gain_gate = nullptr;
    const half**    d_gain_up = nullptr;
    const half**    d_gain_down = nullptr;
    const float**   d_sign_ff = nullptr;
    const half**    d_col_gu = nullptr;
    const half**    d_col_dn = nullptr;
    int32_t*        d_d_ff = nullptr;
    int32_t*        d_kb = nullptr;
    int32_t*        d_kb_dn = nullptr;

    strata::ink2::TqExpertTable tq_tab{};
};

struct VisitState {
    half *kc = nullptr, *vc = nullptr;
    float *st_k = nullptr, *st_v = nullptr, *st_attn = nullptr, *st_ffn = nullptr;
};

static std::string decode_gpt2_token(const std::string& tok) {
    static std::unordered_map<uint32_t, uint8_t> u2b;
    if (u2b.empty()) {
        std::vector<int> bs;
        for (int i = 33; i <= 126; ++i) bs.push_back(i);
        for (int i = 161; i <= 172; ++i) bs.push_back(i);
        for (int i = 174; i <= 255; ++i) bs.push_back(i);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n++); }
        }
        for (size_t i = 0; i < bs.size(); ++i) u2b[(uint32_t)cs[i]] = (uint8_t)bs[i];
    }
    if (tok.size() >= 4 && tok[0] == 60 && tok[1] == 124) return tok;
    std::string out;
    for (size_t i = 0; i < tok.size();) {
        uint8_t c = (uint8_t)tok[i];
        uint32_t cp = c;
        size_t len = 1;
        if ((c & 0xE0) == 0xC0 && i + 1 < tok.size()) { cp = ((c & 0x1F) << 6) | ((uint8_t)tok[i + 1] & 0x3F); len = 2; }
        else if ((c & 0xF0) == 0xE0 && i + 2 < tok.size()) { cp = ((c & 0x0F) << 12) | (((uint8_t)tok[i + 1] & 0x3F) << 6) | ((uint8_t)tok[i + 2] & 0x3F); len = 3; }
        auto it = u2b.find(cp);
        if (it != u2b.end()) out.push_back((char)it->second);
        else out.append(tok, i, len);
        i += len;
    }
    return out;
}

struct DryPenalty {
    float mult = 1.0f;
    float base = 1.75f;
    int allowed = 8;
    int window = 2048;
    int hits = 0;
    std::vector<int32_t> ids;
    std::unordered_map<uint64_t, std::vector<int>> tri;

    static uint64_t tri_key(int32_t a, int32_t b, int32_t c) {
        return ((uint64_t)(uint32_t)(a & 0x1FFFFF) << 42) |
               ((uint64_t)(uint32_t)(b & 0x1FFFFF) << 21) |
               ((uint64_t)(uint32_t)(c & 0x1FFFFF));
    }

    void push(int32_t tok) {
        int pos = (int)ids.size();
        ids.push_back(tok);
        if (pos >= 2) {
            auto& v = tri[tri_key(ids[pos - 2], ids[pos - 1], ids[pos])];
            v.push_back(pos);
            if (v.size() > 16) v.erase(v.begin(), v.begin() + (v.size() - 16));
        }
    }

    void apply(std::vector<float>& logits) {
        if (mult <= 0.0f) return;
        int n = (int)ids.size();
        if (n < allowed + 1) return;
        auto it = tri.find(tri_key(ids[n - 3], ids[n - 2], ids[n - 1]));
        if (it == tri.end() || it->second.size() < 2) return;
        const auto& v = it->second;
        int min_pos = std::max(0, n - 1 - window);
        std::unordered_map<int32_t, float> pen;
        for (size_t i = 0; i + 1 < v.size(); ++i) {
            int p = v[i];
            if (p < min_pos || p + 1 >= n) continue;
            int L = 3, a = p - 3, b = n - 4;
            int lim = std::min(64, allowed + 12);
            while (L < lim && a >= 0 && ids[a] == ids[b]) { ++L; --a; --b; }
            if (L >= allowed) {
                int32_t nxt = ids[p + 1];
                float pv = std::min(20.0f, mult * std::pow(base, (float)(L - allowed)));
                auto pit = pen.find(nxt);
                if (pit == pen.end() || pv > pit->second) pen[nxt] = pv;
            }
        }
        if (pen.empty()) return;
        hits++;
        for (auto& kv : pen) {
            if (kv.first >= 0 && (size_t)kv.first < logits.size()) logits[kv.first] -= kv.second;
        }
    }
};

static bool ink_think_loop_hit(const std::string& text) {
    struct Rule { int k, n, w, step; };
    static const Rule rules[] = {{32, 6, 600, 2}, {64, 4, 2400, 4}, {112, 3, 6000, 4}};
    for (const auto& r : rules) {
        if ((int)text.size() < r.k * r.n) continue;
        size_t start = ((int)text.size() > r.w) ? (text.size() - (size_t)r.w) : 0;
        std::string_view sv(text.data() + start, text.size() - start);
        for (size_t i = 0; i + (size_t)r.k <= sv.size(); i += (size_t)r.step) {
            std::string_view sub = sv.substr(i, (size_t)r.k);
            int cnt = 0;
            size_t pos = 0;
            while ((pos = sv.find(sub, pos)) != std::string_view::npos) {
                if (++cnt >= r.n) return true;
                pos += (size_t)r.k;
            }
        }
    }
    return false;
}

static int32_t sample_logits(std::vector<float>& logits, float temp, float top_p, std::mt19937_64& rng) {
    const int V = (int)logits.size();
    if (temp <= 0.0f) {
        int32_t best = 0; float bv = logits[0];
        for (int i = 1; i < V; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    float maxv = logits[0];
    for (int i = 1; i < V; ++i) if (logits[i] > maxv) maxv = logits[i];
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(256);
    float inv_t = 1.0f / temp;
    float sum = 0.0f;
    for (int i = 0; i < V; ++i) {
        float z = (logits[i] - maxv) * inv_t;
        if (z > -18.0f) {
            float p = expf(z);
            sum += p;
            top.push_back({p, i});
        }
    }
    if (top.empty()) return 0;
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float cut = top_p * sum, acc = 0.0f;
    size_t keep = 0;
    for (; keep < top.size(); ++keep) {
        acc += top[keep].first;
        if (acc >= cut) { ++keep; break; }
    }
    std::uniform_real_distribution<float> dist(0.0f, acc);
    float u = dist(rng), c = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        c += top[i].first;
        if (c >= u) return top[i].second;
    }
    return top[keep - 1].second;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string profile_path;
    double cache_gib = 0.0;
    bool cache_auto = false;
    int clock_slots = 0;
    int max_ctx = 4096;
    int gen_toks = 64;
    float dry_mult = 1.0f, dry_base = 1.75f;
    int dry_allowed = 8, dry_window = 2048;
    bool think_loop_on = true;
    int answer_reserve = 1024;
    float temp = 0.0f, top_p = 0.95f;
    uint64_t seed = 1;
    bool empty_think = false;
    std::vector<int32_t> prompt_ids = {200001, 200002, 200005};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--expert-profile" && i + 1 < argc) profile_path = argv[++i];
        else if (a == "--expert-cache-gib" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "auto" || v == "AUTO") cache_auto = true;
            else cache_gib = atof(v.c_str());
        }
        else if (a == "--clock-slots" && i + 1 < argc) clock_slots = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) gen_toks = atoi(argv[++i]);
        else if (a == "--dry-mult" && i + 1 < argc) dry_mult = (float)atof(argv[++i]);
        else if (a == "--dry-base" && i + 1 < argc) dry_base = (float)atof(argv[++i]);
        else if (a == "--dry-allowed" && i + 1 < argc) dry_allowed = atoi(argv[++i]);
        else if (a == "--dry-window" && i + 1 < argc) dry_window = atoi(argv[++i]);
        else if (a == "--think-loop" && i + 1 < argc) think_loop_on = (atoi(argv[++i]) != 0);
        else if (a == "--answer-reserve" && i + 1 < argc) answer_reserve = atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--empty-think") empty_think = true;
        else if (a == "--prompt-ids" && i + 1 < argc) {
            prompt_ids.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, (char)44)) if (!tok.empty()) prompt_ids.push_back(std::stoi(tok));
        }
    }
    if (model_path.empty()) {
        fprintf(stderr, "Usage: %s --model <gguf-or-dir> [--expert-profile <STRP.bin>] [--expert-cache-gib <GB|auto|0>] [--clock-slots <N>] [--ctx <N>] [--gen <N>] [--dry-mult <F>] [--think-loop 0|1] [--answer-reserve <N>] [--temp <F>] [--top-p <F>] [--seed <N>] [--empty-think] [--prompt-ids <csv>]\n", argv[0]);
        return 1;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    GgufModel gm;
    gm.open_path(model_path);

    const std::string arch = gm.get_str("general.architecture", "inkling2");
    if (arch != "inkling2" && arch != "inkling2_loop") {
        fprintf(stderr, "Unsupported architecture: %s (expected inkling2 or inkling2_loop)\n", arch.c_str());
        return 1;
    }
    const int NL = gm.get_int(arch + ".block_count", 48);
    const int H = gm.get_int(arch + ".embedding_length", 4608);
    const int NH = gm.get_int(arch + ".attention.head_count", 48);
    const int NKV = gm.get_int(arch + ".attention.head_count_kv", 8);
    const int HD = gm.get_int(arch + ".attention.key_length", 128);
    const int DREL = gm.get_int(arch + ".attention.relative_length", 16);
    const int EXTENT = gm.get_int(arch + ".attention.relative_extent", 1024);
    const int WIN = gm.get_int(arch + ".attention.sliding_window", 1024);
    const int TOPK = gm.get_int(arch + ".expert_used_count", 8);
    const int BLOCK = gm.get_int(arch + ".attn_res.block_size", 6);
    const int VOCAB = gm.get_int(arch + ".vocab_size_unpadded", gm.vocab.empty() ? 200058 : (int)gm.vocab.size());
    const float EPS = gm.get_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
    const float QK_CLIP = gm.get_f32(arch + ".attention.qk_clip", 22.6274166f);
    const float REL_CLIP = gm.get_f32(arch + ".attention.relative_clip", 8.0f);
    const float ALPHA = gm.get_f32(arch + ".attention.log_scale_alpha", 0.1f);
    const float FLOOR_POS = gm.get_f32(arch + ".attention.log_scale_floor", 128000.0f);
    const float ROUTE_SCALE = gm.get_f32(arch + ".expert_weights_scale", 8.0f);
    const float GATE_CAP = gm.get_f32(arch + ".activation.situ_beta", 4.0f);
    const float UP_CAP = gm.get_f32(arch + ".activation.situ_linear_beta", 25.0f);
    const float LOGIT_CAP = gm.get_f32(arch + ".final_logit_softcapping", 30.0f);

    const int loop_passes = gm.get_int(arch + ".loop.count", 1);
    const int loop_start = (loop_passes > 1) ? gm.get_int(arch + ".loop.start", 0) : 0;
    const int loop_end = (loop_passes > 1) ? gm.get_int(arch + ".loop.end", 0) : 0;
    const int gate_rank = gm.get_int(arch + ".loop.gate_rank", 64);
    const bool is_loop = (loop_passes > 1 && loop_end > loop_start);
    const int core_blocks = is_loop ? ((loop_end - loop_start) / BLOCK) : 0;
    const int bank_blocks = is_loop ? std::max(0, core_blocks - 1) : 0;
    const int n_visits = is_loop ? (NL + (loop_end - loop_start) * (loop_passes - 1)) : NL;

    printf("[strata-ink2] Arch=%s NL=%d H=%d NH=%d/%d HD=%d TOPK=%d BLOCK=%d floor=%.0f",
           arch.c_str(), NL, H, NH, NKV, HD, TOPK, BLOCK, FLOOR_POS);
    if (is_loop) {
        printf(" | Loop=[%d..%d) x %d passes (%d visits, rank=%d)", loop_start, loop_end, loop_passes, n_visits, gate_rank);
    }
    printf("\n");

    size_t vram_nonexp = 0, vram_kv = 0, vram_exp = 0, vram_clock = 0, host_pinned = 0;

    DevMat tok_embd = upload_mat(gm.req("token_embd.weight"), vram_nonexp);
    DevMat out_head = upload_mat(gm.req("output.weight"), vram_nonexp);
    float* embd_norm = upload_f32_any(gm.req("token_embd_norm.weight"), vram_nonexp);
    float* out_norm = upload_f32_any(gm.req("output_norm.weight"), vram_nonexp);
    float* out_res_q = upload_f32_any(gm.req("output_res_query.weight"), vram_nonexp);

    std::unordered_map<int, float*> d_signs;
    for (auto& kv : gm.tensors) {
        if (kv.first.rfind("tq.sign.", 0) == 0) {
            int k = std::stoi(kv.first.substr(8));
            d_signs[k] = upload_f32_any(kv.second, vram_nonexp);
        }
    }
    float* d_sign_in = d_signs.at(H);

    // Phase 1: Upload all non-expert layer weights & catalog all TQ experts
    std::vector<LayerWeights> layers(NL);
    std::vector<std::vector<ExpHostRecord>> exp_meta(NL);
    std::vector<std::vector<const uint8_t*>> src_g(NL), src_u(NL), src_d(NL);
    const char* sfx[8] = {"", "_g1", "_g2", "_g3", "_g4", "_g5", "_g6", "_g7"};
    const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
    auto swa_it = gm.kv_arr_i64.find(arch + ".attention.sliding_window_pattern");

    size_t total_exp_bytes_all = 0;
    int total_experts = 0;
    int max_n_kept = 384;
    int global_max_dff = 1152;
    bool any_has_col = false;

    for (int l = 0; l < NL; ++l) {
        auto& L = layers[l];
        if (swa_it != gm.kv_arr_i64.end() && l < (int)swa_it->second.size()) {
            L.global = (swa_it->second[l] == 0);
        } else {
            L.global = ((l + 1) % 6 == 0);
        }
        L.is_core = is_loop && (l >= loop_start && l < loop_end);
        auto name = [&](const std::string& tail) { return "blk." + std::to_string(l) + "." + tail; };

        L.wq = upload_mat(gm.req(name("attn_q.weight")), vram_nonexp);
        L.wk = upload_mat(gm.req(name("attn_k.weight")), vram_nonexp);
        L.wv = upload_mat(gm.req(name("attn_v.weight")), vram_nonexp);
        L.wr = upload_mat(gm.req(name("attn_rel.weight")), vram_nonexp);
        L.wgate = upload_mat(gm.req(name("attn_gate.weight")), vram_nonexp);
        L.wsink = upload_mat(gm.req(name("attn_sink_proj.weight")), vram_nonexp);
        L.wo = upload_mat(gm.req(name("attn_output.weight")), vram_nonexp);
        L.q_clip = upload_f32_any(gm.req(name("attn_q_clip.weight")), vram_nonexp);
        L.r_clip = upload_f32_any(gm.req(name("attn_rel_clip.weight")), vram_nonexp);
        L.rel_bias = upload_f32_any(gm.req(name("attn_rel_bias.weight")), vram_nonexp);
        L.k_conv = upload_f32_any(gm.req(name("attn_k_conv.weight")), vram_nonexp);
        L.v_conv = upload_f32_any(gm.req(name("attn_v_conv.weight")), vram_nonexp);
        if (L.global) {
            L.k_conv_proj = upload_mat(gm.req(name("attn_k_conv_proj.weight")), vram_nonexp);
            L.v_conv_proj = upload_mat(gm.req(name("attn_v_conv_proj.weight")), vram_nonexp);
            L.attn_norm[0] = upload_f32_any(gm.req(name("attn_q_inp_norm.weight")), vram_nonexp);
            L.attn_norm[1] = upload_f32_any(gm.req(name("attn_k_inp_norm.weight")), vram_nonexp);
            L.attn_norm[2] = upload_f32_any(gm.req(name("attn_v_inp_norm.weight")), vram_nonexp);
        } else {
            float* n = upload_f32_any(gm.req(name("attn_norm.weight")), vram_nonexp);
            L.attn_norm[0] = L.attn_norm[1] = L.attn_norm[2] = n;
        }
        L.attn_post_conv = upload_f32_any(gm.req(name("attn_post_conv.weight")), vram_nonexp);
        L.ffn_post_conv = upload_f32_any(gm.req(name("ffn_post_conv.weight")), vram_nonexp);
        L.ffn_norm = upload_f32_any(gm.req(name("ffn_norm.weight")), vram_nonexp);
        if (l > 0) L.attn_res_q = upload_f32_any(gm.req(name("attn_res_query.weight")), vram_nonexp);
        L.ffn_res_q = upload_f32_any(gm.req(name("ffn_res_query.weight")), vram_nonexp);

        if (L.is_core) {
            L.loop_msg_q = upload_f32_any(gm.req(name("loop_msg_query.weight")), vram_nonexp);
            for (int c = 0; c < 4; ++c) {
                std::string pfx = std::string("loop_") + ctrl_names[c] + "_ctrl_";
                L.ctrl[c].down = upload_mat(gm.req(name(pfx + "down.weight")), vram_nonexp);
                L.ctrl[c].forget = upload_mat(gm.req(name(pfx + "forget.weight")), vram_nonexp);
                L.ctrl[c].gain = upload_mat(gm.req(name(pfx + "gain.weight")), vram_nonexp);
            }
        }

        auto& rt = gm.req(name("ffn_gate_inp.weight"));
        auto& bt = gm.req(name("exp_probs_b.bias"));
        L.n_kept = (int)rt.ne[1];
        max_n_kept = std::max(max_n_kept, L.n_kept);
        L.router_w = upload_f32_any(rt, vram_nonexp);
        L.router_b = upload_f32_any(bt, vram_nonexp);

        // Catalog TQ experts & upload tiny FP16 gains / optional .tq_col onto VRAM
        std::vector<const half*> h_gg, h_gu, h_gd, h_cgu, h_cdn;
        std::vector<const float*> h_sff;
        std::vector<int32_t> h_dff, h_kb, h_kb_dn;

        for (int g = 0; g < 8; ++g) {
            std::string gs = sfx[g];
            const auto* wg = gm.opt(name("ffn_gate_exps" + gs + ".tq"));
            if (!wg) continue;
            const auto& wu = gm.req(name("ffn_up_exps" + gs + ".tq"));
            const auto& wd = gm.req(name("ffn_down_exps" + gs + ".tq"));
            const auto& gg = gm.req(name("ffn_gate_exps" + gs + ".tq_gain"));
            const auto& gu = gm.req(name("ffn_up_exps" + gs + ".tq_gain"));
            const auto& gd = gm.req(name("ffn_down_exps" + gs + ".tq_gain"));
            const auto* cgu = gm.opt(name("ffn_gate_up_exps" + gs + ".tq_col"));
            const auto* cdn = gm.opt(name("ffn_down_exps" + gs + ".tq_col"));

            int d_ff = (int)(wg->ne[1] * 16);
            int tile_b_gu = (int)(wg->ne[0] / (H / 16));
            int tile_b_dn = (int)(wd.ne[0] / (d_ff / 16));
            int kb = (tile_b_gu == 34) ? 1 : (tile_b_gu == 50) ? 15 : 2;
            int kb_dn = (tile_b_dn == 34) ? 1 : (tile_b_dn == 50) ? 15 : 2;
            int n_exp = (int)wg->ne[2];
            size_t gu_b = wg->nbytes / n_exp;
            size_t dn_b = wd.nbytes / n_exp;
            L.max_d_ff = std::max(L.max_d_ff, d_ff);
            global_max_dff = std::max(global_max_dff, d_ff);

            half* d_gg_blk = (half*)gpu_upload(gg.data, gg.nbytes, vram_nonexp);
            half* d_gu_blk = (half*)gpu_upload(gu.data, gu.nbytes, vram_nonexp);
            half* d_gd_blk = (half*)gpu_upload(gd.data, gd.nbytes, vram_nonexp);
            half* d_cgu_blk = cgu ? (half*)gpu_upload(cgu->data, cgu->nbytes, vram_nonexp) : nullptr;
            half* d_cdn_blk = cdn ? (half*)gpu_upload(cdn->data, cdn->nbytes, vram_nonexp) : nullptr;
            if (d_cgu_blk || d_cdn_blk) { L.has_col = 1; any_has_col = true; }
            float* sff = d_signs.at(d_ff);

            for (int el = 0; el < n_exp; ++el) {
                int e = (int)exp_meta[l].size();
                ExpHostRecord rec;
                rec.layer = l; rec.e = e; rec.d_ff = d_ff; rec.kb = kb; rec.kb_dn = kb_dn;
                rec.gu_bytes = gu_b; rec.dn_bytes = dn_b; rec.total_bytes = gu_b * 2 + dn_b;
                exp_meta[l].push_back(rec);
                src_g[l].push_back(wg->data + (size_t)el * gu_b);
                src_u[l].push_back(wu.data + (size_t)el * gu_b);
                src_d[l].push_back(wd.data + (size_t)el * dn_b);
                h_gg.push_back(d_gg_blk + (size_t)el * d_ff);
                h_gu.push_back(d_gu_blk + (size_t)el * d_ff);
                h_gd.push_back(d_gd_blk + (size_t)el * H);
                h_cgu.push_back(d_cgu_blk ? (d_cgu_blk + (size_t)el * H) : nullptr);
                h_cdn.push_back(d_cdn_blk ? (d_cdn_blk + (size_t)el * d_ff) : nullptr);
                h_sff.push_back(sff);
                h_dff.push_back(d_ff);
                h_kb.push_back(kb);
                h_kb_dn.push_back(kb_dn);
                total_exp_bytes_all += rec.total_bytes;
                total_experts++;
            }
        }
        L.d_gain_gate = (const half**)gpu_upload(h_gg.data(), h_gg.size() * sizeof(half*), vram_nonexp);
        L.d_gain_up   = (const half**)gpu_upload(h_gu.data(), h_gu.size() * sizeof(half*), vram_nonexp);
        L.d_gain_down = (const half**)gpu_upload(h_gd.data(), h_gd.size() * sizeof(half*), vram_nonexp);
        L.d_sign_ff   = (const float**)gpu_upload(h_sff.data(), h_sff.size() * sizeof(float*), vram_nonexp);
        if (L.has_col) {
            L.d_col_gu = (const half**)gpu_upload(h_cgu.data(), h_cgu.size() * sizeof(half*), vram_nonexp);
            L.d_col_dn = (const half**)gpu_upload(h_cdn.data(), h_cdn.size() * sizeof(half*), vram_nonexp);
        }
        L.d_d_ff  = (int32_t*)gpu_upload(h_dff.data(), h_dff.size() * sizeof(int32_t), vram_nonexp);
        L.d_kb    = (int32_t*)gpu_upload(h_kb.data(), h_kb.size() * sizeof(int32_t), vram_nonexp);
        L.d_kb_dn = (int32_t*)gpu_upload(h_kb_dn.data(), h_kb_dn.size() * sizeof(int32_t), vram_nonexp);
    }

    // Allocate per-visit KV caches & causal shortconv states (exact independent state per loop pass!)
    std::vector<int> visit_layer;
    visit_layer.reserve(n_visits);
    if (is_loop) {
        for (int l = 0; l < loop_start; ++l) visit_layer.push_back(l);
        for (int p = 0; p < loop_passes; ++p)
            for (int l = loop_start; l < loop_end; ++l) visit_layer.push_back(l);
        for (int l = loop_end; l < NL; ++l) visit_layer.push_back(l);
    } else {
        for (int l = 0; l < NL; ++l) visit_layer.push_back(l);
    }
    std::vector<VisitState> visits(n_visits);
    for (int v = 0; v < n_visits; ++v) {
        auto& VS = visits[v];
        const auto& L = layers[visit_layer[v]];
        int kv_len = L.global ? max_ctx : std::min(max_ctx, WIN);
        size_t kv_bytes = (size_t)kv_len * NKV * HD * sizeof(half);
        CUDA_CHECK(cudaMalloc(&VS.kc, kv_bytes)); CUDA_CHECK(cudaMemset(VS.kc, 0, kv_bytes));
        CUDA_CHECK(cudaMalloc(&VS.vc, kv_bytes)); CUDA_CHECK(cudaMemset(VS.vc, 0, kv_bytes));
        vram_kv += kv_bytes * 2;
        CUDA_CHECK(cudaMalloc(&VS.st_k, NKV * HD * 3 * 4)); CUDA_CHECK(cudaMemset(VS.st_k, 0, NKV * HD * 3 * 4));
        CUDA_CHECK(cudaMalloc(&VS.st_v, NKV * HD * 3 * 4)); CUDA_CHECK(cudaMemset(VS.st_v, 0, NKV * HD * 3 * 4));
        CUDA_CHECK(cudaMalloc(&VS.st_attn, H * 3 * 4)); CUDA_CHECK(cudaMemset(VS.st_attn, 0, H * 3 * 4));
        CUDA_CHECK(cudaMalloc(&VS.st_ffn, H * 3 * 4)); CUDA_CHECK(cudaMemset(VS.st_ffn, 0, H * 3 * 4));
        vram_kv += (size_t)(NKV * HD * 2 + H * 2) * 3 * 4;
    }

    // Phase 2: Strata ExpertCache Residency Planning (VRAM budget + STRP v1 profile + CLOCK pool!)
    size_t budget_bytes = total_exp_bytes_all + (1ULL << 30);
    if (cache_auto) {
        for (auto& sh : gm.shards) { madvise(sh.ptr, sh.size, MADV_DONTNEED); posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED); }
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t headroom = 3ULL << 30;
        budget_bytes = (free_b > headroom) ? (free_b - headroom) : 0;
        if (budget_bytes > total_exp_bytes_all) budget_bytes = total_exp_bytes_all + (1ULL << 30);
        printf("[strata-ink2] Auto ExpertCache: GPU free=%.2f / %.2f GiB -> expert budget=%.2f GiB (model experts=%.2f GiB)\n",
               free_b / 1073741824.0, total_b / 1073741824.0, std::min(budget_bytes, total_exp_bytes_all) / 1073741824.0, total_exp_bytes_all / 1073741824.0);
    } else if (cache_gib > 0.0) {
        budget_bytes = (size_t)(cache_gib * 1024.0 * 1024.0 * 1024.0);
    }
    StrpProfile prof;
    bool have_prof = !profile_path.empty() && prof.load(profile_path);

    struct Cand { int l, e; int tier; int prof_rank; };
    std::vector<std::vector<int>> prof_r(NL, std::vector<int>(max_n_kept, 999999));
    if (have_prof) {
        for (size_t r = 0; r < prof.ranked.size(); ++r) {
            int l = prof.ranked[r].first, e = prof.ranked[r].second;
            if (l < NL && e < max_n_kept) prof_r[l][e] = (int)r;
        }
    }
    std::vector<Cand> cands;
    cands.reserve(total_experts);
    for (int l = 0; l < NL; ++l) {
        for (int e = 0; e < (int)exp_meta[l].size(); ++e) {
            auto tb_of = [](int kv) { return kv == 1 ? 34 : kv == 15 ? 50 : 66; };
            int tier = (2 * tb_of(exp_meta[l][e].kb) + tb_of(exp_meta[l][e].kb_dn)) * 10000 + exp_meta[l][e].d_ff;
            cands.push_back({l, e, tier, prof_r[l][e]});
        }
    }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.tier != b.tier) return a.tier > b.tier;
        return a.prof_rank < b.prof_rank;
    });

    size_t max_exp_bytes = 0;
    for (int l = 0; l < NL; ++l) for (auto& rec : exp_meta[l]) max_exp_bytes = std::max(max_exp_bytes, rec.total_bytes);
    bool will_spill = (budget_bytes < total_exp_bytes_all);
    std::vector<ClockSlot> clock_pool;
    if (will_spill && clock_slots > 0) {
        size_t clock_need = (size_t)clock_slots * max_exp_bytes;
        if (clock_need * 4 < budget_bytes) {
            budget_bytes -= clock_need;
            clock_pool.resize(clock_slots);
            for (int i = 0; i < clock_slots; ++i) {
                CUDA_CHECK(cudaMalloc(&clock_pool[i].d_buf, max_exp_bytes));
                clock_pool[i].cap = max_exp_bytes;
                vram_clock += max_exp_bytes;
            }
        }
    }

    int n_resident = 0, n_spilled = 0;
    size_t used_exp_vram = 0;
    for (auto& c : cands) {
        auto& rec = exp_meta[c.l][c.e];
        if (used_exp_vram + rec.total_bytes <= budget_bytes) {
            rec.resident = true;
            used_exp_vram += rec.total_bytes;
            n_resident++;
        } else {
            rec.resident = false;
            n_spilled++;
        }
    }

    uint8_t* vram_slab = nullptr;
    if (used_exp_vram > 0) {
        CUDA_CHECK(cudaMalloc(&vram_slab, used_exp_vram));
        vram_exp = used_exp_vram;
    }
    size_t cold_bytes_total = total_exp_bytes_all - used_exp_vram;
    uint8_t* host_slab = nullptr;
    uint8_t* host_dev_slab = nullptr;
    if (cold_bytes_total > 0) {
        CUDA_CHECK(cudaHostAlloc(&host_slab, cold_bytes_total, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&host_dev_slab, host_slab, 0));
        host_pinned = cold_bytes_total;
    }

    const size_t STAGE_CAP = 128ULL << 20;
    uint8_t* stage_buf = nullptr;
    CUDA_CHECK(cudaHostAlloc(&stage_buf, STAGE_CAP, cudaHostAllocDefault));
    size_t stage_used = 0, stage_vram_start = 0;
    auto flush_stage = [&]() {
        if (stage_used > 0) {
            CUDA_CHECK(cudaMemcpy(vram_slab + stage_vram_start, stage_buf, stage_used, cudaMemcpyHostToDevice));
            stage_vram_start += stage_used;
            stage_used = 0;
        }
    };
    size_t v_off = 0, h_off = 0;
    for (int l = 0; l < NL; ++l) {
        auto& L = layers[l];
        std::vector<const uint8_t*> ptr_g(L.n_kept), ptr_u(L.n_kept), ptr_d(L.n_kept);
        for (int e = 0; e < L.n_kept; ++e) {
            auto& rec = exp_meta[l][e];
            if (rec.resident) {
                if (stage_used + rec.total_bytes > STAGE_CAP) flush_stage();
                uint8_t* sd = stage_buf + stage_used;
                memcpy(sd, src_g[l][e], rec.gu_bytes);
                memcpy(sd + rec.gu_bytes, src_u[l][e], rec.gu_bytes);
                memcpy(sd + rec.gu_bytes * 2, src_d[l][e], rec.dn_bytes);
                stage_used += rec.total_bytes;
                uint8_t* dst = vram_slab + v_off;
                rec.d_gate = dst;
                rec.d_up   = dst + rec.gu_bytes;
                rec.d_down = dst + rec.gu_bytes * 2;
                v_off += rec.total_bytes;
            } else {
                uint8_t* hdst = host_slab + h_off;
                uint8_t* ddst = host_dev_slab + h_off;
                memcpy(hdst, src_g[l][e], rec.gu_bytes);
                memcpy(hdst + rec.gu_bytes, src_u[l][e], rec.gu_bytes);
                memcpy(hdst + rec.gu_bytes * 2, src_d[l][e], rec.dn_bytes);
                rec.h_gate = hdst; rec.h_up = hdst + rec.gu_bytes; rec.h_down = hdst + rec.gu_bytes * 2;
                rec.d_gate = ddst; rec.d_up = ddst + rec.gu_bytes; rec.d_down = ddst + rec.gu_bytes * 2;
                h_off += rec.total_bytes;
            }
            ptr_g[e] = rec.d_gate;
            ptr_u[e] = rec.d_up;
            ptr_d[e] = rec.d_down;
        }
        L.d_w_gate = (const uint8_t**)gpu_upload(ptr_g.data(), L.n_kept * sizeof(void*), vram_nonexp);
        L.d_w_up   = (const uint8_t**)gpu_upload(ptr_u.data(), L.n_kept * sizeof(void*), vram_nonexp);
        L.d_w_down = (const uint8_t**)gpu_upload(ptr_d.data(), L.n_kept * sizeof(void*), vram_nonexp);
        L.tq_tab = strata::ink2::TqExpertTable{
            .w_gate = L.d_w_gate,
            .w_up = L.d_w_up,
            .w_down = L.d_w_down,
            .gain_gate = L.d_gain_gate,
            .gain_up = L.d_gain_up,
            .gain_down = L.d_gain_down,
            .sign_ff = L.d_sign_ff,
            .col_gu = L.d_col_gu,
            .col_dn = L.d_col_dn,
            .d_ff = L.d_d_ff,
            .kb = L.d_kb,
            .kb_dn = L.d_kb_dn,
            .sign_in = d_sign_in,
            .n_kept = L.n_kept,
            .H = H,
            .max_d_ff = L.max_d_ff,
            .has_col = L.has_col,
            .gate_cap = GATE_CAP,
            .up_cap = UP_CAP,
        };
    }
    flush_stage();
    CUDA_CHECK(cudaFreeHost(stage_buf));
    for (auto& sh : gm.shards) { madvise(sh.ptr, sh.size, MADV_DONTNEED); posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED); }
    auto t_load1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
    printf("[strata-ink2] Loaded in %.1f s | VRAM: non-exp=%.2f GiB, KV=%.2f GiB, experts=%.2f GiB (%d/%d resident), CLOCK=%.2f GiB (%zu slots) | PinnedHost=%.2f GiB (%d cold)\n",
           load_s, vram_nonexp / 1073741824.0, vram_kv / 1073741824.0, vram_exp / 1073741824.0,
           n_resident, total_experts, vram_clock / 1073741824.0, clock_pool.size(),
           host_pinned / 1073741824.0, n_spilled);
    printf("[strata-ink2] Total VRAM = %.2f GiB\n", (vram_nonexp + vram_kv + vram_exp + vram_clock) / 1073741824.0); fflush(stdout);

    // Scratch buffers
    const int MAX_CHUNK = 32;
    const int MAX_DFF = global_max_dff;
    const int MAX_BLOCKS = (NL / BLOCK) + core_blocks + 4;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    int32_t *d_ids = nullptr, *d_pos = nullptr;
    float *d_h = nullptr, *d_h_next = nullptr, *d_blocks = nullptr, *d_xin = nullptr, *d_xin_raw = nullptr;
    float *d_h0 = nullptr, *d_bank = nullptr, *d_bank_h = nullptr, *d_msg = nullptr;
    float *d_cat_u = nullptr, *d_ctrl_g = nullptr, *d_ctrl_fg = nullptr, *d_ctrl_gn = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_r = nullptr, *d_gate = nullptr, *d_sink = nullptr;
    float *d_dyn_k = nullptr, *d_dyn_v = nullptr, *d_kc_t = nullptr, *d_vc_t = nullptr;
    float *d_att = nullptr, *d_o = nullptr, *d_partial = nullptr, *d_xm = nullptr, *d_moe = nullptr, *d_logits = nullptr;
    void *d_q8 = nullptr;
    int32_t *d_pick = nullptr, *d_xq = nullptr, *d_xzs = nullptr, *d_aq = nullptr, *d_azs = nullptr;
    float *d_rw = nullptr, *d_xsc = nullptr, *d_act = nullptr, *d_asc = nullptr, *d_ypairs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ids, MAX_CHUNK * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, MAX_CHUNK * 4));
    CUDA_CHECK(cudaMalloc(&d_h, (size_t)MAX_CHUNK * H * 4));
    CUDA_CHECK(cudaMalloc(&d_h_next, (size_t)MAX_CHUNK * H * 4));
    CUDA_CHECK(cudaMalloc(&d_blocks, (size_t)MAX_BLOCKS * MAX_CHUNK * H * 4));
    CUDA_CHECK(cudaMalloc(&d_xin, (size_t)3 * MAX_CHUNK * H * 4));
    if (is_loop) {
        CUDA_CHECK(cudaMalloc(&d_xin_raw, (size_t)3 * MAX_CHUNK * H * 4));
        CUDA_CHECK(cudaMalloc(&d_h0, (size_t)MAX_CHUNK * H * 4));
        CUDA_CHECK(cudaMalloc(&d_bank, (size_t)std::max(1, bank_blocks) * MAX_CHUNK * H * 4));
        CUDA_CHECK(cudaMalloc(&d_bank_h, (size_t)MAX_CHUNK * H * 4));
        CUDA_CHECK(cudaMalloc(&d_msg, (size_t)4 * MAX_CHUNK * H * 4));
        CUDA_CHECK(cudaMalloc(&d_cat_u, (size_t)MAX_CHUNK * (2 * H) * 4));
        CUDA_CHECK(cudaMalloc(&d_ctrl_g, (size_t)MAX_CHUNK * gate_rank * 4));
        CUDA_CHECK(cudaMalloc(&d_ctrl_fg, (size_t)MAX_CHUNK * H * 4));
        CUDA_CHECK(cudaMalloc(&d_ctrl_gn, (size_t)MAX_CHUNK * H * 4));
    }
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)MAX_CHUNK * NH * HD * 4));
    CUDA_CHECK(cudaMalloc(&d_k, (size_t)MAX_CHUNK * NKV * HD * 4));
    CUDA_CHECK(cudaMalloc(&d_v, (size_t)MAX_CHUNK * NKV * HD * 4));
    CUDA_CHECK(cudaMalloc(&d_r, (size_t)MAX_CHUNK * NH * DREL * 4));
    CUDA_CHECK(cudaMalloc(&d_gate, (size_t)MAX_CHUNK * NH * HD * 4));
    CUDA_CHECK(cudaMalloc(&d_sink, (size_t)MAX_CHUNK * NH * 4));
    CUDA_CHECK(cudaMalloc(&d_dyn_k, (size_t)MAX_CHUNK * NKV * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_dyn_v, (size_t)MAX_CHUNK * NKV * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_kc_t, (size_t)MAX_CHUNK * NKV * HD * 4));
    CUDA_CHECK(cudaMalloc(&d_vc_t, (size_t)MAX_CHUNK * NKV * HD * 4));
    CUDA_CHECK(cudaMalloc(&d_att, (size_t)MAX_CHUNK * NH * HD * 4));
    CUDA_CHECK(cudaMalloc(&d_o, (size_t)MAX_CHUNK * H * 4));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)MAX_CHUNK * H * 4));
    CUDA_CHECK(cudaMalloc(&d_xm, (size_t)MAX_CHUNK * H * 4));
    CUDA_CHECK(cudaMalloc(&d_moe, (size_t)MAX_CHUNK * H * 4));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)VOCAB * 4));
    CUDA_CHECK(cudaMalloc(&d_q8, strata::kernels::native_q8_1_bytes(std::max(H, NH * HD), 8)));
    CUDA_CHECK(cudaMalloc(&d_pick, (size_t)MAX_CHUNK * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_rw, (size_t)MAX_CHUNK * TOPK * 4));
    const int xq_rows = MAX_CHUNK * (any_has_col ? TOPK : 1);
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)xq_rows * H * 4));
    CUDA_CHECK(cudaMalloc(&d_xsc, (size_t)xq_rows * (H / 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_xzs, (size_t)xq_rows * (H / 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_act, (size_t)MAX_CHUNK * TOPK * MAX_DFF * 4));
    CUDA_CHECK(cudaMalloc(&d_aq, (size_t)MAX_CHUNK * TOPK * MAX_DFF * 4));
    CUDA_CHECK(cudaMalloc(&d_asc, (size_t)MAX_CHUNK * TOPK * (MAX_DFF / 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_azs, (size_t)MAX_CHUNK * TOPK * (MAX_DFF / 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_ypairs, (size_t)MAX_CHUNK * TOPK * H * 4));

    int clock_hand = 0;
    uint64_t stat_hits = 0, stat_misses = 0, stat_promotions = 0, stat_miss_bytes = 0;
    std::vector<int32_t> h_pick(MAX_CHUNK * TOPK);
    std::vector<float> h_logits(VOCAB);

    auto proj_single = [&](const DevMat& m, const float* x, float* y, int nt) {
        if (is_dense_type(m.type)) {
            strata::ink2::dense_gemv(m.type, m.ptr, x, y, m.n_in, m.n_out, nt, stream);
            return;
        }
        for (int off = 0; off < nt; off += 8) {
            int sub = std::min(8, nt - off);
            strata::kernels::native_quantize_q8_1(x + (size_t)off * m.n_in, d_q8, m.n_in, sub, stream);
            strata::kernels::native_mmvq(m.type, m.ptr, d_q8, y + (size_t)off * m.n_out, m.n_in, m.n_out, sub, stream);
        }
    };

    // Project a group of matrices that share the exact same float input x (quantizing Q8_1 at most once per 8-token slice!)
    auto proj_group = [&](const float* x, int nt, std::initializer_list<std::pair<const DevMat*, float*>> ops) {
        bool need_q8 = false;
        for (auto& op : ops) {
            if (op.first->ptr && !is_dense_type(op.first->type)) { need_q8 = true; break; }
        }
        for (auto& op : ops) {
            const DevMat& m = *op.first;
            if (m.ptr && is_dense_type(m.type)) {
                strata::ink2::dense_gemv(m.type, m.ptr, x, op.second, m.n_in, m.n_out, nt, stream);
            }
        }
        if (!need_q8) return;
        for (int off = 0; off < nt; off += 8) {
            int sub = std::min(8, nt - off);
            strata::kernels::native_quantize_q8_1(x + (size_t)off * H, d_q8, H, sub, stream);
            for (auto& op : ops) {
                const DevMat& m = *op.first;
                if (m.ptr && !is_dense_type(m.type)) {
                    strata::kernels::native_mmvq(m.type, m.ptr, d_q8, op.second + (size_t)off * m.n_out, m.n_in, m.n_out, sub, stream);
                }
            }
        }
    };

    auto forward_chunk = [&](const std::vector<int32_t>& ids, int p0, bool want_logits, bool track_cache) -> int32_t {
        const int nt = (int)ids.size();
        std::vector<int32_t> pos(nt);
        for (int i = 0; i < nt; ++i) pos[i] = p0 + i;
        CUDA_CHECK(cudaMemcpyAsync(d_ids, ids.data(), nt * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, pos.data(), nt * 4, cudaMemcpyHostToDevice, stream));

        strata::ink2::embed_any_norm(tok_embd.type, tok_embd.ptr, embd_norm, d_ids, d_h, H, nt, EPS, stream);
        int n_blocks = 0;
        const int blk_stride = nt * H;

        auto run_visit = [&](int l, int v, int pass_p) {
            auto& L = layers[l];
            auto& VS = visits[v];
            const bool boundary = (l % BLOCK == 0);
            const bool has_msg = (L.is_core && pass_p > 0);

            const float *xq = d_xin, *xk = d_xin, *xv = d_xin;
            bool separate_qkv = L.global || has_msg;

            if (!has_msg) {
                if (l == 0) {
                    strata::ink2::attn_res_norm(d_blocks, blk_stride, 0, d_h, out_res_q, L.attn_norm, 1, d_xin, H, nt, EPS, stream);
                } else if (L.global) {
                    strata::ink2::attn_res_norm(d_blocks, blk_stride, n_blocks, d_h, L.attn_res_q, L.attn_norm, 3, d_xin, H, nt, EPS, stream);
                    xq = d_xin;
                    xk = d_xin + (size_t)nt * H;
                    xv = d_xin + (size_t)2 * nt * H;
                } else {
                    strata::ink2::attn_res_norm(d_blocks, blk_stride, n_blocks, d_h, L.attn_res_q, L.attn_norm, 1, d_xin, H, nt, EPS, stream);
                }
            } else {
                // Cross-pass messages [4, nt, H] from previous pass's bank & bank_out
                strata::ink2::attn_res_norm(d_bank, blk_stride, bank_blocks, d_bank_h, L.loop_msg_q, nullptr, 4, d_msg, H, nt, EPS, stream);
                if (l == 0) {
                    CUDA_CHECK(cudaMemcpyAsync(d_xin_raw, d_h, (size_t)nt * H * 4, cudaMemcpyDeviceToDevice, stream));
                } else if (L.global) {
                    strata::ink2::attn_res_norm(d_blocks, blk_stride, n_blocks, d_h, L.attn_res_q, nullptr, 3, d_xin_raw, H, nt, EPS, stream);
                } else {
                    strata::ink2::attn_res_norm(d_blocks, blk_stride, n_blocks, d_h, L.attn_res_q, nullptr, 1, d_xin_raw, H, nt, EPS, stream);
                }
                for (int c = 0; c < 3; ++c) {
                    const float* cur_c = d_xin_raw + (size_t)(L.global ? c : 0) * nt * H;
                    const float* msg_c = d_msg + (size_t)c * nt * H;
                    float* out_c = d_xin + (size_t)c * nt * H;
                    strata::ink2::loop_gate_norm(cur_c, msg_c,
                                                 L.ctrl[c].down.type, L.ctrl[c].down.ptr,
                                                 L.ctrl[c].forget.type, L.ctrl[c].forget.ptr,
                                                 L.ctrl[c].gain.type, L.ctrl[c].gain.ptr,
                                                 L.attn_norm[c],
                                                 d_cat_u, d_ctrl_g, d_ctrl_fg, d_ctrl_gn,
                                                 out_c, H, gate_rank, nt, EPS, stream);
                }
                xq = d_xin;
                xk = d_xin + (size_t)nt * H;
                xv = d_xin + (size_t)2 * nt * H;
            }

            if (!separate_qkv) {
                proj_group(xq, nt, {{&L.wq, d_q}, {&L.wr, d_r}, {&L.wgate, d_gate}, {&L.wsink, d_sink}, {&L.wk, d_k}, {&L.wv, d_v}});
            } else {
                proj_group(xq, nt, {{&L.wq, d_q}, {&L.wr, d_r}, {&L.wgate, d_gate}, {&L.wsink, d_sink}});
                if (L.global) {
                    proj_group(xk, nt, {{&L.wk, d_k}, {&L.k_conv_proj, d_dyn_k}});
                    proj_group(xv, nt, {{&L.wv, d_v}, {&L.v_conv_proj, d_dyn_v}});
                } else {
                    proj_single(L.wk, xk, d_k, nt);
                    proj_single(L.wv, xv, d_v, nt);
                }
            }

            if (L.global) {
                strata::ink2::conv_causal(d_k, VS.st_k, L.k_conv, d_dyn_k, NKV, d_kc_t, nullptr, NKV * HD, nt, 1.0f / 3.0f, stream);
                strata::ink2::conv_causal(d_v, VS.st_v, L.v_conv, d_dyn_v, NKV, d_vc_t, nullptr, NKV * HD, nt, 1.0f / 3.0f, stream);
            } else {
                strata::ink2::conv_causal(d_k, VS.st_k, L.k_conv, nullptr, NKV, d_kc_t, nullptr, NKV * HD, nt, 1.0f / sqrtf(5.0f), stream);
                strata::ink2::conv_causal(d_v, VS.st_v, L.v_conv, nullptr, NKV, d_vc_t, nullptr, NKV * HD, nt, 1.0f / sqrtf(5.0f), stream);
            }

            int kv_len = L.global ? max_ctx : std::min(max_ctx, WIN);
            strata::ink2::head_clip_rms_kv(d_q, d_kc_t, d_vc_t, d_r, L.q_clip, L.r_clip,
                                           QK_CLIP, REL_CLIP, L.global ? ALPHA : 0.0f, FLOOR_POS, EPS,
                                           d_pos, VS.kc, VS.vc, kv_len, NH, NKV, HD, DREL, nt, stream);
            strata::ink2::attention_gated(d_q, d_r, d_sink, VS.kc, VS.vc, L.rel_bias, d_pos, kv_len,
                                          NH, NKV, HD, DREL, EXTENT, L.global ? 0 : WIN, d_gate, d_att, nt, stream);
            proj_single(L.wo, d_att, d_o, nt);

            if (boundary) {
                CUDA_CHECK(cudaMemcpyAsync(d_blocks + (size_t)n_blocks * blk_stride, d_h, (size_t)nt * H * 4, cudaMemcpyDeviceToDevice, stream));
                n_blocks++;
                strata::ink2::conv_causal(d_o, VS.st_attn, L.attn_post_conv, nullptr, 1, d_partial, nullptr, H, nt, 1.0f / sqrtf(5.0f), stream);
            } else {
                strata::ink2::conv_causal(d_o, VS.st_attn, L.attn_post_conv, nullptr, 1, d_partial, d_h, H, nt, 1.0f / sqrtf(5.0f), stream);
            }

            if (!has_msg) {
                const float* mnorm[1] = {L.ffn_norm};
                strata::ink2::attn_res_norm(d_blocks, blk_stride, n_blocks, d_partial, L.ffn_res_q, mnorm, 1, d_xm, H, nt, EPS, stream);
            } else {
                strata::ink2::attn_res_norm(d_blocks, blk_stride, n_blocks, d_partial, L.ffn_res_q, nullptr, 1, d_xin_raw, H, nt, EPS, stream);
                strata::ink2::loop_gate_norm(d_xin_raw, d_msg + (size_t)3 * nt * H,
                                             L.ctrl[3].down.type, L.ctrl[3].down.ptr,
                                             L.ctrl[3].forget.type, L.ctrl[3].forget.ptr,
                                             L.ctrl[3].gain.type, L.ctrl[3].gain.ptr,
                                             L.ffn_norm,
                                             d_cat_u, d_ctrl_g, d_ctrl_fg, d_ctrl_gn,
                                             d_xm, H, gate_rank, nt, EPS, stream);
            }
            strata::ink2::router_topk(d_xm, L.router_w, L.router_b, d_pick, d_rw, L.n_kept, H, TOPK, ROUTE_SCALE, nt, stream);

            if (track_cache && !clock_pool.empty()) {
                CUDA_CHECK(cudaMemcpyAsync(h_pick.data(), d_pick, nt * TOPK * 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int pi = 0; pi < nt * TOPK; ++pi) {
                    int e = h_pick[pi];
                    auto& rec = exp_meta[l][e];
                    if (rec.resident || rec.clock_slot >= 0) {
                        stat_hits++;
                        if (rec.clock_slot >= 0) clock_pool[rec.clock_slot].ref_bit = true;
                    } else {
                        stat_misses++;
                        stat_miss_bytes += rec.total_bytes;
                        if (!clock_pool.empty()) {
                            while (clock_pool[clock_hand].ref_bit) {
                                clock_pool[clock_hand].ref_bit = false;
                                clock_hand = (clock_hand + 1) % (int)clock_pool.size();
                            }
                            auto& sl = clock_pool[clock_hand];
                            if (sl.layer >= 0) {
                                auto& old = exp_meta[sl.layer][sl.e];
                                old.clock_slot = -1;
                                uint8_t* hd_base = nullptr;
                                CUDA_CHECK(cudaHostGetDevicePointer(&hd_base, old.h_gate, 0));
                                old.d_gate = hd_base;
                                old.d_up   = hd_base + old.gu_bytes;
                                old.d_down = hd_base + old.gu_bytes * 2;
                                auto& OL = layers[sl.layer];
                                CUDA_CHECK(cudaMemcpyAsync(OL.d_w_gate + sl.e, &old.d_gate, sizeof(void*), cudaMemcpyHostToDevice, stream));
                                CUDA_CHECK(cudaMemcpyAsync(OL.d_w_up   + sl.e, &old.d_up,   sizeof(void*), cudaMemcpyHostToDevice, stream));
                                CUDA_CHECK(cudaMemcpyAsync(OL.d_w_down + sl.e, &old.d_down, sizeof(void*), cudaMemcpyHostToDevice, stream));
                            }
                            CUDA_CHECK(cudaMemcpyAsync(sl.d_buf, rec.h_gate, rec.total_bytes, cudaMemcpyHostToDevice, stream));
                            sl.layer = l; sl.e = e; sl.ref_bit = true;
                            rec.clock_slot = clock_hand;
                            rec.d_gate = sl.d_buf;
                            rec.d_up   = sl.d_buf + rec.gu_bytes;
                            rec.d_down = sl.d_buf + rec.gu_bytes * 2;
                            CUDA_CHECK(cudaMemcpyAsync(L.d_w_gate + e, &rec.d_gate, sizeof(void*), cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(L.d_w_up   + e, &rec.d_up,   sizeof(void*), cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(L.d_w_down + e, &rec.d_down, sizeof(void*), cudaMemcpyHostToDevice, stream));
                            clock_hand = (clock_hand + 1) % (int)clock_pool.size();
                            stat_promotions++;
                        }
                    }
                }
            }

            strata::ink2::tq_moe_cached(L.tq_tab, d_xm, d_pick, d_rw, d_xq, d_xsc, d_xzs,
                                        d_act, d_aq, d_asc, d_azs, d_ypairs, d_moe, nt, TOPK, stream);
            strata::ink2::conv_causal(d_moe, VS.st_ffn, L.ffn_post_conv, nullptr, 1, d_h_next, d_partial, H, nt, 1.0f / sqrtf(5.0f), stream);
            std::swap(d_h, d_h_next);
        };

        if (!is_loop) {
            for (int l = 0; l < NL; ++l) run_visit(l, l, 0);
        } else {
            int v = 0;
            for (int l = 0; l < loop_start; ++l) run_visit(l, v++, 0);
            const int n0 = n_blocks;
            CUDA_CHECK(cudaMemcpyAsync(d_h0, d_h, (size_t)nt * H * 4, cudaMemcpyDeviceToDevice, stream));
            for (int p = 0; p < loop_passes; ++p) {
                if (p > 0) {
                    if (bank_blocks > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(d_bank, d_blocks + (size_t)(n0 + 1) * blk_stride,
                                                   (size_t)bank_blocks * blk_stride * 4, cudaMemcpyDeviceToDevice, stream));
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_bank_h, d_h, (size_t)nt * H * 4, cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_h, d_h0, (size_t)nt * H * 4, cudaMemcpyDeviceToDevice, stream));
                    n_blocks = n0;
                }
                for (int l = loop_start; l < loop_end; ++l) run_visit(l, v++, p);
            }
            for (int l = loop_end; l < NL; ++l) run_visit(l, v++, 0);
        }

        if (!want_logits) return 0;
        const float* onorm[1] = {out_norm};
        strata::ink2::attn_res_norm(d_blocks, blk_stride, n_blocks, d_h, out_res_q, onorm, 1, d_xm, H, nt, EPS, stream);
        const float* x_last = d_xm + (size_t)(nt - 1) * H;
        if (is_dense_type(out_head.type)) {
            strata::ink2::dense_gemv(out_head.type, out_head.ptr, x_last, d_logits, H, VOCAB, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(x_last, d_q8, H, 1, stream);
            strata::kernels::native_mmvq(out_head.type, out_head.ptr, d_q8, d_logits, H, VOCAB, 1, stream);
        }
        strata::ink2::softcap_f32(d_logits, VOCAB, LOGIT_CAP, stream);
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits, VOCAB * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return 0;
    };

    auto find_tok = [&](const std::string& name, int32_t fallback) -> int32_t {
        for (size_t i = 0; i < gm.vocab.size(); ++i) if (gm.vocab[i] == name) return (int32_t)i;
        return fallback;
    };
    const int32_t T_MODEL = find_tok("<|message_model|>", 200003);
    const int32_t T_THINKING = find_tok("<|content_thinking|>", 200010);
    const int32_t T_TEXT = find_tok("<|content_text|>", 200005);
    const int32_t T_END = find_tok("<|end_message|>", 200008);
    const int32_t T_STOP = find_tok("<|content_model_end_sampling|>", gm.eos_id);

    if (empty_think) {
        prompt_ids.push_back(T_MODEL);
        prompt_ids.push_back(T_THINKING);
        prompt_ids.push_back(T_END);
        prompt_ids.push_back(T_MODEL);
        prompt_ids.push_back(T_TEXT);
    }

    DryPenalty dry;
    dry.mult = dry_mult; dry.base = dry_base; dry.allowed = dry_allowed; dry.window = dry_window;
    std::mt19937_64 rng(seed);
    bool in_thinking = false, think_closed = false, saw_answer = empty_think;
    int think_tokens = 0;
    std::string think_buf;
    std::string close_reason;
    const int eff_reserve = (answer_reserve > 0 && gen_toks >= 1536) ? std::min(answer_reserve, std::max(512, gen_toks / 12)) : 0;
    const int think_budget = (eff_reserve > 0) ? (gen_toks - eff_reserve) : 0;

    // Prefill
    auto t_pf0 = std::chrono::steady_clock::now();
    for (size_t pos = 0; pos < prompt_ids.size(); pos += MAX_CHUNK) {
        size_t cnt = std::min((size_t)MAX_CHUNK, prompt_ids.size() - pos);
        std::vector<int32_t> chunk(prompt_ids.begin() + pos, prompt_ids.begin() + pos + cnt);
        bool is_last = (pos + cnt == prompt_ids.size());
        forward_chunk(chunk, (int)pos, is_last, false);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto t_pf1 = std::chrono::steady_clock::now();
    double pf_s = std::chrono::duration<double>(t_pf1 - t_pf0).count();

    auto pick_next = [&]() -> int32_t {
        if (think_closed && T_THINKING >= 0 && T_THINKING < VOCAB) h_logits[T_THINKING] = -1e30f;
        dry.apply(h_logits);
        return sample_logits(h_logits, temp, top_p, rng);
    };

    stat_hits = stat_misses = stat_promotions = stat_miss_bytes = 0;
    auto t_tg0 = std::chrono::steady_clock::now();
    std::vector<int32_t> gen_ids;
    int cur_pos = (int)prompt_ids.size();
    int32_t next_tok = pick_next();
    for (int step = 0; step < gen_toks; ++step) {
        gen_ids.push_back(next_tok);
        if (next_tok == gm.eos_id || next_tok == T_STOP) break;
        if (next_tok == T_THINKING) { in_thinking = true; }
        else if (next_tok == T_TEXT) { in_thinking = false; saw_answer = true; }
        else if (next_tok == T_END) { in_thinking = false; }
        else if (next_tok != T_MODEL) {
            dry.push(next_tok);
            if (in_thinking) {
                think_tokens++;
                if (next_tok >= 0 && (size_t)next_tok < gm.vocab.size()) {
                    think_buf += decode_gpt2_token(gm.vocab[next_tok]);
                    if (think_buf.size() > 14000) think_buf.erase(0, think_buf.size() - 7000);
                }
            }
        }

        bool trigger_close = false;
        if (in_thinking && !saw_answer && !think_closed) {
            if (think_budget > 0 && (step + 1) >= think_budget) {
                trigger_close = true; close_reason = "answer_reserve";
            } else if (think_loop_on && think_tokens >= 1024 && (think_tokens & 15) == 0 && ink_think_loop_hit(think_buf)) {
                trigger_close = true; close_reason = "think_loop";
            }
        }
        if (trigger_close) {
            think_closed = true;
            in_thinking = false;
            saw_answer = true;
            std::vector<int32_t> close_seq = {next_tok, T_END, T_MODEL, T_TEXT};
            gen_ids.push_back(T_END); gen_ids.push_back(T_MODEL); gen_ids.push_back(T_TEXT);
            forward_chunk(close_seq, cur_pos, true, true);
            cur_pos += (int)close_seq.size();
            step += 3;
            next_tok = pick_next();
            continue;
        }
        forward_chunk({next_tok}, cur_pos++, true, true);
        next_tok = pick_next();
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    printf("\n=== GENERATED (%zu tokens) ===\n", gen_ids.size());
    for (int32_t id : gen_ids) {
        if (id >= 0 && (size_t)id < gm.vocab.size()) printf("%s", decode_gpt2_token(gm.vocab[id]).c_str());
    }
    printf("\n=== BENCHMARK SUMMARY ===\n");
    printf("Guard   : dry_hits=%d think_closed=%s (reason=%s)\n", dry.hits, think_closed ? "true" : "false", close_reason.empty() ? "none" : close_reason.c_str());
    printf("Prefill : %zu tok in %.3f s (%.1f tok/s)\n", prompt_ids.size(), pf_s, prompt_ids.size() / std::max(pf_s, 1e-6));
    printf("Decode  : %zu tok in %.3f s (%.2f tok/s)\n", gen_ids.size(), tg_s, gen_ids.size() / std::max(tg_s, 1e-6));
    if (stat_hits + stat_misses > 0) {
        double hr = 100.0 * (double)stat_hits / (double)(stat_hits + stat_misses);
        double dma_mb = (double)stat_miss_bytes / (1024.0 * 1024.0) / std::max<size_t>(gen_ids.size(), 1);
        printf("Cache   : hits=%llu misses=%llu (hit_rate=%.2f%%) promotions=%llu cold_dma=%.1f MB/tok\n",
               (unsigned long long)stat_hits, (unsigned long long)stat_misses, hr,
               (unsigned long long)stat_promotions, dma_mb);
    }
    return 0;
}
