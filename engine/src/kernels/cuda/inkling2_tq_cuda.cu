#include "strata/kernels/inkling2_tq_cuda.hpp"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace strata::ink2 {

namespace {

static __device__ __forceinline__ int tq_dp4a_us(const uint32_t a, const int b, const int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ float tq_act(const float g, const float u, const float cg, const float cu) {
    return (cg * tanhf(g / cg)) * (1.0f / (1.0f + expf(-g))) * (cu * tanhf(u / cu));
}

// Q6_K row dequant + RMSNorm (one block per token, 256 threads)
__global__ void k_embed_q6k_norm(const uint8_t* __restrict__ W, const float* __restrict__ norm_w,
                                 const int32_t* __restrict__ ids, float* __restrict__ out,
                                 int H, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int id = ids[t];
    const int nb = H / 256;
    const uint8_t* row = W + (size_t)id * nb * 210;
    float* y = out + (size_t)t * H;

    float ss = 0.0f;
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* b = row + bi * 210;
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        const half d_h = *reinterpret_cast<const half*>(b + 208);
        const float d = __half2float(d_h);

        // Each thread decodes 1 element of this 256-element block!
        const int n = tid >> 7;          // 0 or 1
        const int rem = tid & 127;
        const int qgrp = rem >> 5;       // 0..3
        const int l = rem & 31;          // 0..31
        const int is = l >> 4;           // 0 or 1
        const uint8_t* ql_p = ql + n * 64;
        const uint8_t* qh_p = qh + n * 32;
        const int8_t* sc_p = sc + n * 8;
        int q = 0;
        int s_idx = 0;
        if (qgrp == 0) { q = ((ql_p[l] & 0x0f) | (((qh_p[l] >> 0) & 3) << 4)) - 32; s_idx = is + 0; }
        else if (qgrp == 1) { q = ((ql_p[l + 32] & 0x0f) | (((qh_p[l] >> 2) & 3) << 4)) - 32; s_idx = is + 2; }
        else if (qgrp == 2) { q = ((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) - 32; s_idx = is + 4; }
        else { q = ((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) - 32; s_idx = is + 6; }
        const float v = d * (float)sc_p[s_idx] * (float)q;
        y[bi * 256 + tid] = v;
        ss += v * v;
    }
    __shared__ float sm[8];
    for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffu, v, o);
        sm[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < H; i += 256) {
        y[i] = y[i] * inv * norm_w[i];
    }
}

// Generic row dequant (Q8_0=8, BF16=30, F16=1, F32=0) + RMSNorm (one block per token, 256 threads)
__global__ void k_embed_other_norm(int ggml_type, const uint8_t* __restrict__ W, const float* __restrict__ norm_w,
                                   const int32_t* __restrict__ ids, float* __restrict__ out,
                                   int H, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int id = ids[t];
    float* y = out + (size_t)t * H;
    float ss = 0.0f;

    if (ggml_type == 8) {
        const uint8_t* row = W + (size_t)id * (H / 32) * 34;
        for (int i = tid; i < H; i += 256) {
            const uint8_t* b = row + (i >> 5) * 34;
            const float d = __half2float(*reinterpret_cast<const half*>(b));
            const int q = (int)reinterpret_cast<const int8_t*>(b + 2)[i & 31];
            const float v = d * (float)q;
            y[i] = v;
            ss += v * v;
        }
    } else if (ggml_type == 30) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(W) + (size_t)id * H;
        for (int i = tid; i < H; i += 256) {
            const float v = __uint_as_float((uint32_t)row[i] << 16);
            y[i] = v;
            ss += v * v;
        }
    } else if (ggml_type == 1) {
        const half* row = reinterpret_cast<const half*>(W) + (size_t)id * H;
        for (int i = tid; i < H; i += 256) {
            const float v = __half2float(row[i]);
            y[i] = v;
            ss += v * v;
        }
    } else {
        const float* row = reinterpret_cast<const float*>(W) + (size_t)id * H;
        for (int i = tid; i < H; i += 256) {
            const float v = row[i];
            y[i] = v;
            ss += v * v;
        }
    }

    __shared__ float sm[8];
    for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffu, v, o);
        sm[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < H; i += 256) {
        y[i] = y[i] * inv * norm_w[i];
    }
}

// Warp-per-row dense GEMV for BF16 (30), F16 (1), and F32 (0): Grid (n_out, n_tok), Block 32.
__global__ void __launch_bounds__(32) k_dense_gemv(int ggml_type, const void* __restrict__ W,
                                                   const float* __restrict__ x, float* __restrict__ y,
                                                   int n_in, int n_out) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (r >= n_out) return;
    const float* xt = x + (size_t)t * n_in;
    float acc = 0.0f;
    if (ggml_type == 30) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + (size_t)r * n_in;
        for (int i = lane; i < n_in; i += 32) {
            acc = fmaf(__uint_as_float((uint32_t)wr[i] << 16), xt[i], acc);
        }
    } else if (ggml_type == 1) {
        const half* wr = reinterpret_cast<const half*>(W) + (size_t)r * n_in;
        for (int i = lane; i < n_in; i += 32) {
            acc = fmaf(__half2float(wr[i]), xt[i], acc);
        }
    } else {
        const float* wr = reinterpret_cast<const float*>(W) + (size_t)r * n_in;
        for (int i = lane; i < n_in; i += 32) {
            acc = fmaf(wr[i], xt[i], acc);
        }
    }
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(size_t)t * n_out + r] = acc;
}

// Loop controller helper 1: concat([unit_rms(cur), unit_rms(msg)]) -> cat_out [n_tok, 2*H]
__global__ void k_concat_unit_rms(const float* __restrict__ cur, const float* __restrict__ msg,
                                  float* __restrict__ cat_out, int H, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* ct = cur + (size_t)t * H;
    const float* mt = msg + (size_t)t * H;
    float sc = 0.0f, sm_v = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float cv = ct[i], mv = mt[i];
        sc += cv * cv;
        sm_v += mv * mv;
    }
    __shared__ float s0[8], s1[8];
    for (int o = 16; o >= 1; o >>= 1) {
        sc += __shfl_xor_sync(0xffffffffu, sc, o);
        sm_v += __shfl_xor_sync(0xffffffffu, sm_v, o);
    }
    if ((tid & 31) == 0) { s0[tid >> 5] = sc; s1[tid >> 5] = sm_v; }
    __syncthreads();
    if (tid < 8) {
        float v0 = s0[tid], v1 = s1[tid];
        for (int o = 4; o >= 1; o >>= 1) {
            v0 += __shfl_xor_sync(0xffu, v0, o);
            v1 += __shfl_xor_sync(0xffu, v1, o);
        }
        s0[0] = rsqrtf(v0 / (float)H + eps);
        s1[0] = rsqrtf(v1 / (float)H + eps);
    }
    __syncthreads();
    const float ic = s0[0], im = s1[0];
    float* dst = cat_out + (size_t)t * (2 * H);
    for (int i = tid; i < H; i += 256) {
        dst[i] = ct[i] * ic;
        dst[H + i] = mt[i] * im;
    }
}

// Loop controller helper 2: v = cur - tanh(fg)*cur + tanh(gn)*msg, then weighted RMSNorm -> out [n_tok, H]
__global__ void k_ctrl_blend_rms(const float* __restrict__ cur, const float* __restrict__ msg,
                                 const float* __restrict__ fg, const float* __restrict__ gn,
                                 const float* __restrict__ norm_w, float* __restrict__ out,
                                 int H, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t off = (size_t)t * H;
    float* yt = out + off;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float c = cur[off + i];
        const float m = msg[off + i];
        const float v = c - tanhf(fg[off + i]) * c + tanhf(gn[off + i]) * m;
        yt[i] = v;
        ss += v * v;
    }
    __shared__ float sm[8];
    for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffu, v, o);
        sm[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < H; i += 256) {
        yt[i] = yt[i] * inv * norm_w[i];
    }
}

// Block attention residual + final weighted RMSNorm per query q in [0, nq).
// Grid: (n_tok, nq), Block: 256.
__global__ void k_attn_res_norm(const float* __restrict__ blocks, int block_stride, int n_blocks,
                                const float* __restrict__ cur, const float* __restrict__ queries,
                                const float* nw0, const float* nw1, const float* nw2,
                                float* __restrict__ out, int H, int n_tok, float eps) {
    const int t = blockIdx.x;
    const int q = blockIdx.y;
    const int tid = threadIdx.x;
    const int ns = n_blocks + 1; // up to 9 states
    const float* qry = queries + (size_t)q * H;
    const float* nw = (q == 0) ? nw0 : (q == 1 ? nw1 : nw2);

    __shared__ float s_inv[32];
    __shared__ float s_w[32];
    __shared__ float sm[8];

    const float inv_sqrt_h = rsqrtf((float)H);
    for (int s = 0; s < ns; ++s) {
        const float* src = (s < n_blocks) ? (blocks + (size_t)s * block_stride + (size_t)t * H) : (cur + (size_t)t * H);
        float ss = 0.0f;
        float dot = 0.0f;
        for (int i = tid; i < H; i += 256) {
            const float v = src[i];
            ss += v * v;
            dot += v * qry[i];
        }
        for (int o = 16; o >= 1; o >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, o);
            dot += __shfl_xor_sync(0xffffffffu, dot, o);
        }
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
        __syncthreads();
        if (tid < 8) {
            float v = sm[tid];
            for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffu, v, o);
            if (tid == 0) s_inv[s] = rsqrtf(v / (float)H + eps);
        }
        __syncthreads();
        if ((tid & 31) == 0) sm[tid >> 5] = dot;
        __syncthreads();
        if (tid < 8) {
            float v = sm[tid];
            for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffu, v, o);
            if (tid == 0) s_w[s] = v * s_inv[s] * inv_sqrt_h;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float mx = s_w[0];
        for (int s = 1; s < ns; ++s) mx = fmaxf(mx, s_w[s]);
        float sum = 0.0f;
        for (int s = 0; s < ns; ++s) { s_w[s] = expf(s_w[s] - mx); sum += s_w[s]; }
        const float isum = 1.0f / sum;
        for (int s = 0; s < ns; ++s) s_w[s] *= isum;
    }
    __syncthreads();

    float* dst = out + ((size_t)q * n_tok + t) * H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float acc = 0.0f;
        for (int s = 0; s < ns; ++s) {
            const float* src = (s < n_blocks) ? (blocks + (size_t)s * block_stride + (size_t)t * H) : (cur + (size_t)t * H);
            acc += s_w[s] * (src[i] * s_inv[s]);
        }
        dst[i] = acc;
        ss += acc * acc;
    }
    if (nw) {
        for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
        __syncthreads();
        if (tid < 8) {
            float v = sm[tid];
            for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffu, v, o);
            if (tid == 0) sm[0] = rsqrtf(v / (float)H + eps);
        }
        __syncthreads();
        const float inv = sm[0];
        for (int i = tid; i < H; i += 256) dst[i] = dst[i] * inv * nw[i];
    }
}

// 4-tap causal short conv (GGUF layout w[c*4 + lag], oldest-first; dyn[t, head, 0..3] newest-first).
__global__ void k_conv_causal(const float* __restrict__ x, float* __restrict__ state,
                              const float* __restrict__ w, const float* __restrict__ dyn,
                              int heads, float* __restrict__ y, const float* __restrict__ resid_add,
                              int C, int n_tok, float scale) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = state[c * 3 + 0];
    float h1 = state[c * 3 + 1];
    float h2 = state[c * 3 + 2];
    const float w0 = w[c * 4 + 0];
    const float w1 = w[c * 4 + 1];
    const float w2 = w[c * 4 + 2];
    const float w3 = w[c * 4 + 3];
    const int hd = dyn ? (c / (C / heads)) : 0;
    for (int t = 0; t < n_tok; ++t) {
        const size_t at = (size_t)t * C + c;
        const float xt = x[at];
        float v;
        if (dyn) {
            const float* d = dyn + ((size_t)t * heads + hd) * 4;
            v = (w3 + d[0]) * xt + (w2 + d[1]) * h2 + (w1 + d[2]) * h1 + (w0 + d[3]) * h0;
        } else {
            v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt;
        }
        v = (v + xt) * scale;
        y[at] = resid_add ? (resid_add[at] + v) : v;
        h0 = h1; h1 = h2; h2 = xt;
    }
    state[c * 3 + 0] = h0;
    state[c * 3 + 1] = h1;
    state[c * 3 + 2] = h2;
}

// Q/K/V/R head clip + V RMS norm + FP16 KV cache store
__global__ void k_head_clip_q(float* __restrict__ q, const float* __restrict__ q_clip,
                              float qk_thr, float alpha, float floor_pos,
                              const int32_t* __restrict__ pos, int n_head, int hd) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 32 threads, 4 elems each (hd=128)
    float* row = q + ((size_t)t * n_head + h) * hd;
    const float* sc = q_clip + h * hd;
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = row[lane + j * 32] * sc[lane + j * 32];
        ss += v[j] * v[j];
    }
    for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float mul = fminf(1.0f, qk_thr / (sqrtf(ss) + 1e-6f));
    if (alpha > 0.0f) {
        const float p1 = (float)(pos[t] + 1);
        mul *= 1.0f + alpha * logf(fmaxf(1.0f, p1 / floor_pos));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) row[lane + j * 32] = v[j] * mul;
}

__global__ void k_head_clip_r(float* __restrict__ r, const float* __restrict__ r_clip,
                              float r_thr, float alpha, float floor_pos,
                              const int32_t* __restrict__ pos, int n_head, int d_rel) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 16 threads (d_rel=16)
    if (lane >= d_rel) return;
    float* row = r + ((size_t)t * n_head + h) * d_rel;
    float v = row[lane] * r_clip[h * d_rel + lane];
    float ss = v * v;
    for (int o = 8; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffu, ss, o);
    float mul = fminf(1.0f, r_thr / (sqrtf(ss) + 1e-6f));
    if (alpha > 0.0f) {
        const float p1 = (float)(pos[t] + 1);
        mul *= 1.0f + alpha * logf(fmaxf(1.0f, p1 / floor_pos));
    }
    row[lane] = v * mul;
}

__global__ void k_kv_prep_store(const float* __restrict__ k, const float* __restrict__ v,
                                float qk_thr, float eps, const int32_t* __restrict__ pos,
                                half* __restrict__ kc, half* __restrict__ vc, int max_ctx,
                                int n_kv, int hd) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 32 threads, 4 elems each
    const int p = pos[t] % max_ctx;
    const float* kr = k + ((size_t)t * n_kv + h) * hd;
    const float* vr = v + ((size_t)t * n_kv + h) * hd;
    half* ko = kc + ((size_t)p * n_kv + h) * hd;
    half* vo = vc + ((size_t)p * n_kv + h) * hd;
    float kv[4], vv[4];
    float sk = 0.0f, sv = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        kv[j] = kr[lane + j * 32]; sk += kv[j] * kv[j];
        vv[j] = vr[lane + j * 32]; sv += vv[j] * vv[j];
    }
    for (int o = 16; o >= 1; o >>= 1) {
        sk += __shfl_xor_sync(0xffffffffu, sk, o);
        sv += __shfl_xor_sync(0xffffffffu, sv, o);
    }
    const float mk = fminf(1.0f, qk_thr / (sqrtf(sk) + 1e-6f));
    const float mv = rsqrtf(sv / (float)hd + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ko[lane + j * 32] = __float2half(kv[j] * mk);
        vo[lane + j * 32] = __float2half(vv[j] * mv);
    }
}

// Gated relative-bias attention with per-head sink (one warp per (token, q_head), online softmax over FP16 KV cache)
__global__ void k_attention_gated(const float* __restrict__ q, const float* __restrict__ r,
                                  const float* __restrict__ sinks, const half* __restrict__ kc,
                                  const half* __restrict__ vc, const float* __restrict__ rel_bias,
                                  const int32_t* __restrict__ pos, int max_ctx,
                                  int n_head, int n_kv, int hd, int d_rel, int extent, int window,
                                  const float* __restrict__ gate, float* __restrict__ out) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x; // 32 threads, 4 elems each for hd=128
    const int kh = h / (n_head / n_kv);
    const int p = pos[t];
    const int j0 = (window > 0 && p >= window) ? (p - window + 1) : 0;
    const float qscale = rsqrtf((float)hd);

    const float* qr = q + ((size_t)t * n_head + h) * hd;
    const float* rr = r + ((size_t)t * n_head + h) * d_rel;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qr[lane + i * 32] * qscale;
    const float rv = (lane < d_rel) ? rr[lane] : 0.0f;

    float m_max = sinks[(size_t)t * n_head + h];
    float l_sum = 1.0f; // exp(sink - sink)
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = j0; j <= p; ++j) {
        const int cell = j % max_ctx;
        const half* kj = kc + ((size_t)cell * n_kv + kh) * hd;
        const half* vj = vc + ((size_t)cell * n_kv + kh) * hd;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * __half2float(kj[lane + i * 32]);
        for (int o = 16; o >= 1; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

        const int dist = p - j;
        float rb = 0.0f;
        if (dist < extent) {
            rb = (lane < d_rel) ? (rv * rel_bias[(size_t)dist * d_rel + lane]) : 0.0f;
            for (int o = 8; o >= 1; o >>= 1) rb += __shfl_xor_sync(0xffffffffu, rb, o);
            rb = __shfl_sync(0xffffffffu, rb, 0);
        }
        const float sc = dot + rb;
        const float new_m = fmaxf(m_max, sc);
        const float exp_old = expf(m_max - new_m);
        const float exp_new = expf(sc - new_m);
        l_sum = l_sum * exp_old + exp_new;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * exp_old + exp_new * __half2float(vj[lane + i * 32]);
        m_max = new_m;
    }

    const float inv_l = 1.0f / l_sum;
    const float* gr = gate + ((size_t)t * n_head + h) * hd;
    float* oo = out + ((size_t)t * n_head + h) * hd;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g = gr[lane + i * 32];
        const float sig = 1.0f / (1.0f + expf(-g));
        oo[lane + i * 32] = (acc[i] * inv_l) * sig;
    }
}

// Router matvec + sigmoid + bias top-k (one block per token, 256 threads)
__global__ void k_router_topk(const float* __restrict__ x, const float* __restrict__ rw_mat,
                              const float* __restrict__ rb, int32_t* __restrict__ pick,
                              float* __restrict__ rw_out, int n_kept, int H, int topk, float route_scale) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xt = x + (size_t)t * H;
    __shared__ float s_prob[512];
    __shared__ float s_score[512];

    for (int e = warp; e < n_kept; e += 8) {
        const float* we = rw_mat + (size_t)e * H;
        float acc = 0.0f;
        for (int i = lane; i < H; i += 32) acc = fmaf(xt[i], we[i], acc);
        for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            const float p = 1.0f / (1.0f + expf(-acc));
            s_prob[e] = p;
            s_score[e] = p + rb[e];
        }
    }
    __syncthreads();
    if (tid == 0) {
        int32_t ids[16];
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            int best = -1;
            float best_s = -1e30f;
            for (int e = 0; e < n_kept; ++e) {
                if (s_score[e] > best_s) { best_s = s_score[e]; best = e; }
            }
            ids[k] = best;
            s_score[best] = -1e30f;
            wsum += s_prob[best];
        }
        const float inv = (wsum > 0.0f) ? (route_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            pick[(size_t)t * topk + k] = ids[k];
            rw_out[(size_t)t * topk + k] = s_prob[ids[k]] * inv;
        }
    }
}

// ---- TQ Cached Experts (per-expert pointer table: VRAM OR mapped pinned host RAM!) ----
static __device__ __forceinline__ void tq_fwht64(float& a0, float& a1, const int lane) {
    const float u = a0 + a1, v = a0 - a1;
    a0 = u; a1 = v;
#pragma unroll
    for (int h = 16; h >= 1; h >>= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, a0, h);
        const float o1 = __shfl_xor_sync(0xffffffffu, a1, h);
        const bool hi = (lane & h) != 0;
        a0 = hi ? (o0 - a0) : (a0 + o0);
        a1 = hi ? (o1 - a1) : (a1 + o1);
    }
    a0 *= 0.125f; a1 *= 0.125f;
}

static __device__ __forceinline__ void tq_q16_write(float val, int lane, int32_t* xq, float* xsc, int32_t* xzs,
                                                    size_t q_base, size_t sc_base, int half_idx) {
    float amax = fabsf(val);
    for (int o = 8; o >= 1; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv);
    q = max(-127, min(127, q));
    xq[q_base + lane] = (int32_t)((uint32_t)(uint8_t)(int8_t)q * 0x01010101u);
    int zs = q;
    for (int o = 8; o >= 1; o >>= 1) zs += __shfl_xor_sync(0xffffffffu, zs, o);
    if ((lane & 15) == 0) {
        const size_t idx = sc_base + half_idx * 2 + (lane >> 4);
        xsc[idx] = sc; xzs[idx] = zs;
    }
}

__global__ void __launch_bounds__(32) k_tq_rot_f32_q8(const float* __restrict__ x, const float* __restrict__ sign,
                                                      int32_t* __restrict__ xq, float* __restrict__ xsc,
                                                      int32_t* __restrict__ xzs, int H) {
    const int b = blockIdx.x, row = blockIdx.y, lane = threadIdx.x & 31;
    const size_t off = (size_t)row * H;
    float a0 = x[off + b * 64 + lane] * sign[b * 64 + lane];
    float a1 = x[off + b * 64 + 32 + lane] * sign[b * 64 + 32 + lane];
    tq_fwht64(a0, a1, lane);
    const size_t sc_base = (size_t)row * (H >> 4) + (size_t)b * 4;
    tq_q16_write(a0, lane, xq, xsc, xzs, off + b * 64, sc_base, 0);
    tq_q16_write(a1, lane, xq, xsc, xzs, off + b * 64 + 32, sc_base, 1);
}

__global__ void __launch_bounds__(32) k_tq_rot_f32_col_q8(const float* __restrict__ x, const int32_t* __restrict__ pick,
                                                          const TqExpertTable tab, int32_t* __restrict__ xq,
                                                          float* __restrict__ xsc, int32_t* __restrict__ xzs, int topk) {
    const int b = blockIdx.x, p = blockIdx.y, lane = threadIdx.x & 31;
    const int e = pick[p];
    const int row = p / topk;
    const size_t in_off = (size_t)row * tab.H;
    float a0 = x[in_off + b * 64 + lane] * tab.sign_in[b * 64 + lane];
    float a1 = x[in_off + b * 64 + 32 + lane] * tab.sign_in[b * 64 + 32 + lane];
    tq_fwht64(a0, a1, lane);
    if (tab.col_gu && tab.col_gu[e]) {
        const half* ce = tab.col_gu[e] + b * 64;
        a0 *= __half2float(ce[lane]);
        a1 *= __half2float(ce[32 + lane]);
    }
    const size_t out_off = (size_t)p * tab.H;
    const size_t sc_base = (size_t)p * (tab.H >> 4) + (size_t)b * 4;
    tq_q16_write(a0, lane, xq, xsc, xzs, out_off + b * 64, sc_base, 0);
    tq_q16_write(a1, lane, xq, xsc, xzs, out_off + b * 64 + 32, sc_base, 1);
}

__global__ void __launch_bounds__(32) k_tq_rot_act_q8(const float* __restrict__ act, const int32_t* __restrict__ pick,
                                                      const TqExpertTable tab, int32_t* __restrict__ aq,
                                                      float* __restrict__ asc, int32_t* __restrict__ azs) {
    const int b = blockIdx.x, p = blockIdx.y, lane = threadIdx.x & 31;
    const int e = pick[p];
    if (b * 64 >= tab.d_ff[e]) return;
    const float* sgn = tab.sign_ff[e];
    const size_t off = (size_t)p * tab.max_d_ff;
    float a0 = act[off + b * 64 + lane] * sgn[b * 64 + lane];
    float a1 = act[off + b * 64 + 32 + lane] * sgn[b * 64 + 32 + lane];
    tq_fwht64(a0, a1, lane);
    if (tab.col_dn && tab.col_dn[e]) {
        const half* ce = tab.col_dn[e] + b * 64;
        a0 *= __half2float(ce[lane]);
        a1 *= __half2float(ce[32 + lane]);
    }
    const size_t sc_base = (size_t)p * (tab.max_d_ff >> 4) + (size_t)b * 4;
    tq_q16_write(a0, lane, aq, asc, azs, off + b * 64, sc_base, 0);
    tq_q16_write(a1, lane, aq, asc, azs, off + b * 64 + 32, sc_base, 1);
}

static __device__ __forceinline__ constexpr int tq_tb(int kb) {
    return (kb == 1) ? 34 : (kb == 15) ? 50 : 66;
}

static __device__ __forceinline__ void tq1_st(const uint32_t* tw, bool odd, uint32_t (&ST)[9]) {
    uint32_t s0, SB[8];
    if (odd) { s0 = tw[0] >> 16; for (int k = 0; k < 8; ++k) SB[k] = tw[k + 1]; }
    else { s0 = tw[0] & 0xffffu; for (int k = 0; k < 8; ++k) SB[k] = __funnelshift_r(tw[k], tw[k + 1], 16); }
    s0 &= 0x3fffu;
    ST[0] = s0 | (SB[0] << 14);
    for (int w = 1; w < 8; ++w) ST[w] = (SB[w - 1] >> 18) | (SB[w] << 14);
    ST[8] = SB[7] >> 18;
}

static __device__ __forceinline__ uint32_t tq1_state(const uint32_t (&ST)[9], int r, int c) {
    const int b = 16 * r + c;
    const uint64_t ch = (uint64_t)ST[b >> 5] | ((uint64_t)ST[(b >> 5) + 1] << 32);
    return (uint32_t)(ch >> (b & 31)) & 0x3fffu;
}

static __device__ __forceinline__ void tq15_st(const uint32_t* tw, bool odd, uint32_t (&ST)[13]) {
    uint32_t s0, SB[12];
    if (odd) { s0 = tw[0] >> 16; for (int k = 0; k < 12; ++k) SB[k] = tw[k + 1]; }
    else { s0 = tw[0] & 0xffffu; for (int k = 0; k < 12; ++k) SB[k] = __funnelshift_r(tw[k], tw[k + 1], 16); }
    s0 &= 0x3fffu;
    ST[0] = s0 | (SB[0] << 14);
    for (int w = 1; w < 12; ++w) ST[w] = (SB[w - 1] >> 18) | (SB[w] << 14);
    ST[12] = SB[11] >> 18;
}

static __device__ __forceinline__ uint64_t tq15_row_ch(const uint32_t (&ST)[13], int r) {
    const int w = (3 * r) >> 2;
    const uint64_t ch = (uint64_t)ST[w] | ((uint64_t)ST[w + 1] << 32);
    return ch >> ((24 * r) & 31);
}

static __device__ __forceinline__ void tq_strip_q8(const uint8_t* Ws, const int32_t* xq_row,
                                                   const float* xsc_row, const int32_t* xzs_row,
                                                   uint32_t* sm_warp, int jb, int je, int kb, int lane,
                                                   float (&acc)[16]) {
    const int TB = tq_tb(kb);
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (int j0 = jb; j0 < je; j0 += 32) {
        const int nt = min(32, je - j0);
        const uint2* src = reinterpret_cast<const uint2*>(Ws + (size_t)j0 * TB);
        const int n8 = (nt * TB + 7) >> 3;
        __syncwarp();
        for (int i = lane; i < n8; i += 32) {
            const uint2 q = src[i];
            sm_warp[2 * i] = q.x; sm_warp[2 * i + 1] = q.y;
        }
        __syncwarp();
        if (lane < nt) {
            const int j = j0 + lane;
            const int4* xq4 = reinterpret_cast<const int4*>(xq_row + j * 16);
            int xq[16];
            for (int c = 0; c < 4; ++c) {
                const int4 q = __ldg(xq4 + c);
                xq[4*c] = q.x; xq[4*c+1] = q.y; xq[4*c+2] = q.z; xq[4*c+3] = q.w;
            }
            const float sc = xsc_row[j];
            const int z5 = 510 * xzs_row[j];
            const int off = TB * lane;
            const uint32_t* tw = sm_warp + (off >> 2);
            if (kb == 1) {
                uint32_t ST[9];
                tq1_st(tw, (off & 2) != 0, ST);
                for (int r = 0; r < 16; ++r) {
                    int ia = 0;
                    for (int c = 0; c < 16; ++c) ia = tq_dp4a_us(tq1_state(ST, r, c) * 34038481u + 76625530u, xq[c], ia);
                    acc[r] = fmaf(sc, (float)(ia - z5), acc[r]);
                }
            } else if (kb == 15) {
                uint32_t ST[13];
                tq15_st(tw, (off & 2) != 0, ST);
                for (int r = 0; r < 16; ++r) {
                    const uint64_t ch = tq15_row_ch(ST, r);
                    int ia = 0;
                    for (int c = 0; c < 16; ++c) ia = tq_dp4a_us(((uint32_t)(ch >> ((3 * c) >> 1)) & 0x3fffu) * 34038481u + 76625530u, xq[c], ia);
                    acc[r] = fmaf(sc, (float)(ia - z5), acc[r]);
                }
            } else {
                uint32_t s0, SB[16];
                if (off & 2) { s0 = tw[0] >> 16; for (int k = 0; k < 16; ++k) SB[k] = tw[k + 1]; }
                else { s0 = tw[0] & 0xffffu; for (int k = 0; k < 16; ++k) SB[k] = __funnelshift_r(tw[k], tw[k + 1], 16); }
                s0 &= 0x3fffu;
                uint32_t lo = s0 | (SB[0] << 14);
                for (int r = 0; r < 16; ++r) {
                    const uint32_t hi = (SB[r] >> 18) | (r < 15 ? (SB[r + 1] << 14) : 0u);
                    const uint64_t ch = (uint64_t)lo | ((uint64_t)hi << 32);
                    int ia = 0;
                    for (int c = 0; c < 16; ++c) ia = tq_dp4a_us(((uint32_t)(ch >> (2 * c)) & 0x3fffu) * 34038481u + 76625530u, xq[c], ia);
                    acc[r] = fmaf(sc, (float)(ia - z5), acc[r]);
                    lo = hi;
                }
            }
        }
    }
    for (int r = 0; r < 16; ++r) {
        float v = acc[r];
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[r] = v;
    }
}

template <int KS>
__global__ void __launch_bounds__(128) k_tq_gu_cached(const TqExpertTable tab, const int32_t* __restrict__ pick,
                                                      const int32_t* __restrict__ xq, const float* __restrict__ xsc,
                                                      const int32_t* __restrict__ xzs, float* __restrict__ act, int topk) {
    constexpr int SPB = 4 / KS;
    __shared__ uint32_t sm[4][32 * 66 / 4 + 2];
    __shared__ float red_g[4][16], red_u[4][16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sl = warp / KS, part = warp % KS;
    const int strip = blockIdx.x * SPB + sl;
    const int p = blockIdx.y, t = p / topk, e = pick[p];
    const int d_ff = tab.d_ff[e];
    if (strip * 16 >= d_ff) return;

    const int kb = tab.kb[e];
    const int TB = tq_tb(kb);
    const int nc = tab.H >> 4;
    const int L = (((nc + KS - 1) / KS) + 3) & ~3;
    const int jb = min(nc, part * L), je = min(nc, jb + L);
    const int x_idx = tab.has_col ? p : t;
    const int32_t* xq_row = xq + (size_t)x_idx * tab.H;
    const float* xsc_row = xsc + (size_t)x_idx * nc;
    const int32_t* xzs_row = xzs + (size_t)x_idx * nc;

    float acc[16];
    tq_strip_q8(tab.w_gate[e] + (size_t)strip * nc * TB, xq_row, xsc_row, xzs_row, sm[warp], jb, je, kb, lane, acc);
    if (lane < 16) { float v = 0; for (int r = 0; r < 16; ++r) if (r == lane) v = acc[r]; red_g[warp][lane] = v; }
    tq_strip_q8(tab.w_up[e] + (size_t)strip * nc * TB, xq_row, xsc_row, xzs_row, sm[warp], jb, je, kb, lane, acc);
    if (lane < 16) { float v = 0; for (int r = 0; r < 16; ++r) if (r == lane) v = acc[r]; red_u[warp][lane] = v; }
    if constexpr (KS > 1) __syncthreads();
    if (part == 0 && lane < 16) {
        float gv = red_g[warp][lane], uv = red_u[warp][lane];
        if constexpr (KS > 1) for (int k = 1; k < KS; ++k) { gv += red_g[warp + k][lane]; uv += red_u[warp + k][lane]; }
        const int row = strip * 16 + lane;
        gv *= __half2float(tab.gain_gate[e][row]) * (1.0f / 147.8f);
        uv *= __half2float(tab.gain_up[e][row]) * (1.0f / 147.8f);
        act[(size_t)p * tab.max_d_ff + row] = tq_act(gv, uv, tab.gate_cap, tab.up_cap);
    }
}

template <int KS>
__global__ void __launch_bounds__(128) k_tq_down_cached(const TqExpertTable tab, const int32_t* __restrict__ pick,
                                                        const int32_t* __restrict__ aq, const float* __restrict__ asc,
                                                        const int32_t* __restrict__ azs, float* __restrict__ y) {
    constexpr int SPB = 4 / KS;
    __shared__ uint32_t sm[4][32 * 66 / 4 + 2];
    __shared__ float red[4][16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sl = warp / KS, part = warp % KS;
    const int strip = blockIdx.x * SPB + sl;
    const int p = blockIdx.y, e = pick[p];
    if (strip * 16 >= tab.H) return;

    const int d_ff = tab.d_ff[e], kb = tab.kb_dn ? tab.kb_dn[e] : tab.kb[e], TB = tq_tb(kb);
    const int nc = d_ff >> 4;
    const int L = (((nc + KS - 1) / KS) + 3) & ~3;
    const int jb = min(nc, part * L), je = min(nc, jb + L);
    const int32_t* aq_row = aq + (size_t)p * tab.max_d_ff;
    const float* asc_row = asc + (size_t)p * (tab.max_d_ff >> 4);
    const int32_t* azs_row = azs + (size_t)p * (tab.max_d_ff >> 4);

    float acc[16];
    tq_strip_q8(tab.w_down[e] + (size_t)strip * nc * TB, aq_row, asc_row, azs_row, sm[warp], jb, je, kb, lane, acc);
    if (lane < 16) { float v = 0; for (int r = 0; r < 16; ++r) if (r == lane) v = acc[r]; red[warp][lane] = v; }
    if constexpr (KS > 1) __syncthreads();
    if (part == 0 && lane < 16) {
        float v = red[warp][lane];
        if constexpr (KS > 1) for (int k = 1; k < KS; ++k) v += red[warp + k][lane];
        const int row = strip * 16 + lane;
        y[(size_t)p * tab.H + row] = v * __half2float(tab.gain_down[e][row]) * (1.0f / 147.8f);
    }
}

__global__ void k_moe_combine(const float* __restrict__ y_pairs, const float* __restrict__ rw,
                              float* __restrict__ moe_out, int H, int topk, int n_tok) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= H) return;
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        sum = fmaf(rw[(size_t)t * topk + k], y_pairs[((size_t)t * topk + k) * H + c], sum);
    }
    moe_out[(size_t)t * H + c] = sum;
}

__global__ void k_softcap(float* __restrict__ z, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = cap * tanhf(z[i] / cap);
}


// ---- Fast Expert-Grouped 1-Row-Per-Thread Prompt Prefill (reuses TQ weight reads across up to 8 tokens/expert) ----
struct ExpTile {
    int e;
    int cnt;
    int pair_idx[8];
};

__global__ void k_group_pairs(const int32_t* __restrict__ pick, int pairs, int n_kept,
                              ExpTile* __restrict__ tiles, int* __restrict__ n_tiles_out) {
    // pairs <= 256 (MAX_CHUNK=32 * TOPK=8), single-block O(pairs) bucketing -> < 3 us
    __shared__ int head[384];
    __shared__ int next_p[256];
    for (int i = threadIdx.x; i < n_kept; i += blockDim.x) head[i] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int p = pairs - 1; p >= 0; --p) {
            int e = pick[p];
            next_p[p] = head[e];
            head[e] = p;
        }
        int nt = 0;
        for (int e = 0; e < n_kept; ++e) {
            int cur = head[e];
            while (cur >= 0) {
                ExpTile tl;
                tl.e = e;
                int c = 0;
                while (cur >= 0 && c < 8) {
                    tl.pair_idx[c++] = cur;
                    cur = next_p[cur];
                }
                tl.cnt = c;
                tiles[nt++] = tl;
            }
        }
        *n_tiles_out = nt;
    }
}

__global__ void __launch_bounds__(128) k_tq_gu_grouped(const TqExpertTable tab,
                                                       const ExpTile* __restrict__ tiles,
                                                       const int* __restrict__ n_tiles_ptr,
                                                       const int32_t* __restrict__ xq,
                                                       const float* __restrict__ xsc,
                                                       const int32_t* __restrict__ xzs,
                                                       float* __restrict__ act, int topk) {
    const int tile_id = blockIdx.y;
    if (tile_id >= *n_tiles_ptr) return;
    const ExpTile tl = tiles[tile_id];
    const int e = tl.e;
    const int cnt = tl.cnt;
    const int d_ff = tab.d_ff[e];
    const int row = blockIdx.x * 128 + threadIdx.x;
    const int sl = threadIdx.x >> 4;   // 0..7 (strip within block)
    const int r  = threadIdx.x & 15;   // 0..15 (row within strip)
    const int strip = blockIdx.x * 8 + sl;
    const bool valid_row = (row < d_ff);

    const int kb = tab.kb[e];
    const int TB = tq_tb(kb);
    const int nc = tab.H >> 4;

    __shared__ uint8_t sm_g[8][68];
    __shared__ uint8_t sm_u[8][68];
    __shared__ int32_t sm_x[8][16];
    __shared__ float   sm_sc[8];
    __shared__ int32_t sm_z5[8];

    float ag[8], au[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    const uint8_t* wg_strip = valid_row ? (tab.w_gate[e] + (size_t)strip * nc * TB) : nullptr;
    const uint8_t* wu_strip = valid_row ? (tab.w_up[e]   + (size_t)strip * nc * TB) : nullptr;

    for (int j = 0; j < nc; ++j) {
        // Load xq for cnt <= 8 tokens (128 threads load up to 8*16 = 128 int32s in 1 shot!)
        if (threadIdx.x < cnt * 16) {
            const int m = threadIdx.x >> 4;
            const int c = threadIdx.x & 15;
            const int x_idx = tab.has_col ? tl.pair_idx[m] : (tl.pair_idx[m] / topk);
            sm_x[m][c] = __ldg(xq + (size_t)x_idx * tab.H + j * 16 + c);
            if (c == 0) {
                sm_sc[m] = __ldg(xsc + (size_t)x_idx * nc + j);
                sm_z5[m] = 510 * __ldg(xzs + (size_t)x_idx * nc + j);
            }
        }
        // Load 34B/66B gate & up tiles for each active strip (16 threads per strip)
        if (strip * 16 < d_ff) {
            const uint8_t* gs = wg_strip + (size_t)j * TB;
            const uint8_t* us = wu_strip + (size_t)j * TB;
            for (int b = r; b < TB; b += 16) {
                sm_g[sl][b] = gs[b];
                sm_u[sl][b] = us[b];
            }
        }
        __syncthreads();

        if (valid_row) {
            int ig[8], iu[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) { ig[m] = 0; iu[m] = 0; }

            if (kb == 1) {
                uint32_t STg[9], STu[9];
                tq1_st(reinterpret_cast<const uint32_t*>(sm_g[sl]), false, STg);
                tq1_st(reinterpret_cast<const uint32_t*>(sm_u[sl]), false, STu);
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const uint32_t wg = tq1_state(STg, r, c) * 34038481u + 76625530u;
                    const uint32_t wu = tq1_state(STu, r, c) * 34038481u + 76625530u;
                    for (int m = 0; m < cnt; ++m) {
                        const int32_t xv = sm_x[m][c];
                        ig[m] = tq_dp4a_us(wg, xv, ig[m]);
                        iu[m] = tq_dp4a_us(wu, xv, iu[m]);
                    }
                }
            } else if (kb == 15) {
                uint32_t STg[13], STu[13];
                tq15_st(reinterpret_cast<const uint32_t*>(sm_g[sl]), false, STg);
                tq15_st(reinterpret_cast<const uint32_t*>(sm_u[sl]), false, STu);
                const uint64_t chg = tq15_row_ch(STg, r);
                const uint64_t chu = tq15_row_ch(STu, r);
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const uint32_t wg = ((uint32_t)(chg >> ((3 * c) >> 1)) & 0x3fffu) * 34038481u + 76625530u;
                    const uint32_t wu = ((uint32_t)(chu >> ((3 * c) >> 1)) & 0x3fffu) * 34038481u + 76625530u;
                    for (int m = 0; m < cnt; ++m) {
                        const int32_t xv = sm_x[m][c];
                        ig[m] = tq_dp4a_us(wg, xv, ig[m]);
                        iu[m] = tq_dp4a_us(wu, xv, iu[m]);
                    }
                }
            } else {
                // k=2: extract ONLY row r (bit offset 14 + 32*r -> byte offset 2 + 4*r minus 2 bits!)
                const uint32_t* twg = reinterpret_cast<const uint32_t*>(sm_g[sl]);
                const uint32_t* twu = reinterpret_cast<const uint32_t*>(sm_u[sl]);
                auto row_ch = [&](const uint32_t* tw) -> uint64_t {
                    uint32_t s0 = tw[0] & 0x3fffu;
                    auto sb = [&](int k) -> uint32_t { return __funnelshift_r(tw[k], tw[k + 1], 16); };
                    uint32_t lo = (r == 0) ? (s0 | (sb(0) << 14)) : ((sb(r - 1) >> 18) | (sb(r) << 14));
                    uint32_t hi = (sb(r) >> 18) | (r < 15 ? (sb(r + 1) << 14) : 0u);
                    return (uint64_t)lo | ((uint64_t)hi << 32);
                };
                const uint64_t chg = row_ch(twg);
                const uint64_t chu = row_ch(twu);
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const uint32_t wg = ((uint32_t)(chg >> (2 * c)) & 0x3fffu) * 34038481u + 76625530u;
                    const uint32_t wu = ((uint32_t)(chu >> (2 * c)) & 0x3fffu) * 34038481u + 76625530u;
                    for (int m = 0; m < cnt; ++m) {
                        const int32_t xv = sm_x[m][c];
                        ig[m] = tq_dp4a_us(wg, xv, ig[m]);
                        iu[m] = tq_dp4a_us(wu, xv, iu[m]);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const float sc = sm_sc[m];
                const int z5 = sm_z5[m];
                ag[m] = fmaf(sc, (float)(ig[m] - z5), ag[m]);
                au[m] = fmaf(sc, (float)(iu[m] - z5), au[m]);
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        const float gg = __half2float(tab.gain_gate[e][row]) * (1.0f / 147.8f);
        const float gu = __half2float(tab.gain_up[e][row]) * (1.0f / 147.8f);
        for (int m = 0; m < cnt; ++m) {
            act[(size_t)tl.pair_idx[m] * tab.max_d_ff + row] =
                tq_act(ag[m] * gg, au[m] * gu, tab.gate_cap, tab.up_cap);
        }
    }
}

__global__ void __launch_bounds__(128) k_tq_down_grouped(const TqExpertTable tab,
                                                         const ExpTile* __restrict__ tiles,
                                                         const int* __restrict__ n_tiles_ptr,
                                                         const int32_t* __restrict__ aq,
                                                         const float* __restrict__ asc,
                                                         const int32_t* __restrict__ azs,
                                                         float* __restrict__ y) {
    const int tile_id = blockIdx.y;
    if (tile_id >= *n_tiles_ptr) return;
    const ExpTile tl = tiles[tile_id];
    const int e = tl.e;
    const int cnt = tl.cnt;
    const int row = blockIdx.x * 128 + threadIdx.x;
    const int sl = threadIdx.x >> 4;
    const int r  = threadIdx.x & 15;
    const int strip = blockIdx.x * 8 + sl;
    const bool valid_row = (row < tab.H);

    const int d_ff = tab.d_ff[e];
    const int kb = tab.kb_dn ? tab.kb_dn[e] : tab.kb[e];
    const int TB = tq_tb(kb);
    const int nc = d_ff >> 4;
    const int max_nc = tab.max_d_ff >> 4;

    __shared__ uint8_t sm_d[8][68];
    __shared__ int32_t sm_a[8][16];
    __shared__ float   sm_sc[8];
    __shared__ int32_t sm_z5[8];

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const uint8_t* wd_strip = valid_row ? (tab.w_down[e] + (size_t)strip * nc * TB) : nullptr;

    for (int j = 0; j < nc; ++j) {
        if (threadIdx.x < cnt * 16) {
            const int m = threadIdx.x >> 4;
            const int c = threadIdx.x & 15;
            const int p = tl.pair_idx[m];
            sm_a[m][c] = __ldg(aq + (size_t)p * tab.max_d_ff + j * 16 + c);
            if (c == 0) {
                sm_sc[m] = __ldg(asc + (size_t)p * max_nc + j);
                sm_z5[m] = 510 * __ldg(azs + (size_t)p * max_nc + j);
            }
        }
        if (strip * 16 < tab.H) {
            const uint8_t* ds = wd_strip + (size_t)j * TB;
            for (int b = r; b < TB; b += 16) sm_d[sl][b] = ds[b];
        }
        __syncthreads();

        if (valid_row) {
            int ia[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) ia[m] = 0;

            if (kb == 1) {
                uint32_t ST[9];
                tq1_st(reinterpret_cast<const uint32_t*>(sm_d[sl]), false, ST);
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const uint32_t wd = tq1_state(ST, r, c) * 34038481u + 76625530u;
                    for (int m = 0; m < cnt; ++m) ia[m] = tq_dp4a_us(wd, sm_a[m][c], ia[m]);
                }
            } else if (kb == 15) {
                uint32_t ST[13];
                tq15_st(reinterpret_cast<const uint32_t*>(sm_d[sl]), false, ST);
                const uint64_t ch = tq15_row_ch(ST, r);
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const uint32_t wd = ((uint32_t)(ch >> ((3 * c) >> 1)) & 0x3fffu) * 34038481u + 76625530u;
                    for (int m = 0; m < cnt; ++m) ia[m] = tq_dp4a_us(wd, sm_a[m][c], ia[m]);
                }
            } else {
                const uint32_t* tw = reinterpret_cast<const uint32_t*>(sm_d[sl]);
                uint32_t s0 = tw[0] & 0x3fffu;
                auto sb = [&](int k) -> uint32_t { return __funnelshift_r(tw[k], tw[k + 1], 16); };
                uint32_t lo = (r == 0) ? (s0 | (sb(0) << 14)) : ((sb(r - 1) >> 18) | (sb(r) << 14));
                uint32_t hi = (sb(r) >> 18) | (r < 15 ? (sb(r + 1) << 14) : 0u);
                const uint64_t ch = (uint64_t)lo | ((uint64_t)hi << 32);
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const uint32_t wd = ((uint32_t)(ch >> (2 * c)) & 0x3fffu) * 34038481u + 76625530u;
                    for (int m = 0; m < cnt; ++m) ia[m] = tq_dp4a_us(wd, sm_a[m][c], ia[m]);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                acc[m] = fmaf(sm_sc[m], (float)(ia[m] - sm_z5[m]), acc[m]);
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        const float gd = __half2float(tab.gain_down[e][row]) * (1.0f / 147.8f);
        for (int m = 0; m < cnt; ++m) {
            y[(size_t)tl.pair_idx[m] * tab.H + row] = acc[m] * gd;
        }
    }
}

static ExpTile* g_exp_tiles = nullptr;
static int* g_n_tiles = nullptr;

}  // namespace

void embed_any_norm(int ggml_type, const void* tok_embd, const float* embd_norm, const int32_t* ids,
                    float* out, int H, int n_tok, float eps, cudaStream_t s) {
    if (ggml_type == 14) {
        k_embed_q6k_norm<<<n_tok, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(tok_embd), embd_norm, ids, out, H, eps);
    } else {
        k_embed_other_norm<<<n_tok, 256, 0, s>>>(ggml_type, reinterpret_cast<const uint8_t*>(tok_embd), embd_norm, ids, out, H, eps);
    }
}

void embed_q6k_norm(const void* tok_embd_q6k, const float* embd_norm, const int32_t* ids,
                    float* out, int H, int n_tok, float eps, cudaStream_t s) {
    embed_any_norm(14, tok_embd_q6k, embd_norm, ids, out, H, n_tok, eps, s);
}

void dense_gemv(int ggml_type, const void* weights, const float* x, float* y,
                int n_in, int n_out, int n_tok, cudaStream_t s) {
    k_dense_gemv<<<dim3(n_out, n_tok), 32, 0, s>>>(ggml_type, weights, x, y, n_in, n_out);
}

void loop_gate_norm(const float* cur, const float* msg,
                    int down_type, const void* w_down,
                    int fg_type, const void* w_forget,
                    int gn_type, const void* w_gain,
                    const float* norm_w,
                    float* cat_scratch, float* g_scratch, float* fg_scratch, float* gn_scratch,
                    float* out, int H, int rank, int n_tok, float eps, cudaStream_t s) {
    k_concat_unit_rms<<<n_tok, 256, 0, s>>>(cur, msg, cat_scratch, H, eps);
    k_dense_gemv<<<dim3(rank, n_tok), 32, 0, s>>>(down_type, w_down, cat_scratch, g_scratch, 2 * H, rank);
    k_dense_gemv<<<dim3(H, n_tok), 32, 0, s>>>(fg_type, w_forget, g_scratch, fg_scratch, rank, H);
    k_dense_gemv<<<dim3(H, n_tok), 32, 0, s>>>(gn_type, w_gain, g_scratch, gn_scratch, rank, H);
    k_ctrl_blend_rms<<<n_tok, 256, 0, s>>>(cur, msg, fg_scratch, gn_scratch, norm_w, out, H, eps);
}

void attn_res_norm(const float* blocks, int block_stride_floats, int n_blocks, const float* cur,
                   const float* queries, const float* const* norm_w, int nq,
                   float* out, int H, int n_tok, float eps, cudaStream_t s) {
    const float* nw0 = (norm_w && nq > 0) ? norm_w[0] : nullptr;
    const float* nw1 = (norm_w && nq > 1) ? norm_w[1] : nullptr;
    const float* nw2 = (norm_w && nq > 2) ? norm_w[2] : nullptr;
    k_attn_res_norm<<<dim3(n_tok, nq), 256, 0, s>>>(blocks, block_stride_floats, n_blocks, cur, queries, nw0, nw1, nw2, out, H, n_tok, eps);
}

void conv_causal(const float* x, float* state, const float* w, const float* dyn,
                 int heads, float* y, const float* resid_add,
                 int C, int n_tok, float scale, cudaStream_t s) {
    k_conv_causal<<<(C + 255) / 256, 256, 0, s>>>(x, state, w, dyn, heads, y, resid_add, C, n_tok, scale);
}

void head_clip_rms_kv(float* q, float* k, float* v, float* r,
                      const float* q_clip, const float* r_clip,
                      float qk_thr, float r_thr, float alpha, float floor_pos, float eps,
                      const int32_t* pos, half* kc, half* vc, int max_ctx,
                      int n_head, int n_kv, int hd, int d_rel, int n_tok, cudaStream_t s) {
    k_head_clip_q<<<dim3(n_head, n_tok), 32, 0, s>>>(q, q_clip, qk_thr, alpha, floor_pos, pos, n_head, hd);
    k_head_clip_r<<<dim3(n_head, n_tok), 32, 0, s>>>(r, r_clip, r_thr, alpha, floor_pos, pos, n_head, d_rel);
    k_kv_prep_store<<<dim3(n_kv, n_tok), 32, 0, s>>>(k, v, qk_thr, eps, pos, kc, vc, max_ctx, n_kv, hd);
}

void attention_gated(const float* q, const float* r, const float* sinks,
                     const half* kc, const half* vc, const float* rel_bias,
                     const int32_t* pos, int max_ctx,
                     int n_head, int n_kv, int hd, int d_rel, int extent, int window,
                     const float* gate, float* out, int n_tok, cudaStream_t s) {
    k_attention_gated<<<dim3(n_head, n_tok), 32, 0, s>>>(q, r, sinks, kc, vc, rel_bias, pos, max_ctx, n_head, n_kv, hd, d_rel, extent, window, gate, out);
}

void router_topk(const float* x, const float* router_w, const float* router_b,
                 int32_t* pick, float* rw, int n_kept, int H, int topk, float route_scale,
                 int n_tok, cudaStream_t s) {
    k_router_topk<<<n_tok, 256, 0, s>>>(x, router_w, router_b, pick, rw, n_kept, H, topk, route_scale);
}

void tq_moe_cached(const TqExpertTable& tab, const float* x, const int32_t* pick, const float* rw,
                   int32_t* xq, float* xsc, int32_t* xzs,
                   float* act, int32_t* aq, float* asc, int32_t* azs,
                   float* y_pairs, float* moe_out,
                   int n_tok, int topk, cudaStream_t s) {
    const int pairs = n_tok * topk;
    if (tab.has_col) {
        k_tq_rot_f32_col_q8<<<dim3(tab.H / 64, pairs), 32, 0, s>>>(x, pick, tab, xq, xsc, xzs, topk);
    } else {
        k_tq_rot_f32_q8<<<dim3(tab.H / 64, n_tok), 32, 0, s>>>(x, tab.sign_in, xq, xsc, xzs, tab.H);
    }
    if (false && n_tok >= 4 && pairs <= 256) {
        if (!g_exp_tiles) {
            cudaMalloc(&g_exp_tiles, 256 * sizeof(ExpTile));
            cudaMalloc(&g_n_tiles, sizeof(int));
        }
        k_group_pairs<<<1, 128, 0, s>>>(pick, pairs, tab.n_kept, g_exp_tiles, g_n_tiles);
        k_tq_gu_grouped<<<dim3((tab.max_d_ff + 127) / 128, pairs), 128, 0, s>>>(tab, g_exp_tiles, g_n_tiles, xq, xsc, xzs, act, topk);
        k_tq_rot_act_q8<<<dim3(tab.max_d_ff / 64, pairs), 32, 0, s>>>(act, pick, tab, aq, asc, azs);
        k_tq_down_grouped<<<dim3((tab.H + 127) / 128, pairs), 128, 0, s>>>(tab, g_exp_tiles, g_n_tiles, aq, asc, azs, y_pairs);
    } else {
        if (pairs <= 16) {
            k_tq_gu_cached<2><<<dim3(tab.max_d_ff / 32, pairs), 128, 0, s>>>(tab, pick, xq, xsc, xzs, act, topk);
        } else {
            k_tq_gu_cached<1><<<dim3(tab.max_d_ff / 64, pairs), 128, 0, s>>>(tab, pick, xq, xsc, xzs, act, topk);
        }
        k_tq_rot_act_q8<<<dim3(tab.max_d_ff / 64, pairs), 32, 0, s>>>(act, pick, tab, aq, asc, azs);
        if (pairs <= 16) {
            k_tq_down_cached<2><<<dim3(tab.H / 32, pairs), 128, 0, s>>>(tab, pick, aq, asc, azs, y_pairs);
        } else {
            k_tq_down_cached<1><<<dim3(tab.H / 64, pairs), 128, 0, s>>>(tab, pick, aq, asc, azs, y_pairs);
        }
    }
    k_moe_combine<<<dim3((tab.H + 255) / 256, n_tok), 256, 0, s>>>(y_pairs, rw, moe_out, tab.H, topk, n_tok);
}

void softcap_f32(float* logits, int vocab, float cap, cudaStream_t s) {
    k_softcap<<<(vocab + 255) / 256, 256, 0, s>>>(logits, vocab, cap);
}

}  // namespace strata::ink2
