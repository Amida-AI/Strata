#pragma once
#include <cstdint>
#include <cuda_fp16.h>

namespace strata::ink2 {

// Per-layer device pointer table for mixed k=1 / k=2 TQ experts with per-expert VRAM / mapped-host residency
// and optional per-expert rotated column scales (.tq_col)!
struct TqExpertTable {
    const uint8_t* const* w_gate;     // [n_kept] device or mapped-host ptrs
    const uint8_t* const* w_up;       // [n_kept]
    const uint8_t* const* w_down;     // [n_kept]
    const half* const*    gain_gate;  // [n_kept]
    const half* const*    gain_up;    // [n_kept]
    const half* const*    gain_down;  // [n_kept]
    const float* const*   sign_ff;    // [n_kept]
    const half* const*    col_gu;     // [n_kept] optional [H] F16 (nullptr when absent)
    const half* const*    col_dn;     // [n_kept] optional [d_ff] F16 (nullptr when absent)
    const int32_t*        d_ff;       // [n_kept]
    const int32_t*        kb;         // [n_kept] gate/up k_bits (1 -> 34B, 15 -> 50B, 2 -> 66B)
    const int32_t*        kb_dn;      // [n_kept] down k_bits (1, 15, or 2; nullptr => same as kb)
    const float*          sign_in;    // [H]
    int32_t               n_kept;
    int32_t               H;
    int32_t               max_d_ff;
    int32_t               has_col;    // 1 when col_gu/col_dn present
    float                 gate_cap;
    float                 up_cap;
};

void embed_any_norm(int ggml_type, const void* tok_embd, const float* embd_norm, const int32_t* ids,
                    float* out, int H, int n_tok, float eps, cudaStream_t s);

void embed_q6k_norm(const void* tok_embd_q6k, const float* embd_norm, const int32_t* ids,
                    float* out, int H, int n_tok, float eps, cudaStream_t s);

void dense_gemv(int ggml_type, const void* weights, const float* x, float* y,
                int n_in, int n_out, int n_tok, cudaStream_t s);

void loop_gate_norm(const float* cur, const float* msg,
                    int down_type, const void* w_down,
                    int fg_type, const void* w_forget,
                    int gn_type, const void* w_gain,
                    const float* norm_w,
                    float* cat_scratch, float* g_scratch, float* fg_scratch, float* gn_scratch,
                    float* out, int H, int rank, int n_tok, float eps, cudaStream_t s);

void attn_res_norm(const float* blocks, int block_stride_floats, int n_blocks, const float* cur,
                   const float* queries, const float* const* norm_w, int nq,
                   float* out, int H, int n_tok, float eps, cudaStream_t s);

void conv_causal(const float* x, float* state, const float* w, const float* dyn,
                 int heads, float* y, const float* resid_add,
                 int C, int n_tok, float scale, cudaStream_t s);

void head_clip_rms_kv(float* q, float* k, float* v, float* r,
                      const float* q_clip, const float* r_clip,
                      float qk_thr, float r_thr, float alpha, float floor_pos, float eps,
                      const int32_t* pos, half* kc, half* vc, int max_ctx,
                      int n_head, int n_kv, int hd, int d_rel, int n_tok, cudaStream_t s);

void attention_gated(const float* q, const float* r, const float* sinks,
                     const half* kc, const half* vc, const float* rel_bias,
                     const int32_t* pos, int max_ctx,
                     int n_head, int n_kv, int hd, int d_rel, int extent, int window,
                     const float* gate, float* out, int n_tok, cudaStream_t s);

void router_topk(const float* x, const float* router_w, const float* router_b,
                 int32_t* pick, float* rw, int n_kept, int H, int topk, float route_scale,
                 int n_tok, cudaStream_t s);

void tq_moe_cached(const TqExpertTable& tab, const float* x, const int32_t* pick, const float* rw,
                   int32_t* xq, float* xsc, int32_t* xzs,
                   float* act, int32_t* aq, float* asc, int32_t* azs,
                   float* y_pairs, float* moe_out,
                   int n_tok, int topk, cudaStream_t s);

void softcap_f32(float* logits, int vocab, float cap, cudaStream_t s);

}  // namespace strata::ink2
