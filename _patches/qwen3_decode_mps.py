"""Patch: fused M=1 INT8 decode shaders for Qwen3 / Qwen3-VL / Llama TransformerBlock on MPS.

Autoregressive text generation (e.g. Ideogram 4.6 Magic Prompt on Qwen3-VL-8B INT8 + LoRA)
runs one token at a time (B=1, seq_len=1). Stock execution dispatches ~27 Metal kernels and
~30 temporary MPS allocations per layer (~970 launches/token across 36 layers), re-quantizing
the same activation 3x for Q/K/V and 2x for gate/up, rebuilding the RoPE matrix 36x per token,
expanding GQA KV heads, and padding Q to BQ=32 in flash attention.

When a TransformerBlock runs B=1, seq_len=1 unmasked decode with a preallocated KV cache and
all 7 projections on the INT8 W8A8 path, this patch fuses each layer into 10 zero-allocation
Metal kernels using a ~88 KB reusable scratch workspace and 16-byte uint4 GEMV loads:

  1. rmsnorm_rotq_m1          input_layernorm + ConvRot + int8 quantize (shared by Q, K, V)
  2. i8_qkv_gemv              single-launch merged Q + K + V INT8 GEMV (480 GB/s)
  3. qk_norm_rope_kv_write_m1 optional q_norm/k_norm + split-half RoPE + KV cache write
  4. gqa_decode_attn_m1       FP32 online-softmax GQA decode attention (no BQ=32 waste)
  5. rotq_m1                  zero-alloc ConvRot + int8 quantize for o_proj
  6. i8_gemv_res              o_proj INT8 GEMV + residual add
  7. rmsnorm_rotq_m1          post_attention_layernorm + ConvRot + int8 quantize (gate + up)
  8. i8_gate_up_swiglu_gemv   single-launch 2-pass gate + up INT8 GEMV + SwiGLU (501 GB/s)
  9. rotq_m1                  zero-alloc ConvRot + int8 quantize for down_proj
 10. i8_gemv_res              down_proj INT8 GEMV + residual add into output

Prefill (seq_len > 1), masked/batched calls, BF16/FP8/LoRA-bypass layers, FixedKV, sliding
window, non-SwiGLU MLPs, and training fall straight through to stock TransformerBlock.

The per-token logits (BaseQwen3.logits / BaseGenerate.logits, from ComfyUI 0.50 BaseGenerate._logits) of an INT8 TensorWise vocabulary
projection, such as Qwen3-VL-4B's tied embedding table, read the INT8 weights directly in one
GEMV instead of dequantizing the whole [vocab, D] table to BF16 every token (about 2x faster
generation for Qwen3-VL-4B when MLX is off). Products are exact INT8 x FP32 summed in FP32, so
logits differ slightly from stock (closer to the checkpoint's own math); ASFP8_INT8_LOGITS=off
keeps stock logits.
DEFAULT ON where compile_shader works; ASFP8_QWEN3_DECODE=off disables.
"""

import sys

import torch

from .int8_linear_kernel_mps import (
    ROWQ_MSL,
    _get_qtensor_cls,
    direct_int8_target,
    fused_failed,
    fused_ok,
)

TAG = "[AppleSilicon-int8-Fast/qwen3_decode]"

_installed = False
_orig = {}
_libs = {}
_logits_lib = None
_ws = {}

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}
_MSL_TYPES = {torch.bfloat16: ("bf16", "bfloat"), torch.float16: ("f16", "half")}

_MSL_BODY = r"""
#include <metal_stdlib>
using namespace metal;
""" + ROWQ_MSL + r"""
template <int NSG>
inline float tg_sum(float v, uint sg, uint lane, threadgroup float* red) {
  v = simd_sum(v);
  if (NSG > 1) {
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = simd_sum((lane < NSG) ? red[lane] : 0.0f);
  }
  return v;
}

template <typename T>
inline void ld8(const device T* p, thread float (&v)[8]) {
  const device vec<T, 4>* pv = (const device vec<T, 4>*)p;
  const float4 a = float4(pv[0]), b = float4(pv[1]);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

inline void ld8f(const device float* p, thread float (&v)[8]) {
  const device float4* pv = (const device float4*)p;
  const float4 a = pv[0], b = pv[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <typename T>
inline void ldw(const device T* wt, const device float* wf, uint wf32, uint off, thread float (&w)[8]) {
  if (wf32) ld8f(wf + off, w); else ld8<T>(wt + off, w);
}

template <typename T>
inline void rnd8(thread float (&v)[8]) {
  #pragma clang loop unroll(full)
  for (short j = 0; j < 8; ++j) v[j] = float(T(v[j]));
}

// 1) M=1 RMSNorm(x) * (w + w_add) -> round once to T -> optional ConvRot H256 -> int8 (q, scale)
template <typename T, bool ROT, int NSG, int MAXG>
inline void rmsnorm_rotq_m1_impl(
    const device T* x, const device T* wt, const device float* wf, uint wf32, float w_add,
    device char* q, device float* scale, uint K, float eps,
    uint sg, uint lane, threadgroup float* r0, threadgroup float* r1) {
  float buf[MAXG][8];
  float ss = 0.0f;
  const uint ng = K >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG, ++cnt) {
    ld8<T>(x + (gi << 8) + lane * 8, buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) ss += buf[cnt][j] * buf[cnt][j];
  }
  const float inv = rsqrt(tg_sum<NSG>(ss, sg, lane, r0) / float(K) + eps);
  float amax = 0.0f;
  cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG, ++cnt) {
    const uint off = (gi << 8) + lane * 8;
    float w[8];
    ldw<T>(wt, wf, wf32, off, w);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) buf[cnt][j] = buf[cnt][j] * inv * (w[j] + w_add);
    rnd8<T>(buf[cnt]);
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, scale, K, amax, sg, lane, r1);
}

// 2) Zero-alloc M=1 ConvRot + int8 quantize (bit-identical to int8_linear_kernel_mps rotq)
template <typename T, bool ROT, int NSG, int MAXG>
inline void rotq_m1_impl(const device T* x, device char* q, device float* scale, uint K,
                         uint sg, uint lane, threadgroup float* red) {
  float buf[MAXG][8];
  float amax = 0.0f;
  const uint ng = K >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG, ++cnt) {
    load_group_unscaled<T, ROT>(x + (gi << 8), lane, buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, scale, K, amax, sg, lane, red);
}

#define DOT16(acc, bv) { \
  char4 c0 = as_type<char4>(bv.x), c1 = as_type<char4>(bv.y), c2 = as_type<char4>(bv.z), c3 = as_type<char4>(bv.w); \
  acc += i0.x*c0.x + i0.y*c0.y + i0.z*c0.z + i0.w*c0.w \
       + i1.x*c1.x + i1.y*c1.y + i1.z*c1.z + i1.w*c1.w \
       + i2.x*c2.x + i2.y*c2.y + i2.z*c2.z + i2.w*c2.w \
       + i3.x*c3.x + i3.y*c3.y + i3.z*c3.z + i3.w*c3.w; }

// 3) Single-launch merged Q + K + V M=1 INT8 GEMV (4 rows/SG, 16-byte uint4 loads)
// P = {Nq, Nk, Nv, K, per_nq, per_nk, per_nv, has_bq, has_bk, has_bv, sg_q, sg_k}
template <typename T>
inline void i8_qkv_gemv_impl(
    const device int8_t* __restrict A,
    const device int8_t* __restrict Wq, const device int8_t* __restrict Wk, const device int8_t* __restrict Wv,
    device T* __restrict Oq, device T* __restrict Ok, device T* __restrict Ov,
    const device float* __restrict a_scale,
    const device float* __restrict sq, const device float* __restrict sk, const device float* __restrict sv,
    const device T* __restrict bq, const device T* __restrict bk, const device T* __restrict bv,
    constant long* P, uint sg_id, uint lane) {
  const uint Nq = uint(P[0]), Nk = uint(P[1]), Nv = uint(P[2]), K = uint(P[3]);
  const uint sg_q = uint(P[10]), sg_k = uint(P[11]);
  const device int8_t* B;
  device T* D;
  const device float* ws;
  const device T* bi;
  uint N, n0, per_n, has_b;
  if (sg_id < sg_q) {
    n0 = sg_id * 4;
    N = Nq;
    B = Wq;
    D = Oq;
    ws = sq;
    bi = bq;
    per_n = uint(P[4]);
    has_b = uint(P[7]);
  } else if (sg_id < sg_q + sg_k) {
    n0 = (sg_id - sg_q) * 4;
    N = Nk;
    B = Wk;
    D = Ok;
    ws = sk;
    bi = bk;
    per_n = uint(P[5]);
    has_b = uint(P[8]);
  } else {
    n0 = (sg_id - sg_q - sg_k) * 4;
    N = Nv;
    B = Wv;
    D = Ov;
    ws = sv;
    bi = bv;
    per_n = uint(P[6]);
    has_b = uint(P[9]);
  }
  if (n0 >= N) return;
  const uint nr = min(4u, N - n0);
  const uint k16 = K >> 4;
  const device uint4* Ap = (const device uint4*)A;
  const device uint4* B0 = (const device uint4*)(B + ulong(n0 + 0) * K);
  const device uint4* B1 = (const device uint4*)(B + ulong(min(n0 + 1, N - 1)) * K);
  const device uint4* B2 = (const device uint4*)(B + ulong(min(n0 + 2, N - 1)) * K);
  const device uint4* B3 = (const device uint4*)(B + ulong(min(n0 + 3, N - 1)) * K);
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (uint k = lane; k < k16; k += 32) {
    const uint4 av = Ap[k], b0 = B0[k], b1 = B1[k], b2 = B2[k], b3 = B3[k];
    const int4 i0 = int4(as_type<char4>(av.x)), i1 = int4(as_type<char4>(av.y)),
               i2 = int4(as_type<char4>(av.z)), i3 = int4(as_type<char4>(av.w));
    DOT16(a0, b0) DOT16(a1, b1) DOT16(a2, b2) DOT16(a3, b3)
  }
  const int s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
  if (lane == 0) {
    const float as = a_scale[0];
    const float ws0 = per_n ? 0.0f : ws[0];
    const int sums[4] = {s0, s1, s2, s3};
    for (uint j = 0; j < nr; ++j) {
      float y = float(sums[j]) * as * (per_n ? ws[n0 + j] : ws0);
      if (has_b) y += float(bi[n0 + j]);
      D[n0 + j] = T(y);
    }
  }
}

// 4) Optional Q/K per-head RMSNorm (head_dim=128) + split-half RoPE + write K,V into KV cache slot idx.
// P = {H, Hkv, cap, idx, has_qn, qw32, has_kn, kw32}
template <typename T>
inline void qk_norm_rope_kv_write_m1_impl(
    const device T* q_in, const device T* k_in, const device T* v_in,
    device T* q_out, device T* k_cache, device T* v_cache,
    const device T* qwt, const device float* qwf,
    const device T* kwt, const device float* kwf,
    const device float* cos_p, const device float* sin_p, const device float* neg_sin_p,
    constant long* P, float q_add, float k_add, float eps_q, float eps_k,
    uint sg_id, uint lane) {
  const uint H = uint(P[0]), Hkv = uint(P[1]), cap = uint(P[2]), idx = uint(P[3]);
  if (sg_id >= H + Hkv) return;
  const bool lo = (lane < 16);
  const float4 c = *(const device float4*)(cos_p + lane * 4);
  const float4 sp = lo ? *(const device float4*)(neg_sin_p + lane * 4)
                       : *(const device float4*)(sin_p + (lane - 16) * 4);
  if (sg_id < H) {
    const uint h = sg_id;
    float4 v = float4(*(const device vec<T, 4>*)(q_in + ulong(h) * 128 + lane * 4));
    if (P[4]) {
      const float inv = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + eps_q);
      const float4 w = P[5] ? *(const device float4*)(qwf + lane * 4)
                            : float4(*(const device vec<T, 4>*)(qwt + lane * 4));
      v = float4(vec<T, 4>(v * inv * (w + q_add)));
    }
    const float4 p = simd_shuffle_xor(v, ushort(16));
    *(device vec<T, 4>*)(q_out + ulong(h) * 128 + lane * 4) = vec<T, 4>(c * v + sp * p);
  } else {
    const uint hk = sg_id - H;
    float4 v = float4(*(const device vec<T, 4>*)(k_in + ulong(hk) * 128 + lane * 4));
    if (P[6]) {
      const float inv = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + eps_k);
      const float4 w = P[7] ? *(const device float4*)(kwf + lane * 4)
                            : float4(*(const device vec<T, 4>*)(kwt + lane * 4));
      v = float4(vec<T, 4>(v * inv * (w + k_add)));
    }
    const float4 p = simd_shuffle_xor(v, ushort(16));
    const ulong cache_off = (ulong(hk) * cap + idx) * 128 + lane * 4;
    *(device vec<T, 4>*)(k_cache + cache_off) = vec<T, 4>(c * v + sp * p);
    *(device vec<T, 4>*)(v_cache + cache_off) = *(const device vec<T, 4>*)(v_in + ulong(hk) * 128 + lane * 4);
  }
}

// 5) FP32 online-softmax GQA decode attention (Lq=1, head_dim=128, 8 simdgroups/TG per Q head)
template <typename T>
inline void gqa_decode_attn_m1_impl(
    const device T* __restrict Q, const device T* __restrict K_cache, const device T* __restrict V_cache,
    device T* __restrict O, uint gqa, uint cap, uint S, float scale,
    uint h, uint sg, uint lane,
    threadgroup float* sm, threadgroup float* sl, threadgroup float4 (*so)[32]) {
  const uint hk = h / gqa;
  const device T* Kh = K_cache + ulong(hk) * cap * 128;
  const device T* Vh = V_cache + ulong(hk) * cap * 128;
  const float4 qv = float4(*(const device vec<T, 4>*)(Q + ulong(h) * 128 + lane * 4)) * scale;
  float m = -FLT_MAX, l = 0.0f;
  float4 acc = float4(0.0f);
  for (uint pos = sg; pos < S; pos += 8) {
    const ulong off = ulong(pos) * 128 + lane * 4;
    const float4 kv = float4(*(const device vec<T, 4>*)(Kh + off));
    const float score = simd_sum(dot(qv, kv));
    const float4 vv = float4(*(const device vec<T, 4>*)(Vh + off));
    const float mn = max(m, score);
    const float a = (m == -FLT_MAX) ? 0.0f : exp(m - mn);
    const float p = exp(score - mn);
    m = mn;
    l = l * a + p;
    acc = acc * a + p * vv;
  }
  if (lane == 0) { sm[sg] = m; sl[sg] = l; }
  so[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float gm = sm[0];
    #pragma clang loop unroll(full)
    for (int i = 1; i < 8; ++i) gm = max(gm, sm[i]);
    float gl = 0.0f;
    float4 go = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
      if (sm[i] > -FLT_MAX * 0.5f) {
        const float w = exp(sm[i] - gm);
        gl += sl[i] * w;
        go += so[i][lane] * w;
      }
    }
    *(device vec<T, 4>*)(O + ulong(h) * 128 + lane * 4) = vec<T, 4>(go / gl);
  }
}

// 6) M=1 INT8 GEMV + residual add: D[n] = T(float(res[n]) + float(T(dot * as * ws + bias)))
template <typename T>
inline void i8_gemv_res_impl(
    const device int8_t* __restrict A, const device int8_t* __restrict B,
    const device T* __restrict res, device T* __restrict D,
    const device float* __restrict a_scale, const device float* __restrict w_scale,
    const device T* __restrict bias,
    uint N, uint K, uint per_n, uint has_b, uint sg_id, uint lane) {
  const uint n0 = sg_id * 4;
  if (n0 >= N) return;
  const uint nr = min(4u, N - n0);
  const uint k16 = K >> 4;
  const device uint4* Ap = (const device uint4*)A;
  const device uint4* B0 = (const device uint4*)(B + ulong(n0 + 0) * K);
  const device uint4* B1 = (const device uint4*)(B + ulong(min(n0 + 1, N - 1)) * K);
  const device uint4* B2 = (const device uint4*)(B + ulong(min(n0 + 2, N - 1)) * K);
  const device uint4* B3 = (const device uint4*)(B + ulong(min(n0 + 3, N - 1)) * K);
  int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (uint k = lane; k < k16; k += 32) {
    const uint4 av = Ap[k], b0 = B0[k], b1 = B1[k], b2 = B2[k], b3 = B3[k];
    const int4 i0 = int4(as_type<char4>(av.x)), i1 = int4(as_type<char4>(av.y)),
               i2 = int4(as_type<char4>(av.z)), i3 = int4(as_type<char4>(av.w));
    DOT16(a0, b0) DOT16(a1, b1) DOT16(a2, b2) DOT16(a3, b3)
  }
  const int s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
  if (lane == 0) {
    const float as = a_scale[0];
    const float ws0 = per_n ? 0.0f : w_scale[0];
    const int sums[4] = {s0, s1, s2, s3};
    for (uint j = 0; j < nr; ++j) {
      float y = float(sums[j]) * as * (per_n ? w_scale[n0 + j] : ws0);
      if (has_b) y += float(bias[n0 + j]);
      y = float(T(y));
      D[n0 + j] = T(float(res[n0 + j]) + y);
    }
  }
}

// 7) Single-launch 2-pass gate + up INT8 GEMV + SwiGLU (4 pairs/SG, pure stream locality, ~501 GB/s)
// P = {N, K, per_ng, per_nu, has_bg, has_bu}
template <typename T>
inline void i8_gate_up_swiglu_gemv_impl(
    const device int8_t* __restrict A,
    const device int8_t* __restrict Bg, const device int8_t* __restrict Bu,
    device T* __restrict D,
    const device float* __restrict a_scale,
    const device float* __restrict wsg, const device float* __restrict wsu,
    const device T* __restrict bg, const device T* __restrict bu,
    constant long* P, uint sg_id, uint lane) {
  const uint N = uint(P[0]), K = uint(P[1]);
  const uint n0 = sg_id * 4;
  if (n0 >= N) return;
  const uint nr = min(4u, N - n0);
  const uint k16 = K >> 4;
  const device uint4* Ap = (const device uint4*)A;
  int g0 = 0, g1 = 0, g2 = 0, g3 = 0;
  {
    const device uint4* B0 = (const device uint4*)(Bg + ulong(n0 + 0) * K);
    const device uint4* B1 = (const device uint4*)(Bg + ulong(min(n0 + 1, N - 1)) * K);
    const device uint4* B2 = (const device uint4*)(Bg + ulong(min(n0 + 2, N - 1)) * K);
    const device uint4* B3 = (const device uint4*)(Bg + ulong(min(n0 + 3, N - 1)) * K);
    for (uint k = lane; k < k16; k += 32) {
      const uint4 av = Ap[k], b0 = B0[k], b1 = B1[k], b2 = B2[k], b3 = B3[k];
      const int4 i0 = int4(as_type<char4>(av.x)), i1 = int4(as_type<char4>(av.y)),
                 i2 = int4(as_type<char4>(av.z)), i3 = int4(as_type<char4>(av.w));
      DOT16(g0, b0) DOT16(g1, b1) DOT16(g2, b2) DOT16(g3, b3)
    }
  }
  int u0 = 0, u1 = 0, u2 = 0, u3 = 0;
  {
    const device uint4* B0 = (const device uint4*)(Bu + ulong(n0 + 0) * K);
    const device uint4* B1 = (const device uint4*)(Bu + ulong(min(n0 + 1, N - 1)) * K);
    const device uint4* B2 = (const device uint4*)(Bu + ulong(min(n0 + 2, N - 1)) * K);
    const device uint4* B3 = (const device uint4*)(Bu + ulong(min(n0 + 3, N - 1)) * K);
    for (uint k = lane; k < k16; k += 32) {
      const uint4 av = Ap[k], b0 = B0[k], b1 = B1[k], b2 = B2[k], b3 = B3[k];
      const int4 i0 = int4(as_type<char4>(av.x)), i1 = int4(as_type<char4>(av.y)),
                 i2 = int4(as_type<char4>(av.z)), i3 = int4(as_type<char4>(av.w));
      DOT16(u0, b0) DOT16(u1, b1) DOT16(u2, b2) DOT16(u3, b3)
    }
  }
  const int sg0 = simd_sum(g0), sg1 = simd_sum(g1), sg2 = simd_sum(g2), sg3 = simd_sum(g3);
  const int su0 = simd_sum(u0), su1 = simd_sum(u1), su2 = simd_sum(u2), su3 = simd_sum(u3);
  if (lane == 0) {
    const float as = a_scale[0];
    const uint per_ng = uint(P[2]), per_nu = uint(P[3]), has_bg = uint(P[4]), has_bu = uint(P[5]);
    const float wsg0 = per_ng ? 0.0f : wsg[0], wsu0 = per_nu ? 0.0f : wsu[0];
    const int gs[4] = {sg0, sg1, sg2, sg3}, us[4] = {su0, su1, su2, su3};
    for (uint j = 0; j < nr; ++j) {
      float gv = float(gs[j]) * as * (per_ng ? wsg[n0 + j] : wsg0);
      if (has_bg) gv += float(bg[n0 + j]);
      gv = float(T(gv));
      float uv = float(us[j]) * as * (per_nu ? wsu[n0 + j] : wsu0);
      if (has_bu) uv += float(bu[n0 + j]);
      uv = float(T(uv));
      D[n0 + j] = T((gv / (1.0f + exp(-gv))) * uv);
    }
  }
}

#define K_NORM_ROTQ(S, T, RS, ROT, NSG) \
kernel void rmsnorm_rotq_m1_##NSG##_##S##_##RS( \
    const device T* x [[buffer(0)]], const device T* wt [[buffer(1)]], const device float* wf [[buffer(2)]], \
    constant uint& wf32 [[buffer(3)]], constant float& w_add [[buffer(4)]], device char* q [[buffer(5)]], \
    device float* scale [[buffer(6)]], constant uint& K [[buffer(7)]], constant float& eps [[buffer(8)]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float r0[NSG], r1[NSG]; \
  rmsnorm_rotq_m1_impl<T, ROT, NSG, 4>(x, wt, wf, wf32, w_add, q, scale, K, eps, sg, lane, r0, r1); \
} \
kernel void rotq_m1_##NSG##_##S##_##RS( \
    const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
    constant uint& K [[buffer(3)]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSG]; \
  rotq_m1_impl<T, ROT, NSG, 4>(x, q, scale, K, sg, lane, red); \
}

#define K_DECODE_TYPE(S, T) \
K_NORM_ROTQ(S, T, r, true, 8) K_NORM_ROTQ(S, T, n, false, 8) \
K_NORM_ROTQ(S, T, r, true, 16) K_NORM_ROTQ(S, T, n, false, 16) \
kernel void i8_qkv_gemv_##S( \
    const device int8_t* A [[buffer(0)]], const device int8_t* Wq [[buffer(1)]], \
    const device int8_t* Wk [[buffer(2)]], const device int8_t* Wv [[buffer(3)]], \
    device T* Oq [[buffer(4)]], device T* Ok [[buffer(5)]], device T* Ov [[buffer(6)]], \
    const device float* a_scale [[buffer(7)]], const device float* sq [[buffer(8)]], \
    const device float* sk [[buffer(9)]], const device float* sv [[buffer(10)]], \
    const device T* bq [[buffer(11)]], const device T* bk [[buffer(12)]], const device T* bv [[buffer(13)]], \
    constant long* P [[buffer(14)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  i8_qkv_gemv_impl<T>(A, Wq, Wk, Wv, Oq, Ok, Ov, a_scale, sq, sk, sv, bq, bk, bv, P, t >> 5, lane); \
} \
kernel void qk_norm_rope_kv_write_m1_##S( \
    const device T* q_in [[buffer(0)]], const device T* k_in [[buffer(1)]], const device T* v_in [[buffer(2)]], \
    device T* q_out [[buffer(3)]], device T* k_cache [[buffer(4)]], device T* v_cache [[buffer(5)]], \
    const device T* qwt [[buffer(6)]], const device float* qwf [[buffer(7)]], \
    const device T* kwt [[buffer(8)]], const device float* kwf [[buffer(9)]], \
    const device float* cos_p [[buffer(10)]], const device float* sin_p [[buffer(11)]], \
    const device float* neg_sin_p [[buffer(12)]], constant long* P [[buffer(13)]], \
    constant float& q_add [[buffer(14)]], constant float& k_add [[buffer(15)]], \
    constant float& eps_q [[buffer(16)]], constant float& eps_k [[buffer(17)]], \
    uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  qk_norm_rope_kv_write_m1_impl<T>(q_in, k_in, v_in, q_out, k_cache, v_cache, qwt, qwf, kwt, kwf, \
                                   cos_p, sin_p, neg_sin_p, P, q_add, k_add, eps_q, eps_k, t >> 5, lane); \
} \
kernel void gqa_decode_attn_m1_##S( \
    const device T* Q [[buffer(0)]], const device T* K_cache [[buffer(1)]], const device T* V_cache [[buffer(2)]], \
    device T* O [[buffer(3)]], constant uint& gqa [[buffer(4)]], constant uint& cap [[buffer(5)]], \
    constant uint& S_len [[buffer(6)]], constant float& scale [[buffer(7)]], \
    uint h [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float sm[8], sl[8]; \
  threadgroup float4 so[8][32]; \
  gqa_decode_attn_m1_impl<T>(Q, K_cache, V_cache, O, gqa, cap, S_len, scale, h, sg, lane, sm, sl, so); \
} \
kernel void i8_gemv_res_##S( \
    const device int8_t* A [[buffer(0)]], const device int8_t* B [[buffer(1)]], \
    const device T* res [[buffer(2)]], device T* D [[buffer(3)]], \
    const device float* a_scale [[buffer(4)]], const device float* w_scale [[buffer(5)]], \
    const device T* bias [[buffer(6)]], constant uint& N [[buffer(7)]], constant uint& K [[buffer(8)]], \
    constant uint& per_n [[buffer(9)]], constant uint& has_b [[buffer(10)]], \
    uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  i8_gemv_res_impl<T>(A, B, res, D, a_scale, w_scale, bias, N, K, per_n, has_b, t >> 5, lane); \
} \
kernel void i8_gate_up_swiglu_gemv_##S( \
    const device int8_t* A [[buffer(0)]], const device int8_t* Bg [[buffer(1)]], const device int8_t* Bu [[buffer(2)]], \
    device T* D [[buffer(3)]], const device float* a_scale [[buffer(4)]], \
    const device float* wsg [[buffer(5)]], const device float* wsu [[buffer(6)]], \
    const device T* bg [[buffer(7)]], const device T* bu [[buffer(8)]], constant long* P [[buffer(9)]], \
    uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  i8_gate_up_swiglu_gemv_impl<T>(A, Bg, Bu, D, a_scale, wsg, wsu, bg, bu, P, t >> 5, lane); \
}
"""


def _lib(dtype):
    lib = _libs.get(dtype)
    if lib is None:
        s, t = _MSL_TYPES[dtype]
        lib = torch.mps.compile_shader(f"{_MSL_BODY}\nK_DECODE_TYPE({s}, {t})\n")
        _libs[dtype] = lib
    return lib


def _nsg(K):
    return 8 if K <= 8192 else 16


def _workspace(dev, dt, D, Nq, Nk, F):
    key = (dev, dt, D, Nq, Nk, F)
    bufs = _ws.get(key)
    if bufs is None:
        if len(_ws) >= 4:
            _ws.clear()
        bufs = (
            torch.empty(D, device=dev, dtype=torch.int8),      # 0: a8_d
            torch.empty(1, device=dev, dtype=torch.float32),   # 1: as_d
            torch.empty(Nq, device=dev, dtype=dt),             # 2: q_buf
            torch.empty(Nk, device=dev, dtype=dt),             # 3: k_buf
            torch.empty(Nk, device=dev, dtype=dt),             # 4: v_buf
            torch.empty(Nq, device=dev, dtype=dt),             # 5: q_rot
            torch.empty(Nq, device=dev, dtype=dt),             # 6: attn_out
            torch.empty(Nq, device=dev, dtype=torch.int8),     # 7: a8_q
            torch.empty(1, device=dev, dtype=torch.float32),   # 8: as_q
            torch.empty(D, device=dev, dtype=dt),              # 9: res2
            torch.empty(F, device=dev, dtype=dt),              # 10: swiglu_buf
            torch.empty(F, device=dev, dtype=torch.int8),      # 11: a8_f
            torch.empty(1, device=dev, dtype=torch.float32),   # 12: as_f
        )
        _ws[key] = bufs
    return bufs


def _norm_ok(norm, dim, dev):
    if norm is None:
        return True
    if ("forward" in norm.__dict__ or norm._forward_hooks or norm._forward_pre_hooks
            or getattr(norm, "weight_function", None) or getattr(norm, "bias_function", None)):
        return False
    w = getattr(norm, "weight", None)
    return (w is not None and w.numel() == dim and w.device == dev
            and w.dtype in (torch.bfloat16, torch.float16, torch.float32))


def _norm_params(norm, x):
    """(wt, wf, wf32, w_add, eps) for a llama.RMSNorm (or dummy when norm is None)."""
    if norm is None:
        return x, x, 0, 0.0, 0.0
    w = norm.weight
    add = 1.0 if getattr(norm, "add", False) else 0.0
    eps = float(torch.finfo(x.dtype).eps if norm.eps is None else norm.eps)
    if w.dtype == x.dtype:
        return (w if w.is_contiguous() else w.contiguous()), x, 0, add, eps
    if w.dtype == torch.float32:
        return x, (w if w.is_contiguous() else w.contiguous()), 1, add, eps
    return x, w.float().contiguous(), 1, add, eps


def _direct_i8(x, linear, out_dim, in_dim):
    """(qdata, w_scale_1d, per_n, bias_or_x, has_bias, convrot) or None."""
    t = direct_int8_target(x, linear)
    if t is None:
        return None
    w, convrot = t
    qd = w._qdata
    if (qd.shape != (out_dim, in_dim) or not qd.is_contiguous()
            or qd.storage_offset() % 16 != 0 or qd.device != x.device):
        return None
    ws = w._params.scale.reshape(-1)
    if ws.device != x.device or ws.numel() not in (1, out_dim):
        return None
    if ws.dtype != torch.float32:
        ws = ws.float()
    if not ws.is_contiguous():
        ws = ws.contiguous()
    per_n = 1 if ws.numel() == out_dim and out_dim > 1 else 0
    b = linear.bias
    if b is not None:
        if b.device != x.device or b.numel() != out_dim:
            return None
        if b.dtype != x.dtype:
            b = b.to(x.dtype)
        if not b.is_contiguous():
            b = b.contiguous()
        return qd, ws, per_n, b, 1, convrot
    return qd, ws, per_n, x, 0, convrot


def _freqs_m1(freqs_cis, dev):
    """Extract contiguous fp32 (cos[128], sin[64], neg_sin[64]) for M=1 decode, else None."""
    if not (isinstance(freqs_cis, tuple) and len(freqs_cis) == 3):
        return None
    cos, sin, neg_sin = freqs_cis
    if not (torch.is_tensor(cos) and torch.is_tensor(sin) and torch.is_tensor(neg_sin)):
        return None
    if (cos.device != dev or sin.device != dev or neg_sin.device != dev
            or cos.dtype != torch.float32 or sin.dtype != torch.float32 or neg_sin.dtype != torch.float32
            or cos.numel() != 128 or sin.numel() != 64 or neg_sin.numel() != 64):
        return None
    if not cos.is_contiguous():
        cos = cos.contiguous()
    if not sin.is_contiguous():
        sin = sin.contiguous()
    if not neg_sin.is_contiguous():
        neg_sin = neg_sin.contiguous()
    return cos, sin, neg_sin


def _ready():
    from . import _caps
    r = _caps._kernel_ready.get("qwen3_decode")
    if r is True:
        return True
    if r is False:
        return False
    return _caps.kernel_ready("qwen3_decode", _verify)


def _verify():
    try:
        lib = _lib(torch.bfloat16)
    except Exception as e:
        print(f"{TAG} shader did not compile; using stock TransformerBlock decode: {e!r}")
        return False
    import torch.nn.functional as F
    from . import int8_linear_kernel_mps as I
    if not I._int8_ready():
        return False
    g = torch.Generator().manual_seed(0)
    dev, dt = "mps", torch.bfloat16

    def rel(a, b):
        a, b = a.cpu().float(), b.cpu().float()
        return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()

    class _N:
        def __init__(self, w, eps, add=False):
            self.weight, self.eps, self.add = w, eps, add

    ok = True
    # 1) rmsnorm_rotq_m1 & rotq_m1 across 8-SG and 16-SG widths, add=False/True, bf16/fp32 weight
    for K in (512, 12288):
        nsg = _nsg(K)
        x = (torch.randn(K, generator=g) * 2).to(dev, dt)
        for wdt, add in ((dt, False), (torch.float32, True)):
            w = (torch.randn(K, generator=g) * 0.2 + 1.0).to(dev, wdt)
            nrm = _N(w, 1e-6, add)
            wt, wf, w32, wa, eps = _norm_params(nrm, x)
            scale_ref = w.cpu().float() + (1.0 if add else 0.0)
            h_ref = F.rms_norm(x.cpu().float(), (K,), weight=scale_ref, eps=1e-6).to(dt).to(dev)
            for convrot in (True, False):
                rs = "r" if convrot else "n"
                q = torch.empty(K, device=dev, dtype=torch.int8)
                sc = torch.empty(1, device=dev, dtype=torch.float32)
                getattr(lib, f"rmsnorm_rotq_m1_{nsg}_bf16_{rs}")(
                    x, wt, wf, w32, wa, q, sc, K, eps,
                    threads=(nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
                qr, sr = I._quantize_activation(h_ref.view(1, K), convrot)
                ok &= torch.equal(q, qr.view(K)) and torch.equal(sc, sr.view(1))
                q2 = torch.empty(K, device=dev, dtype=torch.int8)
                sc2 = torch.empty(1, device=dev, dtype=torch.float32)
                getattr(lib, f"rotq_m1_{nsg}_bf16_{rs}")(
                    h_ref, q2, sc2, K, threads=(nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
                ok &= torch.equal(q2, qr.view(K)) and torch.equal(sc2, sr.view(1))

    # 2) i8_qkv_gemv, i8_gemv_res, i8_gate_up_swiglu_gemv
    K = 512
    Nq, Nk, Nv, Fw = 512, 256, 256, 768
    a8 = torch.randint(-127, 128, (K,), generator=g, dtype=torch.int8).to(dev)
    a_sc = torch.tensor([0.03], device=dev, dtype=torch.float32)
    Wq = torch.randint(-127, 128, (Nq, K), generator=g, dtype=torch.int8).to(dev)
    Wk = torch.randint(-127, 128, (Nk, K), generator=g, dtype=torch.int8).to(dev)
    Wv = torch.randint(-127, 128, (Nv, K), generator=g, dtype=torch.int8).to(dev)
    sq = (torch.rand(Nq, generator=g) * 0.02 + 0.005).to(dev)
    sk = torch.tensor([0.015], device=dev)  # per-tensor scale path
    sv = (torch.rand(Nv, generator=g) * 0.02 + 0.005).to(dev)
    bq = (torch.randn(Nq, generator=g) * 0.1).to(dev, dt)
    Oq = torch.empty(Nq, device=dev, dtype=dt)
    Ok = torch.empty(Nk, device=dev, dtype=dt)
    Ov = torch.empty(Nv, device=dev, dtype=dt)
    sg_q, sg_k, sg_v = -(-Nq // 4), -(-Nk // 4), -(-Nv // 4)
    P_qkv = [Nq, Nk, Nv, K, 1, 0, 1, 1, 0, 0, sg_q, sg_k]
    lib.i8_qkv_gemv_bf16(a8, Wq, Wk, Wv, Oq, Ok, Ov, a_sc, sq, sk, sv, bq, Oq, Oq, P_qkv,
                         threads=((sg_q + sg_k + sg_v) * 32, 1, 1), group_size=(128, 1, 1))
    af = a8.cpu().float() * a_sc.cpu().item()
    ok &= torch.equal(Oq.cpu(), (Wq.cpu().float() @ af * sq.cpu() + bq.cpu().float()).to(dt))
    ok &= torch.equal(Ok.cpu(), (Wk.cpu().float() @ af * sk.cpu().item()).to(dt))
    ok &= torch.equal(Ov.cpu(), (Wv.cpu().float() @ af * sv.cpu()).to(dt))

    res = (torch.randn(Nq, generator=g) * 1.5).to(dev, dt)
    D_res = torch.empty(Nq, device=dev, dtype=dt)
    lib.i8_gemv_res_bf16(a8, Wq, res, D_res, a_sc, sq, bq, Nq, K, 1, 1,
                         threads=(sg_q * 32, 1, 1), group_size=(128, 1, 1))
    y_ref = (Wq.cpu().float() @ af * sq.cpu() + bq.cpu().float()).to(dt).float()
    ok &= torch.equal(D_res.cpu(), (res.cpu().float() + y_ref).to(dt))

    Wg = torch.randint(-127, 128, (Fw, K), generator=g, dtype=torch.int8).to(dev)
    Wu = torch.randint(-127, 128, (Fw, K), generator=g, dtype=torch.int8).to(dev)
    wsg = (torch.rand(Fw, generator=g) * 0.02 + 0.005).to(dev)
    wsu = (torch.rand(Fw, generator=g) * 0.02 + 0.005).to(dev)
    D_gu = torch.empty(Fw, device=dev, dtype=dt)
    lib.i8_gate_up_swiglu_gemv_bf16(a8, Wg, Wu, D_gu, a_sc, wsg, wsu, D_gu, D_gu, [Fw, K, 1, 1, 0, 0],
                                    threads=(-(-Fw // 4) * 32, 1, 1), group_size=(128, 1, 1))
    gv = (Wg.cpu().float() @ af * wsg.cpu()).to(dt).float()
    uv = (Wu.cpu().float() @ af * wsu.cpu()).to(dt).float()
    ok &= rel(D_gu, (F.silu(gv) * uv).to(dt)) < 1e-3

    # 3) qk_norm_rope_kv_write_m1 & gqa_decode_attn_m1 (S = 1, 5, 37)
    H, Hkv, cap = 8, 2, 48
    ang = torch.randn(64, generator=g)
    cos = torch.cat((torch.cos(ang), torch.cos(ang))).to(dev)
    sin = torch.sin(ang).to(dev)
    nsin = (-sin).contiguous()
    qw = (torch.randn(128, generator=g) * 0.2 + 1.0).to(dev, dt)
    kw = (torch.randn(128, generator=g) * 0.2 + 1.0).to(dev, torch.float32)
    Kc = (torch.randn(1, Hkv, cap, 128, generator=g) * 0.5).to(dev, dt)
    Vc = (torch.randn(1, Hkv, cap, 128, generator=g) * 0.5).to(dev, dt)
    for idx in (0, 4, 36):
        qin = (torch.randn(H * 128, generator=g) * 1.5).to(dev, dt)
        kin = (torch.randn(Hkv * 128, generator=g) * 1.5).to(dev, dt)
        vin = (torch.randn(Hkv * 128, generator=g) * 1.5).to(dev, dt)
        qout = torch.empty_like(qin)
        lib.qk_norm_rope_kv_write_m1_bf16(
            qin, kin, vin, qout, Kc, Vc, qw, qout, qout, kw, cos, sin, nsin,
            [H, Hkv, cap, idx, 1, 0, 1, 1], 0.0, 1.0, 1e-6, 1e-6,
            threads=((H + Hkv) * 32, 1, 1), group_size=(128, 1, 1))
        # Reference q_rot, k_rot
        qn = F.rms_norm(qin.cpu().view(H, 128).float(), (128,), qw.cpu().float(), 1e-6).to(dt).float()
        c_c, s_c, ns_c = cos.cpu(), sin.cpu(), nsin.cpu()
        qr_ref = torch.cat((c_c[:64] * qn[:, :64] + ns_c * qn[:, 64:], s_c * qn[:, :64] + c_c[64:] * qn[:, 64:]), -1).to(dt)
        kn = F.rms_norm(kin.cpu().view(Hkv, 128).float(), (128,), kw.cpu() + 1.0, 1e-6).to(dt).float()
        kr_ref = torch.cat((c_c[:64] * kn[:, :64] + ns_c * kn[:, 64:], s_c * kn[:, :64] + c_c[64:] * kn[:, 64:]), -1).to(dt)
        ok &= rel(qout.view(H, 128), qr_ref) < 3e-3
        ok &= rel(Kc[0, :, idx, :], kr_ref) < 3e-3
        ok &= torch.equal(Vc[0, :, idx, :].cpu(), vin.cpu().view(Hkv, 128))
        ao = torch.empty(H * 128, device=dev, dtype=dt)
        lib.gqa_decode_attn_m1_bf16(qout, Kc, Vc, ao, H // Hkv, cap, idx + 1, float(128 ** -0.5),
                                    threads=(H * 256, 1, 1), group_size=(256, 1, 1))
        S = idx + 1
        q_f = qout.cpu().view(1, H, 1, 128).float()
        k_f = Kc[0, :, :S, :].cpu().float().repeat_interleave(H // Hkv, 0).unsqueeze(0)
        v_f = Vc[0, :, :S, :].cpu().float().repeat_interleave(H // Hkv, 0).unsqueeze(0)
        ref_a = (torch.softmax((q_f @ k_f.transpose(-1, -2)) * (128 ** -0.5), -1) @ v_f).view(H * 128)
        ok &= rel(ao, ref_a) < 4e-3

    if not ok:
        print(f"{TAG} self-check mismatch; using stock TransformerBlock decode.")
    return bool(ok)


def _decode_params(self, x, attention_mask, freqs_cis, optimized_attention, past_key_value):
    """Validate eligibility and collect all buffers for fused M=1 decode, else None."""
    if attention_mask is not None or optimized_attention is None:
        return None
    if not (x.device.type == "mps" and x.dtype in _SUFFIX and x.dim() == 3
            and x.shape[0] == 1 and x.shape[1] == 1 and x.is_contiguous()):
        return None
    D = x.shape[2]
    if D % 256 != 0 or D > 16384:
        return None
    if not (isinstance(past_key_value, tuple) and len(past_key_value) == 3):
        return None
    past_key, past_value, index = past_key_value
    att, mlp = self.self_attn, self.mlp
    if (type(att).forward is not _orig.get("attn") or "forward" in att.__dict__
            or att._forward_hooks or att._forward_pre_hooks
            or type(mlp).forward is not _orig.get("mlp") or "forward" in mlp.__dict__
            or mlp._forward_hooks or mlp._forward_pre_hooks):
        return None
    if att.merged_qkv or mlp.merged_mlp or mlp.merged_input_act != "swiglu":
        return None
    H, Hkv, hd = att.num_heads, att.num_kv_heads, att.head_dim
    Nq, Nk = att.inner_size, att.kv_size
    if hd != 128 or H % Hkv != 0 or Nq != H * 128 or Nk != Hkv * 128 or Nq % 256 != 0 or Nq > 16384:
        return None
    if not (torch.is_tensor(past_key) and torch.is_tensor(past_value)
            and past_key.device == x.device and past_value.device == x.device
            and past_key.dtype == x.dtype and past_value.dtype == x.dtype
            and past_key.is_contiguous() and past_value.is_contiguous()
            and past_key.dim() == 4 and past_value.dim() == 4
            and past_key.shape[0] == 1 and past_key.shape[1] == Hkv and past_key.shape[3] == 128
            and past_value.shape == past_key.shape
            and isinstance(index, int) and 0 <= index < past_key.shape[2]):
        return None
    freqs = _freqs_m1(freqs_cis, x.device)
    if freqs is None:
        return None
    F = getattr(mlp.gate_proj, "out_features", None)
    if F is None or F % 256 != 0 or F > 16384:
        return None
    if not (_norm_ok(self.input_layernorm, D, x.device)
            and _norm_ok(self.post_attention_layernorm, D, x.device)
            and _norm_ok(att.q_norm, 128, x.device)
            and _norm_ok(att.k_norm, 128, x.device)):
        return None
    dq = _direct_i8(x, att.q_proj, Nq, D)
    dk = _direct_i8(x, att.k_proj, Nk, D)
    dv = _direct_i8(x, att.v_proj, Nk, D)
    if dq is None or dk is None or dv is None or not (dq[5] == dk[5] == dv[5]):
        return None
    ws = _workspace(x.device, x.dtype, D, Nq, Nk, F)
    do = _direct_i8(ws[6], att.o_proj, D, Nq)
    dg = _direct_i8(x, mlp.gate_proj, F, D)
    du = _direct_i8(x, mlp.up_proj, F, D)
    dd = _direct_i8(ws[10], mlp.down_proj, D, F)
    if do is None or dg is None or du is None or dd is None or dg[5] != du[5]:
        return None
    return (D, H, Hkv, Nq, Nk, F, past_key, past_value, index, freqs, dq, dk, dv, do, dg, du, dd, ws)


def _fused_decode(self, x, params):
    D, H, Hkv, Nq, Nk, F, past_key, past_value, index, freqs, dq, dk, dv, do, dg, du, dd, ws = params
    dev, dt = x.device, x.dtype
    sfx = _SUFFIX[dt]
    lib = _lib(dt)
    a8_d, as_d, q_buf, k_buf, v_buf, q_rot, attn_out, a8_q, as_q, res2, swiglu_buf, a8_f, as_f = ws
    nsg_d, nsg_q, nsg_f = _nsg(D), _nsg(Nq), _nsg(F)

    # 1) input_layernorm + rotq (shared by Q, K, V)
    n1_wt, n1_wf, n1_w32, n1_add, n1_eps = _norm_params(self.input_layernorm, x)
    rs_qkv = "r" if dq[5] else "n"
    getattr(lib, f"rmsnorm_rotq_m1_{nsg_d}_{sfx}_{rs_qkv}")(
        x, n1_wt, n1_wf, n1_w32, n1_add, a8_d, as_d, D, n1_eps,
        threads=(nsg_d * 32, 1, 1), group_size=(nsg_d * 32, 1, 1))

    # 2) merged Q + K + V INT8 GEMV
    sg_q, sg_k, sg_v = -(-Nq // 4), -(-Nk // 4), -(-Nk // 4)
    P_qkv = [Nq, Nk, Nk, D, dq[2], dk[2], dv[2], dq[4], dk[4], dv[4], sg_q, sg_k]
    getattr(lib, f"i8_qkv_gemv_{sfx}")(
        a8_d, dq[0], dk[0], dv[0], q_buf, k_buf, v_buf, as_d, dq[1], dk[1], dv[1], dq[3], dk[3], dv[3], P_qkv,
        threads=((sg_q + sg_k + sg_v) * 32, 1, 1), group_size=(128, 1, 1))

    # 3) optional q_norm/k_norm + split-half RoPE + write K,V directly into KV cache slot
    att = self.self_attn
    cap = past_key.shape[2]
    has_qn = 1 if att.q_norm is not None else 0
    has_kn = 1 if att.k_norm is not None else 0
    qwt, qwf, qw32, q_add, q_eps = _norm_params(att.q_norm, x)
    kwt, kwf, kw32, k_add, k_eps = _norm_params(att.k_norm, x)
    cos, sin, neg_sin = freqs
    getattr(lib, f"qk_norm_rope_kv_write_m1_{sfx}")(
        q_buf, k_buf, v_buf, q_rot, past_key, past_value, qwt, qwf, kwt, kwf, cos, sin, neg_sin,
        [H, Hkv, cap, index, has_qn, qw32, has_kn, kw32], q_add, k_add, q_eps, k_eps,
        threads=((H + Hkv) * 32, 1, 1), group_size=(128, 1, 1))

    # 4) FP32 online-softmax GQA decode attention over past_key[:, :, :index+1]
    getattr(lib, f"gqa_decode_attn_m1_{sfx}")(
        q_rot, past_key, past_value, attn_out, H // Hkv, cap, index + 1, float(128 ** -0.5),
        threads=(H * 256, 1, 1), group_size=(256, 1, 1))

    # 5) zero-alloc rotq for o_proj
    rs_o = "r" if do[5] else "n"
    getattr(lib, f"rotq_m1_{nsg_q}_{sfx}_{rs_o}")(
        attn_out, a8_q, as_q, Nq, threads=(nsg_q * 32, 1, 1), group_size=(nsg_q * 32, 1, 1))

    # 6) o_proj INT8 GEMV + residual -> res2
    sg_d = -(-D // 4)
    getattr(lib, f"i8_gemv_res_{sfx}")(
        a8_q, do[0], x, res2, as_q, do[1], do[3], D, Nq, do[2], do[4],
        threads=(sg_d * 32, 1, 1), group_size=(128, 1, 1))

    # 7) post_attention_layernorm + rotq (shared by gate_proj, up_proj)
    n2_wt, n2_wf, n2_w32, n2_add, n2_eps = _norm_params(self.post_attention_layernorm, x)
    rs_gu = "r" if dg[5] else "n"
    getattr(lib, f"rmsnorm_rotq_m1_{nsg_d}_{sfx}_{rs_gu}")(
        res2, n2_wt, n2_wf, n2_w32, n2_add, a8_d, as_d, D, n2_eps,
        threads=(nsg_d * 32, 1, 1), group_size=(nsg_d * 32, 1, 1))

    # 8) merged 2-pass gate + up INT8 GEMV + SwiGLU
    sg_f = -(-F // 4)
    getattr(lib, f"i8_gate_up_swiglu_gemv_{sfx}")(
        a8_d, dg[0], du[0], swiglu_buf, as_d, dg[1], du[1], dg[3], du[3],
        [F, D, dg[2], du[2], dg[4], du[4]],
        threads=(sg_f * 32, 1, 1), group_size=(128, 1, 1))

    # 9) zero-alloc rotq for down_proj
    rs_dd = "r" if dd[5] else "n"
    getattr(lib, f"rotq_m1_{nsg_f}_{sfx}_{rs_dd}")(
        swiglu_buf, a8_f, as_f, F, threads=(nsg_f * 32, 1, 1), group_size=(nsg_f * 32, 1, 1))

    # 10) down_proj INT8 GEMV + res2 -> x (matches stock torch.add(residual, x, out=output))
    getattr(lib, f"i8_gemv_res_{sfx}")(
        a8_f, dd[0], res2, x, as_f, dd[1], dd[3], D, F, dd[2], dd[4],
        threads=(sg_d * 32, 1, 1), group_size=(128, 1, 1))

    return x, (past_key, past_value, index + 1)


def _block_forward(self, x, attention_mask=None, freqs_cis=None, optimized_attention=None, past_key_value=None):
    if (x.dim() == 3 and x.shape[0] == 1 and x.shape[1] == 1 and x.device.type == "mps"
            and attention_mask is None and fused_ok()):
        import comfy.model_management as mm
        if not mm.in_training and _ready():
            params = _decode_params(self, x, attention_mask, freqs_cis, optimized_attention, past_key_value)
            if params is not None:
                try:
                    return _fused_decode(self, x, params)
                except Exception as e:
                    fused_failed("Qwen3/Llama M=1 decode", e)
    return _orig["block"](self, x, attention_mask=attention_mask, freqs_cis=freqs_cis,
                          optimized_attention=optimized_attention, past_key_value=past_key_value)


_MSL_LOGITS = r"""
#include <metal_stdlib>
using namespace metal;
""" + ROWQ_MSL + r"""
// Rotate [M, K] input (K % 256 == 0) into FP32 with optional ConvRot H256 (no activation quantization).
template <typename T, bool ROT>
inline void rot_f32_impl(const device T* x, device float* out, uint K, uint2 tgid, uint lane) {
  const ulong off = ulong(tgid.y) * K + ulong(tgid.x) * 256;
  float v[8];
  load_group_unscaled<T, ROT>(x + off, lane, v);
  const float hs = ROT ? 0.0625f : 1.0f;
  device float4* ov = (device float4*)(out + off + lane * 8);
  ov[0] = float4(v[0], v[1], v[2], v[3]) * hs;
  ov[1] = float4(v[4], v[5], v[6], v[7]) * hs;
}

#define ROTF(S, T, RS, ROT) \
kernel void rot_f32_##S##_##RS(const device T* x [[buffer(0)]], device float* out [[buffer(1)]], \
                               constant uint& K [[buffer(2)]], \
                               uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  rot_f32_impl<T, ROT>(x, out, K, tgid, lane); \
}
ROTF(bf16, bfloat, r, true)
ROTF(bf16, bfloat, n, false)
ROTF(f16, half, r, true)
ROTF(f16, half, n, false)

// W8A32 GEMV for INT8 tied embed_tokens / lm_head logits: avoids materializing the full
// BF16/FP16 [vocab, D] table every token (e.g. 778 MB for Qwen3-VL-4B) and avoids quantizing the
// final hidden state. Exact INT8 x FP32 products summed in FP32: not bit-identical to stock (which
// rounds the dequantized table to BF16 first) but closer to the checkpoint's own math. 1 simdgroup computes 4 output rows using 16-byte coalesced uint4 weight loads.
#define FMA16(ACC, BV) \
  ACC = fma(x0, float4(as_type<char4>((BV).x)), ACC); \
  ACC = fma(x1, float4(as_type<char4>((BV).y)), ACC); \
  ACC = fma(x2, float4(as_type<char4>((BV).z)), ACC); \
  ACC = fma(x3, float4(as_type<char4>((BV).w)), ACC);

template <typename OutT, bool PER_N>
inline void w8a32_gemv_impl(const device float* __restrict A, const device int8_t* __restrict B,
                            device OutT* __restrict D, const device float* __restrict w_scale,
                            uint N, uint K, uint2 tgid, uint sg, uint lane) {
  const uint n0 = (tgid.x * 4 + sg) * 4;
  if (n0 >= N) return;
  const uint m = tgid.y;
  const uint nr = min(4u, N - n0);
  const device float4* Ap = (const device float4*)(A + ulong(m) * K);
  const device uint4* B0 = (const device uint4*)(B + ulong(n0 + 0) * K);
  const device uint4* B1 = (const device uint4*)(B + ulong(min(n0 + 1, N - 1)) * K);
  const device uint4* B2 = (const device uint4*)(B + ulong(min(n0 + 2, N - 1)) * K);
  const device uint4* B3 = (const device uint4*)(B + ulong(min(n0 + 3, N - 1)) * K);
  float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const uint k16 = K >> 4;
  for (uint k = lane; k < k16; k += 32) {
    const float4 x0 = Ap[k * 4 + 0], x1 = Ap[k * 4 + 1], x2 = Ap[k * 4 + 2], x3 = Ap[k * 4 + 3];
    const uint4 b0 = B0[k], b1 = B1[k], b2 = B2[k], b3 = B3[k];
    FMA16(a0, b0) FMA16(a1, b1) FMA16(a2, b2) FMA16(a3, b3)
  }
  const float s0 = simd_sum(a0.x + a0.y + a0.z + a0.w);
  const float s1 = simd_sum(a1.x + a1.y + a1.z + a1.w);
  const float s2 = simd_sum(a2.x + a2.y + a2.z + a2.w);
  const float s3 = simd_sum(a3.x + a3.y + a3.z + a3.w);
  if (lane == 0) {
    const float ws0 = PER_N ? 0.0f : w_scale[0];
    const float sums[4] = {s0, s1, s2, s3};
    device OutT* Dm = D + ulong(m) * N + n0;
    for (uint j = 0; j < nr; ++j) {
      Dm[j] = OutT(sums[j] * (PER_N ? w_scale[n0 + j] : ws0));
    }
  }
}

#define W8A32(S, T) \
kernel void w8a32_gemv_##S##_n(const device float* A [[buffer(0)]], const device int8_t* B [[buffer(1)]], \
                               device T* D [[buffer(2)]], const device float* ws [[buffer(3)]], \
                               constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]], \
                               uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                               uint lane [[thread_index_in_simdgroup]]) { \
  w8a32_gemv_impl<T, true>(A, B, D, ws, N, K, tgid, sg, lane); \
} \
kernel void w8a32_gemv_##S##_t(const device float* A [[buffer(0)]], const device int8_t* B [[buffer(1)]], \
                               device T* D [[buffer(2)]], const device float* ws [[buffer(3)]], \
                               constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]], \
                               uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                               uint lane [[thread_index_in_simdgroup]]) { \
  w8a32_gemv_impl<T, false>(A, B, D, ws, N, K, tgid, sg, lane); \
}
W8A32(bf16, bfloat)
W8A32(f16, half)
"""


def _dispatch_w8a32_logits(inp2d, qdata, wscale, convrot):
    M, K = inp2d.shape
    N = qdata.shape[0]
    dt = inp2d.dtype
    sfx = _SUFFIX[dt]
    xr = torch.empty(M, K, device=inp2d.device, dtype=torch.float32)
    getattr(_logits_lib, f"rot_f32_{sfx}_{'r' if convrot else 'n'}")(
        inp2d, xr, K, threads=((K // 256) * 32, M, 1), group_size=(32, 1, 1))
    ws = wscale.reshape(-1)
    if ws.dtype != torch.float32:
        ws = ws.float()
    if not ws.is_contiguous():
        ws = ws.contiguous()
    out = torch.empty(M, 1, N, device=inp2d.device, dtype=dt)
    ntg = -(-(-(-N // 4)) // 4)
    getattr(_logits_lib, f"w8a32_gemv_{sfx}_{'n' if ws.numel() > 1 else 't'}")(
        xr, qdata, out, ws, N, K, threads=(ntg * 128, M, 1), group_size=(128, 1, 1))
    return out


def _verify_logits():
    global _logits_lib
    try:
        _logits_lib = torch.mps.compile_shader(_MSL_LOGITS)
    except Exception as e:
        print(f"{TAG} W8A32 logits shader did not compile; using stock logits: {e!r}")
        return False
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
    g = torch.Generator().manual_seed(23)
    H = _build_hadamard(256, dtype=torch.float32).to("mps")
    for dt, tol in ((torch.bfloat16, 1e-4), (torch.float16, 1e-4)):
        x = (torch.randn(2, 512, generator=g) * 0.5).to(dt).to("mps")
        w = torch.randint(-127, 128, (259, 512), generator=g, dtype=torch.int8).to("mps")
        for rot in (True, False):
            xr = _rotate_activation(x.float(), H, 256) if rot else x.float()
            for per_n in (True, False):
                ws = ((torch.rand(259, 1, generator=g) if per_n else torch.rand(1, generator=g)) * 0.02 + 0.005).to("mps")
                ref = (xr @ (w.float() * ws).t()).to(dt).unsqueeze(1)
                got = _dispatch_w8a32_logits(x, w, ws, rot)
                if not torch.equal(got, ref):
                    rel = ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
                    if rel > tol:
                        print(f"{TAG} W8A32 logits self-check mismatch (dt={dt}, rot={rot}, per_n={per_n}, rel={rel:.3g}).")
                        return False
    return True


def _logits_ready():
    from . import _caps
    r = _caps._kernel_ready.get("qwen3_logits_w8a32")
    if r is not None:
        return r
    return _caps.kernel_ready("qwen3_logits_w8a32", _verify_logits)


def _try_int8_logits(module, x):
    if (x.dim() != 3 or x.shape[0] == 0 or x.shape[0] > 16 or x.shape[1] == 0
            or x.device.type != "mps" or x.dtype not in _SUFFIX or x.shape[-1] % 256):
        return None
    w = getattr(module, "weight", None)
    if getattr(w, "_layout_cls", None) != "TensorWiseINT8Layout":
        return None
    QuantizedTensor = _get_qtensor_cls()
    if isinstance(x, QuantizedTensor) or not isinstance(w, QuantizedTensor) or w.device.type != "mps":
        return None
    if getattr(module, "_full_precision_mm_config", False) or getattr(module, "weight_function", None):
        return None
    qdata = w._qdata
    if (qdata.dim() != 2 or qdata.dtype != torch.int8 or qdata.device.type != "mps"
            or not qdata.is_contiguous() or qdata.shape[1] != x.shape[-1]):
        return None
    params = w._params
    if getattr(params, "transposed", False) or getattr(params, "tiled", False):
        return None
    wscale = getattr(params, "scale", None)
    if wscale is None or wscale.device.type != "mps" or wscale.numel() not in (1, qdata.shape[0]):
        return None
    convrot = bool(getattr(params, "convrot", False))
    if convrot and getattr(params, "convrot_groupsize", 256) != 256:
        return None
    import comfy.model_management as mm
    if mm.in_training or not _logits_ready():
        return None
    inp2d = x[:, -1, :].contiguous()
    try:
        return _dispatch_w8a32_logits(inp2d, qdata, wscale, convrot)
    except Exception as e:
        from . import _caps
        print(f"{TAG} W8A32 logits failed ({e!r}); using stock logits for the rest of this session.")
        _caps.mark_kernel_failed("qwen3_logits_w8a32")
        return None


def _qwen3_logits(self, x):
    if not self.model.config.lm_head:
        out = _try_int8_logits(self.model.embed_tokens, x)
        if out is not None:
            return out
    return _orig["qwen3_logits"](self, x)


def _gen_logits(self, x):
    mod = self.model.lm_head if hasattr(self.model, "lm_head") else self.model.embed_tokens
    out = _try_int8_logits(mod, x)
    if out is not None:
        return out
    return _orig["gen_logits"](self, x)


def _gen_logits_split(self, input):
    """BaseGenerate._logits (ComfyUI 0.50+), which logits() calls with the last token and speculative
    decoding with several. Hooked here and not at logits(), so that an override that scales the result
    (Muse-Glimmer) still applies."""
    if input.shape[1] != 1:
        return _orig["gen_logits"](self, input)
    return _gen_logits(self, input)


def install():
    global _installed
    if _installed or sys.platform != "darwin":
        return
    from . import _caps
    if not _caps.resolve("ASFP8_QWEN3_DECODE", default_on=True, cap=_caps.has_compile_shader):
        return
    try:
        import comfy.text_encoders.llama as lm
    except Exception:
        return
    from . import _upstream
    _orig["block"] = lm.TransformerBlock.forward
    _orig["attn"] = lm.Attention.forward
    _orig["mlp"] = lm.MLP.forward
    if (_upstream.allow("comfy.text_encoders.llama:TransformerBlock.forward", _orig["block"], TAG)
            and _upstream.allow("comfy.text_encoders.llama:Attention.forward", _orig["attn"], TAG)
            and _upstream.allow("comfy.text_encoders.llama:MLP.forward", _orig["mlp"], TAG)):
        lm.TransformerBlock.forward = _block_forward
    logits_hooked = False
    from . import _env
    logits_on = _env.get("ASFP8_INT8_LOGITS", "").strip().lower() not in ("0", "off", "false", "no")
    if logits_on and hasattr(lm, "BaseQwen3") and _upstream.allow("comfy.text_encoders.llama:BaseQwen3.logits", lm.BaseQwen3.logits, TAG):
        _orig["qwen3_logits"] = lm.BaseQwen3.logits
        lm.BaseQwen3.logits = _qwen3_logits
        logits_hooked = True
    if logits_on and hasattr(lm, "BaseGenerate") and hasattr(lm.BaseGenerate, "_logits"):
        if (_upstream.allow("comfy.text_encoders.llama:BaseGenerate._logits", lm.BaseGenerate._logits, TAG)
                and _upstream.allow("comfy.text_encoders.llama:BaseGenerate.logits", lm.BaseGenerate.logits, TAG)):
            _orig["gen_logits"] = lm.BaseGenerate._logits
            lm.BaseGenerate._logits = _gen_logits_split
            logits_hooked = True
    elif logits_on and hasattr(lm, "BaseGenerate") and _upstream.allow("comfy.text_encoders.llama:BaseGenerate.logits", lm.BaseGenerate.logits, TAG):
        _orig["gen_logits"] = lm.BaseGenerate.logits
        lm.BaseGenerate.logits = _gen_logits
        logits_hooked = True
    _installed = True
    extra = ", INT8 logits GEMV without a BF16 weight copy" if logits_hooked else ""
    print(f"{TAG} Qwen3/Llama M=1 INT8 decode fused on MPS (merged QKV/Gate+Up+SwiGLU GEMVs, "
          f"QK-norm+RoPE+KV write, GQA decode attn{extra}; self-check on first use).")
