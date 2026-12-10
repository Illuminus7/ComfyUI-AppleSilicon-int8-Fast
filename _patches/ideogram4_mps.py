"""Patch: single-pass shaders for the Ideogram 4 / 4.6 transformer block on MPS.

Each block runs RMSNorm -> adaLN scale -> qkv, a sandwich RMSNorm + tanh gate + residual after
attention and again after the SwiGLU feed-forward, with silu(w1 x) * w3 x in between: about a
dozen bf16 passes over [tokens, 4608] and [tokens, 12288] tensors (~16% of a 2 MP step). They
become four shaders with fp32 math, rounded once to the model dtype:

  norm_scale      RMSNorm * (1 + scale)                         (+ int8 quantize for qkv)
  gres_norm_scale x + gate * RMSNorm(attn)  then RMSNorm * (1 + scale)  (+ int8 for w1 and w3)
  swiglu2         silu(w1 x) * w3 x from the two projections    (+ int8 for w2)
  gres            x + gate * RMSNorm(ffn)

When the next projection runs the W8A8 kernel, the shader also writes its rotated int8 input
(bit-identical to the separate quantize pass), so w1 and w3 share one quantization and w2 reads
the SwiGLU's int8 output directly. Per-token adaLN rows, LoRA-hooked or non-int8 projections,
fp16/fp32 and training run as before (stock code or the projection's own forward).
DEFAULT ON where compile_shader works; ASFP8_IDEOGRAM4_FUSED=off disables.

Also: ComfyUI sizes sampling memory with its formula for attention that materialises the score
matrix whenever it doesn't see xformers or PyTorch flash attention, as on MPS: 28 GiB for a 2 MP
Ideogram image, 7.5x its flash-attention figure. With this pack's flash kernel the real peak is
~2 GiB, but the estimate makes ComfyUI (and te_offload) unload the 8.7 GiB text encoder before
every image and read it back for every new prompt. While the pack's attention is installed,
Ideogram 4's estimate uses ComfyUI's flash-attention formula instead (independent of the switch
above; ASFP8_ATTENTION=off restores the stock estimate along with stock attention).
"""

import sys
import weakref

import torch
import torch.nn.functional as F

from .int8_linear_kernel_mps import (
    ROWQ_MSL,
    _int8_linear_from_q,
    direct_int8_target,
    fused_failed,
    fused_ok,
    quant_target,
    shared_activation,
)

TAG = "[AppleSilicon-int8-Fast/ideogram4]"

_installed = False
_att_fast_ok = False
_orig = {}
_libs = {}
_llm_cond_cache = weakref.WeakKeyDictionary()

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}
_MSL_TYPES = {torch.bfloat16: ("bf16", "bfloat"), torch.float16: ("f16", "half")}

# MODE: 0 = quantize with ConvRot rotation, 1 = quantize without, 2 = no quantize (write out only)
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

// round to the model dtype in place (what a bf16 tensor holding the value reads back as) and store
template <typename T>
inline void rnd8(thread float (&v)[8]) {
  #pragma clang loop unroll(full)
  for (short j = 0; j < 8; ++j) v[j] = float(T(v[j]));
}

template <typename T>
inline void st8(device T* p, thread float (&v)[8]) {
  device vec<T, 4>* pv = (device vec<T, 4>*)p;
  pv[0] = vec<T, 4>(float4(v[0], v[1], v[2], v[3]));
  pv[1] = vec<T, 4>(float4(v[4], v[5], v[6], v[7]));
}

// norm weight: model dtype (wt) or fp32 (wf when wf32)
template <typename T>
inline void ldw(const device T* wt, const device float* wf, uint wf32, uint off, thread float (&w)[8]) {
  if (wf32) ld8f(wf + off, w); else ld8<T>(wt + off, w);
}

// buf holds the row (this thread's groups) at 1/rms scale applied by the caller; multiplies by the
// norm weight and the modulation row, rounds, optionally writes it and quantizes it.
template <typename T, int MODE, int NSG, int MAXG>
inline void scale_round_q(thread float (&buf)[MAXG][8], float inv, const device T* wt, const device float* wf,
                          uint wf32, const device float* mod, device T* out, device char* q, device float* qs,
                          uint D, uint wout, uint sg, uint lane, threadgroup float* red) {
  const uint ng = D >> 8;
  float amax = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG, ++cnt) {
    const uint off = (gi << 8) + lane * 8;
    float w[8], m[8];
    ldw<T>(wt, wf, wf32, off, w);
    ld8f(mod + off, m);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) buf[cnt][j] = buf[cnt][j] * inv * w[j] * m[j];
    rnd8<T>(buf[cnt]);
    if (wout) st8<T>(out + off, buf[cnt]);
    if (MODE != 2) {
      if (MODE == 0) hadamard256_unscaled(buf[cnt]);
      #pragma clang loop unroll(full)
      for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    }
  }
  if (MODE != 2) rowq_buf_write<MODE == 0, NSG, MAXG>(buf, q, qs, D, amax, sg, lane, red);
}

// h = RMSNorm(x) * w * mod[row / L]  (mod = 1 + adaLN scale, fp32 rows)
template <typename T, int MODE, int NSG, int MAXG>
inline void norm_scale_impl(const device T* x, const device T* wt, const device float* wf, uint wf32,
                            const device float* mod, device T* out, device char* q, device float* qs,
                            uint D, uint L, float eps, uint wout, uint row, uint sg, uint lane,
                            threadgroup float* r0, threadgroup float* r1) {
  const ulong base = ulong(row) * D;
  float buf[MAXG][8];
  float ss = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < (D >> 8); gi += NSG, ++cnt) {
    ld8<T>(x + base + (gi << 8) + lane * 8, buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) ss += buf[cnt][j] * buf[cnt][j];
  }
  const float inv = rsqrt(tg_sum<NSG>(ss, sg, lane, r0) / float(D) + eps);
  scale_round_q<T, MODE, NSG, MAXG>(buf, inv, wt, wf, wf32, mod + ulong(row / L) * D, out + base,
                                    q + base, qs + row, D, wout, sg, lane, r1);
}

// xm = x + gate[row / L] * RMSNorm(o) * wg; then, when NORM2, h = RMSNorm(xm) * wn * mod[row / L]
template <typename T, int MODE, int NSG, int MAXG, bool NORM2>
inline void gres_impl(const device T* x, const device T* o, const device T* wgt, const device float* wgf,
                      uint wg32, const device float* gate, device T* xm,
                      const device T* wnt, const device float* wnf, uint wn32, const device float* mod,
                      device T* out, device char* q, device float* qs,
                      uint D, uint L, float eps_g, float eps_n, uint wout, uint row, uint sg, uint lane,
                      threadgroup float* r0, threadgroup float* r1, threadgroup float* r2) {
  const ulong base = ulong(row) * D;
  const ulong mb = ulong(row / L) * D;
  const uint ng = D >> 8;
  float buf[MAXG][8];
  float ss = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG, ++cnt) {
    ld8<T>(o + base + (gi << 8) + lane * 8, buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) ss += buf[cnt][j] * buf[cnt][j];
  }
  const float inv_o = rsqrt(tg_sum<NSG>(ss, sg, lane, r0) / float(D) + eps_g);
  ss = 0.0f;
  cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG, ++cnt) {
    const uint off = (gi << 8) + lane * 8;
    float xv[8], w[8], g[8];
    ld8<T>(x + base + off, xv);
    ldw<T>(wgt, wgf, wg32, off, w);
    ld8f(gate + mb + off, g);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) buf[cnt][j] = xv[j] + g[j] * (buf[cnt][j] * inv_o * w[j]);
    rnd8<T>(buf[cnt]);
    st8<T>(xm + base + off, buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) ss += buf[cnt][j] * buf[cnt][j];
  }
  if (!NORM2) return;
  const float inv_m = rsqrt(tg_sum<NSG>(ss, sg, lane, r1) / float(D) + eps_n);
  scale_round_q<T, MODE, NSG, MAXG>(buf, inv_m, wnt, wnf, wn32, mod + mb, out + base, q + base, qs + row,
                                    D, wout, sg, lane, r2);
}

// silu(a) * b of two [rows, F] tensors
template <typename T, int MODE, int NSG, int MAXG>
inline void swiglu2_impl(const device T* a, const device T* b, device T* out, device char* q, device float* qs,
                         uint F, uint wout, uint row, uint sg, uint lane, threadgroup float* red) {
  const ulong base = ulong(row) * F;
  float buf[MAXG][8];
  float amax = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < (F >> 8); gi += NSG, ++cnt) {
    const uint off = (gi << 8) + lane * 8;
    float av[8], bv[8];
    ld8<T>(a + base + off, av);
    ld8<T>(b + base + off, bv);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) buf[cnt][j] = av[j] / (1.0f + exp(-av[j])) * bv[j];
    rnd8<T>(buf[cnt]);
    if (wout) st8<T>(out + base + off, buf[cnt]);
    if (MODE != 2) {
      if (MODE == 0) hadamard256_unscaled(buf[cnt]);
      #pragma clang loop unroll(full)
      for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    }
  }
  if (MODE != 2) rowq_buf_write<MODE == 0, NSG, MAXG>(buf, q + base, qs + row, F, amax, sg, lane, red);
}

// Fused QKV split + per-head RMSNorm (Q, K) + split-half MRoPE (Q, K) + contiguous BHLD write +
// optional Q Sylvester-Walsh H_256 + per-row int8 quantize (bit-identical to attention_mps quant8_d256).
// qkv: [B, L, 3, H, 256] contiguous; freqs: [Bf, L, 1, 128, 2, 2] contiguous fp32 (Bf == 1 or B).
// Outputs are contiguous [B, H, L, 256]; qs_out is [B, H, L] fp32.
template <typename T, bool Q8, int NSG>
inline void qkv_rms_rope_bhld_impl(
    const device T* qkv, const device float* freqs,
    const device T* qwt, const device float* qwf, uint qw32,
    const device T* kwt, const device float* kwf, uint kw32,
    device T* q_out, device int8_t* q8_out, device float* qs_out,
    device T* k_out, device T* v_out,
    uint L, uint H, uint Bf, float eps_q, float eps_k,
    uint bl, uint sg, uint lane) {
  const uint b = bl / L, l = bl % L;
  const uint bf = (Bf == 1) ? 0 : b;
  const uint d_off = lane * 8;

  float qw[8], kw[8];
  ldw<T>(qwt, qwf, qw32, d_off, qw);
  ldw<T>(kwt, kwf, kw32, d_off, kw);
  const float4 qw0 = float4(qw[0], qw[1], qw[2], qw[3]);
  const float4 qw1 = float4(qw[4], qw[5], qw[6], qw[7]);
  const float4 kw0 = float4(kw[0], kw[1], kw[2], kw[3]);
  const float4 kw1 = float4(kw[4], kw[5], kw[6], kw[7]);

  const bool lo = (lane < 16);
  const device float4* fp = (const device float4*)(freqs + (ulong(bf) * L + l) * 512 + ((lane & 15) * 8) * 4);
  float4 r_self0, r_self1, r_pair0, r_pair1;
  {
    const float4 f0 = fp[0], f1 = fp[1], f2 = fp[2], f3 = fp[3];
    const float4 f4 = fp[4], f5 = fp[5], f6 = fp[6], f7 = fp[7];
    if (lo) {
      r_self0 = float4(f0.x, f1.x, f2.x, f3.x);
      r_pair0 = float4(f0.y, f1.y, f2.y, f3.y);
      r_self1 = float4(f4.x, f5.x, f6.x, f7.x);
      r_pair1 = float4(f4.y, f5.y, f6.y, f7.y);
    } else {
      r_self0 = float4(f0.w, f1.w, f2.w, f3.w);
      r_pair0 = float4(f0.z, f1.z, f2.z, f3.z);
      r_self1 = float4(f4.w, f5.w, f6.w, f7.w);
      r_pair1 = float4(f4.z, f5.z, f6.z, f7.z);
    }
  }

  const ulong qkv_tok = ulong(bl) * 3 * H * 256;
  const ulong k_off_tok = ulong(H) * 256;
  const ulong v_off_tok = ulong(2) * H * 256;

  for (uint h = sg; h < H; h += NSG) {
    const ulong dst_row = (ulong(b) * H + h) * L + l;
    const ulong dst_off = dst_row * 256 + d_off;

    {
      const device vec<T, 4>* qp = (const device vec<T, 4>*)(qkv + qkv_tok + ulong(h) * 256 + d_off);
      float4 v0 = float4(qp[0]), v1 = float4(qp[1]);
      const float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
      const float inv = rsqrt(ss * (1.0f / 256.0f) + eps_q);
      v0 = v0 * inv * qw0;
      v1 = v1 * inv * qw1;
      const float4 p0 = simd_shuffle_xor(v0, ushort(16));
      const float4 p1 = simd_shuffle_xor(v1, ushort(16));
      const vec<T, 4> t0 = vec<T, 4>(r_self0 * v0 + r_pair0 * p0);
      const vec<T, 4> t1 = vec<T, 4>(r_self1 * v1 + r_pair1 * p1);
      if constexpr (!Q8) {
        device vec<T, 4>* op = (device vec<T, 4>*)(q_out + dst_off);
        op[0] = t0;
        op[1] = t1;
      } else {
        float4 u0 = float4(t0), u1 = float4(t1);
        const float a0 = u0.x + u0.y, a1 = u0.x - u0.y, a2 = u0.z + u0.w, a3 = u0.z - u0.w;
        u0 = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        const float b0 = u1.x + u1.y, b1 = u1.x - u1.y, b2 = u1.z + u1.w, b3 = u1.z - u1.w;
        u1 = float4(b0 + b2, b1 + b3, b0 - b2, b1 - b3);
        const float4 h0 = u0 + u1, h1 = u0 - u1;
        u0 = h0; u1 = h1;
        #pragma clang loop unroll(full)
        for (ushort s = 1; s < 32; s <<= 1) {
          const float4 o0 = simd_shuffle_xor(u0, s);
          const float4 o1 = simd_shuffle_xor(u1, s);
          u0 = (lane & s) ? (o0 - u0) : (u0 + o0);
          u1 = (lane & s) ? (o1 - u1) : (u1 + o1);
        }
        const float4 av = max(fabs(u0), fabs(u1));
        const float amax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
        const float rsq = 0.0625f;
        const float s = max(amax * rsq / 127.0f, 1e-30f), qinv = rsq / s;
        if (lane == 0) qs_out[dst_row] = s;
        device char4* op = (device char4*)(q8_out + dst_off);
        op[0] = char4(clamp(rint(u0 * qinv), -127.0f, 127.0f));
        op[1] = char4(clamp(rint(u1 * qinv), -127.0f, 127.0f));
      }
    }

    {
      const device vec<T, 4>* kp = (const device vec<T, 4>*)(qkv + qkv_tok + k_off_tok + ulong(h) * 256 + d_off);
      float4 v0 = float4(kp[0]), v1 = float4(kp[1]);
      const float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
      const float inv = rsqrt(ss * (1.0f / 256.0f) + eps_k);
      v0 = v0 * inv * kw0;
      v1 = v1 * inv * kw1;
      const float4 p0 = simd_shuffle_xor(v0, ushort(16));
      const float4 p1 = simd_shuffle_xor(v1, ushort(16));
      device vec<T, 4>* op = (device vec<T, 4>*)(k_out + dst_off);
      op[0] = vec<T, 4>(r_self0 * v0 + r_pair0 * p0);
      op[1] = vec<T, 4>(r_self1 * v1 + r_pair1 * p1);
    }

    {
      const device vec<T, 4>* vp = (const device vec<T, 4>*)(qkv + qkv_tok + v_off_tok + ulong(h) * 256 + d_off);
      device vec<T, 4>* op = (device vec<T, 4>*)(v_out + dst_off);
      op[0] = vp[0];
      op[1] = vp[1];
    }
  }
}

#define TG_ARGS uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                uint lane [[thread_index_in_simdgroup]]

#define K_NORM_SCALE(S, T, MS, MODE, NSG) \
kernel void norm_scale_##NSG##_##S##_##MS( \
    const device T* x [[buffer(0)]], const device T* wt [[buffer(1)]], const device float* wf [[buffer(2)]], \
    constant uint& wf32 [[buffer(3)]], const device float* mod [[buffer(4)]], device T* out [[buffer(5)]], \
    device char* q [[buffer(6)]], device float* qs [[buffer(7)]], constant uint& D [[buffer(8)]], \
    constant uint& L [[buffer(9)]], constant float& eps [[buffer(10)]], constant uint& wout [[buffer(11)]], \
    TG_ARGS) { \
  threadgroup float r0[NSG], r1[NSG]; \
  norm_scale_impl<T, MODE, NSG, 4>(x, wt, wf, wf32, mod, out, q, qs, D, L, eps, wout, row, sg, lane, r0, r1); \
}

#define K_GRES(S, T, MS, MODE, NSG, NAME, NORM2) \
kernel void NAME##_##NSG##_##S##_##MS( \
    const device T* x [[buffer(0)]], const device T* o [[buffer(1)]], const device T* wgt [[buffer(2)]], \
    const device float* wgf [[buffer(3)]], constant uint& wg32 [[buffer(4)]], const device float* gate [[buffer(5)]], \
    device T* xm [[buffer(6)]], const device T* wnt [[buffer(7)]], const device float* wnf [[buffer(8)]], \
    constant uint& wn32 [[buffer(9)]], const device float* mod [[buffer(10)]], device T* out [[buffer(11)]], \
    device char* q [[buffer(12)]], device float* qs [[buffer(13)]], constant uint& D [[buffer(14)]], \
    constant uint& L [[buffer(15)]], constant float& eps_g [[buffer(16)]], constant float& eps_n [[buffer(17)]], \
    constant uint& wout [[buffer(18)]], TG_ARGS) { \
  threadgroup float r0[NSG], r1[NSG], r2[NSG]; \
  gres_impl<T, MODE, NSG, 4, NORM2>(x, o, wgt, wgf, wg32, gate, xm, wnt, wnf, wn32, mod, out, q, qs, \
                                    D, L, eps_g, eps_n, wout, row, sg, lane, r0, r1, r2); \
}

#define K_SWIGLU2(S, T, MS, MODE, NSG) \
kernel void swiglu2_##NSG##_##S##_##MS( \
    const device T* a [[buffer(0)]], const device T* b [[buffer(1)]], device T* out [[buffer(2)]], \
    device char* q [[buffer(3)]], device float* qs [[buffer(4)]], constant uint& F [[buffer(5)]], \
    constant uint& wout [[buffer(6)]], TG_ARGS) { \
  threadgroup float red[NSG]; \
  swiglu2_impl<T, MODE, NSG, 4>(a, b, out, q, qs, F, wout, row, sg, lane, red); \
}

#define K_ALL_MODES(S, T, NSG) \
K_NORM_SCALE(S, T, r, 0, NSG) K_NORM_SCALE(S, T, n, 1, NSG) K_NORM_SCALE(S, T, x, 2, NSG) \
K_GRES(S, T, r, 0, NSG, gres_norm_scale, true) K_GRES(S, T, n, 1, NSG, gres_norm_scale, true) \
K_GRES(S, T, x, 2, NSG, gres_norm_scale, true) K_GRES(S, T, x, 2, NSG, gres, false) \
K_SWIGLU2(S, T, r, 0, NSG) K_SWIGLU2(S, T, n, 1, NSG) K_SWIGLU2(S, T, x, 2, NSG)

#define K_QKV_ROPE(S, T) \
kernel void qkv_rms_rope_bhld_##S( \
    const device T* qkv [[buffer(0)]], const device float* freqs [[buffer(1)]], \
    const device T* qwt [[buffer(2)]], const device float* qwf [[buffer(3)]], constant uint& qw32 [[buffer(4)]], \
    const device T* kwt [[buffer(5)]], const device float* kwf [[buffer(6)]], constant uint& kw32 [[buffer(7)]], \
    device T* q_out [[buffer(8)]], device int8_t* q8_out [[buffer(9)]], device float* qs_out [[buffer(10)]], \
    device T* k_out [[buffer(11)]], device T* v_out [[buffer(12)]], \
    constant uint& L [[buffer(13)]], constant uint& H [[buffer(14)]], constant uint& Bf [[buffer(15)]], \
    constant float& eps_q [[buffer(16)]], constant float& eps_k [[buffer(17)]], TG_ARGS) { \
  qkv_rms_rope_bhld_impl<T, false, 6>(qkv, freqs, qwt, qwf, qw32, kwt, kwf, kw32, q_out, q8_out, qs_out, \
                                      k_out, v_out, L, H, Bf, eps_q, eps_k, row, sg, lane); \
} \
kernel void qkv_rms_rope_bhld_q8_##S( \
    const device T* qkv [[buffer(0)]], const device float* freqs [[buffer(1)]], \
    const device T* qwt [[buffer(2)]], const device float* qwf [[buffer(3)]], constant uint& qw32 [[buffer(4)]], \
    const device T* kwt [[buffer(5)]], const device float* kwf [[buffer(6)]], constant uint& kw32 [[buffer(7)]], \
    device T* q_out [[buffer(8)]], device int8_t* q8_out [[buffer(9)]], device float* qs_out [[buffer(10)]], \
    device T* k_out [[buffer(11)]], device T* v_out [[buffer(12)]], \
    constant uint& L [[buffer(13)]], constant uint& H [[buffer(14)]], constant uint& Bf [[buffer(15)]], \
    constant float& eps_q [[buffer(16)]], constant float& eps_k [[buffer(17)]], TG_ARGS) { \
  qkv_rms_rope_bhld_impl<T, true, 6>(qkv, freqs, qwt, qwf, qw32, kwt, kwf, kw32, q_out, q8_out, qs_out, \
                                     k_out, v_out, L, H, Bf, eps_q, eps_k, row, sg, lane); \
}

#define K_TYPE(S, T) K_ALL_MODES(S, T, 8) K_ALL_MODES(S, T, 16) K_QKV_ROPE(S, T)
"""


def _lib(dtype):
    lib = _libs.get(dtype)
    if lib is None:
        s, t = _MSL_TYPES[dtype]
        lib = torch.mps.compile_shader(f"{_MSL_BODY}\nK_TYPE({s}, {t})\n")
        _libs[dtype] = lib
    return lib


def _nsg(D):
    # 4 register groups of 256 per simdgroup: D <= 8192 with 8 simdgroups, <= 16384 with 16
    return 8 if D <= 8192 else 16


def _mode(convrot):
    return "x" if convrot is None else ("r" if convrot else "n")


def _norm_weight(norm, x):
    """(weight in x's dtype or x, fp32 weight or x, 1 when fp32): the kernels read either."""
    w = norm.weight
    if w.device == x.device and w.dtype == x.dtype:
        return (w if w.is_contiguous() else w.contiguous()), x, 0
    if w.device == x.device and w.dtype == torch.float32:
        return x, (w if w.is_contiguous() else w.contiguous()), 1
    return x, w.to(device=x.device, dtype=torch.float32).contiguous(), 1


def _eps(norm, x):
    return float(torch.finfo(x.dtype).eps if norm.eps is None else norm.eps)


def _q_buffers(R, D, x, convrot):
    if convrot is None:
        return x, x
    return (torch.empty(R, D, device=x.device, dtype=torch.int8),
            torch.empty(R, device=x.device, dtype=torch.float32))


def _norm_scale(x2, norm, mod, L, convrot, write_out=True):
    """RMSNorm(x2) * mod[row // L] -> (h or None, (convrot, q, qscale) or None). x2 [R, D], mod fp32 [B, D]."""
    R, D = x2.shape
    nsg = _nsg(D)
    wt, wf, w32 = _norm_weight(norm, x2)
    out = torch.empty_like(x2) if write_out else x2
    q, qs = _q_buffers(R, D, x2, convrot)
    getattr(_lib(x2.dtype), f"norm_scale_{nsg}_{_SUFFIX[x2.dtype]}_{_mode(convrot)}")(
        x2, wt, wf, w32, mod, out, q, qs, D, L, _eps(norm, x2), int(write_out),
        threads=(R * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return (out if write_out else None), (None if convrot is None else (convrot, q, qs))


def _gres(x2, o2, norm_g, gate, L, norm_n=None, mod=None, convrot=None, write_out=True):
    """xm = x2 + gate[row // L] * RMSNorm(o2); with norm_n also RMSNorm(xm) * mod[row // L]
    -> (xm, h or None, (convrot, q, qscale) or None)."""
    R, D = x2.shape
    nsg = _nsg(D)
    gt, gf, g32 = _norm_weight(norm_g, x2)
    xm = torch.empty_like(x2)
    if norm_n is None:
        getattr(_lib(x2.dtype), f"gres_{nsg}_{_SUFFIX[x2.dtype]}_x")(
            x2, o2, gt, gf, g32, gate, xm, x2, x2, 0, gate, x2, x2, x2, D, L, _eps(norm_g, x2), 0.0, 0,
            threads=(R * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
        return xm, None, None
    nt, nf, n32 = _norm_weight(norm_n, x2)
    out = torch.empty_like(x2) if write_out else x2
    q, qs = _q_buffers(R, D, x2, convrot)
    getattr(_lib(x2.dtype), f"gres_norm_scale_{nsg}_{_SUFFIX[x2.dtype]}_{_mode(convrot)}")(
        x2, o2, gt, gf, g32, gate, xm, nt, nf, n32, mod, out, q, qs, D, L,
        _eps(norm_g, x2), _eps(norm_n, x2), int(write_out),
        threads=(R * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return xm, (out if write_out else None), (None if convrot is None else (convrot, q, qs))


def _swiglu2(a, b, convrot, write_out=True):
    """silu(a) * b, a/b [R, F] -> (out or None, (convrot, q, qscale) or None)."""
    R, F = a.shape
    nsg = _nsg(F)
    out = torch.empty_like(a) if write_out else a
    q, qs = _q_buffers(R, F, a, convrot)
    getattr(_lib(a.dtype), f"swiglu2_{nsg}_{_SUFFIX[a.dtype]}_{_mode(convrot)}")(
        a, b, out, q, qs, F, int(write_out), threads=(R * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return (out if write_out else None), (None if convrot is None else (convrot, q, qs))


def _qkv_rms_rope_bhld(qkv, B, L, H, norm_q, norm_k, freqs_cis, quant_q=False):
    """qkv contiguous [B*L, 3*H*256] or [B, L, 3, H, 256] -> contiguous BHLD [B, H, L, 256]:
    quant_q=False -> (q, k, v); quant_q=True -> (q8, qs, k, v)."""
    dev, dt = qkv.device, qkv.dtype
    qwt, qwf, qw32 = _norm_weight(norm_q, qkv)
    kwt, kwf, kw32 = _norm_weight(norm_k, qkv)
    k_out = torch.empty(B, H, L, 256, device=dev, dtype=dt)
    v_out = torch.empty(B, H, L, 256, device=dev, dtype=dt)
    Bf = freqs_cis.shape[0]
    eq, ek = _eps(norm_q, qkv), _eps(norm_k, qkv)
    if quant_q:
        q8_out = torch.empty(B, H, L, 256, device=dev, dtype=torch.int8)
        qs_out = torch.empty(B, H, L, device=dev, dtype=torch.float32)
        getattr(_lib(dt), f"qkv_rms_rope_bhld_q8_{_SUFFIX[dt]}")(
            qkv, freqs_cis, qwt, qwf, qw32, kwt, kwf, kw32,
            qkv, q8_out, qs_out, k_out, v_out,
            L, H, Bf, eq, ek, threads=(B * L * 192, 1, 1), group_size=(192, 1, 1))
        return q8_out, qs_out, k_out, v_out
    q_out = torch.empty(B, H, L, 256, device=dev, dtype=dt)
    getattr(_lib(dt), f"qkv_rms_rope_bhld_{_SUFFIX[dt]}")(
        qkv, freqs_cis, qwt, qwf, qw32, kwt, kwf, kw32,
        q_out, qkv, qkv, k_out, v_out,
        L, H, Bf, eq, ek, threads=(B * L * 192, 1, 1), group_size=(192, 1, 1))
    return q_out, k_out, v_out


def _ready():
    from . import _caps
    r = _caps._kernel_ready.get("ideogram4")
    if r is True:
        return True
    if r is False:
        return False
    return _caps.kernel_ready("ideogram4", _verify)


def _verify():
    """Each shader against fp32 math rounded once to bf16, write-out and no-write-out variants
    agreeing, and the int8 output bit-equal to the separate quantize pass on the written values."""
    try:
        _lib(torch.bfloat16)
    except Exception as e:
        print(f"{TAG} shader did not compile; using the stock Ideogram 4 block: {e!r}")
        return False
    import torch.nn.functional as F
    from . import int8_linear_kernel_mps as I
    g = torch.Generator().manual_seed(0)
    dev, dt = "mps", torch.bfloat16

    def rel(a, b):
        a, b = a.float().cpu(), b.float().cpu()
        return ((a - b).norm() / b.norm()).item()

    class _Norm:
        def __init__(self, w, eps):
            self.weight, self.eps = w, eps

    quantize = I._int8_ready()
    ok = True
    for D, B, L in ((4608, 2, 3), (9216, 1, 5)):   # 8- and 16-simdgroup widths, two timestep rows
        R = B * L
        x = torch.randn(R, D, generator=g) * 3
        o = torch.randn(R, D, generator=g)
        mod = 1 + torch.randn(B, D, generator=g) * 0.3
        gate = torch.tanh(torch.randn(B, D, generator=g))
        w1, w2 = (torch.randn(D, generator=g) * 0.2 + 1 for _ in range(2))
        rows = torch.arange(R) // L
        n1 = _Norm(w1.to(dev, dt), 1e-5)
        n2 = _Norm(w2.to(dev, torch.float32), 1e-6)      # fp32 weight path
        xm_, om_ = x.to(dev, dt), o.to(dev, dt)
        mod_, gate_ = mod.to(dev), gate.to(dev)
        xr, orr = xm_.float().cpu(), om_.float().cpu()
        want_h = F.rms_norm(xr, (D,), eps=1e-5) * w1.to(dt).float() * mod[rows]
        want_xm = (xr + gate[rows] * F.rms_norm(orr, (D,), eps=1e-6) * w2).to(dt)
        want_h2 = F.rms_norm(want_xm.float(), (D,), eps=1e-5) * w1.to(dt).float() * mod[rows]
        for convrot in (None, True, False):
            h, qa = _norm_scale(xm_, n1, mod_, L, convrot)
            xm, h2, qb = _gres(xm_, om_, n2, gate_, L, n1, mod_, convrot)
            xm_only, _, _ = _gres(xm_, om_, n2, gate_, L)
            ok &= rel(h, want_h) < 4e-3 and rel(xm, want_xm.float()) < 4e-3 and rel(h2, want_h2) < 4e-3
            ok &= torch.equal(xm, xm_only)
            if convrot is not None:
                _, qa2 = _norm_scale(xm_, n1, mod_, L, convrot, write_out=False)
                _, _, qb2 = _gres(xm_, om_, n2, gate_, L, n1, mod_, convrot, write_out=False)
                ok &= torch.equal(qa[1], qa2[1]) and torch.equal(qa[2], qa2[2])
                ok &= torch.equal(qb[1], qb2[1]) and torch.equal(qb[2], qb2[2])
                if quantize:
                    for hh, qq in ((h, qa), (h2, qb)):
                        qr, sr = I._quantize_activation(hh, convrot)
                        ok &= torch.equal(qq[1], qr) and torch.equal(qq[2], sr)
        for Fw in (4608, 12288):
            a = (torch.randn(R, Fw, generator=g) * 2).to(dev, dt)
            b = (torch.randn(R, Fw, generator=g) * 2).to(dev, dt)
            want = F.silu(a.float().cpu()) * b.float().cpu()
            for convrot in (None, True, False):
                out, qc = _swiglu2(a, b, convrot)
                ok &= rel(out, want) < 4e-3
                if convrot is not None:
                    _, qc2 = _swiglu2(a, b, convrot, write_out=False)
                    ok &= torch.equal(qc[1], qc2[1]) and torch.equal(qc[2], qc2[2])
                    if quantize:
                        qr, sr = I._quantize_activation(out, convrot)
                        ok &= torch.equal(qc[1], qr) and torch.equal(qc[2], sr)
    # Verify qkv_rms_rope_bhld (both bf16 and fused Q8 Sylvester-Walsh H_256)
    H2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    H256 = H2
    for _ in range(7):
        H256 = torch.kron(H256, H2)
    H256 = H256 * 0.0625
    for B, L, H, Bf in ((2, 7, 4, 1), (2, 5, 18, 2)):
        qkv = (torch.randn(B, L, 3, H, 256, generator=g) * 2).to(dev, dt)
        ang = torch.randn(Bf, L, 1, 128, generator=g)
        c, s = torch.cos(ang), torch.sin(ang)
        fc = torch.stack((c, -s, s, c), dim=-1).reshape(Bf, L, 1, 128, 2, 2).contiguous().to(dev)
        qw = _Norm((torch.randn(256, generator=g) * 0.2 + 1).to(dev, dt), 1e-5)
        kw = _Norm((torch.randn(256, generator=g) * 0.2 + 1).to(dev, torch.float32), 1e-5)
        q_got, k_got, v_got = _qkv_rms_rope_bhld(qkv.reshape(B * L, -1), B, L, H, qw, kw, fc, quant_q=False)
        q8_got, qs_got, k_got2, v_got2 = _qkv_rms_rope_bhld(qkv.reshape(B * L, -1), B, L, H, qw, kw, fc, quant_q=True)
        ok &= torch.equal(k_got, k_got2) and torch.equal(v_got, v_got2)
        q_in, k_in, v_in = qkv.cpu().unbind(dim=2)
        ok &= torch.equal(v_got.cpu(), v_in.transpose(1, 2).contiguous())
        fc_c = fc.cpu()
        for got, raw, nrm in ((q_got, q_in, qw), (k_got, k_in, kw)):
            xn = F.rms_norm(raw.float(), (256,), nrm.weight.cpu().float(), nrm.eps)
            xlo, xhi = xn[..., :128], xn[..., 128:]
            olo = fc_c[..., 0, 0] * xlo + fc_c[..., 0, 1] * xhi
            ohi = fc_c[..., 1, 0] * xlo + fc_c[..., 1, 1] * xhi
            want = torch.cat((olo, ohi), dim=-1).transpose(1, 2)
            ok &= rel(got, want) < 5e-3
        # Check Q8 against Sylvester-Walsh H_256 on the written q_got
        q_rot = q_got.cpu().float() @ H256.T
        ref_qs = (q_rot.abs().amax(dim=-1) / 127.0).clamp_min(1e-30)
        ref_q8 = torch.round(q_rot / ref_qs.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        ok &= ((qs_got.cpu() - ref_qs).abs().max() / ref_qs.abs().max()).item() < 1e-5
        ok &= (q8_got.cpu().int() - ref_q8.int()).abs().max().item() <= 1
    if not ok:
        print(f"{TAG} self-check mismatch; using the stock Ideogram 4 block.")
    return bool(ok)


def _norm_ok(norm, x, dim=None):
    w = getattr(norm, "weight", None)
    want = x.shape[-1] if dim is None else dim
    return (w is not None and w.numel() == want and w.device == x.device
            and not getattr(norm, "weight_function", None) and not getattr(norm, "bias_function", None))


class _KeyValidMask:
    """Lightweight 1D key-padding mask carrier for Ideogram 4/4.6 padded text batches.
    Valid tokens only attend to valid keys (kvalid == 1), matching stock block-diagonal segment
    masking on all valid tokens (including all image tokens returned by _backbone) without
    materializing a [B, 1, L, L] dense mask. Lazily builds the exact stock mask on fallback."""
    __slots__ = ("kvalid", "L_text", "text_mask", "dtype", "_dense")

    def __init__(self, kvalid, L_text, text_mask, dtype):
        self.kvalid = kvalid
        self.L_text = L_text
        self.text_mask = text_mask
        self.dtype = dtype
        self._dense = None

    def dense(self):
        if self._dense is None:
            B, L = self.kvalid.shape
            dev = self.kvalid.device
            segment_ids = torch.ones(B, L, dtype=torch.long, device=dev)
            segment_ids[:, :self.L_text][self.text_mask[..., 0] == 0] = -1
            m = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
            self._dense = torch.zeros_like(m, dtype=self.dtype).masked_fill_(~m, -torch.finfo(self.dtype).max)
        return self._dense


def _att_eligible(att, x, attn_mask, freqs_cis, transformer_options):
    if not _att_fast_ok:
        return False
    from . import attention_mps as A
    if not A._installed:
        return False
    if (type(att).forward is not _orig.get("att") or "forward" in att.__dict__
            or att._forward_hooks or att._forward_pre_hooks):
        return False
    B, L, D = x.shape
    if att.head_dim != 256 or att.hidden_size != D or att.num_heads * 256 != D:
        return False
    if getattr(att.comfy_attention, "function", None) is not None:
        return False
    if transformer_options and "optimized_attention_override" in transformer_options:
        return False
    import comfy.ldm.modules.attention as comfy_attn
    if comfy_attn.get_attn_precision(None, x.dtype) == torch.float32:
        return False
    if getattr(comfy_attn.optimized_attention_masked, "container_function", None) is not None:
        return False
    if not (_norm_ok(att.norm_q, x, 256) and _norm_ok(att.norm_k, x, 256)):
        return False
    if not (freqs_cis is not None and freqs_cis.device == x.device and freqs_cis.dtype == torch.float32
            and freqs_cis.is_contiguous() and freqs_cis.dim() == 6
            and freqs_cis.shape[0] in (1, B) and freqs_cis.shape[1] == L
            and freqs_cis.shape[2] == 1 and freqs_cis.shape[3] == 128
            and freqs_cis.shape[4] == 2 and freqs_cis.shape[5] == 2):
        return False
    if attn_mask is not None and not isinstance(attn_mask, _KeyValidMask):
        return False
    if not A._cap_ready("attention_d256", lambda: A._verify(256)):
        return False
    if isinstance(attn_mask, _KeyValidMask) and not hasattr(A._libs.get(256), f"attn_{_SUFFIX[x.dtype]}_kpad"):
        return False
    return True


def _fused_attn(x2, B, L, D, norm1, s_msa, att, attn_mask, freqs_cis):
    from . import attention_mps as A
    d_qkv = _direct(x2, att.qkv)
    if d_qkv is not None:
        _, q_act = _norm_scale(x2, norm1, s_msa, L, d_qkv[3], write_out=False)
        qkv = _int8_linear_from_q(q_act[1], q_act[2], d_qkv[0], d_qkv[1], d_qkv[2], (B * L,), x2.dtype)
        del q_act
    else:
        h, q_act = _norm_scale(x2, norm1, s_msa, L, quant_target(x2, att.qkv), write_out=True)
        h3 = h.view(B, L, D)
        with shared_activation(h3, q_act):
            qkv = att.qkv(h3)
        del h, h3, q_act
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()

    H = att.num_heads
    kvalid = attn_mask.kvalid if isinstance(attn_mask, _KeyValidMask) else None
    full_prec = not A.int8_allowed_by(getattr(att.comfy_attention, "config", None))
    use_i8 = A.will_use_i8(H, L, H, L, 256, full_precision=full_prec, fused_q=True)
    if use_i8 and kvalid is not None and not hasattr(A._libs_i8.get(256), f"attn_qk8_{_SUFFIX[x2.dtype]}_kpad"):
        use_i8 = False

    if use_i8:
        q8, qs, k, v = _qkv_rms_rope_bhld(qkv, B, L, H, att.norm_q, att.norm_k, freqs_cis, quant_q=True)
        del qkv
        o = A._flash_i8_from_q(q8, qs, k, v, 256 ** -0.5, kvalid=kvalid)
        del q8, qs, k, v
    else:
        q, k, v = _qkv_rms_rope_bhld(qkv, B, L, H, att.norm_q, att.norm_k, freqs_cis, quant_q=False)
        del qkv
        o = A._flash_bf16(q, k, v, 256 ** -0.5, kvalid=kvalid)
        del q, k, v
    return att.o(o.view(B, L, D))


def _eligible(self, x, adaln_input):
    if not (x.device.type == "mps" and x.dtype == torch.bfloat16 and x.dim() == 3 and x.is_contiguous()
            and x.numel() > 0 and x.shape[-1] % 256 == 0 and x.shape[-1] <= 16384):
        return False
    if not (adaln_input.dim() == 3 and adaln_input.shape[0] == x.shape[0] and adaln_input.shape[1] == 1):
        return False
    ff = self.feed_forward
    F = ff.w1.out_features if hasattr(ff.w1, "out_features") else None
    if F is None or F % 256 or F > 16384:
        return False
    return all(_norm_ok(n, x) for n in (self.attention_norm1, self.attention_norm2, self.ffn_norm1, self.ffn_norm2))


def _direct(x, linear):
    """(qdata, qscale, bias) for a linear that runs the W8A8 kernel straight from (q, scale), else None."""
    t = direct_int8_target(x, linear)
    if t is None:
        return None
    w, convrot = t
    return w._qdata, w._params.scale, linear.bias, convrot


def _block_forward(self, x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
    import comfy.model_management
    if (comfy.model_management.in_training or not fused_ok() or not _eligible(self, x, adaln_input)
            or not _ready()):
        if isinstance(attn_mask, _KeyValidMask):
            attn_mask = attn_mask.dense()
        return _orig["block"](self, x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
    try:
        return _fused_block(self, x, attn_mask, freqs_cis, adaln_input, transformer_options)
    except Exception as e:
        fused_failed("Ideogram 4 block", e)
        if isinstance(attn_mask, _KeyValidMask):
            attn_mask = attn_mask.dense()
        return _orig["block"](self, x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)


def _fused_block(self, x, attn_mask, freqs_cis, adaln_input, transformer_options):
    B, L, D = x.shape
    x2 = x.view(B * L, D)
    # [B, 1, 4D] -> fp32 rows: 1 + scale_msa, tanh(gate_msa), 1 + scale_mlp, tanh(gate_mlp)
    m = self.adaln_modulation(adaln_input).reshape(B, 4, D).float()
    s_msa, g_msa = (1.0 + m[:, 0]).contiguous(), torch.tanh(m[:, 1]).contiguous()
    s_mlp, g_mlp = (1.0 + m[:, 2]).contiguous(), torch.tanh(m[:, 3]).contiguous()

    # attention: fast-path merges qkv norm/quant, RMSNorm+MRoPE+BHLD, and regS/INT8 flash attention
    att = self.attention
    if _att_eligible(att, x, attn_mask, freqs_cis, transformer_options):
        attn_out = _fused_attn(x2, B, L, D, self.attention_norm1, s_msa, att, attn_mask, freqs_cis)
    else:
        raw_mask = attn_mask.dense() if isinstance(attn_mask, _KeyValidMask) else attn_mask
        h, q = _norm_scale(x2, self.attention_norm1, s_msa, L, quant_target(x2, att.qkv))
        h = h.view(B, L, D)
        with shared_activation(h, q):
            attn_out = att(h, raw_mask, freqs_cis, transformer_options=transformer_options)
        del h, q

    # x + tanh(gate) * RMSNorm(attn), then RMSNorm * (1 + scale) for w1 / w3 (one shared quantization)
    ff = self.feed_forward
    o2 = attn_out.reshape(B * L, D)
    if not o2.is_contiguous():
        o2 = o2.contiguous()
    d1, d3 = _direct(x2, ff.w1), _direct(x2, ff.w3)
    direct = d1 is not None and d3 is not None and d1[3] == d3[3]
    convrot = d1[3] if direct else quant_target(x2, ff.w1, ff.w3)
    xm, h, q = _gres(x2, o2, self.attention_norm2, g_msa, L, self.ffn_norm1, s_mlp, convrot, write_out=not direct)
    del attn_out, o2
    if direct:
        a = _int8_linear_from_q(q[1], q[2], d1[0], d1[1], d1[2], (B * L,), x.dtype)
        b = _int8_linear_from_q(q[1], q[2], d3[0], d3[1], d3[2], (B * L,), x.dtype)
    else:
        with shared_activation(h, q):
            a, b = ff.w1(h), ff.w3(h)
        a, b = a.reshape(B * L, -1), b.reshape(B * L, -1)
        if not a.is_contiguous():
            a = a.contiguous()
        if not b.is_contiguous():
            b = b.contiguous()
    del h, q

    # silu(w1) * w3, int8 for w2 when it runs the kernel
    d2 = _direct(a, ff.w2)
    if d2 is not None:
        _, q = _swiglu2(a, b, d2[3], write_out=False)
        del a, b
        f = _int8_linear_from_q(q[1], q[2], d2[0], d2[1], d2[2], (B * L,), x.dtype)
    else:
        s, q = _swiglu2(a, b, quant_target(a, ff.w2))
        del a, b
        with shared_activation(s, q):
            f = ff.w2(s)
        del s
    f = f.reshape(B * L, D)
    if not f.is_contiguous():
        f = f.contiguous()
    out, _, _ = _gres(xm, f, self.ffn_norm2, g_mlp, L)
    return out.view(B, L, D)


def _tensor_sig(t, allow_slice_pin=False):
    if t is None:
        return None, None
    st = t.untyped_storage()
    if t.is_inference():
        # Inference tensors have no _base or _version; pin the underlying storage only for
        # sliced views (e.g. Edit-mode context[:, :-3]) so the storage stays valid across steps.
        pin = allow_slice_pin and (t.numel() * t.element_size() < st.nbytes())
        ref = ("s", st) if pin else ("w", weakref.ref(t))
        ver = None
    else:
        owner = t._base if t._base is not None else t
        ref = ("w", weakref.ref(owner))
        ver = t._version
    return ref, (
        st._cdata,
        st.data_ptr(),
        st.nbytes(),
        t.storage_offset(),
        tuple(t.shape),
        tuple(t.stride()),
        t.dtype,
        t.device,
        ver,
    )


def _ref_match(a, b):
    if a is None and b is None:
        return True
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] == "s":
        return a[1]._cdata == b[1]._cdata
    oa, ob = a[1](), b[1]()
    return oa is not None and oa is ob


def _mod_sig(mod):
    if (getattr(mod, "weight_function", None) or getattr(mod, "bias_function", None)
            or mod._forward_hooks or mod._forward_pre_hooks or "forward" in mod.__dict__):
        return None
    w = getattr(mod, "weight", None)
    if w is None or hasattr(w, "_qdata"):
        return None
    b = getattr(mod, "bias", None)
    if b is not None and hasattr(b, "_qdata"):
        return None
    wr, wk = _tensor_sig(w)
    br, bk = _tensor_sig(b)
    return (wr, br), (wk, bk, getattr(mod, "eps", None))


def _project_llm_cond(self, llm_features, text_mask_orig, text_mask_3d):
    """Compute (and cache across denoising steps, up to 2 entries for CFG cond/uncond)
    llm_cond_proj(llm_cond_norm(llm_features)), which has a 468 MB BF16 weight matrix."""
    def _compute():
        if text_mask_3d is None:
            return self.llm_cond_proj(self.llm_cond_norm(llm_features))
        return self.llm_cond_proj(self.llm_cond_norm(llm_features * text_mask_3d)) * text_mask_3d

    if torch.is_grad_enabled():
        return _compute()
    ns = _mod_sig(self.llm_cond_norm)
    ps = _mod_sig(self.llm_cond_proj)
    if ns is None or ps is None:
        return _compute()
    fr, fk = _tensor_sig(llm_features, allow_slice_pin=True)
    mr, mk = _tensor_sig(text_mask_orig, allow_slice_pin=True)
    refs = (fr, mr, ns[0][0], ns[0][1], ps[0][0], ps[0][1])
    key = (fk, mk, ns[1], ps[1])
    cache = _llm_cond_cache.get(self)
    if cache is not None:
        for i, (ckey, crefs, cval) in enumerate(cache):
            if ckey == key and all(_ref_match(r, cr) for r, cr in zip(refs, crefs)):
                if i > 0:
                    cache.insert(0, cache.pop(i))
                return cval
    val = _compute()
    if cache is None:
        cache = []
        _llm_cond_cache[self] = cache
    cache.insert(0, (key, refs, val))
    if len(cache) > 2:
        del cache[2:]
    return val


def _backbone_forward(self, llm_features, ref_tokens, img_tokens, t, position_ids, text_mask, transformer_options={}):
    import comfy.ldm.ideogram4.model as im
    import comfy.model_management as mm
    import comfy.model_prefetch
    if mm.in_training or not fused_ok():
        return _orig["backbone"](self, llm_features, ref_tokens, img_tokens, t, position_ids, text_mask,
                                 transformer_options=transformer_options)
    B, L_img, _ = img_tokens.shape
    device = img_tokens.device

    t_cond = self.t_embedding(t, dtype=img_tokens.dtype)
    if t.dim() == 1:
        t_cond = t_cond.unsqueeze(1)
    adaln_input = F.silu(self.adaln_proj(t_cond))

    parts = []
    L_text = 0
    text_mask_orig = text_mask
    if llm_features is not None:
        L_text = llm_features.shape[1]
        if text_mask is None:
            parts.append(_project_llm_cond(self, llm_features, None, None))
        else:
            text_mask = text_mask.to(llm_features.dtype).unsqueeze(-1)
            parts.append(_project_llm_cond(self, llm_features, text_mask_orig, text_mask))
    if ref_tokens is not None:
        parts.append(self.ref_latent_proj(ref_tokens))
    parts.append(self.input_proj(img_tokens))
    h = torch.cat(parts, dim=1)
    del parts
    L_cond = h.shape[1] - L_img

    is_image = torch.zeros(h.shape[1], dtype=torch.long, device=device)
    is_image[L_cond:] = 1
    h = h + self.embed_image_indicator(is_image, out_dtype=h.dtype)
    if self.reference_latent_indicator is not None:
        is_ref = torch.zeros(h.shape[1], dtype=torch.long, device=device)
        is_ref[L_text:L_cond] = 1
        h = h + self.reference_latent_indicator(is_ref, out_dtype=h.dtype)

    freqs_cis = im.precompute_freqs_cis(
        self.head_dim, position_ids.transpose(0, 1), self.rope_theta,
        rope_dims=self.mrope_section, interleaved_mrope=True, device=device,
    )
    freqs_cis = im._split_half_rope_matrix(freqs_cis)

    attn_mask = None
    if text_mask is not None:
        from . import attention_mps as A
        use_kpad = (
            _att_fast_ok and h.device.type == "mps" and h.dtype == torch.bfloat16
            and self.head_dim == 256 and A._installed and _ready()
            and not (transformer_options and "optimized_attention_override" in transformer_options)
            and A._cap_ready("attention_d256", lambda: A._verify(256))
            and hasattr(A._libs.get(256), "attn_bf16_kpad")
            and all(type(layer).forward is _block_forward and "forward" not in layer.__dict__
                    and not layer._forward_pre_hooks for layer in self.layers)
        )
        if use_kpad:
            kvalid = torch.ones(B, h.shape[1], dtype=torch.uint8, device=device)
            kvalid[:, :L_text] = (text_mask[..., 0] != 0).to(torch.uint8)
            attn_mask = _KeyValidMask(kvalid, L_text, text_mask, h.dtype)
        else:
            segment_ids = torch.ones(B, h.shape[1], dtype=torch.long, device=device)
            segment_ids[:, :L_text][text_mask[..., 0] == 0] = im.SEQUENCE_PADDING_INDICATOR
            attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
            attn_mask = torch.zeros_like(attn_mask, dtype=h.dtype).masked_fill_(~attn_mask, -torch.finfo(h.dtype).max)

    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), device, transformer_options)
    for layer in self.layers:
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, layer, h.dtype)
        h = layer(h, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None)

    return self.final_layer(h[:, L_cond:], adaln_input)


_EST_KEY = "comfy.model_base:BaseModel.memory_required"


def _install_memory_estimate():
    """Ideogram 4's sampling memory estimate as ComfyUI computes it for flash attention."""
    try:
        import comfy.model_base as mb
        import comfy.model_management as mm
    except Exception:
        return
    cls = getattr(mb, "Ideogram4", None)
    if cls is None or "memory_required" in cls.__dict__ or "memory_required" in _orig:
        return
    from . import _upstream, attention_mps
    base = mb.BaseModel.memory_required
    if not _upstream.matches(_EST_KEY, base, TAG):
        return            # the estimate's formula changed upstream: the 0.15 -> 0.01 * dtype ratio may not hold
    _orig["memory_required"] = base

    def memory_required(self, input_shape, cond_shapes={}):
        r = base(self, input_shape, cond_shapes)
        if attention_mps._installed and not (mm.xformers_enabled() or mm.pytorch_attention_flash_attention()):
            r = r * (0.01 * mm.dtype_size(self.get_dtype_inference()) / 0.15)
        return r
    cls.memory_required = memory_required


def install():
    global _installed, _att_fast_ok
    if _installed or sys.platform != "darwin":
        return
    _install_memory_estimate()
    from . import _caps
    if not _caps.resolve("ASFP8_IDEOGRAM4_FUSED", default_on=True, cap=_caps.has_compile_shader):
        return
    try:
        import comfy.ldm.ideogram4.model as im
    except Exception:
        return
    from . import _upstream
    _orig["block"] = im.Ideogram4TransformerBlock.forward
    if not _upstream.allow("comfy.ldm.ideogram4.model:Ideogram4TransformerBlock.forward", _orig["block"], TAG):
        return
    im.Ideogram4TransformerBlock.forward = _block_forward
    _orig["att"] = im.Ideogram4Attention.forward
    _att_fast_ok = _upstream.allow("comfy.ldm.ideogram4.model:Ideogram4Attention.forward", _orig["att"], TAG)
    _orig["backbone"] = im.Ideogram4Transformer._backbone
    if _upstream.allow("comfy.ldm.ideogram4.model:Ideogram4Transformer._backbone", _orig["backbone"], TAG):
        im.Ideogram4Transformer._backbone = _backbone_forward
    _installed = True
    print(f"{TAG} Ideogram 4/4.6 block RMSNorm, adaLN scale/gate, residuals, SwiGLU and QKV+MRoPE attention "
          f"fused on MPS, quantizing for int8 projections/attention (self-check on first use).")
