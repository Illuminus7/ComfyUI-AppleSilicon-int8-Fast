"""Patch: fuse Krea2's per-block elementwise work into single-pass shaders on MPS.

Around its matmuls a Krea2 block spends ~23 ms (of ~110) at 1536x1024 in separate MPS
passes: fp32 copies for every RMSNorm, broadcast adaLN multiply/adds, q/k norm + RoPE,
repeat_interleave of the GQA k/v, and the sigmoid/SiLU/residual gating. Each fused shader
here reads its inputs once, computes in fp32 and writes once (~3 ms per block); the GQA
k/v go to attention un-repeated, and the projections of one input share one int8
activation quantize. Where every projection is a direct int8 layer, the residual add is
fused into the next norm/quantize, gate and up run as one paired int8 GEMM with SiLU*up in
its epilogue (ASFP8_PAIRED_SWIGLU=off disables), and Q/K norm + RoPE is one kernel. The last
block computes queries, gating and MLP only for the image rows the output keeps (text and
reference rows are dropped right after it), via a fingerprint-checked copy of
SingleStreamDiT._forward. That copy also hands each block's last residual to the next block's
first pass, and computes the text branch and the RoPE table once per sampling run instead of
on every step. All of this is bit-identical to the unfused path. Anything the
fast path doesn't cover (attention patches, masks, seamless tiling, other dtypes/devices)
runs the original forward.
DEFAULT ON where compile_shader works; ASFP8_KREA2_FUSED=off disables.
"""

import sys

import torch

from . import _text_once
from ._common import training
from .int8_linear_kernel_mps import (
    ROWQ_MSL,
    _int8_linear_from_q,
    _int8_paired_swiglu_from_q,
    _quantize_activation,
    direct_int8_target,
    fused_failed,
    fused_ok,
    quant_target,
    shared_activation,
)

TAG = "[AppleSilicon-int8-Fast/krea2]"

_installed = False
_lib = None

_MSL = r"""
#include <metal_stdlib>
using namespace metal;
""" + ROWQ_MSL + r"""

// out = x * rsqrt(mean(x^2) + eps) * (1 + w) [* (1 + scale[m]) + shift[m]], one threadgroup
// per row; w is the RMSNorm's zero-centred scale (native T when w_f32==0, else float),
// scale/shift the adaLN modulation rows.
// m = b, the row's batch, or b + ref_off for its tokens from split on (edit mode's reference rows)
template <typename T>
inline void norm_mod(const device T* x, device T* out, const device T* wt, const device float* wf,
                     const device T* scale, const device T* shift, uint D, uint rows_per_b,
                     uint mod_bstride, float eps, uint has_mod, uint split, uint ref_off, uint w_f32,
                     uint row, uint tid, uint nt, uint sg, uint lane, threadgroup float* red) {
  const device T* xr = x + ulong(row) * D;
  float ss = 0.0f;
  for (uint c = tid * 4; c < D; c += nt * 4) {
    const float4 v = float4(*(const device vec<T, 4>*)(xr + c));
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint nsg = (nt + 31) / 32;
  ss = simd_sum((lane < nsg) ? red[lane] : 0.0f);
  const float r = rsqrt(ss / float(D) + eps);
  const ulong mb = ulong(row / rows_per_b + (row % rows_per_b >= split ? ref_off : 0u)) * mod_bstride;
  for (uint c = tid * 4; c < D; c += nt * 4) {
    const float4 wv = w_f32 ? *(const device float4*)(wf + c) : float4(*(const device vec<T, 4>*)(wt + c));
    float4 v = float4(*(const device vec<T, 4>*)(xr + c)) * r * (1.0f + wv);
    if (has_mod)
      v = v * (1.0f + float4(*(const device vec<T, 4>*)(scale + mb + c))) + float4(*(const device vec<T, 4>*)(shift + mb + c));
    *(device vec<T, 4>*)(out + ulong(row) * D + c) = vec<T, 4>(v);
  }
}

// Single-read register-buffered norm_mod + rotate + int8 quantize (1 DRAM read of x instead of 2;
// skips writing the bf16 output tensor entirely when WRITE_OUT=false).
template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void norm_mod_q_impl(const device T* x, device T* out, const device T* wt, const device float* wf,
                            const device T* scale, const device T* shift, device char* q, device float* qscale,
                            uint D, uint rows_per_b, uint mod_bstride, float eps, uint has_mod,
                            uint split, uint ref_off, uint w_f32, uint row, uint sg, uint lane,
                            threadgroup float* red_ss, threadgroup float* red_am) {
  const device T* xr = x + ulong(row) * D;
  device T* orow = WRITE_OUT ? (out + ulong(row) * D) : out;
  q += ulong(row) * D;
  const uint ng = D >> 8;
  float buf[MAXG][8];
  float ss = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* xv = (const device vec<T, 4>*)(xr + off);
    const float4 a = float4(xv[0]), b = float4(xv[1]);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    ss += dot(a, a) + dot(b, b);
    ++cnt;
  }
  ss = simd_sum(ss);
  if (lane == 0) red_ss[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = simd_sum((lane < NSG) ? red_ss[lane] : 0.0f);
  const float r = rsqrt(ss / float(D) + eps);
  const ulong mb = ulong(row / rows_per_b + (row % rows_per_b >= split ? ref_off : 0u)) * mod_bstride;
  float amax = 0.0f;
  cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    float4 w0, w1;
    if (w_f32) {
      const device float4* wv = (const device float4*)(wf + off);
      w0 = wv[0]; w1 = wv[1];
    } else {
      const device vec<T, 4>* wv = (const device vec<T, 4>*)(wt + off);
      w0 = float4(wv[0]); w1 = float4(wv[1]);
    }
    float4 a = float4(buf[cnt][0], buf[cnt][1], buf[cnt][2], buf[cnt][3]) * r * (1.0f + w0);
    float4 b = float4(buf[cnt][4], buf[cnt][5], buf[cnt][6], buf[cnt][7]) * r * (1.0f + w1);
    if (has_mod) {
      const device vec<T, 4>* sv = (const device vec<T, 4>*)(scale + mb + off);
      const device vec<T, 4>* hv = (const device vec<T, 4>*)(shift + mb + off);
      a = a * (1.0f + float4(sv[0])) + float4(hv[0]);
      b = b * (1.0f + float4(sv[1])) + float4(hv[1]);
    }
    const vec<T, 4> a_t = vec<T, 4>(a), b_t = vec<T, 4>(b);
    if (WRITE_OUT) {
      device vec<T, 4>* ov = (device vec<T, 4>*)(orow + off);
      ov[0] = a_t; ov[1] = b_t;
    }
    a = float4(a_t); b = float4(b_t);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, qscale + row, D, amax, sg, lane, red_am);
}

// Single-pass xm = T(x + pregate[m]*y), then RMSNorm(xm) * (1+w) * (1+scale[m]) + shift[m] (+ rotq).
// Eliminates the separate gated_add read/write of xm; rounds xm to T before summing ss so output
// matches _gated_add -> _norm_mod_q bit-for-bit.
template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void gated_add_norm_mod_q_impl(
    const device T* x, const device T* y, const device T* pgate, device T* xm,
    device T* out, const device T* wt, const device float* wf,
    const device T* scale, const device T* shift, device char* q, device float* qscale,
    uint D, uint rows_per_b, uint pg_bstride, uint mod_bstride, float eps,
    uint split, uint ref_off, uint w_f32, uint row, uint sg, uint lane,
    threadgroup float* red_ss, threadgroup float* red_am) {
  const ulong rbase = ulong(row) * D;
  const uint mb_idx = row / rows_per_b + (row % rows_per_b >= split ? ref_off : 0u);
  const ulong pgb = ulong(mb_idx) * pg_bstride;
  const ulong mb = ulong(mb_idx) * mod_bstride;
  const uint ng = D >> 8;
  float buf[MAXG][8];
  float ss = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + rbase + off);
    const device vec<T, 4>* yv = (const device vec<T, 4>*)(y + rbase + off);
    const device vec<T, 4>* gv = (const device vec<T, 4>*)(pgate + pgb + off);
    const vec<T, 4> xma = vec<T, 4>(float4(xv[0]) + float4(gv[0]) * float4(yv[0]));
    const vec<T, 4> xmb = vec<T, 4>(float4(xv[1]) + float4(gv[1]) * float4(yv[1]));
    device vec<T, 4>* xmv = (device vec<T, 4>*)(xm + rbase + off);
    xmv[0] = xma; xmv[1] = xmb;
    const float4 a = float4(xma), b = float4(xmb);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    ss += dot(a, a) + dot(b, b);
    ++cnt;
  }
  ss = simd_sum(ss);
  if (lane == 0) red_ss[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = simd_sum((lane < NSG) ? red_ss[lane] : 0.0f);
  const float r = rsqrt(ss / float(D) + eps);
  device T* orow = WRITE_OUT ? (out + rbase) : out;
  q += rbase;
  float amax = 0.0f;
  cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    float4 w0, w1;
    if (w_f32) {
      const device float4* wv = (const device float4*)(wf + off);
      w0 = wv[0]; w1 = wv[1];
    } else {
      const device vec<T, 4>* wv = (const device vec<T, 4>*)(wt + off);
      w0 = float4(wv[0]); w1 = float4(wv[1]);
    }
    const device vec<T, 4>* sv = (const device vec<T, 4>*)(scale + mb + off);
    const device vec<T, 4>* hv = (const device vec<T, 4>*)(shift + mb + off);
    float4 a = float4(buf[cnt][0], buf[cnt][1], buf[cnt][2], buf[cnt][3]) * r * (1.0f + w0);
    float4 b = float4(buf[cnt][4], buf[cnt][5], buf[cnt][6], buf[cnt][7]) * r * (1.0f + w1);
    a = a * (1.0f + float4(sv[0])) + float4(hv[0]);
    b = b * (1.0f + float4(sv[1])) + float4(hv[1]);
    const vec<T, 4> a_t = vec<T, 4>(a), b_t = vec<T, 4>(b);
    if (WRITE_OUT) {
      device vec<T, 4>* ov = (device vec<T, 4>*)(orow + off);
      ov[0] = a_t; ov[1] = b_t;
    }
    a = float4(a_t); b = float4(b_t);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, qscale + row, D, amax, sg, lane, red_am);
}

// Single-pass register-buffered silu(g)*u + rotate + int8 quantize (skips 537 MB out alloc when WRITE_OUT=false).
template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void silu_mul_q_impl(const device T* g, const device T* u, device T* out, device char* q,
                            device float* qscale, uint D, uint row, uint sg, uint lane, threadgroup float* red) {
  g += ulong(row) * D;
  u += ulong(row) * D;
  q += ulong(row) * D;
  if (WRITE_OUT) out += ulong(row) * D;
  float buf[MAXG][8];
  float amax = 0.0f;
  const uint ng = D >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* gv = (const device vec<T, 4>*)(g + off);
    const device vec<T, 4>* uv = (const device vec<T, 4>*)(u + off);
    const float4 g0 = float4(gv[0]), g1 = float4(gv[1]);
    const vec<T, 4> a_t = vec<T, 4>(g0 / (1.0f + exp(-g0)) * float4(uv[0]));
    const vec<T, 4> b_t = vec<T, 4>(g1 / (1.0f + exp(-g1)) * float4(uv[1]));
    if (WRITE_OUT) {
      device vec<T, 4>* ov = (device vec<T, 4>*)(out + off);
      ov[0] = a_t; ov[1] = b_t;
    }
    const float4 a = float4(a_t), b = float4(b_t);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, qscale + row, D, amax, sg, lane, red);
}

// Single-pass register-buffered y*sigmoid(g) + rotate + int8 quantize (for Krea2 attention output gate -> wo).
template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void sigmoid_mul_q_impl(const device T* y, const device T* g, device T* out, device char* q,
                               device float* qscale, uint D, uint row, uint sg, uint lane, threadgroup float* red) {
  y += ulong(row) * D;
  g += ulong(row) * D;
  q += ulong(row) * D;
  if (WRITE_OUT) out += ulong(row) * D;
  float buf[MAXG][8];
  float amax = 0.0f;
  const uint ng = D >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* yv = (const device vec<T, 4>*)(y + off);
    const device vec<T, 4>* gv = (const device vec<T, 4>*)(g + off);
    const vec<T, 4> a_t = vec<T, 4>(float4(yv[0]) / (1.0f + exp(-float4(gv[0]))));
    const vec<T, 4> b_t = vec<T, 4>(float4(yv[1]) / (1.0f + exp(-float4(gv[1]))));
    if (WRITE_OUT) {
      device vec<T, 4>* ov = (device vec<T, 4>*)(out + off);
      ov[0] = a_t; ov[1] = b_t;
    }
    const float4 a = float4(a_t), b = float4(b_t);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, qscale + row, D, amax, sg, lane, red);
}

// x: rows of H heads x 128 (row stride in_stride) -> out [B, H, L, 128], RMSNorm with
// (1 + w), then RoPE out[2i+j] = f[i][j][0] * x[2i] + f[i][j][1] * x[2i+1] with f the
// [B, L, 64, 2, 2] fp32 table. One simdgroup per (b, l, h), 4 elements per lane.
template <typename T>
inline void qk_norm_rope(const device T* x, device T* out, const device T* wt, const device float* wf,
                         const device float* f, uint L, uint H, uint in_stride, uint f_bstride,
                         float eps, uint has_rope, uint w_f32, uint gid, uint lane) {
  const uint h = gid % H, l = (gid / H) % L, b = gid / (H * L);
  float4 v = float4(*(const device vec<T, 4>*)(x + ulong(b * L + l) * in_stride + h * 128 + lane * 4));
  const float r = rsqrt(simd_sum(dot(v, v)) / 128.0f + eps);
  const float4 wv = w_f32 ? *(const device float4*)(wf + lane * 4) : float4(*(const device vec<T, 4>*)(wt + lane * 4));
  v = v * r * (1.0f + wv);
  if (has_rope) {
    const device float4* fr = (const device float4*)(f + ulong(b) * f_bstride + ulong(l) * 256 + lane * 8);
    const float4 f0 = fr[0], f1 = fr[1];  // pair 2*lane: (f00, f01, f10, f11), pair 2*lane + 1
    v = float4(f0.x * v.x + f0.y * v.y, f0.z * v.x + f0.w * v.y, f1.x * v.z + f1.y * v.w, f1.z * v.z + f1.w * v.w);
  }
  *(device vec<T, 4>*)(out + (ulong(b * H + h) * L + l) * 128 + lane * 4) = vec<T, 4>(v);
}

// Fused Q + K RMSNorm + interleaved RoPE -> contiguous BHLD, with optional Q Sylvester-Walsh H_128
// int8 quantization (bit-identical to attention_mps quant8_d128). Loads freqs once per (b, l)
// instead of once per (b, l, h). Supports trimmed Q covering [q_start, q_start + Lq).
template <typename T, bool Q8, int NSG>
inline void qk_norm_rope_pair_impl(
    const device T* q_in, const device T* k_in, const device float* f,
    const device T* qwt, const device float* qwf, uint qw_f32,
    const device T* kwt, const device float* kwf, uint kw_f32,
    device T* q_out, device int8_t* q8_out, device float* qs_out, device T* k_out,
    uint L, uint Lq, uint q_start, uint H, uint Hk, uint f_bstride,
    float eps_q, float eps_k, uint bl, uint sg, uint lane) {
  const uint b = bl / L, l = bl % L;
  const float4 qw = 1.0f + (qw_f32 ? *(const device float4*)(qwf + lane * 4) : float4(*(const device vec<T, 4>*)(qwt + lane * 4)));
  const float4 kw = 1.0f + (kw_f32 ? *(const device float4*)(kwf + lane * 4) : float4(*(const device vec<T, 4>*)(kwt + lane * 4)));
  const device float4* fr = (const device float4*)(f + ulong(b) * f_bstride + ulong(l) * 256 + lane * 8);
  const float4 f0 = fr[0], f1 = fr[1];
  const uint q_in_stride = H * 128, k_in_stride = Hk * 128;

  if (l >= q_start && l < q_start + Lq) {
    const uint lq = l - q_start;
    const ulong q_tok = (ulong(b) * Lq + lq) * q_in_stride + lane * 4;
    for (uint h = sg; h < H; h += NSG) {
      float4 v = float4(*(const device vec<T, 4>*)(q_in + q_tok + ulong(h) * 128));
      const float r = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + eps_q);
      v = v * r * qw;
      v = float4(f0.x * v.x + f0.y * v.y, f0.z * v.x + f0.w * v.y,
                 f1.x * v.z + f1.y * v.w, f1.z * v.z + f1.w * v.w);
      const vec<T, 4> vt = vec<T, 4>(v);
      const ulong dst_row = ulong(b * H + h) * Lq + lq;
      if constexpr (!Q8) {
        *(device vec<T, 4>*)(q_out + dst_row * 128 + lane * 4) = vt;
      } else {
        float4 u = float4(vt);
        const float a0 = u.x + u.y, a1 = u.x - u.y, a2 = u.z + u.w, a3 = u.z - u.w;
        u = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma clang loop unroll(full)
        for (ushort s = 1; s < 32; s <<= 1) {
          const float4 o = simd_shuffle_xor(u, s);
          u = (lane & s) ? (o - u) : (u + o);
        }
        const float4 av = fabs(u);
        const float amax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
        const float rsq = rsqrt(128.0f);
        const float sc = max(amax * rsq / 127.0f, 1e-30f), inv = rsq / sc;
        if (lane == 0) qs_out[dst_row] = sc;
        *(device char4*)(q8_out + dst_row * 128 + lane * 4) = char4(clamp(rint(u * inv), -127.0f, 127.0f));
      }
    }
  }

  const ulong k_tok = ulong(bl) * k_in_stride + lane * 4;
  for (uint hk = sg; hk < Hk; hk += NSG) {
    float4 v = float4(*(const device vec<T, 4>*)(k_in + k_tok + ulong(hk) * 128));
    const float r = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + eps_k);
    v = v * r * kw;
    v = float4(f0.x * v.x + f0.y * v.y, f0.z * v.x + f0.w * v.y,
               f1.x * v.z + f1.y * v.w, f1.z * v.z + f1.w * v.w);
    *(device vec<T, 4>*)(k_out + (ulong(b * Hk + hk) * L + l) * 128 + lane * 4) = vec<T, 4>(v);
  }
}

#define K2Q_ONE(NAME, IMPL, S, T, RS, ROT, OS, WOUT, NSG, MAXG) \
kernel void NAME##_##NSG##_##S##_##RS##_##OS(const device T* a [[buffer(0)]], const device T* b [[buffer(1)]], \
                                             device T* out [[buffer(2)]], device char* q [[buffer(3)]], \
                                             device float* qs [[buffer(4)]], constant uint& D [[buffer(5)]], \
                                             uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                                             uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSG]; \
  IMPL<T, ROT, WOUT, NSG, MAXG>(a, b, out, q, qs, D, row, sg, lane, red); \
}
#define K2NM_ONE(S, T, RS, ROT, OS, WOUT, NSG, MAXG) \
kernel void norm_mod_q_##NSG##_##S##_##RS##_##OS(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], \
                                                 const device T* wt [[buffer(2)]], const device float* wf [[buffer(3)]], \
                                                 const device T* scale [[buffer(4)]], const device T* shift [[buffer(5)]], \
                                                 device char* q [[buffer(6)]], device float* qs [[buffer(7)]], \
                                                 constant uint& D [[buffer(8)]], constant uint& rows_per_b [[buffer(9)]], \
                                                 constant uint& mod_bstride [[buffer(10)]], constant float& eps [[buffer(11)]], \
                                                 constant uint& has_mod [[buffer(12)]], constant uint& split [[buffer(13)]], \
                                                 constant uint& ref_off [[buffer(14)]], constant uint& w_f32 [[buffer(15)]], \
                                                 uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                                                 uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red_ss[NSG]; \
  threadgroup float red_am[NSG]; \
  norm_mod_q_impl<T, ROT, WOUT, NSG, MAXG>(x, out, wt, wf, scale, shift, q, qs, D, rows_per_b, mod_bstride, eps, \
                                           has_mod, split, ref_off, w_f32, row, sg, lane, red_ss, red_am); \
}
#define K2Q_PAIR(NAME, IMPL, S, T, RS, ROT) \
K2Q_ONE(NAME, IMPL, S, T, RS, ROT, n, false, 8, 4) \
K2Q_ONE(NAME, IMPL, S, T, RS, ROT, o, true,  8, 4) \
K2Q_ONE(NAME, IMPL, S, T, RS, ROT, n, false, 16, 4) \
K2Q_ONE(NAME, IMPL, S, T, RS, ROT, o, true,  16, 4)
#define K2GANM_ONE(S, T, RS, ROT, OS, WOUT, NSG, MAXG) \
kernel void gated_add_norm_mod_q_##NSG##_##S##_##RS##_##OS( \
    const device T* x [[buffer(0)]], const device T* y [[buffer(1)]], const device T* pgate [[buffer(2)]], \
    device T* xm [[buffer(3)]], device T* out [[buffer(4)]], const device T* wt [[buffer(5)]], \
    const device float* wf [[buffer(6)]], const device T* scale [[buffer(7)]], const device T* shift [[buffer(8)]], \
    device char* q [[buffer(9)]], device float* qs [[buffer(10)]], constant uint& D [[buffer(11)]], \
    constant uint& rows_per_b [[buffer(12)]], constant uint& pg_bstride [[buffer(13)]], \
    constant uint& mod_bstride [[buffer(14)]], constant float& eps [[buffer(15)]], \
    constant uint& split [[buffer(16)]], constant uint& ref_off [[buffer(17)]], constant uint& w_f32 [[buffer(18)]], \
    uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red_ss[NSG]; \
  threadgroup float red_am[NSG]; \
  gated_add_norm_mod_q_impl<T, ROT, WOUT, NSG, MAXG>( \
      x, y, pgate, xm, out, wt, wf, scale, shift, q, qs, D, rows_per_b, pg_bstride, mod_bstride, \
      eps, split, ref_off, w_f32, row, sg, lane, red_ss, red_am); \
}
#define K2GANM_PAIR(S, T, RS, ROT) \
K2GANM_ONE(S, T, RS, ROT, n, false, 8, 4) \
K2GANM_ONE(S, T, RS, ROT, o, true,  8, 4) \
K2GANM_ONE(S, T, RS, ROT, n, false, 16, 4) \
K2GANM_ONE(S, T, RS, ROT, o, true,  16, 4)
#define K2NM_PAIR(S, T, RS, ROT) \
K2NM_ONE(S, T, RS, ROT, n, false, 8, 4) \
K2NM_ONE(S, T, RS, ROT, o, true,  8, 4) \
K2NM_ONE(S, T, RS, ROT, n, false, 16, 4) \
K2NM_ONE(S, T, RS, ROT, o, true,  16, 4)

#define KERNELS(S, T) \
kernel void norm_mod_##S(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], const device T* wt [[buffer(2)]], \
                         const device float* wf [[buffer(3)]], const device T* scale [[buffer(4)]], \
                         const device T* shift [[buffer(5)]], constant uint& D [[buffer(6)]], \
                         constant uint& rows_per_b [[buffer(7)]], constant uint& mod_bstride [[buffer(8)]], \
                         constant float& eps [[buffer(9)]], constant uint& has_mod [[buffer(10)]], \
                         constant uint& split [[buffer(11)]], constant uint& ref_off [[buffer(12)]], \
                         constant uint& w_f32 [[buffer(13)]], uint row [[threadgroup_position_in_grid]], \
                         uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]], \
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[32]; \
  norm_mod<T>(x, out, wt, wf, scale, shift, D, rows_per_b, mod_bstride, eps, has_mod, split, ref_off, w_f32, row, tid, nt, sg, lane, red); \
} \
K2NM_PAIR(S, T, r, true) \
K2NM_PAIR(S, T, n, false) \
K2GANM_PAIR(S, T, r, true) \
K2GANM_PAIR(S, T, n, false) \
K2Q_PAIR(silu_mul_q, silu_mul_q_impl, S, T, r, true) \
K2Q_PAIR(silu_mul_q, silu_mul_q_impl, S, T, n, false) \
K2Q_PAIR(sigmoid_mul_q, sigmoid_mul_q_impl, S, T, r, true) \
K2Q_PAIR(sigmoid_mul_q, sigmoid_mul_q_impl, S, T, n, false) \
kernel void qk_norm_rope_##S(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], const device T* wt [[buffer(2)]], \
                             const device float* wf [[buffer(3)]], const device float* f [[buffer(4)]], \
                             constant uint& L [[buffer(5)]], constant uint& H [[buffer(6)]], \
                             constant uint& in_stride [[buffer(7)]], constant uint& f_bstride [[buffer(8)]], \
                             constant float& eps [[buffer(9)]], constant uint& has_rope [[buffer(10)]], \
                             constant uint& w_f32 [[buffer(11)]], uint t [[thread_position_in_grid]], \
                             uint lane [[thread_index_in_simdgroup]]) { \
  qk_norm_rope<T>(x, out, wt, wf, f, L, H, in_stride, f_bstride, eps, has_rope, w_f32, t / 32, lane); \
} \
kernel void qk_norm_rope_pair_##S( \
    const device T* q_in [[buffer(0)]], const device T* k_in [[buffer(1)]], const device float* f [[buffer(2)]], \
    const device T* qwt [[buffer(3)]], const device float* qwf [[buffer(4)]], constant uint& qw_f32 [[buffer(5)]], \
    const device T* kwt [[buffer(6)]], const device float* kwf [[buffer(7)]], constant uint& kw_f32 [[buffer(8)]], \
    device T* q_out [[buffer(9)]], device int8_t* q8_out [[buffer(10)]], device float* qs_out [[buffer(11)]], \
    device T* k_out [[buffer(12)]], constant uint& L [[buffer(13)]], constant uint& Lq [[buffer(14)]], \
    constant uint& q_start [[buffer(15)]], constant uint& H [[buffer(16)]], constant uint& Hk [[buffer(17)]], \
    constant uint& f_bstride [[buffer(18)]], constant float& eps_q [[buffer(19)]], constant float& eps_k [[buffer(20)]], \
    uint bl [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  qk_norm_rope_pair_impl<T, false, 6>(q_in, k_in, f, qwt, qwf, qw_f32, kwt, kwf, kw_f32, \
                                      q_out, q8_out, qs_out, k_out, L, Lq, q_start, H, Hk, f_bstride, eps_q, eps_k, bl, sg, lane); \
} \
kernel void qk_norm_rope_pair_q8_##S( \
    const device T* q_in [[buffer(0)]], const device T* k_in [[buffer(1)]], const device float* f [[buffer(2)]], \
    const device T* qwt [[buffer(3)]], const device float* qwf [[buffer(4)]], constant uint& qw_f32 [[buffer(5)]], \
    const device T* kwt [[buffer(6)]], const device float* kwf [[buffer(7)]], constant uint& kw_f32 [[buffer(8)]], \
    device T* q_out [[buffer(9)]], device int8_t* q8_out [[buffer(10)]], device float* qs_out [[buffer(11)]], \
    device T* k_out [[buffer(12)]], constant uint& L [[buffer(13)]], constant uint& Lq [[buffer(14)]], \
    constant uint& q_start [[buffer(15)]], constant uint& H [[buffer(16)]], constant uint& Hk [[buffer(17)]], \
    constant uint& f_bstride [[buffer(18)]], constant float& eps_q [[buffer(19)]], constant float& eps_k [[buffer(20)]], \
    uint bl [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  qk_norm_rope_pair_impl<T, true, 6>(q_in, k_in, f, qwt, qwf, qw_f32, kwt, kwf, kw_f32, \
                                     q_out, q8_out, qs_out, k_out, L, Lq, q_start, H, Hk, f_bstride, eps_q, eps_k, bl, sg, lane); \
} \
/* out = x + g[m] * y, g broadcast over the rows of each batch; m = b, or b + ref_off from */ \
/* element split_e of the batch on (edit mode's reference tokens) */ \
kernel void gated_add_##S(const device T* x [[buffer(0)]], const device T* g [[buffer(1)]], const device T* y [[buffer(2)]], \
                          device T* out [[buffer(3)]], constant uint& D [[buffer(4)]], constant uint& per_b [[buffer(5)]], \
                          constant uint& g_bstride [[buffer(6)]], constant uint& split_e [[buffer(7)]], \
                          constant uint& ref_off [[buffer(8)]], uint i [[thread_position_in_grid]]) { \
  const ulong e = ulong(i) * 4; \
  const ulong m = e / per_b + (e % per_b >= split_e ? ref_off : 0u); \
  const float4 gv = float4(*(const device vec<T, 4>*)(g + m * g_bstride + e % D)); \
  *(device vec<T, 4>*)(out + e) = vec<T, 4>(float4(*(const device vec<T, 4>*)(x + e)) + gv * float4(*(const device vec<T, 4>*)(y + e))); \
} \
kernel void sigmoid_mul_##S(const device T* y [[buffer(0)]], const device T* g [[buffer(1)]], device T* out [[buffer(2)]], \
                            uint i [[thread_position_in_grid]]) { \
  const float4 gv = float4(((const device vec<T, 4>*)g)[i]); \
  ((device vec<T, 4>*)out)[i] = vec<T, 4>(float4(((const device vec<T, 4>*)y)[i]) / (1.0f + exp(-gv))); \
} \
kernel void silu_mul_##S(const device T* g [[buffer(0)]], const device T* u [[buffer(1)]], device T* out [[buffer(2)]], \
                         uint i [[thread_position_in_grid]]) { \
  const float4 gv = float4(((const device vec<T, 4>*)g)[i]); \
  ((device vec<T, 4>*)out)[i] = vec<T, 4>(gv / (1.0f + exp(-gv)) * float4(((const device vec<T, 4>*)u)[i])); \
}
KERNELS(bf16, bfloat)
KERNELS(f16, half)
"""

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}

_orig = {}


def _fn(name, dtype):
    return getattr(_lib, f"{name}_{_SUFFIX[dtype]}")


def _mod_layout(x, scale, tzi):
    """(rows_per_b, bstride, has_mod, split, ref_off): how the kernels address modulation rows.
    Row r of batch b reads scale[b]; with tzi (Krea2 edit mode, scale holding the B image rows
    then the B reference rows) its tokens from tzi on read scale[B + b] instead."""
    rows = x.numel() // x.shape[-1]
    if scale is None:
        return rows, 0, 0, rows, 0
    if tzi is None:
        rows_per_b = rows // scale.shape[0]
        return rows_per_b, scale.stride(0), 1, rows_per_b, 0
    return rows // x.shape[0], scale.stride(0), 1, int(tzi), x.shape[0]


def _prep_scale_weight(w, x):
    """Return (wt, wf, w_f32) without casting when norm.scale is already resident in x.dtype or fp32."""
    if w.device == x.device and w.dtype == x.dtype:
        wc = w if w.is_contiguous() else w.contiguous()
        return wc, x, 0
    if w.device == x.device and w.dtype == torch.float32:
        wc = w if w.is_contiguous() else w.contiguous()
        return x, wc, 1
    return x, w.to(device=x.device, dtype=torch.float32).contiguous(), 1


def _norm_mod(x, norm, scale=None, shift=None, tzi=None):
    """norm(x) [* (1 + scale) + shift] for a Krea2 RMSNorm; scale/shift are [B, 1, D] rows
    ([2B, 1, D] with tzi, see _mod_layout)."""
    D = x.shape[-1]
    x = x.contiguous()
    out = torch.empty_like(x)
    wt, wf, w_f32 = _prep_scale_weight(norm.scale, x)
    rows = x.numel() // D
    rows_per_b, bstride, has_mod, split, ref_off = _mod_layout(x, scale, tzi)
    if scale is None:
        scale = shift = x
    else:
        if scale.device != x.device or scale.dtype != x.dtype:
            scale = scale.to(device=x.device, dtype=x.dtype)
        if shift.device != x.device or shift.dtype != x.dtype:
            shift = shift.to(device=x.device, dtype=x.dtype)
    nt = min(1024, max(32, D // 4 // 32 * 32))
    _fn("norm_mod", x.dtype)(x, out, wt, wf, scale, shift, D, rows_per_b, bstride,
                             float(norm.eps), has_mod, split, ref_off, w_f32,
                             threads=(rows * nt, 1, 1), group_size=(nt, 1, 1))
    return out


def _qk_norm_rope(x, heads, norm, freqs):
    """[B, L, heads*128] -> RMSNorm(+RoPE) -> [B, heads, L, 128] contiguous."""
    x = x.contiguous()
    B, L = x.shape[0], x.shape[1]
    out = torch.empty(B, heads, L, 128, device=x.device, dtype=x.dtype)
    wt, wf, w_f32 = _prep_scale_weight(norm.scale, x)
    if freqs is None:
        f, fb, has_rope = wf, 0, 0
    else:
        f = freqs.to(device=x.device, dtype=torch.float32).contiguous() if (freqs.device != x.device or freqs.dtype != torch.float32) else freqs.contiguous()
        fb, has_rope = (f.stride(0) if f.shape[0] > 1 else 0), 1
    _fn("qk_norm_rope", x.dtype)(x, out, wt, wf, f, L, heads, x.shape[-1], fb,
                                 float(norm.eps), has_rope, w_f32,
                                 threads=(B * L * heads * 32, 1, 1), group_size=(256, 1, 1))
    return out


def _qk_norm_rope_pair(q, k, H, Hk, qnorm, knorm, freqs, q_start=0, quant_q=False):
    """Fused Q+K RMSNorm + interleaved RoPE -> contiguous BHLD, optional Q Sylvester-Walsh H_128 int8."""
    q = q.contiguous()
    k = k.contiguous()
    B, L = k.shape[0], k.shape[1]
    Lq = q.shape[1]
    dev, dt = q.device, q.dtype
    qwt, qwf, qw_f32 = _prep_scale_weight(qnorm.scale, q)
    kwt, kwf, kw_f32 = _prep_scale_weight(knorm.scale, k)
    f = (freqs.to(device=dev, dtype=torch.float32).contiguous()
         if (freqs.device != dev or freqs.dtype != torch.float32) else freqs.contiguous())
    fb = f.stride(0) if f.shape[0] > 1 else 0
    k_out = torch.empty(B, Hk, L, 128, device=dev, dtype=dt)
    eq, ek = float(qnorm.eps), float(knorm.eps)
    if quant_q:
        q8_out = torch.empty(B, H, Lq, 128, device=dev, dtype=torch.int8)
        qs_out = torch.empty(B, H, Lq, device=dev, dtype=torch.float32)
        _fn("qk_norm_rope_pair_q8", dt)(
            q, k, f, qwt, qwf, qw_f32, kwt, kwf, kw_f32,
            k, q8_out, qs_out, k_out, L, Lq, q_start, H, Hk, fb, eq, ek,
            threads=(B * L * 192, 1, 1), group_size=(192, 1, 1))
        return q8_out, qs_out, k_out
    q_out = torch.empty(B, H, Lq, 128, device=dev, dtype=dt)
    _fn("qk_norm_rope_pair", dt)(
        q, k, f, qwt, qwf, qw_f32, kwt, kwf, kw_f32,
        q_out, k, k, k_out, L, Lq, q_start, H, Hk, fb, eq, ek,
        threads=(B * L * 192, 1, 1), group_size=(192, 1, 1))
    return q_out, k_out


def _gated_add(x, g, y, tzi=None):
    """x + g * y with g a [B, 1, D] row per batch ([2B, 1, D] with tzi: tokens from tzi on
    take the reference rows g[B:])."""
    x = x.contiguous()
    y = y.to(device=x.device, dtype=x.dtype).contiguous() if (y.device != x.device or y.dtype != x.dtype) else y.contiguous()
    if g.device != x.device or g.dtype != x.dtype:
        g = g.to(device=x.device, dtype=x.dtype)
    out = torch.empty_like(x)
    D = x.shape[-1]
    per_b = x.numel() // x.shape[0]
    split_e, ref_off = (per_b, 0) if tzi is None else (int(tzi) * D, x.shape[0])
    _fn("gated_add", x.dtype)(x, g, y, out, D, per_b, g.stride(0), split_e, ref_off,
                              threads=(x.numel() // 4, 1, 1))
    return out


def _sigmoid_mul(y, g):
    out = torch.empty_like(y)
    _fn("sigmoid_mul", y.dtype)(y.contiguous(), g.contiguous(), out, threads=(y.numel() // 4, 1, 1))
    return out


def _norm_mod_q_run(x, norm, scale, shift, convrot, tzi=None, write_out=True):
    """(norm_mod(x) or placeholder, (convrot, q, qscale)) in one pass; D a multiple of 256, <= 16384."""
    D = x.shape[-1]
    x = x.contiguous()
    out = torch.empty_like(x) if write_out else torch.empty(1, device=x.device, dtype=x.dtype).expand(x.shape)
    wt, wf, w_f32 = _prep_scale_weight(norm.scale, x)
    rows = x.numel() // D
    rows_per_b, bstride, has_mod, split, ref_off = _mod_layout(x, scale, tzi)
    if scale is None:
        scale = shift = x
    else:
        if scale.device != x.device or scale.dtype != x.dtype:
            scale = scale.to(device=x.device, dtype=x.dtype)
        if shift.device != x.device or shift.dtype != x.dtype:
            shift = shift.to(device=x.device, dtype=x.dtype)
    q = torch.empty(rows, D, device=x.device, dtype=torch.int8)
    qscale = torch.empty(rows, device=x.device, dtype=torch.float32)
    nsg = 8 if D <= 8192 else 16
    kname = f"norm_mod_q_{nsg}_{_SUFFIX[x.dtype]}_{'r' if convrot else 'n'}_{'o' if write_out else 'n'}"
    getattr(_lib, kname)(x, out if write_out else x, wt, wf, scale, shift, q, qscale,
                         D, rows_per_b, bstride, float(norm.eps), has_mod, split, ref_off, w_f32,
                         threads=(rows * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return out, (convrot, q, qscale)


def _gated_add_norm_mod_q_run(x, y, pgate, norm, scale, shift, convrot, tzi=None, write_out=True):
    """Single-pass xm = x + pgate*y and norm_mod_q(xm) -> (xm, out or placeholder, (convrot, q, qs))."""
    D = x.shape[-1]
    x = x.contiguous()
    y = y.to(device=x.device, dtype=x.dtype).contiguous() if (y.device != x.device or y.dtype != x.dtype) else y.contiguous()
    pgate = pgate.to(device=x.device, dtype=x.dtype) if (pgate.device != x.device or pgate.dtype != x.dtype) else pgate
    scale = scale.to(device=x.device, dtype=x.dtype) if (scale.device != x.device or scale.dtype != x.dtype) else scale
    shift = shift.to(device=x.device, dtype=x.dtype) if (shift.device != x.device or shift.dtype != x.dtype) else shift
    xm = torch.empty_like(x)
    out = torch.empty_like(x) if write_out else torch.empty(1, device=x.device, dtype=x.dtype).expand(x.shape)
    wt, wf, w_f32 = _prep_scale_weight(norm.scale, x)
    rows = x.numel() // D
    rows_per_b, bstride, _, split, ref_off = _mod_layout(x, scale, tzi)
    q = torch.empty(rows, D, device=x.device, dtype=torch.int8)
    qscale = torch.empty(rows, device=x.device, dtype=torch.float32)
    nsg = 8 if D <= 8192 else 16
    kname = f"gated_add_norm_mod_q_{nsg}_{_SUFFIX[x.dtype]}_{'r' if convrot else 'n'}_{'o' if write_out else 'n'}"
    getattr(_lib, kname)(
        x, y, pgate, xm, out if write_out else x, wt, wf, scale, shift, q, qscale,
        D, rows_per_b, pgate.stride(0), bstride, float(norm.eps), split, ref_off, w_f32,
        threads=(rows * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return xm, out, (convrot, q, qscale)


def _direct_group(x, linears):
    """(convrot, ((qdata, scale, bias), ...)) when EVERY linear is direct-int8 sharing convrot, else None."""
    if not linears:
        return None
    rot = None
    items = []
    for lin in linears:
        res = direct_int8_target(x, lin)
        if res is None:
            return None
        w, r = res
        if rot is None:
            rot = r
        elif r != rot:
            return None
        items.append((w._qdata, w._params.scale, lin.bias))
    return rot, tuple(items)


def _all_direct_same_rot(x, linears):
    """convrot when EVERY linear in `linears` is direct-int8 sharing the same convrot, else None."""
    if not linears:
        return None
    rot = None
    for lin in linears:
        res = direct_int8_target(x, lin)
        if res is None:
            return None
        if rot is None:
            rot = res[1]
        elif res[1] != rot:
            return None
    return rot


def _norm_mod_q(x, norm, scale, shift, *linears, tzi=None, skip_write=False):
    """norm_mod(x) + pre-quantized (convrot, q, qscale) in one pass when any target linear runs int8.
    When `skip_write` is True and every target linear is direct-int8 with the same convrot, skips
    writing the full bf16/f16 output buffer (returns a zero-byte stride-0 view for shared_activation)."""
    D = x.shape[-1]
    if D <= 16384 and D % 256 == 0 and _q_ok():
        if skip_write:
            rot_all = _all_direct_same_rot(x, linears)
            if rot_all is not None:
                try:
                    return _norm_mod_q_run(x, norm, scale, shift, rot_all, tzi, write_out=False)
                except Exception as e:
                    fused_failed("Krea2 norm_mod_q", e)
                    return _norm_mod(x, norm, scale, shift, tzi), None
        convrot = quant_target(x, *linears)
        if convrot is not None:
            try:
                return _norm_mod_q_run(x, norm, scale, shift, convrot, tzi)
            except Exception as e:
                fused_failed("Krea2 norm_mod_q", e)
    return _norm_mod(x, norm, scale, shift, tzi), None


def _silu_mul_q(g, u, convrot, write_out):
    g, u = g.contiguous(), u.contiguous()
    D = g.shape[-1]
    rows = g.numel() // D
    nsg = 8 if D <= 8192 else 16
    q = torch.empty(rows, D, device=g.device, dtype=torch.int8)
    qs = torch.empty(rows, device=g.device, dtype=torch.float32)
    out = torch.empty_like(g) if write_out else g
    kname = f"silu_mul_q_{nsg}_{_SUFFIX[g.dtype]}_{'r' if convrot else 'n'}_{'o' if write_out else 'n'}"
    getattr(_lib, kname)(g, u, out, q, qs, D, threads=(rows * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return (out if write_out else None), q, qs


def _sigmoid_mul_q(y, g, convrot, write_out):
    y, g = y.contiguous(), g.contiguous()
    D = y.shape[-1]
    rows = y.numel() // D
    nsg = 8 if D <= 8192 else 16
    q = torch.empty(rows, D, device=y.device, dtype=torch.int8)
    qs = torch.empty(rows, device=y.device, dtype=torch.float32)
    out = torch.empty_like(y) if write_out else y
    kname = f"sigmoid_mul_q_{nsg}_{_SUFFIX[y.dtype]}_{'r' if convrot else 'n'}_{'o' if write_out else 'n'}"
    getattr(_lib, kname)(y, g, out, q, qs, D, threads=(rows * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return (out if write_out else None), q, qs


def _silu_mul(g, u):
    out = torch.empty_like(g)
    _fn("silu_mul", g.dtype)(g.contiguous(), u.contiguous(), out, threads=(g.numel() // 4, 1, 1))
    return out


def _verify():
    global _lib
    try:
        _lib = torch.mps.compile_shader(_MSL)
    except Exception as e:
        print(f"{TAG} shader did not compile; using the stock Krea2 forward: {e!r}")
        return False
    import comfy.ldm.krea2.model as km
    from comfy.ldm.flux.math import _apply_rope1
    g = torch.Generator().manual_seed(0)
    norm = km.RMSNorm(256)
    norm.scale = torch.nn.Parameter(torch.randn(256, generator=g) * 0.1)
    x = torch.randn(2, 5, 256, generator=g)
    s, b = (torch.randn(2, 1, 256, generator=g) * 0.1 for _ in range(2))
    ref = (1 + s) * _orig["RMSNorm"](norm, x) + b
    out = _norm_mod(x.to("mps", torch.bfloat16), norm, s.to("mps", torch.bfloat16), b.to("mps", torch.bfloat16)).cpu().float()
    errs = [((out - ref).norm() / ref.norm()).item()]
    # edit mode: tokens from tzi on take the reference rows s2[2:], b2[2:]
    s2, b2 = (torch.randn(4, 1, 256, generator=g) * 0.1 for _ in range(2))
    ref = _orig["RMSNorm"](norm, x)
    ref = torch.cat([(1 + s2[:2]) * ref[:, :3] + b2[:2], (1 + s2[2:]) * ref[:, 3:] + b2[2:]], dim=1)
    out = _norm_mod(x.to("mps", torch.bfloat16), norm, s2.to("mps", torch.bfloat16), b2.to("mps", torch.bfloat16), 3)
    errs.append(((out.cpu().float() - ref).norm() / ref.norm()).item())
    yy = torch.randn(2, 5, 256, generator=g)
    want = torch.cat([x[:, :3] + s2[:2] * yy[:, :3], x[:, 3:] + s2[2:] * yy[:, 3:]], dim=1)
    got = _gated_add(x.to("mps", torch.bfloat16), s2.to("mps", torch.bfloat16), yy.to("mps", torch.bfloat16), 3)
    errs.append(((got.cpu().float() - want).norm() / want.norm()).item())
    qn = km.RMSNorm(128)
    qn.scale = torch.nn.Parameter(torch.randn(128, generator=g) * 0.1)
    q = torch.randn(2, 7, 3 * 128, generator=g)
    f = torch.randn(2, 1, 7, 64, 2, 2, generator=g)
    ref = _apply_rope1(_orig["RMSNorm"](qn, q.unflatten(-1, (3, 128)).transpose(1, 2)), f)
    out = _qk_norm_rope(q.to("mps", torch.bfloat16), 3, qn, f.to("mps")).cpu().float()
    errs.append(((out - ref).norm() / ref.norm()).item())
    # Verify fused qk_norm_rope_pair (full & trimmed, bf16 & Q8) against _qk_norm_rope
    kn = km.RMSNorm(128)
    kn.scale = torch.nn.Parameter(torch.randn(128, generator=g) * 0.1)
    qm, km_t = q.to("mps", torch.bfloat16), torch.randn(2, 7, 2 * 128, generator=g).to("mps", torch.bfloat16)
    fm = f.to("mps")
    q_ref = _qk_norm_rope(qm, 3, qn, fm)
    k_ref = _qk_norm_rope(km_t, 2, kn, fm)
    qp, kp = _qk_norm_rope_pair(qm, km_t, 3, 2, qn, kn, fm, q_start=0, quant_q=False)
    errs.append(((qp.float() - q_ref.float()).norm() / q_ref.float().norm()).item())
    errs.append(((kp.float() - k_ref.float()).norm() / k_ref.float().norm()).item())
    qpt, kpt = _qk_norm_rope_pair(qm[:, 2:], km_t, 3, 2, qn, kn, fm, q_start=2, quant_q=False)
    if not (torch.equal(qpt, qp[:, :, 2:]) and torch.equal(kpt, kp)):
        errs.append(1.0)
    from . import attention_mps as A
    if A._installed and A._cap_ready("attention_i8_d128", lambda: A._verify_i8(128)):
        q8p, qsp, kp2 = _qk_norm_rope_pair(qm, km_t, 3, 2, qn, kn, fm, q_start=0, quant_q=True)
        q8t, qst, kpt2 = _qk_norm_rope_pair(qm[:, 2:], km_t, 3, 2, qn, kn, fm, q_start=2, quant_q=True)
        q8_r = torch.empty_like(q8p)
        qs_r = torch.empty_like(qsp)
        mk_d = torch.empty(2, 3, 128, device="mps")
        A._libs_i8[128].quant8_bf16(qp, q8_r, qs_r, mk_d, [7, 3, *qp.stride()[:3]], 0,
                                    threads=(2 * 3 * 7 * 32, 1, 1), group_size=(256, 1, 1))
        if not (torch.equal(q8p, q8_r) and torch.equal(qsp, qs_r) and torch.equal(kp2, kp)
                and torch.equal(q8t, q8p[:, :, 2:]) and torch.equal(qst, qsp[:, :, 2:]) and torch.equal(kpt2, kp)):
            errs.append(1.0)
    y, gate = (torch.randn(2, 5, 256, generator=g) for _ in range(2))
    for got, want in ((_gated_add(x.to("mps", torch.bfloat16), s.to("mps", torch.bfloat16), y.to("mps", torch.bfloat16)), x + s * y),
                      (_sigmoid_mul(y.to("mps", torch.bfloat16), gate.to("mps", torch.bfloat16)), y * torch.sigmoid(gate)),
                      (_silu_mul(gate.to("mps", torch.bfloat16), y.to("mps", torch.bfloat16)), torch.nn.functional.silu(gate) * y)):
        errs.append(((got.cpu().float() - want).norm() / want.norm()).item())
    if not _verify_q(y, gate, x, s, b, norm, errs):
        return False
    if not max(errs) < 0.01:
        print(f"{TAG} self-check mismatch (rel errs {[f'{e:.3g}' for e in errs]}); using the stock Krea2 forward.")
        return False
    return True


def _verify_q(y, gate, x, s, b, norm, errs):
    """The fused *_q kernels: each one's activation (as the plain kernel's, within tolerance),
    its write-out and no-write-out variants agreeing, and, when the int8 kernel is available, their
    int8 values and scales bit-equal to the separate rotq pass on that activation. A mismatch only
    turns the fused paths off; the plain kernels checked above stay in use."""
    from . import int8_linear_kernel_mps as I
    ym, gm = y.to("mps", torch.bfloat16), gate.to("mps", torch.bfloat16)
    xm, sm, bm = x.to("mps", torch.bfloat16), s.to("mps", torch.bfloat16), b.to("mps", torch.bfloat16)
    quantize = I._int8_ready()
    ok = True
    for rot in (True, False):
        cases = []
        for fn, a1, a2, plain in ((_silu_mul_q, gm, ym, _silu_mul(gm, ym)), (_sigmoid_mul_q, ym, gm, _sigmoid_mul(ym, gm))):
            o, q, qs = fn(a1, a2, rot, write_out=True)
            _, q2, qs2 = fn(a1, a2, rot, write_out=False)
            ok &= torch.equal(q, q2) and torch.equal(qs, qs2)
            errs.append(((o.float() - plain.float()).norm() / plain.float().norm()).item())
            cases.append((o, q, qs))
        o, (_, q, qs) = _norm_mod_q_run(xm, norm, sm, bm, rot, write_out=True)
        _, (_, q2, qs2) = _norm_mod_q_run(xm, norm, sm, bm, rot, write_out=False)
        ok &= torch.equal(q, q2) and torch.equal(qs, qs2)
        plain = _norm_mod(xm, norm, sm, bm)
        errs.append(((o.float() - plain.float()).norm() / plain.float().norm()).item())
        cases.append((o, q, qs))
        # Verify gated_add_norm_mod_q matches _gated_add -> _norm_mod_q_run (normal & edit tzi)
        for tzi_v, pg_v, sc_v, sh_v in (
            (None, sm, sm, bm),
            (3, torch.cat([sm, bm], 0), torch.cat([sm, bm], 0), torch.cat([bm, sm], 0)),
        ):
            xr = _gated_add(xm, pg_v, ym, tzi_v)
            or_, (_, q_r, qs_r) = _norm_mod_q_run(xr, norm, sc_v, sh_v, rot, tzi_v, write_out=True)
            xf, of, (_, q_f, qs_f) = _gated_add_norm_mod_q_run(xm, ym, pg_v, norm, sc_v, sh_v, rot, tzi_v, write_out=True)
            xf2, _, (_, q_f2, qs_f2) = _gated_add_norm_mod_q_run(xm, ym, pg_v, norm, sc_v, sh_v, rot, tzi_v, write_out=False)
            ok &= torch.equal(xf, xr) and torch.equal(xf2, xr)
            ok &= torch.equal(of, or_) and torch.equal(q_f, q_r) and torch.equal(qs_f, qs_r)
            ok &= torch.equal(q_f2, q_r) and torch.equal(qs_f2, qs_r)
        if quantize:
            for o, q, qs in cases:
                qr, sr = I._quantize_activation(o.reshape(-1, o.shape[-1]).contiguous(), rot)
                ok &= torch.equal(q, qr) and torch.equal(qs, sr)
    if not ok:
        print(f"{TAG} fused *_q kernel self-check mismatch; the norm/gating outputs are no longer pre-quantized.")
        I._caps.mark_kernel_failed("krea2_q")
    return True


def _q_ok():
    """The fused *_q paths are on: no fused int8 failure this session and the Krea2 *_q self-check
    passed (it runs with the krea2 self-check, before any of these paths is reached)."""
    from . import _caps
    return fused_ok() and _caps._kernel_ready.get("krea2_q") is not False


def _fast(x):
    from . import _caps
    if not (x.device.type == "mps" and x.dtype in _SUFFIX and x.shape[-1] % 4 == 0) or training(x):
        return False
    r = _caps._kernel_ready.get("krea2")
    if r is True:
        return True
    if r is False:
        return False
    return _caps.kernel_ready("krea2", _verify)


def _rmsnorm_forward(self, x):
    if not _fast(x):
        return _orig["RMSNorm"](self, x)
    return _norm_mod(x, self)


def _swiglu_from_gu(self, g, u):
    D = g.shape[-1]
    if D <= 16384 and D % 256 == 0 and g.shape == u.shape and g.dtype == u.dtype and _q_ok():
        fused = None
        try:
            direct = direct_int8_target(g, self.down)
            if direct is not None:
                w, convrot = direct
                bshape, gdt = g.shape[:-1], g.dtype
                _, q, qs = _silu_mul_q(g, u, convrot, write_out=False)
                del g, u
                return _int8_linear_from_q(q, qs, w._qdata, w._params.scale, self.down.bias, bshape, gdt)
            convrot = quant_target(g, self.down)
            if convrot is not None:
                fused = _silu_mul_q(g, u, convrot, write_out=True), convrot
        except Exception as e:
            fused_failed("Krea2 SwiGLU", e)
        if fused is not None:
            (a, q, qs), convrot = fused
            with shared_activation(a, (convrot, q, qs)):
                return self.down(a)
    return self.down(_silu_mul(g, u))


def _swiglu_forward(self, x):
    if not _fast(x):
        return _orig["SwiGLU"](self, x)
    with shared_activation(x):
        g, u = self.gate(x), self.up(x)
    return _swiglu_from_gu(self, g, u)


def _att_direct_ok(att, B, L, dtype, freqs, transformer_options):
    from . import attention_mps as A
    if not A._installed or att.headdim != 128 or att.heads % att.kvheads != 0:
        return False
    if getattr(att.comfy_attention, "function", None) is not None:
        return False
    if transformer_options and ("optimized_attention_override" in transformer_options
                                or transformer_options.get("torus")):
        return False
    import comfy.ldm.modules.attention as comfy_attn
    if comfy_attn.get_attn_precision(None, dtype) == torch.float32:
        return False
    if getattr(comfy_attn.optimized_attention_masked, "container_function", None) is not None:
        return False
    if not (freqs is not None and freqs.dim() == 6 and freqs.shape[0] in (1, B)
            and freqs.shape[1] == 1 and freqs.shape[2] == L
            and freqs.shape[3] == 64 and freqs.shape[4] == 2 and freqs.shape[5] == 2):
        return False
    return A._cap_ready("attention_d128", lambda: A._verify(128))


def _attn_from_qkvg(self, q, k, v, gate, freqs, q_start, transformer_options):
    import comfy.ldm.krea2.model as km
    B, L = k.shape[0], k.shape[1]
    Lq = q.shape[1]
    v = v.unflatten(-1, (self.kvheads, self.headdim)).transpose(1, 2)
    if _att_direct_ok(self, B, L, q.dtype, freqs, transformer_options):
        from . import attention_mps as A
        full_prec = not A.int8_allowed_by(getattr(self.comfy_attention, "config", None))
        # Use full L so trimmed last block never flips INT8/BF16 attention precision.
        if A.will_use_i8(self.heads, L, self.kvheads, L, 128, full_precision=full_prec):
            q8, qs, kb = _qk_norm_rope_pair(q, k, self.heads, self.kvheads, self.qknorm.qnorm, self.qknorm.knorm,
                                            freqs, q_start=q_start, quant_q=True)
            del q, k
            out = A._flash_i8_from_q(q8, qs, kb, v, 128 ** -0.5)
            del q8, qs, kb, v
        else:
            qb, kb = _qk_norm_rope_pair(q, k, self.heads, self.kvheads, self.qknorm.qnorm, self.qknorm.knorm,
                                        freqs, q_start=q_start, quant_q=False)
            del q, k
            out = A._flash_bf16(qb, kb, v, 128 ** -0.5)
            del qb, kb, v
        out = out.view(B, Lq, self.heads * 128)
    else:
        if freqs is not None and freqs.dim() == 6 and freqs.shape[0] in (1, B) and freqs.shape[1] == 1 and freqs.shape[2] == L:
            qb, kb = _qk_norm_rope_pair(q, k, self.heads, self.kvheads, self.qknorm.qnorm, self.qknorm.knorm,
                                        freqs, q_start=q_start, quant_q=False)
        else:
            freqs_q = None if freqs is None else (freqs[:, :, q_start:q_start + Lq] if q_start > 0 or Lq < L else freqs)
            qb = _qk_norm_rope(q, self.heads, self.qknorm.qnorm, freqs_q)
            kb = _qk_norm_rope(k, self.kvheads, self.qknorm.knorm, freqs)
        del q, k
        out = km.optimized_attention_masked(
            km.AttentionTensorContainer(qb), km.AttentionTensorContainer(kb), km.AttentionTensorContainer(v), self.heads,
            skip_reshape=True, enable_gqa=self.kvheads != self.heads, preferred_attention=self.comfy_attention,
            transformer_options=transformer_options)
        del qb, kb, v
    D = out.shape[-1]
    if D <= 16384 and D % 256 == 0 and out.shape == gate.shape and out.dtype == gate.dtype and _q_ok():
        fused = None
        try:
            direct = direct_int8_target(out, self.wo)
            if direct is not None:
                w, convrot = direct
                bshape, odt = out.shape[:-1], out.dtype
                _, q8, qs = _sigmoid_mul_q(out, gate, convrot, write_out=False)
                del out, gate
                return _int8_linear_from_q(q8, qs, w._qdata, w._params.scale, self.wo.bias, bshape, odt)
            convrot = quant_target(out, self.wo)
            if convrot is not None:
                fused = _sigmoid_mul_q(out, gate, convrot, write_out=True), convrot
        except Exception as e:
            fused_failed("Krea2 attention gate", e)
        if fused is not None:
            (a, q8, qs), convrot = fused
            with shared_activation(a, (convrot, q8, qs)):
                return self.wo(a)
    return self.wo(_sigmoid_mul(out, gate))


def _attention_forward(self, x, freqs=None, mask=None, transformer_options={}):
    patches = transformer_options.get("patches", {})
    if (mask is not None or self.headdim != 128 or not _fast(x)
            or ("block_index" in transformer_options and ("attn1_patch" in patches or "attn1_output_patch" in patches))):
        return _orig["Attention"](self, x, freqs, mask, transformer_options=transformer_options)
    with shared_activation(x):
        q, k, v, gate = self.wq(x), self.wk(x), self.wv(x), self.gate(x)
    return _attn_from_qkvg(self, q, k, v, gate, freqs, 0, transformer_options)


def _edit_mode_ok(x, vec, tzi):
    """Edit mode (reference latents) the kernels can address: vec holds the B image rows then
    B reference rows, and tzi splits each batch's tokens between them."""
    return (isinstance(tzi, int) and not isinstance(tzi, bool) and 0 <= tzi <= x.shape[1]
            and x.dim() == 3 and vec.shape[0] == 2 * x.shape[0])


def _mod_uses_fn(mod, fn):
    return (getattr(type(mod), "forward", None) is fn
            and "forward" not in getattr(mod, "__dict__", ())
            and not getattr(mod, "_forward_hooks", None)
            and not getattr(mod, "_forward_pre_hooks", None))


def _slice_q_act(q_act, B, L, qs0, qs1):
    if q_act is None:
        return None
    convrot, q8, qs = q_act
    if B == 1:
        return (convrot, q8[qs0:qs1], qs[qs0:qs1])
    Lq = qs1 - qs0
    return (convrot,
            q8.view(B, L, -1)[:, qs0:qs1].contiguous().view(B * Lq, -1),
            qs.view(B, L)[:, qs0:qs1].contiguous().view(B * Lq))


def _attention_forward_trimmed(self, h, h_q, q_attn, q_attn_q, freqs, q_start, transformer_options):
    """Run Attention computing K/V on full h and Q/gate/O on trimmed h_q (last block, lossless)."""
    with shared_activation(h, q_attn):
        k, v = self.wk(h), self.wv(h)
    with shared_activation(h_q, q_attn_q):
        q, gate = self.wq(h_q), self.gate(h_q)
    return _attn_from_qkvg(self, q, k, v, gate, freqs, q_start, transformer_options)


def _block_forward(self, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}, q_slice=None,
                   pending=None, defer=False):
    """pending = (gate, y, tzi) is the previous block's last residual, still to be added to x: it goes
    into this block's first norm pass. With defer=True this block returns (x, its own pending), or
    (output, None) where the stock forward ran."""
    tzi = timestep_zero_index
    fast = _fast(x) and (tzi is None or _edit_mode_ok(x, vec, tzi))
    mods = self.mod(vec) if fast else None
    if mods is None or (tzi is not None and mods[0].shape[0] != 2 * x.shape[0]):
        if pending is not None:
            x = _gated_add(x, *pending)
        out = _orig["SingleStreamBlock"](self, x, vec, freqs, mask, timestep_zero_index, transformer_options)
        return (out, None) if defer else out
    prescale, preshift, pregate, postscale, postshift, postgate = mods
    attn_projs = tuple(p for n in ("wq", "wk", "wv", "gate") if (p := getattr(self.attn, n, None)) is not None)
    patches = transformer_options.get("patches", {})
    attn_ok = (
        len(attn_projs) == 4
        and _mod_uses_fn(self.attn, _attention_forward)
        and mask is None
        and getattr(self.attn, "headdim", None) == 128
        and not ("block_index" in transformer_options and ("attn1_patch" in patches or "attn1_output_patch" in patches))
    )
    B, L, D = x.shape
    trimmed = (q_slice is not None and attn_ok and 0 <= q_slice[0] < q_slice[1] <= L
               and (q_slice[1] - q_slice[0]) < L)
    attn_dir = _direct_group(x, attn_projs) if (attn_ok and D <= 16384 and D % 256 == 0 and _q_ok()) else None
    if attn_dir is not None:
        rot, ((wq8, wqs, wqb), (wk8, wks, wkb), (wv8, wvs, wvb), (wg8, wgs, wgb)) = attn_dir
        if pending is not None:
            x, _, q_attn = _gated_add_norm_mod_q_run(x, pending[1], pending[0], self.prenorm, prescale, preshift, rot, tzi, write_out=False)
            pending = None
        else:
            _, q_attn = _norm_mod_q_run(x, self.prenorm, prescale, preshift, rot, tzi, write_out=False)
        a8, as_ = q_attn[1], q_attn[2]
        if trimmed:
            qs0, qs1 = q_slice
            Lq = qs1 - qs0
            _, a8_q, as_q = _slice_q_act(q_attn, B, L, qs0, qs1)
            q = _int8_linear_from_q(a8_q, as_q, wq8, wqs, wqb, (B, Lq), x.dtype)
            k = _int8_linear_from_q(a8, as_, wk8, wks, wkb, (B, L), x.dtype)
            v = _int8_linear_from_q(a8, as_, wv8, wvs, wvb, (B, L), x.dtype)
            gate = _int8_linear_from_q(a8_q, as_q, wg8, wgs, wgb, (B, Lq), x.dtype)
            del q_attn, a8, as_, a8_q, as_q
            attn_out = _attn_from_qkvg(self.attn, q, k, v, gate, freqs, qs0, transformer_options)
        else:
            q = _int8_linear_from_q(a8, as_, wq8, wqs, wqb, (B, L), x.dtype)
            k = _int8_linear_from_q(a8, as_, wk8, wks, wkb, (B, L), x.dtype)
            v = _int8_linear_from_q(a8, as_, wv8, wvs, wvb, (B, L), x.dtype)
            gate = _int8_linear_from_q(a8, as_, wg8, wgs, wgb, (B, L), x.dtype)
            del q_attn, a8, as_
            attn_out = _attn_from_qkvg(self.attn, q, k, v, gate, freqs, 0, transformer_options)
        del q, k, v, gate
    else:
        q_rot = (quant_target(x, *attn_projs) if pending is not None and D <= 16384 and D % 256 == 0 and _q_ok() else None)
        if q_rot is not None:
            x, h, q_attn = _gated_add_norm_mod_q_run(x, pending[1], pending[0], self.prenorm, prescale, preshift, q_rot, tzi, write_out=True)
        else:
            if pending is not None:
                x = _gated_add(x, *pending)
            h, q_attn = _norm_mod_q(x, self.prenorm, prescale, preshift, *attn_projs, tzi=tzi, skip_write=attn_ok)
        pending = None
        if trimmed:
            qs0, qs1 = q_slice
            if q_attn is not None and h.stride(0) == 0 and h.stride(1) == 0 and h.stride(2) == 0:
                h_q = h[:, qs0:qs1, :]
            else:
                h_q = h[:, qs0:qs1, :].contiguous()
            q_attn_q = _slice_q_act(q_attn, B, L, qs0, qs1)
            attn_out = _attention_forward_trimmed(self.attn, h, h_q, q_attn, q_attn_q, freqs, qs0, transformer_options)
        else:
            with shared_activation(h, q_attn):
                attn_out = self.attn(h, freqs, mask, transformer_options=transformer_options)
        del h, q_attn

    Lq = (q_slice[1] - q_slice[0]) if trimmed else L
    if trimmed:
        qs0, qs1 = q_slice
        x = x[:, qs0:qs1, :].contiguous()
        if tzi is not None:
            if qs1 <= tzi:
                pregate, postscale, postshift, postgate = pregate[:B], postscale[:B], postshift[:B], postgate[:B]
                tzi = None
            elif qs0 >= tzi:
                pregate, postscale, postshift, postgate = pregate[B:], postscale[B:], postshift[B:], postgate[B:]
                tzi = None
            else:
                tzi = tzi - qs0

    mlp_projs = tuple(p for n in ("gate", "up") if (p := getattr(self.mlp, n, None)) is not None)
    mlp_ok = len(mlp_projs) == 2 and _mod_uses_fn(self.mlp, _swiglu_forward)
    mlp_dir = _direct_group(x, mlp_projs) if (mlp_ok and D <= 16384 and D % 256 == 0 and _q_ok()) else None
    if mlp_dir is not None:
        rot, ((mg8, mgs, mgb), (mu8, mus, mub)) = mlp_dir
        x, _, q_mlp = _gated_add_norm_mod_q_run(x, attn_out, pregate, self.postnorm, postscale, postshift, rot, tzi, write_out=False)
        del attn_out
        m8, ms_ = q_mlp[1], q_mlp[2]
        y_sw = _int8_paired_swiglu_from_q(m8, ms_, mg8, mgs, mgb, mu8, mus, mub, x.dtype)
        if y_sw is not None:
            del q_mlp, m8, ms_
            down = self.mlp.down
            F = y_sw.shape[-1]
            ddir = direct_int8_target(y_sw, down) if (F <= 16384 and F % 256 == 0 and _q_ok()) else None
            if ddir is not None:
                wd, rotd = ddir
                qd, qsd = _quantize_activation(y_sw, rotd)
                del y_sw
                mlp_out = _int8_linear_from_q(qd, qsd, wd._qdata, wd._params.scale, down.bias, (B, Lq), x.dtype)
            else:
                y_v = y_sw.view(B, Lq, F)
                qrot = quant_target(y_v, down) if (F <= 16384 and F % 256 == 0 and _q_ok()) else None
                if qrot is not None:
                    qd, qsd = _quantize_activation(y_sw, qrot)
                    with shared_activation(y_v, (qrot, qd, qsd)):
                        mlp_out = down(y_v)
                else:
                    mlp_out = down(y_v)
                del y_sw, y_v
        else:
            g = _int8_linear_from_q(m8, ms_, mg8, mgs, mgb, (B, Lq), x.dtype)
            u = _int8_linear_from_q(m8, ms_, mu8, mus, mub, (B, Lq), x.dtype)
            del q_mlp, m8, ms_
            mlp_out = _swiglu_from_gu(self.mlp, g, u)
            del g, u
    else:
        q_rot = quant_target(x, *mlp_projs) if (D <= 16384 and D % 256 == 0 and _q_ok()) else None
        if q_rot is not None:
            x, h, q_mlp = _gated_add_norm_mod_q_run(x, attn_out, pregate, self.postnorm, postscale, postshift, q_rot, tzi, write_out=True)
            del attn_out
        else:
            x = _gated_add(x, pregate, attn_out, tzi)
            del attn_out
            h, q_mlp = _norm_mod_q(x, self.postnorm, postscale, postshift, *mlp_projs, tzi=tzi, skip_write=mlp_ok)
        with shared_activation(h, q_mlp):
            mlp_out = self.mlp(h)
        del h, q_mlp
    if defer:
        return x, (postgate, mlp_out, tzi)
    return _gated_add(x, postgate, mlp_out, tzi)


def _krea2_extra_conds(self, **kwargs):
    return _text_once.pin(self, _orig["Krea2.extra_conds"](self, **kwargs), kwargs)


def _rope_table(self, pos, layout):
    """pe_embedder(pos), kept between steps: ComfyUI computes it on the CPU in fp64, which waits for the
    GPU to finish everything queued before it. layout is all that pos depends on."""
    from comfy.ldm.flux.layers import EmbedND
    emb = self.pe_embedder
    if (type(emb) is not EmbedND or not _mod_uses_fn(emb, EmbedND.forward) or "process_img" in self.__dict__
            or type(self).process_img is not _orig.get("SingleStreamDiT.process_img") or not torch.is_inference_mode_enabled()):
        return emb(pos)
    key = (layout, emb.dim, emb.theta, tuple(emb.axes_dim), str(pos.device))
    cache = self.__dict__.setdefault("_asfp8_rope", {})
    freqs = cache.pop(key, None)
    if freqs is None:
        freqs = emb(pos)
        while len(cache) >= 2:      # positive and negative prompts of different lengths
            cache.pop(next(iter(cache)))
    cache[key] = freqs
    return freqs


def _dit_forward(self, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
    import comfy.model_management as mm
    import comfy.model_prefetch
    import comfy.utils
    from comfy.ldm.flux.layers import timestep_embedding
    from einops import rearrange

    patches = transformer_options.get("patches", {})
    tiling = transformer_options.get("seamless_tiling")
    if (mm.in_training or x.device.type != "mps" or patches or tiling
            or "optimized_attention_override" in transformer_options):
        return _orig["SingleStreamDiT._forward"](
            self, x, timesteps, context, attention_mask=attention_mask,
            ref_latents=ref_latents, transformer_options=transformer_options, **kwargs)

    transformer_options = transformer_options.copy()
    temporal = x.ndim == 5
    if temporal:
        b5, c5, t5, h5, w5 = x.shape
        x = x.reshape(b5 * t5, c5, h5, w5)
    bs, _, h_orig, w_orig = x.shape
    patch = self.patch

    img, imgpos, h_, w_ = self.process_img(x)
    img_tokens = img.shape[1]
    layout = [bs, (h_, w_)]
    timestep_zero_index = None
    ref_method = kwargs.get("ref_latents_method", self.default_ref_method)
    if ref_method is not None and ref_latents is not None and len(ref_latents) > 0:
        ref_tokens = []
        ref_pos = []
        ref_num_tokens = []
        for index, ref in enumerate(ref_latents, 1):
            if ref.ndim == 5:
                rb, rc, rt, rh5, rw5 = ref.shape
                ref = ref.reshape(rb * rt, rc, rh5, rw5)
            ref = comfy.utils.repeat_to_batch_size(ref, bs)
            kontext, kontext_ids, ref_h, ref_w = self.process_img(ref, index=index)
            layout.append((ref_h, ref_w))
            ref_tokens.append(kontext)
            ref_pos.append(kontext_ids)
            ref_num_tokens.append(kontext.shape[1])
        img = torch.cat([img] + ref_tokens, dim=1)
        imgpos = torch.cat([imgpos] + ref_pos, dim=1)
        del ref_tokens, ref_pos
        if ref_method == "index_timestep_zero":
            timestep_zero_index = img_tokens
        transformer_options["reference_image_num_tokens"] = ref_num_tokens

    img = self.first(img)
    # same calls as upstream (not one batched tmlp/tproj), so results stay bit-identical at any batch size
    t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
    tvec = self.tproj(t)
    if timestep_zero_index is not None:
        t0 = self.tmlp(timestep_embedding(torch.zeros_like(timesteps), self.tdim).unsqueeze(1).to(img.dtype))
        tvec = torch.cat((tvec, self.tproj(t0)), dim=0)

    context = _text_once.tokens(self, context, lambda: self.txtmlp(self.txtfusion(
        self._unpack_context(context), mask=None, transformer_options=transformer_options)))

    txtlen = context.shape[1]
    device = context.device
    txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)

    combined = torch.cat((context, img), dim=1)
    del context, img
    if timestep_zero_index is not None:
        timestep_zero_index += txtlen

    pos = torch.cat((txtpos, imgpos), dim=1)
    del txtpos, imgpos
    freqs = _rope_table(self, pos, (txtlen, *layout))
    del pos

    n_blocks = len(self.blocks)
    transformer_options["total_blocks"] = n_blocks
    transformer_options["block_type"] = "single"
    transformer_options["img_slice"] = [txtlen, combined.shape[1]]
    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), x.device, transformer_options)
    enable_graph = self.diffusion_graphs and not patches and "optimized_attention_override" not in transformer_options
    last_trimmed = False
    pending = None      # the previous block's last residual, added in the next block's first pass
    for i, block in enumerate(self.blocks):
        transformer_options["block_index"] = i
        is_last = (i == n_blocks - 1 and _mod_uses_fn(block, _block_forward)
                   and (txtlen > 0 or img_tokens < combined.shape[1]))
        fused = _mod_uses_fn(block, _block_forward)
        def core(block=block, is_last=is_last, fused=fused, defer=i < n_blocks - 1):
            nonlocal combined, last_trimmed, pending
            if pending is not None and not fused:
                combined, pending = _gated_add(combined, *pending), None
            if is_last:
                output = _block_forward(
                    block, combined, tvec, freqs, None,
                    timestep_zero_index=timestep_zero_index,
                    transformer_options=transformer_options,
                    q_slice=(txtlen, txtlen + img_tokens),
                    pending=pending,
                )
                pending = None
                if output.shape[1] == img_tokens:
                    combined = output
                    last_trimmed = True
                    return
                combined = output
            elif fused:
                output = _block_forward(block, combined, tvec, freqs, None, timestep_zero_index=timestep_zero_index,
                                        transformer_options=transformer_options, pending=pending, defer=defer)
                combined, pending = output if defer else (output, None)
            else:
                combined = block(combined, tvec, freqs, None, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)

        comfy.model_prefetch.prefetch_queue_pop(
            prefetch_queue, x.device, block, combined.dtype, core=core, enable_graph=enable_graph,
            malloc_scope="block",
        )

    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")

    with comfy.model_prefetch.pause_malloc_graph():
        final = self.last(combined, t)
        out = final if last_trimmed else final[:, txtlen:txtlen + img_tokens, :]
        out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                        h=h_, w=w_, ph=patch, pw=patch, c=self.channels)
        out = out[:, :, :h_orig, :w_orig]
        if temporal:
            out = out.reshape(b5, t5, self.channels, h_orig, w_orig).movedim(1, 2)
    return out


def _last_forward(self, x, tvec):
    if not _fast(x):
        return _orig["LastLayer"](self, x, tvec)
    scale, shift = self.modulation(tvec)
    return self.linear(_norm_mod(x, self.norm, scale, shift))


def install():
    global _installed
    if _installed or sys.platform != "darwin":
        return
    from . import _caps
    if not _caps.resolve("ASFP8_KREA2_FUSED", default_on=True, cap=_caps.has_compile_shader):
        return
    try:
        import comfy.ldm.krea2.model as km
    except Exception:
        return
    from . import _upstream
    for cls, fn in ((km.RMSNorm, _rmsnorm_forward), (km.SwiGLU, _swiglu_forward), (km.Attention, _attention_forward),
                    (km.SingleStreamBlock, _block_forward), (km.LastLayer, _last_forward)):
        _orig[cls.__name__] = cls.forward
        if _upstream.allow(f"comfy.ldm.krea2.model:{cls.__name__}.forward", cls.forward, TAG):
            cls.forward = fn
    # _dit_forward is a copy of the whole upstream forward (to trim the last block), so unlike the
    # fused kernels above it installs only on the exact upstream version it was copied from:
    # a newer forward keeps running as is, it just loses the last-block trim
    key = "comfy.ldm.krea2.model:SingleStreamDiT._forward"
    _orig["SingleStreamDiT._forward"] = km.SingleStreamDiT._forward
    if _upstream.fingerprint(km.SingleStreamDiT._forward) in _upstream.KNOWN.get(key, ()):
        km.SingleStreamDiT._forward = _dit_forward
        _orig["SingleStreamDiT.process_img"] = km.SingleStreamDiT.process_img
        import comfy.model_base
        _orig["Krea2.extra_conds"] = comfy.model_base.Krea2.extra_conds
        comfy.model_base.Krea2.extra_conds = _krea2_extra_conds
    else:
        print(f"{TAG} ComfyUI's SingleStreamDiT._forward is a version this pack doesn't know; "
              f"keeping it (the last-block trim and the once-per-run text branch are off, everything else stays fused).", flush=True)
    _installed = True
    print(f"{TAG} Krea2 norm/modulation/RoPE/gating fused on MPS (self-check on first use).")
