"""Patch: single-pass shaders for MiniMax H3's elementwise work on MPS.

comfy_kitchen has no MPS kernel for the fused per-head q/k RMSNorm + split-half RoPE H3
runs in place on its qkv buffer, so its eager fallback costs ~40 ms per block at 20k
tokens; the per-segment adaLN modulate is two broadcast passes; and the "swiglu" input
act of the MLP down-projection is chunk + silu + mul. Each becomes one shader pass with
fp32 math. When fc2 runs the int8 kernel the swiglu shader also quantizes its output for it
(~2x faster than swiglu + the separate pass at 20k tokens), so the MLP forward is replaced
to hand that over. Masked (per-token) modulation rows and other shapes run the original code.
DEFAULT ON where compile_shader works; ASFP8_MINIMAX_H3_FUSED=off disables.
"""

import sys

import torch

from ._common import training
from .int8_linear_kernel_mps import (
    ROWQ_MSL,
    _int8_linear_from_q,
    direct_int8_target,
    fused_failed,
    fused_ok,
    quant_target,
    shared_activation,
)

TAG = "[AppleSilicon-int8-Fast/minimax_h3]"

_installed = False
_lib = None
_orig = {}
_hm = None   # comfy.ldm.minimax.model, read for MLP_CHUNK_TOKENS

_MSL = r"""
#include <metal_stdlib>
using namespace metal;
""" + ROWQ_MSL + r"""

// Single-pass register-buffered SwiGLU + rotate + int8 quantize for F <= 16384.
// Rounds activation to T before Hadamard so (q, qs) is bit-exact with rotq(swiglu(x)).
template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void swiglu_q1p_impl(const device T* x, device T* out, device char* q, device float* qs,
                            uint F, uint row, uint sg, uint lane, threadgroup float* red) {
  const device T* xg = x + ulong(row) * 2 * F;
  const device T* xu = xg + F;
  q += ulong(row) * F;
  if (WRITE_OUT) out += ulong(row) * F;
  float buf[MAXG][8];
  float amax = 0.0f;
  const uint ng = F >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* gv = (const device vec<T, 4>*)(xg + off);
    const device vec<T, 4>* uv = (const device vec<T, 4>*)(xu + off);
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
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, qs + row, F, amax, sg, lane, red);
}

#define SWIGLU1P_ONE(S, T, RS, ROT, OS, WOUT, NSG, MAXG) \
kernel void swiglu_q1p_##NSG##_##S##_##RS##_##OS(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], \
                                                 device char* q [[buffer(2)]], device float* qs [[buffer(3)]], \
                                                 constant uint& F [[buffer(4)]], uint row [[threadgroup_position_in_grid]], \
                                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSG]; \
  swiglu_q1p_impl<T, ROT, WOUT, NSG, MAXG>(x, out, q, qs, F, row, sg, lane, red); \
}
#define SWIGLU1P_PAIR(S, T, RS, ROT) \
SWIGLU1P_ONE(S, T, RS, ROT, n, false, 8, 4) \
SWIGLU1P_ONE(S, T, RS, ROT, o, true,  8, 4) \
SWIGLU1P_ONE(S, T, RS, ROT, n, false, 16, 4) \
SWIGLU1P_ONE(S, T, RS, ROT, o, true,  16, 4)

// In place on one head row of D = 32 * E elements (one simdgroup, E per lane): RMSNorm with
// weight w, then split-half RoPE over the first rot dims with the [S, rot/2, 2, 2] table f:
// y[i] = f[i][0][0]*x[i] + f[i][0][1]*x[i+h],  y[i+h] = f[i][1][0]*x[i] + f[i][1][1]*x[i+h].
template <typename T, int E>
inline void rms_rope_row(device T* x, const device float* w, const device T* f, uint half_, float eps, uint lane) {
  vec<float, E> v = vec<float, E>(*(device vec<T, E>*)(x + lane * E));
  float ss = 0.0f;
  for (short c = 0; c < E; ++c) ss += v[c] * v[c];
  v *= rsqrt(simd_sum(ss) / float(32 * E) + eps) * *(const device vec<float, E>*)(w + lane * E);
  const uint e = lane * E, hl = half_ / E;
  const bool lo = e < half_, hi = !lo && e < 2 * half_;
  const vec<float, E> p = simd_shuffle(v, ushort(lo ? lane + hl : (hi ? lane - hl : lane)));
  if (lo || hi) {
    const uint i0 = lo ? e : e - half_;
    for (short c = 0; c < E; ++c) {
      const device T* fr = f + (i0 + c) * 4;
      v[c] = lo ? float(fr[0]) * v[c] + float(fr[1]) * p[c] : float(fr[2]) * p[c] + float(fr[3]) * v[c];
    }
  }
  *(device vec<T, E>*)(x + lane * E) = vec<T, E>(v);
}

// h[r, c] = h[r, c] * (1 + scale[c]) + shift[c] over one contiguous segment, in place
template <typename T>
inline void mod_scale_shift(device T* h, const device float* scale, const device float* shift, uint D, uint i) {
  const uint e = i * 4, c = e % D;
  const float4 v = float4(*(device vec<T, 4>*)(h + e));
  *(device vec<T, 4>*)(h + e) = vec<T, 4>(v * (1.0f + *(const device float4*)(scale + c)) + *(const device float4*)(shift + c));
}

// the same with a mod row per token (masked denoise): row r of the segment reads table row idx[r]
template <typename T>
inline void mod_scale_shift_idx(device T* h, const device float* scale, const device float* shift,
                                const device int* idx, uint D, uint i) {
  const uint e = i * 4, c = e % D;
  const ulong o = ulong(idx[e / D]) * D + c;
  const float4 v = float4(*(device vec<T, 4>*)(h + e));
  *(device vec<T, 4>*)(h + e) = vec<T, 4>(v * (1.0f + *(const device float4*)(scale + o)) + *(const device float4*)(shift + o));
}

// x[r, c] += other[r, c] * gate[c] over one contiguous segment, in place
template <typename T>
inline void mod_gate(device T* x, const device T* other, const device float* gate, uint D, uint i) {
  const uint e = i * 4, c = e % D;
  const float4 xv = float4(*(device vec<T, 4>*)(x + e));
  const float4 ov = float4(*(const device vec<T, 4>*)(other + e));
  *(device vec<T, 4>*)(x + e) = vec<T, 4>(xv + ov * *(const device float4*)(gate + c));
}

template <typename T>
inline void mod_gate_idx(device T* x, const device T* other, const device float* gate,
                         const device int* idx, uint D, uint i) {
  const uint e = i * 4, c = e % D;
  const ulong o = ulong(idx[e / D]) * D + c;
  const float4 xv = float4(*(device vec<T, 4>*)(x + e));
  const float4 ov = float4(*(const device vec<T, 4>*)(other + e));
  *(device vec<T, 4>*)(x + e) = vec<T, 4>(xv + ov * *(const device float4*)(gate + o));
}

// Single-pass register-buffered RMSNorm(x, w, eps) * (1 + scale) + shift -> out + int8 (q, qs)
// for DiTBlock norm1 -> qkv_proj and norm2 -> fc1. Reads x once from DRAM instead of 3 passes.
template <typename T, bool ROT, bool HAS_IDX, int NSG, int MAXG>
inline void norm_mod_seg_q_impl(const device T* x, device T* out, const device T* wt, const device float* wf,
                                const device float* scale, const device float* shift, const device int* idx,
                                device char* q, device float* qs, uint D, float eps, uint w_f32, uint row,
                                uint sg, uint lane, threadgroup float* red_ss, threadgroup float* red_am) {
  x += ulong(row) * D;
  out += ulong(row) * D;
  q += ulong(row) * D;
  const uint ng = D >> 8;
  float buf[MAXG][8];
  float ss = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + off);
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
  const float inv = rsqrt(ss / float(D) + eps);
  const ulong moff = HAS_IDX ? ulong(idx[row]) * D : 0ul;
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
    const device float4* sv = (const device float4*)(scale + moff + off);
    const device float4* hv = (const device float4*)(shift + moff + off);
    float4 a = float4(buf[cnt][0], buf[cnt][1], buf[cnt][2], buf[cnt][3]) * inv * w0;
    float4 b = float4(buf[cnt][4], buf[cnt][5], buf[cnt][6], buf[cnt][7]) * inv * w1;
    a = a * (1.0f + sv[0]) + hv[0];
    b = b * (1.0f + sv[1]) + hv[1];
    const vec<T, 4> a_t = vec<T, 4>(a), b_t = vec<T, 4>(b);
    device vec<T, 4>* ov = (device vec<T, 4>*)(out + off);
    ov[0] = a_t; ov[1] = b_t;
    a = float4(a_t); b = float4(b_t);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, qs + row, D, amax, sg, lane, red_am);
}

#define H3NM_ONE(NAME, S, T, RS, ROT, HIDX, NSG, MAXG) \
kernel void NAME##_##NSG##_##S##_##RS(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], \
                                      const device T* wt [[buffer(2)]], const device float* wf [[buffer(3)]], \
                                      const device float* scale [[buffer(4)]], const device float* shift [[buffer(5)]], \
                                      const device int* idx [[buffer(6)]], device char* q [[buffer(7)]], \
                                      device float* qs [[buffer(8)]], constant uint& D [[buffer(9)]], \
                                      constant float& eps [[buffer(10)]], constant uint& w_f32 [[buffer(11)]], \
                                      uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                                      uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red_ss[NSG]; \
  threadgroup float red_am[NSG]; \
  norm_mod_seg_q_impl<T, ROT, HIDX, NSG, MAXG>(x, out, wt, wf, scale, shift, idx, q, qs, D, eps, w_f32, \
                                               row, sg, lane, red_ss, red_am); \
}
#define H3NM_SET(S, T, RS, ROT) \
H3NM_ONE(norm_mod_seg_q, S, T, RS, ROT, false, 8, 4) \
H3NM_ONE(norm_mod_seg_q, S, T, RS, ROT, false, 16, 4) \
H3NM_ONE(norm_mod_seg_idx_q, S, T, RS, ROT, true, 8, 4) \
H3NM_ONE(norm_mod_seg_idx_q, S, T, RS, ROT, true, 16, 4)

#define KERNELS(S, T) \
/* q/k: [B, S, H, D] with strides P = {sb, ss, sh}; table batch stride P[3] (0 when shared) */ \
kernel void rms_rope_##S(device T* q [[buffer(0)]], device T* k [[buffer(1)]], const device T* f [[buffer(2)]], \
                         const device float* qw [[buffer(3)]], const device float* kw [[buffer(4)]], constant uint& S_ [[buffer(5)]], \
                         constant uint& H [[buffer(6)]], constant long* P [[buffer(7)]], constant uint& half_ [[buffer(8)]], \
                         constant float& eps [[buffer(9)]], constant uint& rows [[buffer(10)]], constant uint& D [[buffer(11)]], \
                         uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  const uint g = t / 32, r = g % rows, b = r / (S_ * H), s = (r / H) % S_, h = r % H; \
  const bool is_k = g >= rows; \
  device T* x = (is_k ? k : q) + b * P[0] + s * P[1] + h * P[2]; \
  const device T* fs = f + b * P[3] + ulong(s) * half_ * 4; \
  if (D == 128) rms_rope_row<T, 4>(x, is_k ? kw : qw, fs, half_, eps, lane); \
  else rms_rope_row<T, 2>(x, is_k ? kw : qw, fs, half_, eps, lane); \
} \
kernel void mod_scale_shift_##S(device T* h [[buffer(0)]], const device float* scale [[buffer(1)]], \
                                const device float* shift [[buffer(2)]], constant uint& D [[buffer(3)]], \
                                uint i [[thread_position_in_grid]]) { \
  mod_scale_shift<T>(h, scale, shift, D, i); \
} \
kernel void mod_scale_shift_idx_##S(device T* h [[buffer(0)]], const device float* scale [[buffer(1)]], \
                                    const device float* shift [[buffer(2)]], const device int* idx [[buffer(3)]], \
                                    constant uint& D [[buffer(4)]], uint i [[thread_position_in_grid]]) { \
  mod_scale_shift_idx<T>(h, scale, shift, idx, D, i); \
} \
kernel void mod_gate_##S(device T* x [[buffer(0)]], const device T* other [[buffer(1)]], \
                         const device float* gate [[buffer(2)]], constant uint& D [[buffer(3)]], \
                         uint i [[thread_position_in_grid]]) { \
  mod_gate<T>(x, other, gate, D, i); \
} \
kernel void mod_gate_idx_##S(device T* x [[buffer(0)]], const device T* other [[buffer(1)]], \
                             const device float* gate [[buffer(2)]], const device int* idx [[buffer(3)]], \
                             constant uint& D [[buffer(4)]], uint i [[thread_position_in_grid]]) { \
  mod_gate_idx<T>(x, other, gate, idx, D, i); \
} \
H3NM_SET(S, T, r, true) \
H3NM_SET(S, T, n, false) \
/* out[r, c] = silu(x[r, c]) * x[r, F + c] */ \
kernel void swiglu_##S(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], constant uint& F [[buffer(2)]], \
                       uint i [[thread_position_in_grid]]) { \
  const ulong e = ulong(i) * 4, r = e / F, c = e % F; \
  const float4 g = float4(*(const device vec<T, 4>*)(x + r * 2 * F + c)); \
  *(device vec<T, 4>*)(out + e) = vec<T, 4>(g / (1.0f + exp(-g)) * float4(*(const device vec<T, 4>*)(x + r * 2 * F + F + c))); \
} \
/* swiglu one row per threadgroup, then the int8 quantization of it (rowq fallback for F > 16384) */ \
kernel void swiglu_q_##S(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], device char* q [[buffer(2)]], \
                         device float* qs [[buffer(3)]], constant uint& F [[buffer(4)]], constant uint& rotate [[buffer(5)]], \
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                         uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
                         uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[32]; \
  const ulong r = row; \
  for (uint c = tid * 4; c < F; c += nt * 4) { \
    const float4 g = float4(*(const device vec<T, 4>*)(x + r * 2 * F + c)); \
    *(device vec<T, 4>*)(out + r * F + c) = vec<T, 4>(g / (1.0f + exp(-g)) * float4(*(const device vec<T, 4>*)(x + r * 2 * F + F + c))); \
  } \
  rowq<T>(out + r * F, q + r * F, qs + row, F, rotate, sg, nt / 32, lane, red); \
} \
SWIGLU1P_PAIR(S, T, r, true) \
SWIGLU1P_PAIR(S, T, n, false)
KERNELS(bf16, bfloat)
KERNELS(f16, half)
"""

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}


def _fn(name, dtype):
    return getattr(_lib, f"{name}_{_SUFFIX[dtype]}")


def _ready():
    from . import _caps
    r = _caps._kernel_ready.get("minimax_h3")
    if r is True:
        return True
    if r is False:
        return False
    return _caps.kernel_ready("minimax_h3", _verify)


def _rope_eligible(q, k, freqs_cis, q_scale, k_scale, rot_dim):
    if not (q.device.type == "mps" and k.device == q.device and freqs_cis.device == q.device
            and q.dtype in _SUFFIX and k.dtype == q.dtype and freqs_cis.dtype == q.dtype):
        return False
    D = q.shape[-1]
    half = rot_dim // 2
    E = D // 32
    return (q.dim() == 4 and D in (64, 128) and k.shape == q.shape and q.stride() == k.stride() and q.stride(-1) == 1
            and all(st % E == 0 for st in q.stride()[:3]) and half % E == 0 and 0 < rot_dim <= D
            and freqs_cis.is_contiguous() and freqs_cis.numel() in (q.shape[1] * half * 4, q.numel() // D * half * 4 // q.shape[2])
            and freqs_cis.shape[-3] == half
            and q_scale.numel() == D and k_scale.numel() == D and q.numel() > 0)


def _rms_rope_split_half_(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    """comfy_kitchen.rms_rope_split_half_ on MPS: q/k [B, S, H, D] strided views (e.g. of a qkv buffer)."""
    k_scale = q_scale if k_scale is None else k_scale
    rot = rot_dim or q.shape[-1]
    if training(q, k, q_scale, k_scale) or not (_rope_eligible(q, k, freqs_cis, q_scale, k_scale, rot) and _ready()):
        return _orig["rms_rope_split_half_"](q, k, freqs_cis, q_scale, k_scale, epsilon=epsilon, rot_dim=rot_dim)
    B, S, H, D = q.shape
    rows = B * S * H
    qw, kw = (w.to(device=q.device, dtype=torch.float32).contiguous() for w in (q_scale, k_scale))
    fbs = 0 if freqs_cis.numel() == S * (rot // 2) * 4 else S * (rot // 2) * 4
    _fn("rms_rope", q.dtype)(q, k, freqs_cis, qw, kw, S, H, [*q.stride()[:3], fbs], rot // 2, float(epsilon), rows, D,
                             threads=(2 * rows * 32, 1, 1), group_size=(256, 1, 1))
    return q, k


def _mod_scale_shift(h, shift, scale, segments):
    """Stock _mod_scale_shift on the shader. A segment's mod row is an int, or (masked denoise)
    a per-token LongTensor of rows, gathered in the kernel; anything else runs that one
    segment the stock way, so one odd segment no longer sends every segment to stock."""
    D = h.shape[-1]
    if not (h.device.type == "mps" and h.dtype in _SUFFIX and h.is_contiguous() and D % 4 == 0
            and h.numel() > 0 and scale.dim() == 2 and shift.dim() == 2
            and scale.shape[-1] == D and shift.shape[-1] == D and not training(h, shift, scale) and _ready()):
        return _orig["_mod_scale_shift"](h, shift, scale, segments)
    # the tables are a few rows (timesteps x modalities): one fp32 copy per call, sliced per segment
    sc = scale.to(device=h.device, dtype=torch.float32).contiguous()
    sh = shift.to(device=h.device, dtype=torch.float32).contiguous()
    rows = h.view(-1, D)
    nrows, nmod = rows.shape[0], sc.shape[0]
    for a, b, row in segments:
        if b <= a:
            continue
        if a < 0 or b > nrows:
            _orig["_mod_scale_shift"](h, shift, scale, [(a, b, row)])
            continue
        if isinstance(row, int) and not isinstance(row, bool) and -nmod <= row < nmod:
            r_idx = row if row >= 0 else nmod + row
            _fn("mod_scale_shift", h.dtype)(rows[a:b], sc[r_idx], sh[r_idx], D, threads=((b - a) * D // 4, 1, 1))
        elif (isinstance(row, torch.Tensor) and row.dim() == 1 and row.numel() == b - a
              and not row.is_floating_point()):
            idx = row.to(device=h.device, dtype=torch.int32).contiguous()
            _fn("mod_scale_shift_idx", h.dtype)(rows[a:b], sc, sh, idx, D, threads=((b - a) * D // 4, 1, 1))
        else:
            _orig["_mod_scale_shift"](h, shift, scale, [(a, b, row)])
    return h


def _mod_gate(x, gate, other, segments):
    """Stock _mod_gate (x[a:b] += other[a:b] * gate[row]) in one Metal pass per segment."""
    D = x.shape[-1]
    if not (x.device.type == "mps" and other.device == x.device
            and x.dtype in _SUFFIX and other.dtype == x.dtype
            and x.shape == other.shape and x.is_contiguous() and other.is_contiguous()
            and D % 4 == 0 and x.numel() > 0 and gate.dim() == 2 and gate.shape[-1] == D
            and not training(x, gate, other) and _ready()):
        return _orig["_mod_gate"](x, gate, other, segments)
    g = gate.to(device=x.device, dtype=torch.float32).contiguous()
    xr = x.view(-1, D)
    orr = other.view(-1, D)
    nrows, nmod = xr.shape[0], g.shape[0]
    for a, b, row in segments:
        if b <= a:
            continue
        if a < 0 or b > nrows:
            _orig["_mod_gate"](x, gate, other, [(a, b, row)])
            continue
        if isinstance(row, int) and not isinstance(row, bool) and -nmod <= row < nmod:
            r_idx = row if row >= 0 else nmod + row
            _fn("mod_gate", x.dtype)(xr[a:b], orr[a:b], g[r_idx], D, threads=((b - a) * D // 4, 1, 1))
        elif (isinstance(row, torch.Tensor) and row.dim() == 1 and row.numel() == b - a
              and not row.is_floating_point()):
            idx = row.to(device=x.device, dtype=torch.int32).contiguous()
            _fn("mod_gate_idx", x.dtype)(xr[a:b], orr[a:b], g, idx, D, threads=((b - a) * D // 4, 1, 1))
        else:
            _orig["_mod_gate"](x, gate, other, [(a, b, row)])
    return x


def _prep_norm_weight(w, x):
    if w.device == x.device and w.dtype == x.dtype:
        wc = w if w.is_contiguous() else w.contiguous()
        return wc, x, 0
    if w.device == x.device and w.dtype == torch.float32:
        wc = w if w.is_contiguous() else w.contiguous()
        return x, wc, 1
    return x, w.to(device=x.device, dtype=torch.float32).contiguous(), 1


def _norm_mod_seg_q_run(x, norm, shift, scale, segments, convrot):
    """Single-pass RMSNorm + segmented adaLN scale/shift + rotate/quantize -> (h, (convrot, q, qs))."""
    S, D = x.shape
    sc = scale.to(device=x.device, dtype=torch.float32).contiguous()
    sh = shift.to(device=x.device, dtype=torch.float32).contiguous()
    wt, wf, w_f32 = _prep_norm_weight(norm.weight, x)
    eps = float(torch.finfo(x.dtype).eps if norm.eps is None else norm.eps)
    out = torch.empty_like(x)
    q = torch.empty(S, D, device=x.device, dtype=torch.int8)
    qs = torch.empty(S, device=x.device, dtype=torch.float32)
    nsg = 8 if D <= 8192 else 16
    tail = f"{nsg}_{_SUFFIX[x.dtype]}_{'r' if convrot else 'n'}"
    k_int = getattr(_lib, f"norm_mod_seg_q_{tail}")
    k_idx = getattr(_lib, f"norm_mod_seg_idx_q_{tail}")
    nmod = sc.shape[0]
    for a, b, row in segments:
        if b <= a:
            continue
        seg_n = b - a
        if isinstance(row, int) and not isinstance(row, bool):
            r_idx = row if row >= 0 else nmod + row
            k_int(x[a:b], out[a:b], wt, wf, sc[r_idx], sh[r_idx], x, q[a:b], qs[a:b],
                  D, eps, w_f32, threads=(seg_n * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
        else:
            idx = row.to(device=x.device, dtype=torch.int32).contiguous()
            k_idx(x[a:b], out[a:b], wt, wf, sc, sh, idx, q[a:b], qs[a:b],
                  D, eps, w_f32, threads=(seg_n * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return out, (convrot, q, qs)


def _segments_cover(S, nmod, segments):
    covered = 0
    for a, b, row in segments:
        if b < a or a < 0 or b > S:
            return False
        if b == a:
            continue
        if isinstance(row, int) and not isinstance(row, bool):
            if not (-nmod <= row < nmod):
                return False
        elif not (isinstance(row, torch.Tensor) and row.dim() == 1 and row.numel() == b - a
                  and not row.is_floating_point()):
            return False
        covered += b - a
    return covered == S


def _norm_mod_seg_q(x, norm, shift, scale, segments, linear):
    """Fused norm + _mod_scale_shift (+ pre-quantize for an int8 downstream linear), else stock."""
    if (x.device.type == "mps" and x.dtype in _SUFFIX and x.dim() == 2 and x.is_contiguous()
            and x.numel() > 0 and x.shape[1] <= 16384 and x.shape[1] % 256 == 0
            and getattr(norm, "weight", None) is not None and norm.weight.numel() == x.shape[1]
            and not getattr(norm, "weight_function", None) and not getattr(norm, "bias_function", None)
            and scale.dim() == 2 and shift.dim() == 2
            and scale.shape[-1] == x.shape[1] and shift.shape[-1] == x.shape[1]
            and _segments_cover(x.shape[0], scale.shape[0], segments)
            and _ready() and _q_ok()):
        convrot = quant_target(x, linear)
        if convrot is not None:
            try:
                return _norm_mod_seg_q_run(x, norm, shift, scale, segments, convrot)
            except Exception as e:
                fused_failed("MiniMax H3 norm_mod_seg_q", e)
    return _mod_scale_shift(norm(x), shift, scale, segments), None


def _dit_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
    import comfy.model_management
    if comfy.model_management.in_training:
        return _orig["DiTBlock"](self, x, t_emb, mod_segments, rope_freqs,
                                 transformer_options=transformer_options, attention=attention)
    attention = self.attn if attention is None else attention
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    qkv_lin = getattr(attention, "qkv_proj", None)
    if qkv_lin is not None:
        h, q_msa = _norm_mod_seg_q(x, self.norm1, shift_msa, scale_msa, mod_segments, qkv_lin)
    else:
        h, q_msa = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments), None
    with shared_activation(h, q_msa):
        attn_out = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
    x = _mod_gate(x, gate_msa, attn_out, mod_segments)
    fc1_lin = getattr(self.mlp, "fc1", None)
    if fc1_lin is not None:
        h, q_mlp = _norm_mod_seg_q(x, self.norm2, shift_mlp, scale_mlp, mod_segments, fc1_lin)
    else:
        h, q_mlp = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments), None
    chunk_tokens = getattr(_hm, "MLP_CHUNK_TOKENS", None) if _hm is not None else None
    if chunk_tokens is None or h.shape[0] <= chunk_tokens:
        with shared_activation(h, q_mlp):
            mlp_out = self.mlp(h)
        return _mod_gate(x, gate_mlp, mlp_out, mod_segments)
    # As upstream (ComfyUI 0.48+): above MLP_CHUNK_TOKENS the MLP runs on each half of the
    # tokens in turn, which halves the [tokens, 2 * ffn] fc1 buffer. Rows are independent, so
    # each half takes its rows of the pre-quantized activation and the result is the same.
    halves = h.tensor_split(2)
    q_halves = ((None, None) if q_mlp is None
                else tuple((q_mlp[0], q, s) for q, s in zip(q_mlp[1].tensor_split(2), q_mlp[2].tensor_split(2))))
    for hs, qs in zip(halves, q_halves):
        with shared_activation(hs, qs):
            out = self.mlp(hs)
        hs.copy_(out)
        del out
    return _mod_gate(x, gate_mlp, h, mod_segments)


def _swiglu_q(x, linear):
    """(_swiglu(x), its int8 quantization for linear) for shared_activation, or None unless
    linear runs the int8 kernel and the shader takes x."""
    F = x.shape[-1] // 2
    if x.shape[-1] % 2 or not (x.device.type == "mps" and x.dtype in _SUFFIX and x.is_contiguous()):
        return None
    if not (_ready() and _q_ok()):
        return None
    convrot = quant_target(x[..., :F], linear)
    if convrot is None:
        return None
    try:
        return _swiglu_q_run(x, convrot, write_out=True)
    except Exception as e:
        fused_failed("MiniMax H3 SwiGLU", e)
        return None


def _swiglu_q_run(x, convrot, write_out):
    """(swiglu(x) or None, (convrot, q, scale)): single pass for F <= 16384, else swiglu + rowq."""
    F = x.shape[-1] // 2
    rows = x.numel() // (2 * F)
    q = torch.empty(rows, F, device=x.device, dtype=torch.int8)
    scale = torch.empty(rows, device=x.device)
    if F <= 16384:
        out = torch.empty(*x.shape[:-1], F, device=x.device, dtype=x.dtype) if write_out else x
        nsg = 8 if F <= 8192 else 16
        kname = f"swiglu_q1p_{nsg}_{_SUFFIX[x.dtype]}_{'r' if convrot else 'n'}_{'o' if write_out else 'n'}"
        getattr(_lib, kname)(x, out, q, scale, F, threads=(rows * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    else:
        out = torch.empty(*x.shape[:-1], F, device=x.device, dtype=x.dtype)
        nt = min(1024, max(32, F // 4 // 32 * 32))
        _fn("swiglu_q", x.dtype)(x, out, q, scale, F, int(convrot), threads=(rows * nt, 1, 1), group_size=(nt, 1, 1))
    return (out if write_out or F > 16384 else None), (convrot, q, scale)


def _q_ok():
    """No fused int8 failure this session and the swiglu_q self-check (run with the H3 one) passed."""
    from . import _caps
    return fused_ok() and _caps._kernel_ready.get("minimax_h3_q") is not False


def _mlp_forward(self, x):
    """fc2(swiglu(fc1(x))) with the swiglu shader quantizing for fc2 when that runs the int8
    kernel; otherwise the stock linear_input_act."""
    import comfy.ops
    if training(x):
        return _orig["MLP"](self, x)
    h = self.fc1(x)
    F = h.shape[-1] // 2
    if (h.shape[-1] % 2 == 0 and h.device.type == "mps" and h.dtype in _SUFFIX and h.is_contiguous()
            and F <= 16384 and F % 256 == 0):
        try:
            # _ready() first: it runs the self-checks _q_ok() reads
            direct = direct_int8_target(h[..., :F], self.fc2) if _ready() and _q_ok() else None
            if direct is not None:
                w, convrot = direct
                _, (_, q, scale) = _swiglu_q_run(h, convrot, write_out=False)
                return _int8_linear_from_q(q, scale, w._qdata, w._params.scale, self.fc2.bias, h.shape[:-1], h.dtype)
        except Exception as e:
            fused_failed("MiniMax H3 MLP", e)
    fused = _swiglu_q(h, self.fc2)
    if fused is None:
        return comfy.ops.linear_input_act(self.fc2, h, "swiglu")
    a, quantized = fused
    with shared_activation(a, quantized):
        return self.fc2(a)


def _swiglu(x):
    F = x.shape[-1] // 2
    if not (x.device.type == "mps" and x.dtype in _SUFFIX and x.is_contiguous() and F % 4 == 0
            and not training(x) and _ready()):
        return _orig["swiglu"](x)
    out = torch.empty(*x.shape[:-1], F, device=x.device, dtype=x.dtype)
    _fn("swiglu", x.dtype)(x, out, F, threads=(out.numel() // 4, 1, 1))
    return out


def _verify():
    global _lib
    try:
        _lib = torch.mps.compile_shader(_MSL)
    except Exception as e:
        print(f"{TAG} shader did not compile; using the stock H3 ops: {e!r}")
        return False
    import comfy.quant_ops
    g = torch.Generator().manual_seed(0)
    errs = []
    # q/k as strided views of a qkv buffer: H3's DiT (D 128, rot 96, [S, H*D] per projection)
    # and its VAE (D 64, rot 48, heads interleaved as [S, H, 3*D])
    for D, rot, interleaved in ((128, 96, False), (64, 48, True)):
        S_, H = 37, 4
        qkv = torch.randn(1, S_, 3 * H * D, generator=g).to(torch.bfloat16)
        ang = torch.rand(S_, rot // 2, generator=g) * 6
        f = torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], -1).reshape(1, S_, 1, rot // 2, 2, 2).to(torch.bfloat16)
        qw, kw = torch.randn(D, generator=g).to(torch.bfloat16), torch.randn(D, generator=g)

        def views(t):
            if interleaved:
                q, k, _ = t.view(1, S_, H, 3 * D).chunk(3, dim=-1)
                return q, k
            q, k, _ = t.split(H * D, dim=-1)
            return q.view(1, S_, H, D), k.view(1, S_, H, D)

        ref = qkv.clone()
        _orig["rms_rope_split_half_"](*views(ref), f, qw.float(), kw, epsilon=1e-5, rot_dim=rot)
        out = qkv.to("mps")
        q, k = views(out)
        rows = S_ * H
        _fn("rms_rope", torch.bfloat16)(q, k, f.to("mps"), qw.float().to("mps"), kw.to("mps"), S_, H, [*q.stride()[:3], 0],
                                        rot // 2, 1e-5, rows, D, threads=(2 * rows * 32, 1, 1), group_size=(256, 1, 1))
        errs.append(((out.cpu().float() - ref.float()).norm() / ref.float().norm()).item())
    h = torch.randn(30, 256, generator=g)
    sc, sh = torch.randn(3, 256, generator=g) * 0.1, torch.randn(3, 256, generator=g) * 0.1
    segs = [(0, 7, 1), (7, 30, 2)]
    want = _orig["_mod_scale_shift"](h.clone(), sh, sc, segs)
    got = h.to("mps", torch.bfloat16)
    for a, b, row in segs:
        _fn("mod_scale_shift", torch.bfloat16)(got[a:b], sc[row].to("mps"), sh[row].to("mps"), 256, threads=((b - a) * 64, 1, 1))
    errs.append(((got.cpu().float() - want).norm() / want.norm()).item())
    # per-token rows (masked denoise): the gather variant
    idx = torch.tensor([2, 0, 1] * 10)
    want = _orig["_mod_scale_shift"](h.clone(), sh, sc, [(0, 30, idx)])
    got = h.to("mps", torch.bfloat16)
    _fn("mod_scale_shift_idx", torch.bfloat16)(got, sc.to("mps"), sh.to("mps"), idx.to("mps", torch.int32), 256,
                                                threads=(30 * 64, 1, 1))
    errs.append(((got.cpu().float() - want).norm() / want.norm()).item())
    # _mod_gate (both int-row segments and per-token masked denoise)
    other = torch.randn(30, 256, generator=g)
    gt_ref_fn = _orig.get("_mod_gate")
    if gt_ref_fn is None:
        import comfy.ldm.minimax.model as hm
        gt_ref_fn = hm._mod_gate
    want_g = gt_ref_fn(h.clone(), sc, other, segs)
    got_g = h.to("mps", torch.bfloat16)
    oth_m = other.to("mps", torch.bfloat16)
    for a, b, row in segs:
        _fn("mod_gate", torch.bfloat16)(got_g[a:b], oth_m[a:b], sc[row].to("mps"), 256, threads=((b - a) * 64, 1, 1))
    errs.append(((got_g.cpu().float() - want_g).norm() / want_g.norm()).item())
    want_gi = gt_ref_fn(h.clone(), sc, other, [(0, 30, idx)])
    got_gi = h.to("mps", torch.bfloat16)
    _fn("mod_gate_idx", torch.bfloat16)(got_gi, oth_m, sc.to("mps"), idx.to("mps", torch.int32), 256, threads=(30 * 64, 1, 1))
    errs.append(((got_gi.cpu().float() - want_gi).norm() / want_gi.norm()).item())
    x = torch.randn(9, 2 * 64, generator=g)
    got = torch.empty(9, 64, device="mps", dtype=torch.bfloat16)
    _fn("swiglu", torch.bfloat16)(x.to("mps", torch.bfloat16), got, 64, threads=(9 * 16, 1, 1))
    want = _orig["swiglu"](x)
    errs.append(((got.cpu().float() - want).norm() / want.norm()).item())
    _verify_q(g)
    if not max(errs) < 0.01:
        print(f"{TAG} self-check mismatch (rel errs {[f'{e:.3g}' for e in errs]}); using the stock H3 ops.")
        return False
    return True


def _verify_q(g):
    """swiglu_q and norm_mod_seg_q: activations match reference and int8 (q, scale) is bit-equal to
    separate rotq on the written activation. A mismatch turns off only the pre-quantized paths."""
    from . import _caps
    from . import int8_linear_kernel_mps as I
    if not I._int8_ready():
        return
    ok = True
    try:
        for F in (256, 8448, 16640):
            x = (torch.randn(3, 2 * F, generator=g) * 2).to("mps", torch.bfloat16)
            plain = torch.empty(3, F, device="mps", dtype=torch.bfloat16)
            _fn("swiglu", torch.bfloat16)(x, plain, F, threads=(3 * F // 4, 1, 1))
            for rot in (True, False):
                out, (_, q, s) = _swiglu_q_run(x, rot, write_out=True)
                qr, sr = I._quantize_activation(plain, rot)
                ok &= torch.equal(out, plain) and torch.equal(q, qr) and torch.equal(s, sr)
                if F <= 16384:
                    _, (_, q2, s2) = _swiglu_q_run(x, rot, write_out=False)
                    ok &= torch.equal(q, q2) and torch.equal(s, s2)
        # Verify norm_mod_seg_q (both int-row and masked idx segments)
        D = 256
        norm = torch.nn.RMSNorm(D, eps=1e-6, device="mps", dtype=torch.bfloat16)
        norm.weight.data = (torch.randn(D, generator=g) * 0.5 + 1.0).to("mps", torch.bfloat16)
        xn = (torch.randn(10, D, generator=g) * 2).to("mps", torch.bfloat16)
        sc = (torch.randn(3, D, generator=g) * 0.2).to("mps")
        sh = (torch.randn(3, D, generator=g) * 0.2).to("mps")
        idx_t = torch.tensor([0, 2, 1, 0, 1], device="mps")
        segs = [(0, 5, 1), (5, 10, idx_t)]
        ref_n = _orig["_mod_scale_shift"](
            torch.nn.functional.rms_norm(xn.float(), (D,), norm.weight.float(), 1e-6).cpu(),
            sh.cpu(), sc.cpu(), [(0, 5, 1), (5, 10, idx_t.cpu())])
        for rot in (True, False):
            out, (_, q, s) = _norm_mod_seg_q_run(xn, norm, sh, sc, segs, rot)
            qr, sr = I._quantize_activation(out, rot)
            rel = ((out.cpu().float() - ref_n).norm() / ref_n.norm()).item()
            ok &= (rel < 0.01) and torch.equal(q, qr) and torch.equal(s, sr)
    except Exception as e:
        print(f"{TAG} swiglu_q/norm_mod_seg_q self-check raised ({e!r}).")
        ok = False
    if not ok:
        print(f"{TAG} swiglu_q/norm_mod_seg_q self-check mismatch; pre-quantized H3 paths disabled.")
        _caps.mark_kernel_failed("minimax_h3_q")


def install():
    global _installed
    if _installed or sys.platform != "darwin":
        return
    from . import _caps
    if not _caps.resolve("ASFP8_MINIMAX_H3_FUSED", default_on=True, cap=_caps.has_compile_shader):
        return
    try:
        import comfy.ldm.minimax.model as hm
        import comfy.ops
        import comfy.quant_ops
    except Exception:
        return
    global _hm
    _hm = hm
    ck = comfy.quant_ops.ck
    _orig["rms_rope_split_half_"] = ck.rms_rope_split_half_
    _orig["_mod_scale_shift"] = hm._mod_scale_shift
    _orig["_mod_gate"] = hm._mod_gate
    _orig["swiglu"] = comfy.ops.INPUT_ACT_EAGER["swiglu"]
    from . import _upstream
    from ._common import rebind_everywhere
    ck.rms_rope_split_half_ = _rms_rope_split_half_
    if _upstream.allow("comfy.ops:_swiglu_eager", _orig["swiglu"], TAG):
        comfy.ops.INPUT_ACT_EAGER["swiglu"] = _swiglu
    _orig["MLP"] = hm.MLP.forward
    if _upstream.allow("comfy.ldm.minimax.model:MLP.forward", hm.MLP.forward, TAG):
        hm.MLP.forward = _mlp_forward
    _orig["DiTBlock"] = hm.DiTBlock.forward
    if _upstream.allow("comfy.ldm.minimax.model:DiTBlock.forward", hm.DiTBlock.forward, TAG):
        hm.DiTBlock.forward = _dit_block_forward
    # block forwards (stock, and nodes that copy it such as KJ's MiniMaxLowVRAMAttention)
    # bind _mod_scale_shift / _mod_gate by name at import
    if _upstream.allow("comfy.ldm.minimax.model:_mod_scale_shift", _orig["_mod_scale_shift"], TAG):
        rebind_everywhere(_orig["_mod_scale_shift"], _mod_scale_shift)
    if _upstream.allow("comfy.ldm.minimax.model:_mod_gate", _orig["_mod_gate"], TAG):
        rebind_everywhere(_orig["_mod_gate"], _mod_gate)
    _installed = True
    print(f"{TAG} MiniMax H3 q/k norm+RoPE, DiTBlock norm+mod+quant, adaLN gate/modulate and SwiGLU fused on MPS "
          f"(self-check on first use).")
