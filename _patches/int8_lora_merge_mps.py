"""Patch: fast INT8 (ConvRot) LoRA weight merging and FWHT dequant/quant on MPS.

Merging even a small rank-4 LoRA into a 12B ConvRot INT8 model (like Krea 2, 256 layers)
on ComfyUI's stock path runs two dense 256x256 Hadamard matmuls per layer (~13 TFLOPs total),
materializes multiple 400 MB FP32 intermediates per layer (~750 GB total DRAM traffic), and
calls torch.rand() over 12.8B elements for stochastic rounding.

Two lossless optimizations eliminate this startup stall:
  1. Algebraic ConvRot-space LoRA merge in ModelPatcher.patch_weight_to_device (and
     StreamingEngine._apply_lora_if_needed): since ConvRot's Hadamard matrix H_256 is
     symmetric and involutory (H^T = H, H^2 = I),
       ((Q * s) @ H^T + sum_m c_m U_m D_m) @ H^T = Q * s + sum_m (c_m U_m) (D_m @ H^T).
     Rotating only the tiny [R, K] LoRA down matrices instead of the [N, K] weight skips
     both 12.8B Hadamard matmuls and removes base-weight round-trip quantization error,
     then a single-pass Metal shader fuses dequant + low-rank add + rowwise scale +
     stochastic rounding with zero [N, K] float intermediates.
  2. In-register FWHT Metal kernels for comfy_kitchen's dequantize_int8_convrot_weight*
     and quantize_int8_convrot_weight on MPS (used for non-plain adapters such as DoRA,
     LoHa, LoKr, or dense diff patches).

DEFAULT ON where compile_shader works; ASFP8_INT8_LORA_MERGE=off disables.
"""

from __future__ import annotations

import collections
import dataclasses
import sys

import torch

from . import _caps
from .int8_linear_kernel_mps import ROWQ_MSL

TAG = "[AppleSilicon-int8-Fast/int8_lora_merge]"

_installed = False
_lib = None
_orig_patch_weight = None
_hadamard_mps_cache: dict[int, torch.Tensor] = {}

_BACKUP_DIM = collections.namedtuple("Dimension", ["weight", "inplace_update"])

_DTYPE_SUFFIX = {
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
}

_DTYPE_CODE_TO_TORCH = {
    0: torch.float32,
    1: torch.float16,
    2: torch.bfloat16,
}

_MSL = r"""
#include <metal_stdlib>
using namespace metal;
""" + ROWQ_MSL + r"""

// Stateless counter-based uniform float in [0, 1) (exact 24-bit mantissa, unbiased).
inline float _lm_hash_u01(uint seed, ulong idx) {
  uint lo = uint(idx & 0xFFFFFFFFul);
  uint hi = uint(idx >> 32);
  uint h = seed ^ (lo * 0x9E3779B9u) ^ (hi * 0x85EBCA6Bu);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  h ^= h >> 16;
  return float(h >> 8) * 5.960464477539063e-08f;
}

inline char _lm_quant_elem(float v, float inv_s, uint seed, ulong idx) {
  float x = v * inv_s;
  float q = (seed != 0u) ? floor(x + _lm_hash_u01(seed, idx)) : rint(x);
  return char(clamp(q, -128.0f, 127.0f));
}

// Single-pass register-buffered low-rank INT8 merge:
//   w_new[row, c] = q_in[row, c] * old_scale * model_scale + sum_{r=0..R-1} u[row, r] * d_rot[r, c]
//   scale_out[row] = max(amax_row / 127.0f, 1e-30f)
//   q_out[row, c] = quant(w_new[row, c] / scale_out[row], seed)
// Covers K % 4 == 0 and K <= NSG * 32 * 4 * 8 (8192 for NSG=8, 16384 for NSG=16) with R <= 64.
template <int NSG>
inline void int8_lora_merge_1p_impl(
    const device char* q_in,
    const device float* old_scale,
    const device float* u_cat,
    const device float* d_rot,
    device char* q_out,
    device float* scale_out,
    uint K,
    uint R,
    uint per_row,
    float model_scale,
    uint seed,
    uint row,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* u_tg,
    threadgroup float* red) {
  constexpr uint NT = NSG * 32;
  for (uint r = tid; r < R; r += NT) {
    u_tg[r] = u_cat[ulong(row) * R + r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float old_s = (per_row ? old_scale[row] : old_scale[0]) * model_scale;
  const uint K4 = K >> 2;
  const device char4* qr = (const device char4*)(q_in + ulong(row) * K);
  device char4* qor = (device char4*)(q_out + ulong(row) * K);

  float4 buf[8];
  float amax = 0.0f;
  int cnt = 0;
  for (uint c4 = tid; c4 < K4; c4 += NT) {
    float4 acc = float4(qr[c4]) * old_s;
    for (uint r = 0; r < R; ++r) {
      const device float4* dr = (const device float4*)(d_rot + ulong(r) * K);
      acc = fma(u_tg[r], dr[c4], acc);
    }
    buf[cnt++] = acc;
    amax = max(amax, max(max(fabs(acc.x), fabs(acc.y)), max(fabs(acc.z), fabs(acc.w))));
  }

  amax = simd_max(amax);
  if (lane == 0) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = simd_max((lane < NSG) ? red[lane] : 0.0f);

  const float new_s = max(amax / 127.0f, 1e-30f);
  const float inv_s = 1.0f / new_s;
  if (tid == 0) scale_out[row] = new_s;

  cnt = 0;
  for (uint c4 = tid; c4 < K4; c4 += NT) {
    const float4 v = buf[cnt++];
    const ulong base = ulong(row) * K + ulong(c4) * 4ul;
    qor[c4] = char4(
        _lm_quant_elem(v.x, inv_s, seed, base),
        _lm_quant_elem(v.y, inv_s, seed, base + 1ul),
        _lm_quant_elem(v.z, inv_s, seed, base + 2ul),
        _lm_quant_elem(v.w, inv_s, seed, base + 3ul));
  }
}

kernel void int8_lora_merge_1p_8(
    const device char* q_in [[buffer(0)]],
    const device float* old_scale [[buffer(1)]],
    const device float* u_cat [[buffer(2)]],
    const device float* d_rot [[buffer(3)]],
    device char* q_out [[buffer(4)]],
    device float* scale_out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& R [[buffer(7)]],
    constant uint& per_row [[buffer(8)]],
    constant float& model_scale [[buffer(9)]],
    constant uint& seed [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float u_tg[64];
  threadgroup float red[8];
  int8_lora_merge_1p_impl<8>(q_in, old_scale, u_cat, d_rot, q_out, scale_out,
                             K, R, per_row, model_scale, seed, row, tid, sg, lane, u_tg, red);
}

kernel void int8_lora_merge_1p_16(
    const device char* q_in [[buffer(0)]],
    const device float* old_scale [[buffer(1)]],
    const device float* u_cat [[buffer(2)]],
    const device float* d_rot [[buffer(3)]],
    device char* q_out [[buffer(4)]],
    device float* scale_out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& R [[buffer(7)]],
    constant uint& per_row [[buffer(8)]],
    constant float& model_scale [[buffer(9)]],
    constant uint& seed [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float u_tg[64];
  threadgroup float red[16];
  int8_lora_merge_1p_impl<16>(q_in, old_scale, u_cat, d_rot, q_out, scale_out,
                              K, R, per_row, model_scale, seed, row, tid, sg, lane, u_tg, red);
}

// 2-pass fallback for arbitrary K (e.g. K > 16384 or K % 4 != 0) with R <= 64.
kernel void int8_lora_merge_2p(
    const device char* q_in [[buffer(0)]],
    const device float* old_scale [[buffer(1)]],
    const device float* u_cat [[buffer(2)]],
    const device float* d_rot [[buffer(3)]],
    device char* q_out [[buffer(4)]],
    device float* scale_out [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& R [[buffer(7)]],
    constant uint& per_row [[buffer(8)]],
    constant float& model_scale [[buffer(9)]],
    constant uint& seed [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NSG = 8;
  constexpr uint NT = NSG * 32;
  threadgroup float u_tg[64];
  threadgroup float red[NSG];
  for (uint r = tid; r < R; r += NT) {
    u_tg[r] = u_cat[ulong(row) * R + r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float old_s = (per_row ? old_scale[row] : old_scale[0]) * model_scale;
  const device char* qr = q_in + ulong(row) * K;
  device char* qor = q_out + ulong(row) * K;

  float amax = 0.0f;
  for (uint c = tid; c < K; c += NT) {
    float acc = float(qr[c]) * old_s;
    for (uint r = 0; r < R; ++r) {
      acc = fma(u_tg[r], d_rot[ulong(r) * K + c], acc);
    }
    amax = max(amax, fabs(acc));
  }

  amax = simd_max(amax);
  if (lane == 0) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = simd_max((lane < NSG) ? red[lane] : 0.0f);

  const float new_s = max(amax / 127.0f, 1e-30f);
  const float inv_s = 1.0f / new_s;
  if (tid == 0) scale_out[row] = new_s;

  for (uint c = tid; c < K; c += NT) {
    float acc = float(qr[c]) * old_s;
    for (uint r = 0; r < R; ++r) {
      acc = fma(u_tg[r], d_rot[ulong(r) * K + c], acc);
    }
    qor[c] = _lm_quant_elem(acc, inv_s, seed, ulong(row) * K + ulong(c));
  }
}

// High-rank fallback (R > 64): fuse q_in * old_scale * model_scale + delta[row, c] -> rowwise int8.
template <typename T>
inline void int8_add_delta_2p_impl(
    const device char* q_in,
    const device float* old_scale,
    const device T* delta,
    device char* q_out,
    device float* scale_out,
    uint K,
    uint per_row,
    float model_scale,
    uint seed,
    uint row,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* red) {
  constexpr uint NSG = 8;
  constexpr uint NT = NSG * 32;
  const float old_s = (per_row ? old_scale[row] : old_scale[0]) * model_scale;
  const device char* qr = q_in + ulong(row) * K;
  const device T* dr = delta + ulong(row) * K;
  device char* qor = q_out + ulong(row) * K;

  float amax = 0.0f;
  for (uint c = tid; c < K; c += NT) {
    float acc = fma(float(qr[c]), old_s, float(dr[c]));
    amax = max(amax, fabs(acc));
  }

  amax = simd_max(amax);
  if (lane == 0) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = simd_max((lane < NSG) ? red[lane] : 0.0f);

  const float new_s = max(amax / 127.0f, 1e-30f);
  const float inv_s = 1.0f / new_s;
  if (tid == 0) scale_out[row] = new_s;

  for (uint c = tid; c < K; c += NT) {
    float acc = fma(float(qr[c]), old_s, float(dr[c]));
    qor[c] = _lm_quant_elem(acc, inv_s, seed, ulong(row) * K + ulong(c));
  }
}

#define ADD_DELTA_K(S, T) \
kernel void int8_add_delta_##S( \
    const device char* q_in [[buffer(0)]], const device float* old_scale [[buffer(1)]], \
    const device T* delta [[buffer(2)]], device char* q_out [[buffer(3)]], \
    device float* scale_out [[buffer(4)]], constant uint& K [[buffer(5)]], \
    constant uint& per_row [[buffer(6)]], constant float& model_scale [[buffer(7)]], \
    constant uint& seed [[buffer(8)]], uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[8]; \
  int8_add_delta_2p_impl<T>(q_in, old_scale, delta, q_out, scale_out, K, per_row, model_scale, seed, row, tid, sg, lane, red); \
}
ADD_DELTA_K(f32, float)
ADD_DELTA_K(f16, half)
ADD_DELTA_K(bf16, bfloat)

// In-register FWHT ConvRot dequantize: 1 simdgroup per 256-element group (8 simdgroups / TG).
template <typename T>
inline void dequant_convrot_impl(
    const device char* q,
    const device float* scale,
    device T* out,
    uint K,
    uint total_groups,
    uint per_row,
    uint tgid,
    uint sg,
    uint lane) {
  const uint g = tgid * 8u + sg;
  if (g >= total_groups) return;
  const uint ng = K >> 8;
  const uint row = g / ng;
  const uint gi = g - row * ng;
  const float s = per_row ? scale[row] : scale[0];
  const ulong off = ulong(row) * K + (ulong(gi) << 8) + ulong(lane) * 8ul;
  const device char4* qp = (const device char4*)(q + off);
  const float4 a = float4(qp[0]) * s;
  const float4 b = float4(qp[1]) * s;
  float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  hadamard256(v);
  device vec<T, 4>* op = (device vec<T, 4>*)(out + off);
  op[0] = vec<T, 4>(T(v[0]), T(v[1]), T(v[2]), T(v[3]));
  op[1] = vec<T, 4>(T(v[4]), T(v[5]), T(v[6]), T(v[7]));
}

#define DEQUANT_CR_K(S, T) \
kernel void dequant_convrot_##S( \
    const device char* q [[buffer(0)]], const device float* scale [[buffer(1)]], \
    device T* out [[buffer(2)]], constant uint& K [[buffer(3)]], \
    constant uint& total_groups [[buffer(4)]], constant uint& per_row [[buffer(5)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  dequant_convrot_impl<T>(q, scale, out, K, total_groups, per_row, tgid, sg, lane); \
}
DEQUANT_CR_K(f32, float)
DEQUANT_CR_K(f16, half)
DEQUANT_CR_K(bf16, bfloat)

// Single-pass register-buffered FWHT ConvRot weight quantize with optional stochastic rounding.
template <typename T, int NSG, int MAXG>
inline void quant_convrot_1p_impl(
    const device T* x,
    device char* q,
    device float* scale,
    uint K,
    uint seed,
    uint row,
    uint sg,
    uint lane,
    threadgroup float* red) {
  const device T* xr = x + ulong(row) * K;
  device char* qr = q + ulong(row) * K;
  const uint ng = K >> 8;
  float buf[MAXG][8];
  float amax = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    load_group_unscaled<T, true>(xr + (gi << 8), lane, buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  amax = simd_max(amax);
  if (lane == 0) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = simd_max((lane < NSG) ? red[lane] : 0.0f);

  const float s = max(amax * 0.0625f / 127.0f, 1e-30f);
  const float inv = 0.0625f / s;
  if (sg == 0 && lane == 0) scale[row] = s;

  cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const ulong col_off = (ulong(gi) << 8) + ulong(lane) * 8ul;
    const ulong base = ulong(row) * K + col_off;
    device char4* qv = (device char4*)(qr + col_off);
    qv[0] = char4(
        _lm_quant_elem(buf[cnt][0], inv, seed, base),
        _lm_quant_elem(buf[cnt][1], inv, seed, base + 1ul),
        _lm_quant_elem(buf[cnt][2], inv, seed, base + 2ul),
        _lm_quant_elem(buf[cnt][3], inv, seed, base + 3ul));
    qv[1] = char4(
        _lm_quant_elem(buf[cnt][4], inv, seed, base + 4ul),
        _lm_quant_elem(buf[cnt][5], inv, seed, base + 5ul),
        _lm_quant_elem(buf[cnt][6], inv, seed, base + 6ul),
        _lm_quant_elem(buf[cnt][7], inv, seed, base + 7ul));
    ++cnt;
  }
}

// 2-pass FWHT ConvRot weight quantize fallback for K > 16384.
template <typename T>
inline void quant_convrot_2p_impl(
    const device T* x,
    device char* q,
    device float* scale,
    uint K,
    uint seed,
    uint row,
    uint sg,
    uint lane,
    threadgroup float* red) {
  constexpr uint NSG = 8;
  const device T* xr = x + ulong(row) * K;
  device char* qr = q + ulong(row) * K;
  const uint ng = K >> 8;
  float v[8];
  float amax = 0.0f;
  for (uint gi = sg; gi < ng; gi += NSG) {
    load_group_unscaled<T, true>(xr + (gi << 8), lane, v);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(v[j]));
  }
  amax = simd_max(amax);
  if (lane == 0) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = simd_max((lane < NSG) ? red[lane] : 0.0f);

  const float s = max(amax * 0.0625f / 127.0f, 1e-30f);
  const float inv = 0.0625f / s;
  if (sg == 0 && lane == 0) scale[row] = s;

  for (uint gi = sg; gi < ng; gi += NSG) {
    load_group_unscaled<T, true>(xr + (gi << 8), lane, v);
    const ulong col_off = (ulong(gi) << 8) + ulong(lane) * 8ul;
    const ulong base = ulong(row) * K + col_off;
    device char4* qv = (device char4*)(qr + col_off);
    qv[0] = char4(
        _lm_quant_elem(v[0], inv, seed, base),
        _lm_quant_elem(v[1], inv, seed, base + 1ul),
        _lm_quant_elem(v[2], inv, seed, base + 2ul),
        _lm_quant_elem(v[3], inv, seed, base + 3ul));
    qv[1] = char4(
        _lm_quant_elem(v[4], inv, seed, base + 4ul),
        _lm_quant_elem(v[5], inv, seed, base + 5ul),
        _lm_quant_elem(v[6], inv, seed, base + 6ul),
        _lm_quant_elem(v[7], inv, seed, base + 7ul));
  }
}

#define QUANT_CR_ONE(S, T, NSG, MAXG) \
kernel void quant_convrot_1p_##NSG##_##S( \
    const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
    constant uint& K [[buffer(3)]], constant uint& seed [[buffer(4)]], \
    uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSG]; \
  quant_convrot_1p_impl<T, NSG, MAXG>(x, q, scale, K, seed, row, sg, lane, red); \
}
#define QUANT_CR_ALL(S, T) \
QUANT_CR_ONE(S, T, 8, 4) \
QUANT_CR_ONE(S, T, 16, 4) \
kernel void quant_convrot_2p_##S( \
    const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
    constant uint& K [[buffer(3)]], constant uint& seed [[buffer(4)]], \
    uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[8]; \
  quant_convrot_2p_impl<T>(x, q, scale, K, seed, row, sg, lane, red); \
}
QUANT_CR_ALL(f32, float)
QUANT_CR_ALL(f16, half)
QUANT_CR_ALL(bf16, bfloat)
"""


def _norm_seed(seed: int | None) -> int:
    """Map an arbitrary ComfyUI seed (0 or CRC32) to a non-negative 31-bit uint for Metal."""
    if seed is None or seed <= 0:
        return 0
    s = int(seed) & 0x7FFFFFFF
    return s if s != 0 else 1


def _get_hadamard_mps(group_size: int, device: torch.device) -> torch.Tensor:
    h = _hadamard_mps_cache.get(group_size)
    if h is None or h.device != device:
        from comfy_kitchen.tensor.int8_utils import _build_hadamard
        h = _build_hadamard(group_size, device=device, dtype=torch.float32).contiguous()
        _hadamard_mps_cache[group_size] = h
    return h


def _run_lora_merge_kernel(
    q_in: torch.Tensor,
    old_scale: torch.Tensor,
    u_cat: torch.Tensor,
    d_rot: torch.Tensor,
    model_scale: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, K = q_in.shape
    R = d_rot.shape[0]
    q_in_c = q_in.contiguous()
    os_c = old_scale.to(device=q_in_c.device, dtype=torch.float32).reshape(-1).contiguous()
    per_row = 1 if os_c.numel() == N else 0
    q_out = torch.empty((N, K), device=q_in_c.device, dtype=torch.int8)
    scale_out = torch.empty((N, 1), device=q_in_c.device, dtype=torch.float32)
    s_u32 = _norm_seed(seed)

    if R <= 64:
        u_c = u_cat.contiguous()
        d_c = d_rot.contiguous()
        if K % 4 == 0 and K <= 8192:
            _lib.int8_lora_merge_1p_8(
                q_in_c, os_c, u_c, d_c, q_out, scale_out,
                K, R, per_row, float(model_scale), s_u32,
                threads=(N * 256, 1, 1), group_size=(256, 1, 1),
            )
        elif K % 4 == 0 and K <= 16384:
            _lib.int8_lora_merge_1p_16(
                q_in_c, os_c, u_c, d_c, q_out, scale_out,
                K, R, per_row, float(model_scale), s_u32,
                threads=(N * 512, 1, 1), group_size=(512, 1, 1),
            )
        else:
            _lib.int8_lora_merge_2p(
                q_in_c, os_c, u_c, d_c, q_out, scale_out,
                K, R, per_row, float(model_scale), s_u32,
                threads=(N * 256, 1, 1), group_size=(256, 1, 1),
            )
    else:
        # High stacked rank (R > 64): row-chunked exact FP32 MPS GEMM (<= 16 MiB transient delta)
        # followed by fused int8_add_delta_f32 quantization.
        chunk_rows = max(1, min(N, (16 * 1024 * 1024) // max(1, K * 4)))
        for row0 in range(0, N, chunk_rows):
            row1 = min(N, row0 + chunk_rows)
            cn = row1 - row0
            delta = torch.mm(u_cat[row0:row1], d_rot).contiguous()
            s_slice = os_c[row0:row1] if per_row else os_c
            # Adjust per-element hash seed offset by row0 so stochastic rounding stays independent across chunks.
            chunk_seed = _norm_seed((s_u32 ^ (row0 * 0x9E3779B9)) if s_u32 else 0)
            _lib.int8_add_delta_f32(
                q_in_c[row0:row1], s_slice, delta, q_out[row0:row1], scale_out[row0:row1],
                K, per_row, float(model_scale), chunk_seed,
                threads=(cn * 256, 1, 1), group_size=(256, 1, 1),
            )
    return q_out, scale_out


def _run_dequant_convrot_mps(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    orig_shape = q.shape
    K = orig_shape[-1]
    rows = q.numel() // K
    q_c = q.reshape(rows, K).contiguous()
    s_c = scale.to(device=q.device, dtype=torch.float32).reshape(-1).contiguous()
    per_row = 1 if s_c.numel() == rows else 0
    out = torch.empty((rows, K), device=q.device, dtype=out_dtype)
    total_groups = rows * (K >> 8)
    num_tgs = (total_groups + 7) // 8
    getattr(_lib, "dequant_convrot_" + _DTYPE_SUFFIX[out_dtype])(
        q_c, s_c, out, K, total_groups, per_row,
        threads=(num_tgs * 256, 1, 1), group_size=(256, 1, 1),
    )
    return out.reshape(orig_shape)


def _run_quant_convrot_mps(weight: torch.Tensor, stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = weight.shape
    K = orig_shape[-1]
    rows = weight.numel() // K
    w_c = weight.reshape(rows, K).contiguous()
    q_out = torch.empty((rows, K), device=weight.device, dtype=torch.int8)
    scale_out = torch.empty((rows, 1), device=weight.device, dtype=torch.float32)
    s_u32 = _norm_seed(stochastic_rounding)
    suf = _DTYPE_SUFFIX[weight.dtype]
    if K <= 8192:
        getattr(_lib, f"quant_convrot_1p_8_{suf}")(
            w_c, q_out, scale_out, K, s_u32,
            threads=(rows * 256, 1, 1), group_size=(256, 1, 1),
        )
    elif K <= 16384:
        getattr(_lib, f"quant_convrot_1p_16_{suf}")(
            w_c, q_out, scale_out, K, s_u32,
            threads=(rows * 512, 1, 1), group_size=(512, 1, 1),
        )
    else:
        getattr(_lib, f"quant_convrot_2p_{suf}")(
            w_c, q_out, scale_out, K, s_u32,
            threads=(rows * 256, 1, 1), group_size=(256, 1, 1),
        )
    return q_out.reshape(orig_shape), scale_out.reshape(*orig_shape[:-1], 1)


def _verify() -> bool:
    global _lib
    try:
        _lib = torch.mps.compile_shader(_MSL)
    except Exception as e:
        print(f"{TAG} shader did not compile; using stock INT8 LoRA merge path: {e!r}")
        return False

    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

    g = torch.Generator().manual_seed(42)
    H = _build_hadamard(256, device="cpu", dtype=torch.float32)
    dev = torch.device("mps")

    # 1. Verify low-rank ConvRot merge (1p_8, 1p_16, 2p, high-rank add_delta, deterministic + stochastic).
    for N, K, R, convrot in ((64, 512, 4, True), (32, 8448, 8, True), (32, 516, 4, False), (32, 512, 72, True)):
        q = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
        s = (torch.rand(N, 1, generator=g) * 0.04 + 1e-3).float()
        u = (torch.randn(N, R, generator=g) * 0.05).float()
        d = (torch.randn(R, K, generator=g) * 0.05).float()
        ms = 0.85

        if convrot:
            w_base = _rotate_weight(q.float() * s, H, 256) * ms
            w_ref_rot = _rotate_weight(w_base + u @ d, H, 256)
            d_rot = _rotate_weight(d, H, 256)
        else:
            w_ref_rot = (q.float() * s) * ms + u @ d
            d_rot = d

        ref_scale = (w_ref_rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
        ref_q = (w_ref_rot / ref_scale).round().clamp(-128.0, 127.0).to(torch.int8)

        q_out, s_out = _run_lora_merge_kernel(
            q.to(dev), s.to(dev), u.to(dev), d_rot.to(dev), model_scale=ms, seed=0
        )
        q_cpu, s_cpu = q_out.cpu(), s_out.cpu()
        s_err = ((s_cpu - ref_scale).abs() / ref_scale).max().item()
        dq = (q_cpu.int() - ref_q.int()).abs().max().item()
        if s_err > 1e-4 or dq > 1:
            print(f"{TAG} merge self-check mismatch at {(N, K, R, convrot)} (s_err={s_err:.3g}, dq={dq}).")
            return False

        # Stochastic rounding check: bounded within 1 LSB of round-to-nearest and unbiased mean.
        q_sr, s_sr = _run_lora_merge_kernel(
            q.to(dev), s.to(dev), u.to(dev), d_rot.to(dev), model_scale=ms, seed=12345
        )
        dq_sr = (q_sr.cpu().int() - ref_q.int()).abs().max().item()
        sr_recon = q_sr.cpu().float() * s_sr.cpu()
        rel_sr = ((sr_recon - w_ref_rot).norm() / w_ref_rot.norm()).item()
        if dq_sr > 1 or rel_sr > 0.02:
            print(f"{TAG} stochastic merge self-check mismatch at {(N, K, R, convrot)} (dq={dq_sr}, rel={rel_sr:.3g}).")
            return False

    # 2. Verify FWHT ConvRot dequant and quant against comfy_kitchen reference.
    for N, K in ((64, 512), (16, 8448)):
        q = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
        s = (torch.rand(N, 1, generator=g) * 0.04 + 1e-3).float()
        ref_dq = _rotate_weight(q.float() * s, H, 256)
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            got_dq = _run_dequant_convrot_mps(q.to(dev), s.to(dev), dt).cpu().float()
            rel = ((got_dq - ref_dq).norm() / ref_dq.norm()).item()
            if rel > (1e-4 if dt == torch.float32 else 0.01):
                print(f"{TAG} dequant_convrot self-check mismatch at {(N, K, dt)} (rel={rel:.3g}).")
                return False

            w_in = ref_dq.to(dt)
            ref_rot = _rotate_weight(w_in.float(), H, 256)
            ref_s = (ref_rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
            ref_q = (ref_rot / ref_s).round().clamp(-128.0, 127.0).to(torch.int8)
            got_q, got_s = _run_quant_convrot_mps(w_in.to(dev), stochastic_rounding=0)
            s_err = ((got_s.cpu() - ref_s).abs() / ref_s).max().item()
            dq = (got_q.cpu().int() - ref_q.int()).abs().max().item()
            if s_err > 1e-3 or dq > 1:
                print(f"{TAG} quant_convrot self-check mismatch at {(N, K, dt)} (s_err={s_err:.3g}, dq={dq}).")
                return False

    return True


def _ready() -> bool:
    if not _installed:
        return False
    r = _caps._kernel_ready.get("int8_lora_merge")
    if r is True:
        return True
    if r is False:
        return False
    return _caps.kernel_ready("int8_lora_merge", _verify)


def _extract_plain_merge_loras(
    patches: list,
    out_f: int,
    in_f: int,
) -> tuple[float, list[tuple[torch.Tensor, torch.Tensor, float]]] | None:
    """Return ``(model_scale, [(up, down, eff_scale), ...])`` when *patches* are all plain 2D
    additive ``LoRAAdapter`` entries compatible with algebraic ConvRot-space merging.
    Returns ``None`` if any patch is non-plain (DoRA, LoHa, LoKr, mid, reshape, offset, function).
    """
    if not patches:
        return None
    try:
        from comfy.weight_adapter.lora import LoRAAdapter
    except Exception:
        return None

    model_scale = 1.0
    entries: list[list] = []  # [up, down, eff_scale]
    for p in patches:
        if not isinstance(p, (list, tuple)) or len(p) < 5:
            return None
        strength, v, strength_model, offset, function = p[0], p[1], p[2], p[3], p[4]
        if offset is not None or function is not None:
            return None
        if type(v) is not LoRAAdapter or getattr(v, "is_conv", False):
            return None
        w = getattr(v, "weights", None)
        if not isinstance(w, (list, tuple)) or len(w) < 6:
            return None
        up, down, alpha, mid, dora_scale, reshape = w[0], w[1], w[2], w[3], w[4], w[5]
        if mid is not None or dora_scale is not None or reshape is not None:
            return None
        if not (torch.is_tensor(up) and torch.is_tensor(down)):
            return None
        if up.ndim != 2 or down.ndim != 2:
            return None
        if up.shape[0] != out_f or down.shape[1] != in_f or up.shape[1] != down.shape[0]:
            return None
        rank = down.shape[0]
        if rank <= 0:
            return None

        sm = float(strength_model)
        if sm != 1.0:
            model_scale *= sm
            for e in entries:
                e[2] *= sm

        eff_alpha = (float(alpha) / rank) if alpha is not None else 1.0
        eff_scale = float(strength) * eff_alpha
        if eff_scale != 0.0:
            entries.append([up, down, eff_scale])

    return model_scale, [(e[0], e[1], e[2]) for e in entries]


def try_fast_int8_lora_merge(
    weight,
    patches: list,
    key: str,
    device_to: torch.device | None,
    seed: int = 0,
):
    """Merge plain 2D ``LoRAAdapter`` patches directly into a ``TensorWiseINT8Layout``
    ``QuantizedTensor`` on MPS in rotated ConvRot space.

    Returns the new ``QuantizedTensor`` on *device_to* (same layout, ``convrot``, and
    ``orig_dtype``), or ``None`` if this patch/weight should take ComfyUI's general path.
    """
    from comfy.quant_ops import QuantizedTensor

    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return None
    params = weight._params
    if (
        not getattr(params, "is_weight", True)
        or getattr(params, "transposed", False)
        or getattr(params, "tiled", False)
    ):
        return None

    qdata = weight._qdata
    if qdata.ndim != 2 or qdata.dtype != torch.int8 or qdata.numel() == 0:
        return None
    out_f, in_f = qdata.shape

    convrot = bool(getattr(params, "convrot", False))
    group_size = int(getattr(params, "convrot_groupsize", 256))
    if convrot and (group_size != 256 or in_f % 256 != 0):
        return None

    scale = params.scale
    per_channel = bool(convrot or scale.dim() > 0)
    if not per_channel:
        return None
    if scale.numel() not in (1, out_f):
        return None

    target_dev = torch.device(device_to) if device_to is not None else qdata.device
    if target_dev.type != "mps":
        return None

    parsed = _extract_plain_merge_loras(patches, out_f, in_f)
    if parsed is None:
        return None
    model_scale, loras = parsed

    # Fast no-op when all LoRA strengths are 0 and model_scale == 1.0
    if not loras and model_scale == 1.0:
        if qdata.device == target_dev and scale.device == target_dev:
            new_q = qdata.clone()
            new_s = scale.clone()
        else:
            new_q = qdata.to(device=target_dev)
            new_s = scale.to(device=target_dev)
        new_params = dataclasses.replace(params, scale=new_s)
        return QuantizedTensor(new_q, weight._layout_cls, new_params)

    if not _ready():
        return None

    # Build stacked U_cat [N, R] and rotated D_rot [R, K] in FP32 on MPS.
    if loras:
        u_parts = []
        d_parts = []
        for up, down, eff_scale in loras:
            u_parts.append(up.detach().to(device=target_dev, dtype=torch.float32) * eff_scale)
            d_parts.append(down.detach().to(device=target_dev, dtype=torch.float32))
        u_cat = u_parts[0] if len(u_parts) == 1 else torch.cat(u_parts, dim=1)
        d_cat = d_parts[0] if len(d_parts) == 1 else torch.cat(d_parts, dim=0)
        if convrot:
            h_mps = _get_hadamard_mps(256, target_dev)
            r_tot = d_cat.shape[0]
            d_rot = torch.matmul(d_cat.reshape(r_tot, in_f // 256, 256), h_mps).reshape(r_tot, in_f)
        else:
            d_rot = d_cat
    else:
        # Only model_scale != 1.0: pass zero rank-1 dummy (trivial scale rescaling).
        u_cat = torch.zeros((out_f, 1), device=target_dev, dtype=torch.float32)
        d_rot = torch.zeros((1, in_f), device=target_dev, dtype=torch.float32)

    q_dev = qdata if qdata.device == target_dev else qdata.to(device=target_dev)
    s_dev = scale if scale.device == target_dev else scale.to(device=target_dev)

    q_out, scale_out = _run_lora_merge_kernel(
        q_dev, s_dev, u_cat, d_rot, model_scale=model_scale, seed=seed
    )
    new_params = dataclasses.replace(params, scale=scale_out)
    return QuantizedTensor(q_out, weight._layout_cls, new_params)


def install():
    global _installed, _orig_patch_weight
    if _installed or sys.platform != "darwin":
        return
    if not _caps.resolve("ASFP8_INT8_LORA_MERGE", default_on=True, cap=_caps.shader_gate):
        return
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return

    patched_parts = []

    # 1. Patch ModelPatcher.patch_weight_to_device for algebraic ConvRot-space LoRA merging.
    try:
        import comfy.model_patcher as mp
        import comfy.utils
        from . import _upstream

        orig = mp.ModelPatcher.patch_weight_to_device
        if _upstream.allow("comfy.model_patcher:ModelPatcher.patch_weight_to_device", orig, TAG):
            _orig_patch_weight = orig

            def patch_weight_to_device(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
                if (
                    key in self.patches
                    and not inplace_update
                    and not self.weight_inplace_update
                    and isinstance(key, str)
                    and key.endswith(".weight")
                ):
                    try:
                        weight, set_func, _convert_func = mp.get_key_weight(self.model, key)
                        if set_func is not None:
                            op = getattr(set_func, "__self__", None)
                            if (
                                op is not None
                                and getattr(op, "layout_type", None) == "TensorWiseINT8Layout"
                                and getattr(op, "weight", None) is weight
                            ):
                                seed = comfy.utils.string_to_seed(key)
                                merged = try_fast_int8_lora_merge(weight, self.patches[key], key, device_to, seed=seed)
                                if merged is not None:
                                    if return_weight:
                                        return merged
                                    if key not in self.backup:
                                        self.backup[key] = _BACKUP_DIM(
                                            weight.to(device=self.offload_device, copy=False),
                                            False,
                                        )
                                    op.weight = torch.nn.Parameter(merged, requires_grad=False)
                                    return None
                    except Exception as e:
                        print(f"{TAG} fast INT8 LoRA merge failed on {key} ({e!r}); falling back to stock path.")
                return orig(self, key, device_to=device_to, inplace_update=inplace_update, return_weight=return_weight, force_cast=force_cast)

            mp.ModelPatcher.patch_weight_to_device = patch_weight_to_device
            patched_parts.append("ModelPatcher.patch_weight_to_device")
    except Exception as e:
        print(f"{TAG} could not hook ModelPatcher.patch_weight_to_device: {e!r}")

    # 2. Patch comfy_kitchen eager ConvRot dequant/quant for fast MPS FWHT fallback (DoRA/LoHa/etc.).
    try:
        import comfy_kitchen  # noqa: F401
        from comfy_kitchen.registry import registry
        import comfy_kitchen.backends.eager.quantization as qmod

        eager = registry._backends.get("eager")
        if eager is not None:
            orig_dq = getattr(eager, "dequantize_int8_convrot_weight", None)
            orig_dq_dt = getattr(eager, "dequantize_int8_convrot_weight_dtype", None)
            orig_q = getattr(eager, "quantize_int8_convrot_weight", None)

            if orig_dq is not None:
                def dequantize_int8_convrot_weight(q, scale, group_size):
                    if (
                        q.device.type == "mps"
                        and q.dtype == torch.int8
                        and q.ndim >= 2
                        and q.numel() > 0
                        and group_size == 256
                        and q.shape[-1] % 256 == 0
                        and scale.numel() in (1, q.numel() // q.shape[-1])
                        and _ready()
                    ):
                        return _run_dequant_convrot_mps(q, scale, torch.float32)
                    return orig_dq(q, scale, group_size)

                for mod in (eager, qmod):
                    mod.dequantize_int8_convrot_weight = dequantize_int8_convrot_weight
                patched_parts.append("dequant_convrot")

            if orig_dq_dt is not None:
                def dequantize_int8_convrot_weight_dtype(q, scale, group_size, output_dtype_code):
                    out_dt = _DTYPE_CODE_TO_TORCH.get(output_dtype_code)
                    if (
                        out_dt is not None
                        and q.device.type == "mps"
                        and q.dtype == torch.int8
                        and q.ndim >= 2
                        and q.numel() > 0
                        and group_size == 256
                        and q.shape[-1] % 256 == 0
                        and scale.numel() in (1, q.numel() // q.shape[-1])
                        and _ready()
                    ):
                        return _run_dequant_convrot_mps(q, scale, out_dt)
                    return orig_dq_dt(q, scale, group_size, output_dtype_code)

                for mod in (eager, qmod):
                    mod.dequantize_int8_convrot_weight_dtype = dequantize_int8_convrot_weight_dtype
                patched_parts.append("dequant_convrot_dtype")

            if orig_q is not None:
                def quantize_int8_convrot_weight(weight, group_size, stochastic_rounding=0):
                    if (
                        weight.device.type == "mps"
                        and weight.dtype in _DTYPE_SUFFIX
                        and weight.ndim >= 2
                        and weight.numel() > 0
                        and group_size == 256
                        and weight.shape[-1] % 256 == 0
                        and _ready()
                    ):
                        return _run_quant_convrot_mps(weight, stochastic_rounding=stochastic_rounding)
                    return orig_q(weight, group_size, stochastic_rounding=stochastic_rounding)

                for mod in (eager, qmod):
                    mod.quantize_int8_convrot_weight = quantize_int8_convrot_weight
                patched_parts.append("quant_convrot")
    except Exception as e:
        print(f"{TAG} could not hook comfy_kitchen ConvRot ops: {e!r}")

    if patched_parts:
        _installed = True
        print(
            f"{TAG} fast INT8 ConvRot LoRA merge + FWHT kernels installed on MPS "
            f"({', '.join(patched_parts)})."
        )
