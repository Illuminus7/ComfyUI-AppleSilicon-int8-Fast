"""Patch: run comfy_kitchen INT8 (convrot) Linears as W8A8 on the M5 Neural Accelerators.

comfy treats int8 as a disabled format on MPS and dequantizes (and un-rotates) the whole
weight on every call. Instead one shader rotates + per-row quantizes the activation, and
an int8 x int8 matmul2d GEMM applies both scales and the bias in its epilogue (int8 runs
at twice the bf16 rate on M5). DEFAULT ON where the shader builds and passes its
self-check; ASFP8_INT8_EXT=off disables.
"""

import contextlib
import sys

import torch
from . import _caps, _env
from ._common import training

TAG = "[AppleSilicon-int8-Fast/int8_kernel]"

_installed = False
_lib = None
_libs = {}
_libs_small = {}
_libs_act = {}
_libs_paired = {}
_QuantizedTensor = None


def _get_qtensor_cls():
    global _QuantizedTensor
    if _QuantizedTensor is None:
        from comfy_kitchen.tensor import QuantizedTensor
        _QuantizedTensor = QuantizedTensor
    return _QuantizedTensor


def _int8_ready():
    r = _caps._kernel_ready.get("int8")
    if r is True:
        return True
    if r is False:
        return False
    return _caps.kernel_ready("int8", _verify)


# Rotate + int8-quantize helpers, also compiled into the model patches' shaders so a kernel
# producing a projection input can quantize the rows it just wrote (rowq): the same values and
# scales as rotq on that output, without the separate pass over it.
ROWQ_MSL = r"""
// Lane t holds group elements t*8..t*8+7. ConvRot's Hadamard is H4 (x) H4 (x) H4 (x) H4 / 16,
// and since H4 = J - 2*antidiag every base-4 digit transforms as y_k = (x_k + x_{k^m1}) + (x_{k^m2} - x_{k^(m1^m2)})
// which factors into 2 xor-shuffles instead of 3.
inline void h4_lanes(thread float (&v)[8], ushort m1, ushort m2) {
  #pragma clang loop unroll(full)
  for (short j = 0; j < 8; ++j) {
    float a = simd_shuffle_xor(v[j], m1);
    float s = v[j] + a, d = v[j] - a;
    v[j] = s + simd_shuffle_xor(d, m2);
  }
}

// Unscaled Hadamard256 (outputs 16 * H256 * x; the exact power-of-2 factor 0.0625f is folded into scale/inv).
inline void hadamard256_unscaled(thread float (&r)[8]) {
  #pragma clang loop unroll(full)
  for (short h = 0; h < 8; h += 4) {
    float a0 = r[h], a1 = r[h + 1], a2 = r[h + 2], a3 = r[h + 3], s = a0 + a1 + a2 + a3;
    r[h] = s - 2.0f * a3; r[h + 1] = s - 2.0f * a2; r[h + 2] = s - 2.0f * a1; r[h + 3] = s - 2.0f * a0;
  }
  float p[8], o[8];
  #pragma clang loop unroll(full)
  for (short j = 0; j < 8; ++j) { p[j] = simd_shuffle_xor(r[j], ushort(1)); o[j] = r[j]; }
  #pragma clang loop unroll(full)
  for (short j = 0; j < 8; ++j) r[j] = o[j] + o[j ^ 4] + p[j] - p[j ^ 4];
  h4_lanes(r, 2, 4);
  h4_lanes(r, 8, 16);
}

inline void hadamard256(thread float (&r)[8]) {
  hadamard256_unscaled(r);
  #pragma clang loop unroll(full)
  for (short j = 0; j < 8; ++j) r[j] *= 0.0625f;
}

template <typename T, bool ROT>
inline void load_group_unscaled(const device T* x, uint lane, thread float (&v)[8]) {
  const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + lane * 8);
  const float4 a = float4(xv[0]), b = float4(xv[1]);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  if (ROT) hadamard256_unscaled(v);
}

template <typename T>
inline void load_group(const device T* x, uint lane, uint rotate, thread float (&v)[8]) {
  const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + lane * 8);
  const float4 a = float4(xv[0]), b = float4(xv[1]);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  if (rotate) hadamard256(v);
}

// Single-pass register-buffered quantize finish: given per-threadgroups unscaled rotated values
// in buf[0..cnt-1][8] and this thread's local amax, reduce amax across the NSG simdgroups (1 barrier)
// and write int8 q + row scale. Matches rotq bit-for-bit.
template <bool ROT, int NSG, int MAXG>
inline void rowq_buf_write(thread float (&buf)[MAXG][8], device char* q, device float* scale,
                           uint K, float amax, uint sg, uint lane, threadgroup float* red) {
  amax = simd_max(amax);
  if (NSG > 1) {
    if (lane == 0) red[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    amax = simd_max((lane < NSG) ? red[lane] : 0.0f);
  }
  const float hscale = ROT ? 0.0625f : 1.0f;
  const float s = max(amax * hscale / 127.0f, 1e-30f), inv = hscale / s;
  if (sg == 0 && lane == 0) *scale = s;
  const uint ng = K >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    device char4* qv = (device char4*)(q + (gi << 8) + lane * 8);
    qv[0] = char4(clamp(rint(float4(buf[cnt][0], buf[cnt][1], buf[cnt][2], buf[cnt][3]) * inv), -127.0f, 127.0f));
    qv[1] = char4(clamp(rint(float4(buf[cnt][4], buf[cnt][5], buf[cnt][6], buf[cnt][7]) * inv), -127.0f, 127.0f));
    ++cnt;
  }
}

// Rotate (when rotate) and int8-quantize one row of D (a multiple of 256) that this threadgroup
// has just written to x; its 256-wide groups are split over the nsg simdgroups. Every thread of
// the threadgroup must call it.
template <typename T>
inline void rowq(const device T* x, device char* q, device float* scale, uint D, uint rotate,
                 uint sg, uint nsg, uint lane, threadgroup float* red) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  float v[8];
  float amax = 0.0f;
  for (uint g = sg * 256; g < D; g += nsg * 256) {
    const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + g + lane * 8);
    const float4 a = float4(xv[0]), b = float4(xv[1]);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    if (rotate) hadamard256_unscaled(v);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(v[j]));
  }
  amax = simd_max(amax);
  if (lane == 0) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = simd_max((lane < nsg) ? red[lane] : 0.0f);
  const float hscale = rotate ? 0.0625f : 1.0f;
  const float s = max(amax * hscale / 127.0f, 1e-30f), inv = hscale / s;
  if (sg == 0 && lane == 0) *scale = s;
  for (uint g = sg * 256; g < D; g += nsg * 256) {
    const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + g + lane * 8);
    const float4 a = float4(xv[0]), b = float4(xv[1]);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    if (rotate) hadamard256_unscaled(v);
    device char4* qv = (device char4*)(q + g + lane * 8);
    qv[0] = char4(clamp(rint(float4(v[0], v[1], v[2], v[3]) * inv), -127.0f, 127.0f));
    qv[1] = char4(clamp(rint(float4(v[4], v[5], v[6], v[7]) * inv), -127.0f, 127.0f));
  }
}
"""

_MSL_BODY = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
""" + ROWQ_MSL + r"""
// Single-pass register-buffered rotate + per-row int8 quantize: 1 DRAM read and 1 Hadamard per
// row (instead of 2x) for all K <= 16384. Compile-time ROT folds 0.0625f into the row scale.
// K <= 768 (1-3 groups): 1 simdgroup/row; 1024..1792: 4 SG; 2048..8192: 8 SG; 8448..16384: 16 SG;
// K > 16384 falls back to 2-pass streaming rotq_msg_2p.
template <typename T, bool ROT>
inline void rotq_1sg(const device T* x, device char* q, device float* scale, uint M, uint K, uint t, uint lane) {
  const uint row = t / 32;
  if (row >= M) return;
  x += ulong(row) * K;
  q += ulong(row) * K;
  float buf[3][8];
  float amax = 0.0f;
  const uint ng = K >> 8;
  for (uint gi = 0; gi < ng; ++gi) {
    load_group_unscaled<T, ROT>(x + (gi << 8), lane, buf[gi]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[gi][j]));
  }
  amax = simd_max(amax);
  const float hscale = ROT ? 0.0625f : 1.0f;
  const float s = max(amax * hscale / 127.0f, 1e-30f), inv = hscale / s;
  if (lane == 0) scale[row] = s;
  for (uint gi = 0; gi < ng; ++gi) {
    device char4* qv = (device char4*)(q + (gi << 8) + lane * 8);
    qv[0] = char4(clamp(rint(float4(buf[gi][0], buf[gi][1], buf[gi][2], buf[gi][3]) * inv), -127.0f, 127.0f));
    qv[1] = char4(clamp(rint(float4(buf[gi][4], buf[gi][5], buf[gi][6], buf[gi][7]) * inv), -127.0f, 127.0f));
  }
}

template <typename T, bool ROT, int NSG, int MAXG>
inline void rotq_msg_1p(const device T* x, device char* q, device float* scale, uint K,
                        uint row, uint sg, uint lane, threadgroup float* red) {
  x += ulong(row) * K;
  q += ulong(row) * K;
  float buf[MAXG][8];
  float amax = 0.0f;
  const uint ng = K >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    load_group_unscaled<T, ROT>(x + (gi << 8), lane, buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, scale + row, K, amax, sg, lane, red);
}

template <typename T, bool ROT, int NSG>
inline void rotq_msg_2p(const device T* x, device char* q, device float* scale, uint K,
                        uint row, uint sg, uint lane, threadgroup float* red) {
  x += ulong(row) * K;
  q += ulong(row) * K;
  float v[8];
  float amax = 0.0f;
  const uint ng = K >> 8;
  for (uint gi = sg; gi < ng; gi += NSG) {
    load_group_unscaled<T, ROT>(x + (gi << 8), lane, v);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(v[j]));
  }
  amax = simd_max(amax);
  if (lane == 0) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = simd_max((lane < NSG) ? red[lane] : 0.0f);
  const float hscale = ROT ? 0.0625f : 1.0f;
  const float s = max(amax * hscale / 127.0f, 1e-30f), inv = hscale / s;
  if (sg == 0 && lane == 0) scale[row] = s;
  for (uint gi = sg; gi < ng; gi += NSG) {
    load_group_unscaled<T, ROT>(x + (gi << 8), lane, v);
    device char4* qv = (device char4*)(q + (gi << 8) + lane * 8);
    qv[0] = char4(clamp(rint(float4(v[0], v[1], v[2], v[3]) * inv), -127.0f, 127.0f));
    qv[1] = char4(clamp(rint(float4(v[4], v[5], v[6], v[7]) * inv), -127.0f, 127.0f));
  }
}

#define ROTQ_ONE(S, T, RS, ROT) \
kernel void rotq1_##S##_##RS(const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
                             constant uint& M [[buffer(3)]], constant uint& K [[buffer(4)]], \
                             uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  rotq_1sg<T, ROT>(x, q, scale, M, K, t, lane); \
} \
kernel void rotq4_##S##_##RS(const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
                             constant uint& K [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[4]; \
  rotq_msg_1p<T, ROT, 4, 2>(x, q, scale, K, row, sg, lane, red); \
} \
kernel void rotq8_##S##_##RS(const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
                             constant uint& K [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[8]; \
  rotq_msg_1p<T, ROT, 8, 4>(x, q, scale, K, row, sg, lane, red); \
} \
kernel void rotq16_##S##_##RS(const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
                              constant uint& K [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[16]; \
  rotq_msg_1p<T, ROT, 16, 4>(x, q, scale, K, row, sg, lane, red); \
} \
kernel void rotq8p2_##S##_##RS(const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
                               constant uint& K [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[8]; \
  rotq_msg_2p<T, ROT, 8>(x, q, scale, K, row, sg, lane, red); \
}
#define ROTQ_T(S, T) ROTQ_ONE(S, T, r, true) ROTQ_ONE(S, T, n, false)

// D[M,N] = (A[M,K] @ B[N,K]^T) * a_scale[m] * w_scale[n or 0] (+ bias[n]), int8 operands, int32 acc.
// Tiles run in bands of GM row tiles walking N so threadgroups in flight share B (weight) tiles in
// L2/SLC. Each threadgroup runs 4 independent execution_simdgroup (32x64) matmul2d ops in a 2x2
// grid (64x128 total) with dynamic_extent K and mode::multiply, eliminating cross-simdgroup barriers
// and accumulator zero-init. When M is not a multiple of BM the last row tile starts at M - BM: it
// overlaps the tile above and rewrites the same values there, so the leftover rows share the band's
// cached weights instead of streaming all of them once more in a pass of their own. (Skipping the
// overlapped rows in the store costs the whole kernel ~20%.) Needs M >= BM. The partial last column
// takes i8mme; small M takes dedicated GEMV / thin-tile kernels.
constant constexpr int BM = 64, BN = 128, GM = 32;

template <typename OutT, bool PER_N, bool BIAS>
inline void i8mm(device int8_t* A, device int8_t* B, device OutT* D, const device float* a_scale,
                 const device float* w_scale, const device OutT* bias, uint M_, uint N_, uint K_,
                 uint3 tgid, uint sg) {
  const int M = M_, N = N_, K = K_;
  const int tiles_m = (M + BM - 1) / BM, tiles_n = N / BN;
  const int per = GM * tiles_n, first = int(tgid.x) / per * GM, t = int(tgid.x) % per, gsz = min(GM, tiles_m - first);
  const int n0_base = t / gsz * BN, m0_base = min((first + t % gsz) * BM, M - BM);
  const int m0 = m0_base + int(sg >> 1) * 32;
  const int n0 = n0_base + int(sg & 1) * 64;

  constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A + ulong(m0) * K, dextents<int32_t, 2>(K, 32));
  auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B + ulong(n0) * K, dextents<int32_t, 2>(K, 64));
  auto a = tA.slice<dynamic_extent, 32>(0, 0);
  auto b = tB.slice<dynamic_extent, 64>(0, 0);
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), int>();
  op.run(a, b, c);

  device OutT* __restrict Dp = D + ulong(m0) * N + n0;
  const device float* __restrict as_p = a_scale;
  const device float* __restrict ws_p = w_scale;
  const device OutT* __restrict bi_p = bias;
  const float ws0 = PER_N ? 0.0f : ws_p[0];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c.get_capacity(); ++i) {
    if (c.is_valid_element(i)) {
      auto idx = c.get_multidimensional_index(i);
      float y = float(c[i]) * as_p[m0 + idx[1]] * (PER_N ? ws_p[n0 + idx[0]] : ws0);
      if (BIAS) y += float(bi_p[n0 + idx[0]]);
      c[i] = as_type<int>(y);
    }
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c.get_capacity(); ++i) {
    if (c.is_valid_element(i)) {
      auto idx = c.get_multidimensional_index(i);
      Dp[ulong(idx[1]) * N + idx[0]] = OutT(as_type<float>(c[i]));
    }
  }
}

// the tiles i8mm leaves: the partial last column, over all rows
template <typename OutT, bool PER_N, bool BIAS>
inline void i8mme(device int8_t* A, device int8_t* B, device OutT* D, const device float* a_scale,
                  const device float* w_scale, const device OutT* bias, uint M_, uint N_, uint K_,
                  uint3 tgid, uint sg) {
  const int M = M_, N = N_, K = K_;
  const int m0 = int(tgid.x) * BM + int(sg >> 1) * 32;
  const int n0 = N / BN * BN + int(sg & 1) * 64;
  if (m0 >= M || n0 >= N) return;
  const int mr = min(32, M - m0), nr = min(64, N - n0);

  constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto tA = tensor(A + ulong(m0) * K, dextents<int, 2>{K, mr}, array<int, 2>{1, K});
  auto tB = tensor(B + ulong(n0) * K, dextents<int, 2>{K, nr}, array<int, 2>{1, K});
  using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>;
  using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(tB)>;
  auto c = op.template get_destination_cooperative_tensor<AT, BT, int>();
  op.run(tA, tB, c);

  device OutT* __restrict Dp = D + ulong(m0) * N + n0;
  const device float* __restrict as_p = a_scale;
  const device float* __restrict ws_p = w_scale;
  const device OutT* __restrict bi_p = bias;
  const float ws0 = PER_N ? 0.0f : ws_p[0];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c.get_capacity(); ++i) {
    if (c.is_valid_element(i)) {
      auto idx = c.get_multidimensional_index(i);
      if (int(idx[1]) < mr && int(idx[0]) < nr) {
        float y = float(c[i]) * as_p[m0 + idx[1]] * (PER_N ? ws_p[n0 + idx[0]] : ws0);
        if (BIAS) y += float(bi_p[n0 + idx[0]]);
        c[i] = as_type<int>(y);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c.get_capacity(); ++i) {
    if (c.is_valid_element(i)) {
      auto idx = c.get_multidimensional_index(i);
      if (int(idx[1]) < mr && int(idx[0]) < nr) {
        Dp[ulong(idx[1]) * N + idx[0]] = OutT(as_type<float>(c[i]));
      }
    }
  }
}

// i8mm[e]_<dtype>_<n: per-output-channel weight scale | t: per-tensor>[b: bias]
#define I8MM_ONE(NAME, T, PER_N, BIAS) \
kernel void i8mm_##NAME(device int8_t* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device T* D [[buffer(2)]], \
                 const device float* a_scale [[buffer(3)]], const device float* w_scale [[buffer(4)]], \
                 const device T* bias [[buffer(5)]], constant uint& M [[buffer(6)]], constant uint& N [[buffer(7)]], \
                 constant uint& K [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  i8mm<T, PER_N, BIAS>(A, B, D, a_scale, w_scale, bias, M, N, K, tgid, sg); \
} \
kernel void i8mme_##NAME(device int8_t* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device T* D [[buffer(2)]], \
                 const device float* a_scale [[buffer(3)]], const device float* w_scale [[buffer(4)]], \
                 const device T* bias [[buffer(5)]], constant uint& M [[buffer(6)]], constant uint& N [[buffer(7)]], \
                 constant uint& K [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  i8mme<T, PER_N, BIAS>(A, B, D, a_scale, w_scale, bias, M, N, K, tgid, sg); \
}
#define I8MM(S, T) \
I8MM_ONE(S##_n, T, true, false) I8MM_ONE(S##_nb, T, true, true) \
I8MM_ONE(S##_t, T, false, false) I8MM_ONE(S##_tb, T, false, true)
"""

# Small-M INT8 GEMV (M=1) and narrow-tile matmul2d (M <= 192): compiled lazily per dtype.
# Saturates GPU cores and memory bandwidth when M is too small for 64x128 tiles (1.3-2.6x faster).
_MSL_SMALL_BODY = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <typename OutT, bool PER_N, bool BIAS>
inline void i8_gemv_impl(const device int8_t* __restrict A, const device int8_t* __restrict B,
                         device OutT* __restrict D, const device float* __restrict a_scale,
                         const device float* __restrict w_scale, const device OutT* __restrict bias,
                         uint N, uint K, uint sg_id, uint lane) {
  const uint n0 = sg_id * 4;
  if (n0 >= N) return;
  const uint nr = min(4u, N - n0);
  int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  const uint k4 = K >> 2;
  const device char4* Ap = (const device char4*)A;
  const device char4* B0 = (const device char4*)(B + ulong(n0 + 0) * K);
  const device char4* B1 = (const device char4*)(B + ulong(min(n0 + 1, N - 1)) * K);
  const device char4* B2 = (const device char4*)(B + ulong(min(n0 + 2, N - 1)) * K);
  const device char4* B3 = (const device char4*)(B + ulong(min(n0 + 3, N - 1)) * K);
  for (uint k = lane * 4; k < k4; k += 32 * 4) {
    #pragma clang loop unroll(full)
    for (int u = 0; u < 4; ++u) {
      int4 ai = int4(Ap[k + u]);
      char4 b0 = B0[k + u], b1 = B1[k + u], b2 = B2[k + u], b3 = B3[k + u];
      acc0 += ai.x * int(b0.x) + ai.y * int(b0.y) + ai.z * int(b0.z) + ai.w * int(b0.w);
      acc1 += ai.x * int(b1.x) + ai.y * int(b1.y) + ai.z * int(b1.z) + ai.w * int(b1.w);
      acc2 += ai.x * int(b2.x) + ai.y * int(b2.y) + ai.z * int(b2.z) + ai.w * int(b2.w);
      acc3 += ai.x * int(b3.x) + ai.y * int(b3.y) + ai.z * int(b3.z) + ai.w * int(b3.w);
    }
  }
  int s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2), s3 = simd_sum(acc3);
  if (lane == 0) {
    const float as = a_scale[0];
    const float ws0 = PER_N ? 0.0f : w_scale[0];
    int sums[4] = {s0, s1, s2, s3};
    for (uint j = 0; j < nr; ++j) {
      float y = float(sums[j]) * as * (PER_N ? w_scale[n0 + j] : ws0);
      if (BIAS) y += float(bias[n0 + j]);
      D[n0 + j] = OutT(y);
    }
  }
}

template <typename OutT, bool PER_N, bool BIAS, int SGM, int SGN, int NSG>
inline void i8_thin_impl(device int8_t* A, device int8_t* B, device OutT* D,
                         const device float* a_scale, const device float* w_scale, const device OutT* bias,
                         uint M_, uint N_, uint K_, uint3 tgid, uint sg) {
  const int M = M_, N = N_, K = K_;
  const int tiles_m = (M + SGM - 1) / SGM;
  const int tm = int(tgid.x) % tiles_m;
  const int tn = int(tgid.x) / tiles_m * NSG + int(sg);
  const int m0 = tm * SGM, n0 = tn * SGN;
  if (m0 >= M || n0 >= N) return;
  const int mr = min(SGM, M - m0), nr = min(SGN, N - n0);

  constexpr auto desc = matmul2d_descriptor(SGM, SGN, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto tA = tensor(A + ulong(m0) * K, dextents<int, 2>{K, mr}, array<int, 2>{1, K});
  auto tB = tensor(B + ulong(n0) * K, dextents<int, 2>{K, nr}, array<int, 2>{1, K});
  using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>;
  using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(tB)>;
  auto c = op.template get_destination_cooperative_tensor<AT, BT, int>();
  op.run(tA, tB, c);

  device OutT* __restrict Dp = D + ulong(m0) * N + n0;
  const device float* __restrict as_p = a_scale;
  const device float* __restrict ws_p = w_scale;
  const device OutT* __restrict bi_p = bias;
  const float ws0 = PER_N ? 0.0f : ws_p[0];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c.get_capacity(); ++i) {
    if (c.is_valid_element(i)) {
      auto idx = c.get_multidimensional_index(i);
      if (int(idx[1]) < mr && int(idx[0]) < nr) {
        float y = float(c[i]) * as_p[m0 + idx[1]] * (PER_N ? ws_p[n0 + idx[0]] : ws0);
        if (BIAS) y += float(bi_p[n0 + idx[0]]);
        c[i] = as_type<int>(y);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c.get_capacity(); ++i) {
    if (c.is_valid_element(i)) {
      auto idx = c.get_multidimensional_index(i);
      if (int(idx[1]) < mr && int(idx[0]) < nr) {
        Dp[ulong(idx[1]) * N + idx[0]] = OutT(as_type<float>(c[i]));
      }
    }
  }
}

#define I8SMALL_ONE(NAME, T, PER_N, BIAS) \
kernel void i8_gemv_##NAME(const device int8_t* A [[buffer(0)]], const device int8_t* B [[buffer(1)]], device T* D [[buffer(2)]], \
                 const device float* a_scale [[buffer(3)]], const device float* w_scale [[buffer(4)]], \
                 const device T* bias [[buffer(5)]], constant uint& M [[buffer(6)]], constant uint& N [[buffer(7)]], \
                 constant uint& K [[buffer(8)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  i8_gemv_impl<T, PER_N, BIAS>(A, B, D, a_scale, w_scale, bias, N, K, t / 32, lane); \
} \
kernel void i8_t16_##NAME(device int8_t* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device T* D [[buffer(2)]], \
                 const device float* a_scale [[buffer(3)]], const device float* w_scale [[buffer(4)]], \
                 const device T* bias [[buffer(5)]], constant uint& M [[buffer(6)]], constant uint& N [[buffer(7)]], \
                 constant uint& K [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  i8_thin_impl<T, PER_N, BIAS, 16, 32, 4>(A, B, D, a_scale, w_scale, bias, M, N, K, tgid, sg); \
} \
kernel void i8_t32_##NAME(device int8_t* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device T* D [[buffer(2)]], \
                 const device float* a_scale [[buffer(3)]], const device float* w_scale [[buffer(4)]], \
                 const device T* bias [[buffer(5)]], constant uint& M [[buffer(6)]], constant uint& N [[buffer(7)]], \
                 constant uint& K [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  i8_thin_impl<T, PER_N, BIAS, 32, 32, 4>(A, B, D, a_scale, w_scale, bias, M, N, K, tgid, sg); \
} \
kernel void i8_t32x64_##NAME(device int8_t* A [[buffer(0)]], device int8_t* B [[buffer(1)]], device T* D [[buffer(2)]], \
                 const device float* a_scale [[buffer(3)]], const device float* w_scale [[buffer(4)]], \
                 const device T* bias [[buffer(5)]], constant uint& M [[buffer(6)]], constant uint& N [[buffer(7)]], \
                 constant uint& K [[buffer(8)]], uint3 tgid [[threadgroup_position_in_grid]], \
                 uint sg [[simdgroup_index_in_threadgroup]]) { \
  i8_thin_impl<T, PER_N, BIAS, 32, 64, 2>(A, B, D, a_scale, w_scale, bias, M, N, K, tgid, sg); \
}
#define I8SMALL(S, T) \
I8SMALL_ONE(S##_n, T, true, false) I8SMALL_ONE(S##_nb, T, true, true) \
I8SMALL_ONE(S##_t, T, false, false) I8SMALL_ONE(S##_tb, T, false, true)
"""

# Single-pass register-buffered activation + rotate + int8 quantize for ops.linear_input_act
# (gelu_tanh, swiglu, situ, rms_norm), plus 2-pass fallbacks for K_out > 16384.
# Compiled lazily per dtype on first eligible call.
_MSL_ACT_BODY = r"""
#include <metal_stdlib>
using namespace metal;
""" + ROWQ_MSL + r"""
inline float4 gelu_tanh4(float4 x) {
  // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
  // = x / (1 + exp2(-2 * log2(e) * sqrt(2/pi) * (x + 0.044715 * x^3)))
  const float4 u2 = (x + 0.044715f * x * x * x) * (-2.30220660949f);
  return x / (1.0f + fast::exp2(u2));
}

inline float4 situ4(float4 h, float4 g) {
  // comfy.ops._situ_eager: (4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(h / 25))
  const float4 sg = 1.0f / (1.0f + exp(-g));
  return (4.0f * tanh(g * 0.25f) * sg) * (25.0f * tanh(h / 25.0f));
}

template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void gelu_tanh_rotq_impl(const device T* x, device T* out, device char* q, device float* scale,
                                uint K, uint row, uint sg, uint lane, threadgroup float* red) {
  x += ulong(row) * K;
  q += ulong(row) * K;
  if (WRITE_OUT) out += ulong(row) * K;
  float buf[MAXG][8];
  float amax = 0.0f;
  const uint ng = K >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + off);
    const vec<T, 4> a_t = vec<T, 4>(gelu_tanh4(float4(xv[0])));
    const vec<T, 4> b_t = vec<T, 4>(gelu_tanh4(float4(xv[1])));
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
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, scale + row, K, amax, sg, lane, red);
}

template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void swiglu_rotq_impl(const device T* x, device T* out, device char* q, device float* scale,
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
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, scale + row, F, amax, sg, lane, red);
}

// Note chunk order vs swiglu: situ splits into (hidden, gate) — first half is hidden, second is gate.
template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void situ_rotq_impl(const device T* x, device T* out, device char* q, device float* scale,
                           uint F, uint row, uint sg, uint lane, threadgroup float* red) {
  const device T* xh = x + ulong(row) * 2 * F;
  const device T* xg = xh + F;
  q += ulong(row) * F;
  if (WRITE_OUT) out += ulong(row) * F;
  float buf[MAXG][8];
  float amax = 0.0f;
  const uint ng = F >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* hv = (const device vec<T, 4>*)(xh + off);
    const device vec<T, 4>* gv = (const device vec<T, 4>*)(xg + off);
    const vec<T, 4> a_t = vec<T, 4>(situ4(float4(hv[0]), float4(gv[0])));
    const vec<T, 4> b_t = vec<T, 4>(situ4(float4(hv[1]), float4(gv[1])));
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
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, scale + row, F, amax, sg, lane, red);
}

// 2-pass streaming fallback for K_out > 16384 (ACT_KIND: 0=gelu_tanh, 1=swiglu, 2=situ).
template <typename T, int ACT_KIND, bool ROT, bool WRITE_OUT, int NSG>
inline void act_rotq_2p_impl(const device T* x, device T* out, device char* q, device float* scale,
                             uint F, uint row, uint sg, uint lane, threadgroup float* red) {
  const device T* x0 = x + ulong(row) * ((ACT_KIND == 0) ? F : 2 * F);
  const device T* x1 = x0 + F;
  q += ulong(row) * F;
  if (WRITE_OUT) out += ulong(row) * F;
  const uint ng = F >> 8;
  float v[8];
  float amax = 0.0f;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    vec<T, 4> a_t, b_t;
    if (ACT_KIND == 0) {
      const device vec<T, 4>* xv = (const device vec<T, 4>*)(x0 + off);
      a_t = vec<T, 4>(gelu_tanh4(float4(xv[0])));
      b_t = vec<T, 4>(gelu_tanh4(float4(xv[1])));
    } else if (ACT_KIND == 1) {
      const device vec<T, 4>* gv = (const device vec<T, 4>*)(x0 + off);
      const device vec<T, 4>* uv = (const device vec<T, 4>*)(x1 + off);
      const float4 g0 = float4(gv[0]), g1 = float4(gv[1]);
      a_t = vec<T, 4>(g0 / (1.0f + exp(-g0)) * float4(uv[0]));
      b_t = vec<T, 4>(g1 / (1.0f + exp(-g1)) * float4(uv[1]));
    } else {
      const device vec<T, 4>* hv = (const device vec<T, 4>*)(x0 + off);
      const device vec<T, 4>* gv = (const device vec<T, 4>*)(x1 + off);
      a_t = vec<T, 4>(situ4(float4(hv[0]), float4(gv[0])));
      b_t = vec<T, 4>(situ4(float4(hv[1]), float4(gv[1])));
    }
    if (WRITE_OUT) {
      device vec<T, 4>* ov = (device vec<T, 4>*)(out + off);
      ov[0] = a_t; ov[1] = b_t;
    }
    const float4 a = float4(a_t), b = float4(b_t);
    v[0]=a.x;
    v[1]=a.y;
    v[2]=a.z;
    v[3]=a.w;
    v[4]=b.x;
    v[5]=b.y;
    v[6]=b.z;
    v[7]=b.w;
    if (ROT) hadamard256_unscaled(v);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(v[j]));
  }
  amax = simd_max(amax);
  if (lane == 0) red[sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = simd_max((lane < NSG) ? red[lane] : 0.0f);
  const float hscale = ROT ? 0.0625f : 1.0f;
  const float s = max(amax * hscale / 127.0f, 1e-30f), inv = hscale / s;
  if (sg == 0 && lane == 0) scale[row] = s;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    vec<T, 4> a_t, b_t;
    if (ACT_KIND == 0) {
      const device vec<T, 4>* xv = (const device vec<T, 4>*)(x0 + off);
      a_t = vec<T, 4>(gelu_tanh4(float4(xv[0])));
      b_t = vec<T, 4>(gelu_tanh4(float4(xv[1])));
    } else if (ACT_KIND == 1) {
      const device vec<T, 4>* gv = (const device vec<T, 4>*)(x0 + off);
      const device vec<T, 4>* uv = (const device vec<T, 4>*)(x1 + off);
      const float4 g0 = float4(gv[0]), g1 = float4(gv[1]);
      a_t = vec<T, 4>(g0 / (1.0f + exp(-g0)) * float4(uv[0]));
      b_t = vec<T, 4>(g1 / (1.0f + exp(-g1)) * float4(uv[1]));
    } else {
      const device vec<T, 4>* hv = (const device vec<T, 4>*)(x0 + off);
      const device vec<T, 4>* gv = (const device vec<T, 4>*)(x1 + off);
      a_t = vec<T, 4>(situ4(float4(hv[0]), float4(gv[0])));
      b_t = vec<T, 4>(situ4(float4(hv[1]), float4(gv[1])));
    }
    const float4 a = float4(a_t), b = float4(b_t);
    v[0]=a.x;
    v[1]=a.y;
    v[2]=a.z;
    v[3]=a.w;
    v[4]=b.x;
    v[5]=b.y;
    v[6]=b.z;
    v[7]=b.w;
    if (ROT) hadamard256_unscaled(v);
    device char4* qv = (device char4*)(q + off);
    qv[0] = char4(clamp(rint(float4(v[0], v[1], v[2], v[3]) * inv), -127.0f, 127.0f));
    qv[1] = char4(clamp(rint(float4(v[4], v[5], v[6], v[7]) * inv), -127.0f, 127.0f));
  }
}

// Single-pass register-buffered RMSNorm + optional rotate + int8 quantize (1 DRAM read of x).
template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void rmsnorm_rotq_impl(const device T* x, const device T* w, device T* out, device char* q,
                              device float* scale, uint K, uint has_w, float eps, uint row,
                              uint sg, uint lane, threadgroup float* red_ss, threadgroup float* red_am) {
  x += ulong(row) * K;
  q += ulong(row) * K;
  if (WRITE_OUT) out += ulong(row) * K;
  float buf[MAXG][8];
  float ss = 0.0f;
  const uint ng = K >> 8;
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
  const float inv_rms = rsqrt(ss / float(K) + eps);

  float amax = 0.0f;
  cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    float4 a = float4(buf[cnt][0], buf[cnt][1], buf[cnt][2], buf[cnt][3]) * inv_rms;
    float4 b = float4(buf[cnt][4], buf[cnt][5], buf[cnt][6], buf[cnt][7]) * inv_rms;
    if (has_w) {
      const device vec<T, 4>* wv = (const device vec<T, 4>*)(w + off);
      a *= float4(wv[0]);
      b *= float4(wv[1]);
    }
    const vec<T, 4> a_t = vec<T, 4>(a), b_t = vec<T, 4>(b);
    if (WRITE_OUT) {
      device vec<T, 4>* ov = (device vec<T, 4>*)(out + off);
      ov[0] = a_t; ov[1] = b_t;
    }
    const float4 af = float4(a_t), bf = float4(b_t);
    buf[cnt][0]=af.x; buf[cnt][1]=af.y; buf[cnt][2]=af.z; buf[cnt][3]=af.w;
    buf[cnt][4]=bf.x; buf[cnt][5]=bf.y; buf[cnt][6]=bf.z; buf[cnt][7]=bf.w;
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, scale + row, K, amax, sg, lane, red_am);
}

#define ACT_ONE(ACT, IMPL, S, T, RS, ROT, OS, WOUT, NSG, MAXG) \
kernel void ACT##_##NSG##_##S##_##RS##_##OS(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], \
                                            device char* q [[buffer(2)]], device float* scale [[buffer(3)]], \
                                            constant uint& K [[buffer(4)]], uint row [[threadgroup_position_in_grid]], \
                                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSG]; \
  IMPL<T, ROT, WOUT, NSG, MAXG>(x, out, q, scale, K, row, sg, lane, red); \
}
#define ACT_2P(ACT, KIND, S, T, RS, ROT, OS, WOUT) \
kernel void ACT##_2p_##S##_##RS##_##OS(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], \
                                       device char* q [[buffer(2)]], device float* scale [[buffer(3)]], \
                                       constant uint& K [[buffer(4)]], uint row [[threadgroup_position_in_grid]], \
                                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[8]; \
  act_rotq_2p_impl<T, KIND, ROT, WOUT, 8>(x, out, q, scale, K, row, sg, lane, red); \
}
#define ACT_WOUT(ACT, IMPL, KIND, S, T, RS, ROT) \
ACT_ONE(ACT, IMPL, S, T, RS, ROT, n, false, 8, 4) \
ACT_ONE(ACT, IMPL, S, T, RS, ROT, o, true,  8, 4) \
ACT_ONE(ACT, IMPL, S, T, RS, ROT, n, false, 16, 4) \
ACT_ONE(ACT, IMPL, S, T, RS, ROT, o, true,  16, 4) \
ACT_2P(ACT, KIND, S, T, RS, ROT, n, false) \
ACT_2P(ACT, KIND, S, T, RS, ROT, o, true)

#define RMS_ONE(S, T, RS, ROT, OS, WOUT, NSG, MAXG) \
kernel void rmsnorm_rotq_##NSG##_##S##_##RS##_##OS(const device T* x [[buffer(0)]], const device T* w [[buffer(1)]], \
                                                   device T* out [[buffer(2)]], device char* q [[buffer(3)]], \
                                                   device float* scale [[buffer(4)]], constant uint& K [[buffer(5)]], \
                                                   constant uint& has_w [[buffer(6)]], constant float& eps [[buffer(7)]], \
                                                   uint row [[threadgroup_position_in_grid]], \
                                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red_ss[NSG]; \
  threadgroup float red_am[NSG]; \
  rmsnorm_rotq_impl<T, ROT, WOUT, NSG, MAXG>(x, w, out, q, scale, K, has_w, eps, row, sg, lane, red_ss, red_am); \
}
#define RMS_WOUT(S, T, RS, ROT) \
RMS_ONE(S, T, RS, ROT, n, false, 8, 4) \
RMS_ONE(S, T, RS, ROT, o, true,  8, 4) \
RMS_ONE(S, T, RS, ROT, n, false, 16, 4) \
RMS_ONE(S, T, RS, ROT, o, true,  16, 4)

#define ACT_T(S, T) \
ACT_WOUT(gelu_rotq, gelu_tanh_rotq_impl, 0, S, T, r, true) \
ACT_WOUT(gelu_rotq, gelu_tanh_rotq_impl, 0, S, T, n, false) \
ACT_WOUT(swiglu_rotq, swiglu_rotq_impl, 1, S, T, r, true) \
ACT_WOUT(swiglu_rotq, swiglu_rotq_impl, 1, S, T, n, false) \
ACT_WOUT(situ_rotq, situ_rotq_impl, 2, S, T, r, true) \
ACT_WOUT(situ_rotq, situ_rotq_impl, 2, S, T, n, false) \
RMS_WOUT(S, T, r, true) \
RMS_WOUT(S, T, n, false)
"""

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
_MSL_TYPES = {torch.bfloat16: ("bf16", "bfloat"), torch.float16: ("f16", "half"), torch.float32: ("f32", "float")}
_ACT_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}


def _get_lib(dtype):
    lib = _libs.get(dtype)
    if lib is None:
        s, t = _MSL_TYPES[dtype]
        lib = torch.mps.compile_shader(f"{_MSL_BODY}\nROTQ_T({s}, {t})\nI8MM({s}, {t})\n")
        _libs[dtype] = lib
    return lib


def _get_small_lib(dtype):
    lib = _libs_small.get(dtype)
    if lib is None:
        s, t = _MSL_TYPES[dtype]
        lib = torch.mps.compile_shader(f"{_MSL_SMALL_BODY}\nI8SMALL({s}, {t})\n")
        _libs_small[dtype] = lib
    return lib


def _get_act_lib(dtype):
    lib = _libs_act.get(dtype)
    if lib is None:
        s, t = _MSL_TYPES[dtype]
        lib = torch.mps.compile_shader(f"{_MSL_ACT_BODY}\nACT_T({s}, {t})\n")
        _libs_act[dtype] = lib
    return lib


# Interleaved paired gate/up INT8 GEMM + fused SwiGLU epilogue (zero weight repacking).
# Each threadgroup covers 64x64 with 4 independent execution_simdgroup (32x32) ops in a 2x2 grid,
# stepping K in BK=32 chunks so each 32x32 A tile (1 KB) stays resident across both W_gate and W_up.
# Accumulators are exact int32; gate and up are rounded to OutT before silu(g)*u so output is
# bit-identical to two i8mm calls followed by silu(g)*u, while halving the intermediate [M, N] buffer.
_MSL_PAIRED_BODY = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <typename OutT, bool PER_N, bool BIAS>
inline void i8mm_pswiglu_impl(
    device int8_t* A, device int8_t* Bg, device int8_t* Bu, device OutT* D,
    const device float* __restrict as_p, const device float* __restrict wsg,
    const device float* __restrict wsu, const device OutT* __restrict bg_p,
    const device OutT* __restrict bu_p, uint M_, uint N_, uint K_,
    uint3 tgid, uint sg) {
  constexpr int BM = 64, BN = 64, BK = 32, GM = 64;
  const int M = M_, N = N_, K = K_;
  const int tiles_m = (M + BM - 1) / BM, tiles_n = N / BN;
  const int per = GM * tiles_n, first = int(tgid.x) / per * GM, t = int(tgid.x) % per, gsz = min(GM, tiles_m - first);
  const int n0 = (t / gsz) * BN + int(sg & 1) * 32;
  const int m0 = min((first + t % gsz) * BM, M - BM) + int(sg >> 1) * 32;   // last tile overlaps, as in i8mm

  constexpr auto d0 = matmul2d_descriptor(32, 32, BK, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(32, 32, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> opa;
  device int8_t* pA = A + ulong(m0) * K;
  device int8_t* pBg = Bg + ulong(n0) * K;
  device int8_t* pBu = Bu + ulong(n0) * K;
  auto a0 = tensor(pA, dextents<int, 2>{BK, 32}, array<int, 2>{1, K});
  auto bg0 = tensor(pBg, dextents<int, 2>{BK, 32}, array<int, 2>{1, K});
  auto bu0 = tensor(pBu, dextents<int, 2>{BK, 32}, array<int, 2>{1, K});
  auto cg = op0.template get_destination_cooperative_tensor<decltype(a0), decltype(bg0), int>();
  auto cu = op0.template get_destination_cooperative_tensor<decltype(a0), decltype(bu0), int>();
  op0.run(a0, bg0, cg);
  op0.run(a0, bu0, cu);
  for (int k = BK; k < K; k += BK) {
    auto ak = tensor(pA + k, dextents<int, 2>{BK, 32}, array<int, 2>{1, K});
    auto bgk = tensor(pBg + k, dextents<int, 2>{BK, 32}, array<int, 2>{1, K});
    auto buk = tensor(pBu + k, dextents<int, 2>{BK, 32}, array<int, 2>{1, K});
    opa.run(ak, bgk, cg);
    opa.run(ak, buk, cu);
  }
  device OutT* __restrict Dp = D + ulong(m0) * N + n0;
  const float wsg0 = PER_N ? 0.0f : wsg[0];
  const float wsu0 = PER_N ? 0.0f : wsu[0];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cg.get_capacity(); ++i) {
    if (cg.is_valid_element(i)) {
      auto idx = cg.get_multidimensional_index(i);
      const float asv = as_p[m0 + idx[1]];
      float gv = float(cg[i]) * asv * (PER_N ? wsg[n0 + idx[0]] : wsg0);
      float uv = float(cu[i]) * asv * (PER_N ? wsu[n0 + idx[0]] : wsu0);
      if (BIAS) { gv += float(bg_p[n0 + idx[0]]); uv += float(bu_p[n0 + idx[0]]); }
      const float g = float(OutT(gv)), u = float(OutT(uv));
      Dp[ulong(idx[1]) * N + idx[0]] = OutT((g / (1.0f + exp(-g))) * u);
    }
  }
}

template <typename OutT, bool PER_N, bool BIAS>
inline void i8mm_pswiglue_impl(
    device int8_t* A, device int8_t* Bg, device int8_t* Bu, device OutT* D,
    const device float* __restrict as_p, const device float* __restrict wsg,
    const device float* __restrict wsu, const device OutT* __restrict bg_p,
    const device OutT* __restrict bu_p, uint M_, uint N_, uint K_,
    uint3 tgid, uint sg) {
  constexpr int BM = 64, BN = 64, BK = 32;
  const int M = M_, N = N_, K = K_;
  const int m0 = int(tgid.x) * BM + int(sg >> 1) * 32;
  const int n0 = N / BN * BN + int(sg & 1) * 32;
  if (m0 >= M || n0 >= N) return;
  const int mr = min(32, M - m0), nr = min(32, N - n0);

  constexpr auto d0 = matmul2d_descriptor(32, 32, BK, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto da = matmul2d_descriptor(32, 32, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<da, execution_simdgroup> opa;
  device int8_t* pA = A + ulong(m0) * K;
  device int8_t* pBg = Bg + ulong(n0) * K;
  device int8_t* pBu = Bu + ulong(n0) * K;
  auto a0 = tensor(pA, dextents<int, 2>{BK, mr}, array<int, 2>{1, K});
  auto bg0 = tensor(pBg, dextents<int, 2>{BK, nr}, array<int, 2>{1, K});
  auto bu0 = tensor(pBu, dextents<int, 2>{BK, nr}, array<int, 2>{1, K});
  using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(a0)>;
  using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(bg0)>;
  auto cg = op0.template get_destination_cooperative_tensor<AT, BT, int>();
  auto cu = op0.template get_destination_cooperative_tensor<AT, BT, int>();
  op0.run(a0, bg0, cg);
  op0.run(a0, bu0, cu);
  for (int k = BK; k < K; k += BK) {
    auto ak = tensor(pA + k, dextents<int, 2>{BK, mr}, array<int, 2>{1, K});
    auto bgk = tensor(pBg + k, dextents<int, 2>{BK, nr}, array<int, 2>{1, K});
    auto buk = tensor(pBu + k, dextents<int, 2>{BK, nr}, array<int, 2>{1, K});
    opa.run(ak, bgk, cg);
    opa.run(ak, buk, cu);
  }
  device OutT* __restrict Dp = D + ulong(m0) * N + n0;
  const float wsg0 = PER_N ? 0.0f : wsg[0];
  const float wsu0 = PER_N ? 0.0f : wsu[0];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cg.get_capacity(); ++i) {
    if (cg.is_valid_element(i)) {
      auto idx = cg.get_multidimensional_index(i);
      if (int(idx[1]) < mr && int(idx[0]) < nr) {
        const float asv = as_p[m0 + idx[1]];
        float gv = float(cg[i]) * asv * (PER_N ? wsg[n0 + idx[0]] : wsg0);
        float uv = float(cu[i]) * asv * (PER_N ? wsu[n0 + idx[0]] : wsu0);
        if (BIAS) { gv += float(bg_p[n0 + idx[0]]); uv += float(bu_p[n0 + idx[0]]); }
        const float g = float(OutT(gv)), u = float(OutT(uv));
        Dp[ulong(idx[1]) * N + idx[0]] = OutT((g / (1.0f + exp(-g))) * u);
      }
    }
  }
}

#define I8PSW_ONE(NAME, T, PER_N, BIAS) \
kernel void i8mm_pswiglu_##NAME( \
    device int8_t* A [[buffer(0)]], device int8_t* Bg [[buffer(1)]], device int8_t* Bu [[buffer(2)]], \
    device T* D [[buffer(3)]], const device float* as_p [[buffer(4)]], \
    const device float* wsg [[buffer(5)]], const device float* wsu [[buffer(6)]], \
    const device T* bg_p [[buffer(7)]], const device T* bu_p [[buffer(8)]], \
    constant uint& M [[buffer(9)]], constant uint& N [[buffer(10)]], constant uint& K [[buffer(11)]], \
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  i8mm_pswiglu_impl<T, PER_N, BIAS>(A, Bg, Bu, D, as_p, wsg, wsu, bg_p, bu_p, M, N, K, tgid, sg); \
} \
kernel void i8mm_pswiglue_##NAME( \
    device int8_t* A [[buffer(0)]], device int8_t* Bg [[buffer(1)]], device int8_t* Bu [[buffer(2)]], \
    device T* D [[buffer(3)]], const device float* as_p [[buffer(4)]], \
    const device float* wsg [[buffer(5)]], const device float* wsu [[buffer(6)]], \
    const device T* bg_p [[buffer(7)]], const device T* bu_p [[buffer(8)]], \
    constant uint& M [[buffer(9)]], constant uint& N [[buffer(10)]], constant uint& K [[buffer(11)]], \
    uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) { \
  i8mm_pswiglue_impl<T, PER_N, BIAS>(A, Bg, Bu, D, as_p, wsg, wsu, bg_p, bu_p, M, N, K, tgid, sg); \
}
#define I8PSW(S, T) \
I8PSW_ONE(S##_n, T, true, false) I8PSW_ONE(S##_nb, T, true, true) \
I8PSW_ONE(S##_t, T, false, false) I8PSW_ONE(S##_tb, T, false, true)
"""


def _get_paired_lib(dtype):
    lib = _libs_paired.get(dtype)
    if lib is None:
        s, t = _MSL_TYPES[dtype]
        lib = torch.mps.compile_shader(f"{_MSL_PAIRED_BODY}\nI8PSW({s}, {t})\n")
        _libs_paired[dtype] = lib
    return lib


def _prep_wscale(ws):
    ws = ws.reshape(-1)
    if ws.dtype != torch.float32:
        ws = ws.float()
    return ws if ws.is_contiguous() else ws.contiguous()


def _prep_bias(b, dtype):
    if b is None:
        return None
    if b.dtype != dtype:
        b = b.to(dtype)
    return b if b.is_contiguous() else b.contiguous()


def _dispatch_paired_swiglu(a8, a_scale, wg, wsg, bg, wu, wsu, bu, out_dtype):
    M, K = a8.shape
    N = wg.shape[0]
    wsg = _prep_wscale(wsg)
    wsu = _prep_wscale(wsu)
    bg = _prep_bias(bg, out_dtype)
    bu = _prep_bias(bu, out_dtype)
    out = torch.empty(M, N, device=a8.device, dtype=out_dtype)
    name = f"{_ACT_SUFFIX[out_dtype]}_{'n' if wsg.numel() > 1 else 't'}{'' if bg is None else 'b'}"
    args = (a8, wg, wu, out, a_scale, wsg, wsu, out if bg is None else bg, out if bu is None else bu, M, N, K)
    lib = _get_paired_lib(out_dtype)
    tiles_m, full_n = -(-M // 64), N // 64   # M >= 64: see the callers
    if full_n:
        getattr(lib, "i8mm_pswiglu_" + name)(*args, threads=(tiles_m * full_n * 128, 1, 1), group_size=(128, 1, 1))
    if N % 64:
        getattr(lib, "i8mm_pswiglue_" + name)(*args, threads=(tiles_m * 128, 1, 1), group_size=(128, 1, 1))
    return out


def _verify_paired():
    if _env.get("ASFP8_PAIRED_SWIGLU", "").strip().lower() in ("0", "off", "false", "no"):
        return False
    if not _int8_ready():
        return False
    try:
        _get_paired_lib(torch.bfloat16)
    except Exception as e:
        print(f"{TAG} paired SwiGLU shader did not compile; using separate gate/up: {e!r}")
        return False
    g = torch.Generator().manual_seed(17)
    for M, N, K in ((256, 256, 512), (200, 200, 512), (317, 192, 256)):
        a8 = torch.randint(-127, 128, (M, K), generator=g, dtype=torch.int8).to("mps")
        asc = (torch.rand(M, generator=g) * 0.02 + 0.005).to("mps")
        wg = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8).to("mps")
        wu = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8).to("mps")
        for per_n in (True, False):
            wsg = ((torch.rand(N, generator=g) if per_n else torch.rand(1, generator=g)) * 0.02 + 0.005).to("mps")
            wsu = ((torch.rand(N, generator=g) if per_n else torch.rand(1, generator=g)) * 0.02 + 0.005).to("mps")
            for has_b in (False, True):
                bg = (torch.randn(N, generator=g) * 0.1).to(torch.bfloat16).to("mps") if has_b else None
                bu = (torch.randn(N, generator=g) * 0.1).to(torch.bfloat16).to("mps") if has_b else None
                rg = _int8_matmul(a8, asc, wg, wsg, bg, torch.bfloat16).float()
                ru = _int8_matmul(a8, asc, wu, wsu, bu, torch.bfloat16).float()
                ref = ((rg / (1.0 + torch.exp(-rg))) * ru).to(torch.bfloat16)
                got = _dispatch_paired_swiglu(a8, asc, wg, wsg, bg, wu, wsu, bu, torch.bfloat16)
                if not torch.equal(got, ref):
                    rel = ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()
                    if rel > 1e-3:
                        print(f"{TAG} paired SwiGLU self-check mismatch at {(M, N, K)} per_n={per_n} bias={has_b} (rel {rel:.3g}).")
                        return False
    return True


def _paired_swiglu_ready():
    r = _caps._kernel_ready.get("int8_paired")
    if r is not None:
        return r
    return _caps.kernel_ready("int8_paired", _verify_paired)


def _int8_paired_swiglu_from_q(a8, a_scale, wg, wsg, bg, wu, wsu, bu, out_dtype):
    """Return [M, N] out_dtype = silu(a @ wg^T) * (a @ wu^T) via one interleaved BK=32 INT8 kernel,
    or None if ineligible/unavailable so the caller falls back to two _int8_linear_from_q calls."""
    if not fused_ok() or out_dtype not in _ACT_SUFFIX:
        return None
    M, K = a8.shape
    if (M < 512 or K % 32 or wg.shape != wu.shape or wg.shape[1] != K or wg.shape[0] < 64
            or (wsg.numel() > 1) != (wsu.numel() > 1) or (bg is None) != (bu is None)):
        return None
    if not _paired_swiglu_ready():
        return None
    try:
        return _dispatch_paired_swiglu(a8, a_scale, wg, wsg, bg, wu, wsu, bu, out_dtype)
    except Exception as e:
        fused_failed("paired SwiGLU", e)
        return None


def _quantize_activation(x2d, rotate):
    """Rotate (ConvRot Hadamard, group 256) and per-row int8-quantize, in one pass."""
    M, K = x2d.shape
    q = torch.empty(M, K, device=x2d.device, dtype=torch.int8)
    scale = torch.empty(M, device=x2d.device, dtype=torch.float32)
    lib = _get_lib(x2d.dtype)
    suf = f"{_SUFFIX[x2d.dtype]}_{'r' if rotate else 'n'}"
    if K > 16384:
        getattr(lib, "rotq8p2_" + suf)(x2d, q, scale, K, threads=(M * 256, 1, 1), group_size=(256, 1, 1))
    elif K > 8192:
        getattr(lib, "rotq16_" + suf)(x2d, q, scale, K, threads=(M * 512, 1, 1), group_size=(512, 1, 1))
    elif K >= 2048:
        getattr(lib, "rotq8_" + suf)(x2d, q, scale, K, threads=(M * 256, 1, 1), group_size=(256, 1, 1))
    elif K >= 1024:
        getattr(lib, "rotq4_" + suf)(x2d, q, scale, K, threads=(M * 128, 1, 1), group_size=(128, 1, 1))
    else:
        getattr(lib, "rotq1_" + suf)(x2d, q, scale, M, K, threads=(M * 32, 1, 1), group_size=(256, 1, 1))
    return q, scale


def _int8_matmul(a8, a_scale, w8, w_scale, bias, out_dtype):
    M, K = a8.shape
    N = w8.shape[0]
    out = torch.empty(M, N, device=a8.device, dtype=out_dtype)
    name = f"{_SUFFIX[out_dtype]}_{'n' if w_scale.numel() > 1 else 't'}{'' if bias is None else 'b'}"
    args = (a8, w8, out, a_scale, w_scale, out if bias is None else bias, M, N, K)
    if M <= 192:
        slib = _get_small_lib(out_dtype)
        if M == 1 and K % 16 == 0:
            nsg = (N + 3) // 4
            getattr(slib, "i8_gemv_" + name)(*args, threads=(nsg * 32, 1, 1), group_size=(128, 1, 1))
            return out
        if M <= 16:
            tm, tn = 1, (N + 127) // 128
            getattr(slib, "i8_t16_" + name)(*args, threads=(tm * tn * 128, 1, 1), group_size=(128, 1, 1))
            return out
        if M <= 64:
            tm, tn = (M + 31) // 32, (N + 127) // 128
            getattr(slib, "i8_t32_" + name)(*args, threads=(tm * tn * 128, 1, 1), group_size=(128, 1, 1))
            return out
        tm, tn = (M + 31) // 32, (N + 127) // 128
        getattr(slib, "i8_t32x64_" + name)(*args, threads=(tm * tn * 64, 1, 1), group_size=(64, 1, 1))
        return out
    lib = _get_lib(out_dtype)
    tiles_m, full_n = -(-M // 64), N // 128   # M > 192 here
    if full_n:
        getattr(lib, "i8mm_" + name)(*args, threads=(tiles_m * full_n * 128, 1, 1), group_size=(128, 1, 1))
    if N % 128:
        getattr(lib, "i8mme_" + name)(*args, threads=(tiles_m * 128, 1, 1), group_size=(128, 1, 1))
    return out


_shared = None   # [x, convrot, q, scale] inside a shared_activation(x) block


@contextlib.contextmanager
def shared_activation(x, quantized=None):
    """The caller promises x is not modified inside this block, so every int8 projection of
    it (q/k/v of one input) shares one rotate + quantize. quantized = (convrot, q, scale)
    from the kernel that produced x; an inner block on the same x keeps the outer one's."""
    global _shared
    outer = _shared
    if quantized is None and outer is not None and outer[0] is x:
        yield
        return
    _shared = [x, *(quantized or (None, None, None))]
    try:
        yield
    finally:
        _shared = outer


def can_direct_int8(linear):
    """True when linear is our patched MixedPrecisionOps Linear with no instance-level
    forward override (e.g. BypassForwardHook LoRA) or PyTorch forward hooks."""
    return (
        getattr(type(linear), "_asfp8_int8_patched", False)
        and "forward" not in getattr(linear, "__dict__", ())
        and not getattr(linear, "comfy_force_forward", False)
        and not getattr(linear, "_forward_hooks", None)
        and not getattr(linear, "_forward_pre_hooks", None)
    )


# The fused activation -> int8 paths (here and in the model patches) skip the layer's own forward,
# so a kernel failure there would otherwise end the run instead of falling back like the Linear
# seam does. Every caller wraps them in try/except and reports through fused_failed(), which
# latches them off for the session; the caller then runs its unfused path.
_FUSED = "int8_fused"


def fused_ok():
    """False once a fused activation -> int8 path has failed in this session."""
    return _caps._kernel_ready.get(_FUSED) is not False


def fused_failed(where, e):
    if fused_ok():
        print(f"{TAG} fused int8 path failed in {where} ({e!r}); using the unfused path "
              f"for the rest of this session.")
    _caps.mark_kernel_failed(_FUSED)


def direct_int8_target(x, linear):
    """(weight, convrot) when linear can run directly from pre-quantized (q, scale) without
    allocating or passing through an intermediate activation tensor, else None."""
    if not _installed or not fused_ok() or not can_direct_int8(linear):
        return None
    if _dequant_enabled():
        _maybe_dequant_weight(linear, x)
    return _kernel_params(linear, x)


def _int8_linear_from_q(q, scale, weight, weight_scale, bias, out_shape, out_dtype):
    if bias is not None:
        if bias.dtype != out_dtype:
            bias = bias.to(out_dtype)
        if not bias.is_contiguous():
            bias = bias.contiguous()
    ws = weight_scale.reshape(-1)
    if ws.dtype != torch.float32:
        ws = ws.float()
    if not ws.is_contiguous():
        ws = ws.contiguous()
    out = _int8_matmul(q, scale, weight, ws, bias, out_dtype)
    return out.reshape(*out_shape, weight.shape[0])


_ACT_PREFIX = {"gelu_tanh": "gelu_rotq", "swiglu": "swiglu_rotq", "situ": "situ_rotq"}


def _fused_act_rotq(x, act, convrot, write_out, act_weight=None, act_eps=0.0):
    """Single-pass activation (gelu_tanh | swiglu | situ | rms_norm) + rotate + int8 quantize,
    with 2-pass streaming fallback for gelu_tanh / swiglu / situ when K_out > 16384."""
    K_in = x.shape[-1]
    K_out = K_in // 2 if act in ("swiglu", "situ") else K_in
    x2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, K_in).contiguous()
    M = x2d.shape[0]
    q = torch.empty(M, K_out, device=x.device, dtype=torch.int8)
    scale = torch.empty(M, device=x.device, dtype=torch.float32)
    out = torch.empty(*x.shape[:-1], K_out, device=x.device, dtype=x.dtype) if write_out else x2d
    lib = _get_act_lib(x.dtype)
    tail = f"{_ACT_SUFFIX[x.dtype]}_{'r' if convrot else 'n'}_{'o' if write_out else 'n'}"
    if act == "rms_norm":
        nsg = 8 if K_out <= 8192 else 16
        has_w = 1 if act_weight is not None else 0
        w_buf = act_weight.to(device=x.device, dtype=x.dtype).contiguous() if has_w else x2d
        eps = float(torch.finfo(x.dtype).eps if act_eps is None else act_eps)
        kname = f"rmsnorm_rotq_{nsg}_{tail}"
        getattr(lib, kname)(x2d, w_buf, out, q, scale, K_out, has_w, eps,
                            threads=(M * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    else:
        prefix = _ACT_PREFIX[act]
        if K_out > 16384:
            nsg = 8
            kname = f"{prefix}_2p_{tail}"
        else:
            nsg = 8 if K_out <= 8192 else 16
            kname = f"{prefix}_{nsg}_{tail}"
        getattr(lib, kname)(x2d, out, q, scale, K_out,
                            threads=(M * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return (out if write_out else None), q, scale


def _verify_act():
    """Verify fused gelu_tanh / swiglu / situ / rms_norm + rotate + quantize kernels against
    the fp32 activation (rounded once to bf16) followed by rotq across 8-SG, 16-SG, and 2-pass
    widths, both rotation settings, and write_out=True/False agreement."""
    if not _int8_ready():
        return False
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(2)
    for K in (512, 8448):
        x = (torch.randn(5, 2 * K, generator=g) * 2).to(torch.bfloat16)
        w_rn = (torch.randn(K, generator=g) * 0.5 + 1.0).to(torch.bfloat16)
        xh, xg = x[:, :K].float(), x[:, K:].float()
        situ_want = (4.0 * torch.tanh(xg / 4.0) * torch.sigmoid(xg)) * (25.0 * torch.tanh(xh / 25.0))
        rn_want_w = F.rms_norm(x[:, :K].float(), (K,), weight=w_rn.float(), eps=1e-6)
        rn_want_nw = F.rms_norm(x[:, :K].float(), (K,), eps=1e-6)
        cases = [
            ("gelu_tanh", x[:, :K], F.gelu(xh, approximate="tanh"), None, 0.0),
            ("swiglu", x, F.silu(xh) * xg, None, 0.0),
            ("situ", x, situ_want, None, 0.0),
            ("rms_norm", x[:, :K], rn_want_w, w_rn.to("mps"), 1e-6),
            ("rms_norm", x[:, :K], rn_want_nw, None, 1e-6),
        ]
        for act, inp, want, aw, aeps in cases:
            want = want.to(torch.bfloat16).to("mps")
            inp_mps = inp.contiguous().to("mps")
            for rot in (True, False):
                out, q, s = _fused_act_rotq(inp_mps, act, rot, True, act_weight=aw, act_eps=aeps)
                _, q2, s2 = _fused_act_rotq(inp_mps, act, rot, False, act_weight=aw, act_eps=aeps)
                qr, sr = _quantize_activation(want, rot)
                dq = (q.int() - qr.int()).abs()
                bad = (not (torch.equal(q, q2) and torch.equal(s, s2)) or dq.max().item() > 1
                       or (dq > 0).float().mean().item() > 0.1
                       or ((s - sr).abs() / sr).max().item() > 0.02
                       or ((out.float() - want.float()).norm() / want.float().norm()).item() > 0.01)
                if bad:
                    print(f"{TAG} fused {act} quantize self-check mismatch (K={K}, rotate={rot}); "
                          f"using the unfused path.")
                    return False
    # Verify 2-pass streaming fallback above 16384 (e.g. wide SwiGLU MLPs like F=18432).
    K2 = 16640
    x2 = (torch.randn(2, 2 * K2, generator=g) * 2).to(torch.bfloat16)
    want2 = (F.silu(x2[:, :K2].float()) * x2[:, K2:].float()).to(torch.bfloat16).to("mps")
    out, q, s = _fused_act_rotq(x2.contiguous().to("mps"), "swiglu", True, True)
    _, q2, s2 = _fused_act_rotq(x2.contiguous().to("mps"), "swiglu", True, False)
    qr, sr = _quantize_activation(want2, True)
    dq = (q.int() - qr.int()).abs()
    if (not (torch.equal(q, q2) and torch.equal(s, s2)) or dq.max().item() > 1
            or (dq > 0).float().mean().item() > 0.1
            or ((s - sr).abs() / sr).max().item() > 0.02
            or ((out.float() - want2.float()).norm() / want2.float().norm()).item() > 0.01):
        print(f"{TAG} fused swiglu 2-pass self-check mismatch (K={K2}); using the unfused path.")
        return False
    return True


def _act_ready():
    r = _caps._kernel_ready.get("int8_act")
    if r is not None:
        return r
    return _caps.kernel_ready("int8_act", _verify_act)


def quant_target(x, *linears):
    """The convrot flag to pre-quantize x (a projection input about to be produced, or a tensor
    like it) with, from the first of linears that will run the W8A8 kernel on it; None if none will."""
    if not _installed or x.dtype not in _SUFFIX or x.shape[-1] % 256:
        return None
    for linear in linears:
        params = _kernel_params(linear, x)
        if params is not None:
            return params[1]
    return None


def _int8_linear_kernel(x, weight, weight_scale, bias, convrot):
    s = _shared
    if s is not None and s[0] is x:
        if s[2] is None or s[1] != convrot:
            x2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, x.shape[-1]).contiguous()
            s[1:] = convrot, *_quantize_activation(x2d, convrot)
        q, scale = s[2], s[3]
    else:
        x2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, x.shape[-1]).contiguous()
        q, scale = _quantize_activation(x2d, convrot)
    return _int8_linear_from_q(q, scale, weight, weight_scale, bias, x.shape[:-1], x.dtype)


def _verify():
    """The contract _caps.kernel_ready expects: build the bf16 library, then check numerics
    (rotation and GEMM, full/edge/small-M/GEMV paths included) against a float reference."""
    global _lib
    try:
        _lib = _get_lib(torch.bfloat16)
    except Exception as e:
        print(f"{TAG} int8 shader did not compile; using comfy's int8 path: {e!r}")
        return False
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
    g = torch.Generator().manual_seed(0)
    H = _build_hadamard(256, dtype=torch.float32)
    # every GEMM path: full + edge tiles (M=200), GEMV (M=1), thin tiles (16, 40, 140),
    # and every single-pass rotq width (512: rotq1, 1024: rotq4, 2048: rotq8, 8448: rotq16)
    for M, N, K in ((200, 200, 512), (1, 200, 2048), (16, 200, 512), (40, 200, 1024),
                    (140, 200, 512), (4, 64, 8448)):
        x = torch.randn(M, K, generator=g).to(torch.bfloat16)
        w = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
        xr = _rotate_activation(x.float(), H, 256)
        ref = xr @ (w.float() * 0.01).t()
        q, scale = _quantize_activation(x.to("mps"), True)
        out = _int8_matmul(q, scale, w.to("mps"), torch.tensor([0.01], device="mps"), None, torch.bfloat16).cpu().float()
        err = ((out - ref).norm() / ref.norm()).item()
        if not err < 0.02:
            print(f"{TAG} self-check mismatch at {(M, N, K)} (rel err {err:.3g}); using comfy's int8 path.")
            return False
    return True


def _kernel_params(self, input):
    """(weight, convrot) when this layer's forward takes the kernel W8A8 path on input, else None.

    The shader is compiled only after every cheap eligibility gate passes, so a model
    with no int8 layers never pays for it.
    """
    w = getattr(self, "weight", None)
    if getattr(w, "_layout_cls", None) != "TensorWiseINT8Layout":
        return None
    QuantizedTensor = _get_qtensor_cls()

    if not isinstance(input, torch.Tensor) or input.device.type != "mps":
        return None
    if training(input, w, getattr(self, "bias", None)):
        return None
    if isinstance(input, QuantizedTensor) or input.dtype not in _SUFFIX:
        return None
    if input.numel() == 0 or input.shape[-1] % 256:
        return None
    if not isinstance(w, QuantizedTensor):
        return None
    # offloaded weight: transient, so let comfy's forward cast it in rather than
    # latch mark_kernel_failed for the session
    if w.device.type != "mps":
        return None
    # only the checkpoint's own full_precision_matrix_mult opts out: comfy also sets
    # _full_precision_mm for every int8 layer on MPS (format "disabled" there), which
    # is exactly the case this kernel exists for
    if getattr(self, "_full_precision_mm_config", False):
        return None
    # deliberately no comfy_force_cast_weights check: on a quantized weight that
    # cast IS the per-call dequant/un-rotation this path exists to bypass
    if len(getattr(self, "weight_function", [])) or len(getattr(self, "bias_function", [])):
        return None
    # AWQ input scaling is applied in comfy's Linear.forward, which this path bypasses
    if getattr(self, "pre_quant_scale", None) is not None:
        return None

    qdata = w._qdata
    if (qdata.dim() != 2 or qdata.dtype != torch.int8 or qdata.device.type != "mps"
            or not qdata.is_contiguous() or qdata.shape[1] != input.shape[-1]):
        return None
    params = w._params
    # the kernel reads row-major (N, K) codes: not transposed, not comfy-kitchen's tiled order
    if getattr(params, "transposed", False) or getattr(params, "tiled", False):
        return None
    wscale = getattr(params, "scale", None)
    if wscale is None or wscale.device.type != "mps" or wscale.numel() not in (1, qdata.shape[0]):
        return None
    bias = getattr(self, "bias", None)
    if bias is not None and (bias.device.type != "mps" or bias.numel() != qdata.shape[0]):
        return None
    convrot = getattr(params, "convrot", False)
    if convrot and getattr(params, "convrot_groupsize", 256) != 256:
        return None

    if not _int8_ready():
        return None
    return w, convrot


def _try_int8_kernel_forward(self, input):
    """Return the layer output via the kernel W8A8 path, or None to fall back."""
    try:
        kp = _kernel_params(self, input)
        if kp is None:
            return None
        w, convrot = kp
        return _int8_linear_kernel(input, w._qdata, w._params.scale, self.bias, convrot)
    except Exception as e:
        # latch off: verification already passed, so this repeats on every later layer
        if _caps._kernel_ready.get("int8"):
            print(f"{TAG} kernel forward failed ({e!r}); using comfy's int8 path "
                  f"for the rest of this session.")
        _caps.mark_kernel_failed("int8")
        return None


def _kernel_owns(linear, x):
    """Would this layer's forward take the kernel? Cheap checks first; the build last."""
    QuantizedTensor = _get_qtensor_cls()
    w = getattr(linear, "weight", None)
    if not (isinstance(w, QuantizedTensor) and getattr(w, "_layout_cls", None) == "TensorWiseINT8Layout"
            and w.device.type == "mps" and isinstance(x, torch.Tensor) and not isinstance(x, QuantizedTensor)
            and x.device.type == "mps" and x.dtype in _SUFFIX
            and not getattr(linear, "_full_precision_mm_config", False)
            and getattr(linear, "pre_quant_scale", None) is None
            and not getattr(linear, "weight_function", None)
            and not getattr(linear, "bias_function", None)):
        return False
    params = getattr(w, "_params", None)
    if params is None or getattr(params, "transposed", False) or getattr(params, "tiled", False):
        return False
    return _int8_ready()


_DEQUANT_MODE = None


def _dequant_enabled():
    """Opt-in gate for once-at-load weight dequant, plus a >= 48 GiB total-RAM check.

    Opt-in because the plain copy lands after comfy's model_management has budgeted
    around the loaded int8 size.
    """
    global _DEQUANT_MODE
    if _DEQUANT_MODE is None:
        import os
        v = _env.get("ASFP8_INT8_DEQUANT", "").strip().lower()
        _DEQUANT_MODE = False
        if v in ("1", "on", "true"):
            try:
                import psutil
                _DEQUANT_MODE = psutil.virtual_memory().total >= 48 * (1 << 30)
                if not _DEQUANT_MODE:
                    print(f"{TAG} ASFP8_INT8_DEQUANT=1 ignored: needs >= 48 GiB RAM "
                          f"for the dequantised weight copy.")
            except Exception:
                _DEQUANT_MODE = False
    return _DEQUANT_MODE


def _maybe_dequant_weight(self, input):
    """One-off per layer: replace an eligible int8 (or fp16) weight with a plain
    tensor in the compute dtype, resident on MPS.

    At M=1..2 the per-call rotate/quant/rescale dispatch overhead dominates the matmul,
    so paying the dequant once is faster and numerically identical to comfy's W8A16.
    """
    if getattr(self, "_asfp8_deq_done", False):
        return
    try:
        from comfy_kitchen.tensor import QuantizedTensor

        # checks before the flag are properties of this call, so leave it unset for a
        # later one; everything past it is a stable property of the layer
        if not isinstance(input, torch.Tensor) or isinstance(input, QuantizedTensor):
            return
        if input.device.type != "mps":
            return
        # half precision only: fp32 would double the copy the RAM gate budgets for
        if input.dtype not in (torch.float16, torch.bfloat16):
            return
        # offloaded weight: dequantising would pull a bigger copy back onto the GPU
        # and undo the offload
        w = getattr(self, "weight", None)
        if w is None or getattr(w, "device", None) is None or w.device.type != "mps":
            return
        self._asfp8_deq_done = True
        if getattr(self, "_full_precision_mm_config", False):
            return
        if len(getattr(self, "weight_function", [])) or len(getattr(self, "bias_function", [])):
            return

        if isinstance(w, QuantizedTensor):
            if getattr(w, "_layout_cls", None) != "TensorWiseINT8Layout":
                return
            if getattr(w._params, "transposed", False):
                return
            plain = w.dequantize()
        elif isinstance(w, torch.Tensor) and w.dtype == torch.float16 and w.dtype != input.dtype:
            plain = w.detach()
        else:
            return
        if plain.dtype != input.dtype:
            plain = plain.to(input.dtype)
        if plain.device.type != "mps":
            plain = plain.to("mps")
        self.weight = torch.nn.Parameter(plain.contiguous(), requires_grad=False)
        b = getattr(self, "bias", None)
        if isinstance(b, torch.Tensor) and not isinstance(b, QuantizedTensor) and b.dtype != input.dtype:
            self.bias = torch.nn.Parameter(b.detach().to(device="mps", dtype=input.dtype), requires_grad=False)
        self.comfy_force_cast_weights = False
    except Exception as e:
        # latch on failure too, or the same error prints on every call
        self._asfp8_deq_done = True
        print(f"{TAG} weight dequant skipped ({e!r})")


def _maybe_dequant_embedding(self, dtype_hint):
    """One-off per Embedding: replace an int8 (or fp16) table with a plain tensor in
    the compute dtype, so cast_bias_weight stops casting it on every lookup."""
    if getattr(self, "_asfp8_deq_done", False):
        return
    try:
        from comfy_kitchen.tensor import QuantizedTensor

        w = self.weight
        # off-MPS is transient (offload), so leave the flag unset for a later call
        if w is None or w.device.type != "mps":
            return
        self._asfp8_deq_done = True
        if len(getattr(self, "weight_function", [])) or len(getattr(self, "bias_function", [])):
            return
        # half precision only, same memory budget as _maybe_dequant_weight
        if dtype_hint not in (torch.float16, torch.bfloat16):
            dtype_hint = None
        target = dtype_hint if dtype_hint is not None else torch.bfloat16
        if isinstance(w, QuantizedTensor):
            plain = w.dequantize().to(target)
        elif isinstance(w, torch.Tensor) and w.dtype == torch.float16 and w.dtype != target:
            plain = w.detach().to(target)
        else:
            return
        self.weight = torch.nn.Parameter(plain.contiguous(), requires_grad=False)
        self.comfy_force_cast_weights = False
    except Exception as e:
        self._asfp8_deq_done = True
        print(f"{TAG} embedding dequant skipped ({e!r})")


def install():
    global _installed
    if _installed:
        return
    if sys.platform != "darwin":
        return
    from . import _caps
    if not _caps.resolve("ASFP8_INT8_EXT", default_on=True, cap=_caps.shader_gate):
        return
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return

    # pick_operations() calls the factory by module name at model load, so wrapping
    # the module attribute is enough
    try:
        import comfy.ops as ops

        orig_factory = ops.mixed_precision_ops
        if getattr(orig_factory, "_asfp8_wrapped", False):
            _installed = True
            return

        def wrapped_factory(*a, **k):
            cls = orig_factory(*a, **k)
            linear_cls = getattr(cls, "Linear", None)
            if linear_cls is not None and not getattr(linear_cls, "_asfp8_int8_patched", False):
                orig_forward = linear_cls.forward
                # the kernel path stands in for this forward's quantized branch: warn if it moved
                from . import _upstream
                _upstream.matches("comfy.ops:mixed_precision_ops.<locals>.MixedPrecisionOps.Linear.forward",
                                  orig_forward, TAG)

                def forward(self, input, *args, **kwargs):
                    if training(input, getattr(self, "weight", None), getattr(self, "bias", None)):
                        return orig_forward(self, input, *args, **kwargs)
                    if _dequant_enabled():
                        _maybe_dequant_weight(self, input)
                    res = _try_int8_kernel_forward(self, input)
                    if res is not None:
                        return res
                    return orig_forward(self, input, *args, **kwargs)

                linear_cls.forward = forward
                linear_cls._asfp8_int8_patched = True
            emb_cls = getattr(cls, "Embedding", None)
            if emb_cls is not None and not getattr(emb_cls, "_asfp8_int8_patched", False):
                orig_emb_forward = emb_cls.forward

                def emb_forward(self, input, *args, **kwargs):
                    if _dequant_enabled():
                        hint = kwargs.get("out_dtype", args[0] if args else None)
                        _maybe_dequant_embedding(self, hint)
                    return orig_emb_forward(self, input, *args, **kwargs)

                emb_cls.forward = emb_forward
                emb_cls._asfp8_int8_patched = True
            return cls

        wrapped_factory._asfp8_wrapped = True
        ops.mixed_precision_ops = wrapped_factory

        # ops.linear_input_act reads linear.weight directly and never calls Linear.forward,
        # so the dequant has to hook here too, and an int8 layer whose format comfy did not
        # disable (e.g. the MiniMax H3 VAE) would run comfy_kitchen's int8_linear, i.e.
        # torch._int_mm in fp32 on MPS. getattr: a comfy without it must not abort install().
        orig_lia = getattr(ops, "linear_input_act", None)
        if orig_lia is not None and not getattr(orig_lia, "_asfp8_deq_wrapped", False):
            from . import _upstream
            _upstream.matches("comfy.ops:linear_input_act", orig_lia, TAG)
            _ia_weight_ctx = getattr(ops, "_input_act_weight", None)

            def linear_input_act(linear, x, input_act, act_weight=None, act_eps=0.0,
                                 residual=None, residual_scale=None):
                if training(x, act_weight, getattr(linear, "weight", None), getattr(linear, "bias", None)):
                    return orig_lia(linear, x, input_act, act_weight, act_eps, residual, residual_scale)
                if _dequant_enabled():
                    _maybe_dequant_weight(linear, x)
                if _kernel_owns(linear, x):
                    if (input_act in ("gelu_tanh", "swiglu", "situ", "rms_norm") and _lib is not None
                            and x.dtype in _ACT_SUFFIX and x.numel() > 0 and fused_ok()):
                        halves = input_act in ("swiglu", "situ")
                        K_in = x.shape[-1]
                        K_out = K_in // 2 if halves else K_in
                        if (K_out > 0 and K_out % 256 == 0
                                and (not halves or K_in % 2 == 0)
                                and (input_act != "rms_norm" or K_out <= 16384)):
                            kp = _kernel_params(linear, x if K_out == K_in else x[..., :K_out])
                            if kp is not None and kp[0].shape[1] == K_out and _act_ready():
                                w, convrot = kp
                                out = act_out = None
                                with (_ia_weight_ctx(x, input_act, act_weight, act_eps)
                                      if (input_act == "rms_norm" and _ia_weight_ctx is not None)
                                      else contextlib.nullcontext((act_weight, act_eps))) as (w_act, eps_act):
                                    w_ok = (input_act != "rms_norm" or w_act is None
                                            or (isinstance(w_act, torch.Tensor) and w_act.ndim == 1
                                                and w_act.shape[0] == K_out))
                                    if w_ok:
                                        try:
                                            if can_direct_int8(linear):
                                                _, q, scale = _fused_act_rotq(
                                                    x, input_act, convrot, write_out=False,
                                                    act_weight=w_act, act_eps=eps_act)
                                                out = _int8_linear_from_q(
                                                    q, scale, w._qdata, w._params.scale,
                                                    linear.bias, x.shape[:-1], x.dtype)
                                            else:
                                                act_out, q, scale = _fused_act_rotq(
                                                    x, input_act, convrot, write_out=True,
                                                    act_weight=w_act, act_eps=eps_act)
                                        except Exception as e:
                                            fused_failed("linear_input_act", e)
                                if act_out is not None:
                                    # the module call (outside the try) keeps its hooks, e.g. a bypass LoRA
                                    with shared_activation(act_out, (convrot, q, scale)):
                                        out = linear(act_out)
                                if out is not None:
                                    return out if residual is None else torch.addcmul(residual, out, residual_scale)
                    # the module call keeps instance-level hooks (LoRA bypass) in the path
                    out = linear(ops._eager_input_act(x, input_act, act_weight, act_eps))
                    return out if residual is None else torch.addcmul(residual, out, residual_scale)
                return orig_lia(linear, x, input_act, act_weight, act_eps, residual, residual_scale)

            linear_input_act._asfp8_deq_wrapped = True
            ops.linear_input_act = linear_input_act
    except Exception as e:
        print(f"{TAG} could not wrap mixed_precision_ops: {e!r}")
        return

    _installed = True
    deq = "on" if _dequant_enabled() else "off"
    print(
        f"{TAG} INT8 Linear seam installed on MPS (W8A8: fused rotate+quant, "
        f"int8 matmul2d; per-call weight dequant bypassed). The shader compiles and "
        f"runs its self-check on the first int8 layer, and only routes if that passes. "
        f"Once-at-load weight dequant: {deq} (opt-in: ASFP8_INT8_DEQUANT=1, "
        f"needs >= 48 GiB RAM)."
    )
