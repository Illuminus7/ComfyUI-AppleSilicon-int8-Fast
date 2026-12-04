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

TAG = "[AppleSilicon-int8-Fast/int8_kernel]"

_installed = False
_lib = None
_lib_small = None
_lib_act = None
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

_MSL = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
""" + ROWQ_MSL + r"""
// Rotate + per-row int8 quantize: 1 simdgroup/row for small K (< 1024), 4 or 8 simdgroups/row for
// wide K (saturates unified memory bandwidth, ~1.25-3.2x faster than 1 SG/row). Compile-time ROT
// avoids branch overhead and folds 0.0625f into the row scale.
template <typename T, bool ROT>
inline void rotq_1sg(const device T* x, device char* q, device float* scale, uint M, uint K, uint t, uint lane) {
  const uint row = t / 32;
  if (row >= M) return;
  x += ulong(row) * K;
  q += ulong(row) * K;
  float v[8];
  float amax = 0.0f;
  for (uint g = 0; g < K; g += 256) {
    load_group_unscaled<T, ROT>(x + g, lane, v);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(v[j]));
  }
  amax = simd_max(amax);
  const float hscale = ROT ? 0.0625f : 1.0f;
  const float s = max(amax * hscale / 127.0f, 1e-30f), inv = hscale / s;
  if (lane == 0) scale[row] = s;
  for (uint g = 0; g < K; g += 256) {
    load_group_unscaled<T, ROT>(x + g, lane, v);
    device char4* qv = (device char4*)(q + g + lane * 8);
    qv[0] = char4(clamp(rint(float4(v[0], v[1], v[2], v[3]) * inv), -127.0f, 127.0f));
    qv[1] = char4(clamp(rint(float4(v[4], v[5], v[6], v[7]) * inv), -127.0f, 127.0f));
  }
}

template <typename T, bool ROT, int NSG>
inline void rotq_msg(const device T* x, device char* q, device float* scale, uint K,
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
  rotq_msg<T, ROT, 4>(x, q, scale, K, row, sg, lane, red); \
} \
kernel void rotq8_##S##_##RS(const device T* x [[buffer(0)]], device char* q [[buffer(1)]], device float* scale [[buffer(2)]], \
                             constant uint& K [[buffer(3)]], uint row [[threadgroup_position_in_grid]], \
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[8]; \
  rotq_msg<T, ROT, 8>(x, q, scale, K, row, sg, lane, red); \
}
#define ROTQ_T(S, T) ROTQ_ONE(S, T, r, true) ROTQ_ONE(S, T, n, false)
ROTQ_T(bf16, bfloat)
ROTQ_T(f16, half)
ROTQ_T(f32, float)

// D[M,N] = (A[M,K] @ B[N,K]^T) * a_scale[m] * w_scale[n or 0] (+ bias[n]), int8 operands, int32 acc.
// Tiles run in bands of GM row tiles walking N so threadgroups in flight share B (weight) tiles in
// L2/SLC. Each threadgroup runs 4 independent execution_simdgroup (32x64) matmul2d ops in a 2x2
// grid (64x128 total) with dynamic_extent K and mode::multiply, eliminating cross-simdgroup barriers
// and accumulator zero-init. Partial tiles take i8mme; small M takes dedicated GEMV / thin-tile kernels.
constant constexpr int BM = 64, BN = 128, GM = 32;

template <typename OutT, bool PER_N, bool BIAS>
inline void i8mm(device int8_t* A, device int8_t* B, device OutT* D, const device float* a_scale,
                 const device float* w_scale, const device OutT* bias, uint M_, uint N_, uint K_,
                 uint3 tgid, uint sg) {
  const int M = M_, N = N_, K = K_;
  const int tiles_m = M / BM, tiles_n = N / BN;
  const int per = GM * tiles_n, first = int(tgid.x) / per * GM, t = int(tgid.x) % per, gsz = min(GM, tiles_m - first);
  const int n0_base = t / gsz * BN, m0_base = (first + t % gsz) * BM;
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

// the tiles i8mm leaves: the partial last row band, then the partial last column
template <typename OutT, bool PER_N, bool BIAS>
inline void i8mme(device int8_t* A, device int8_t* B, device OutT* D, const device float* a_scale,
                  const device float* w_scale, const device OutT* bias, uint M_, uint N_, uint K_,
                  uint3 tgid, uint sg) {
  const int M = M_, N = N_, K = K_;
  const int band = M % BM ? (N + BN - 1) / BN : 0, e = int(tgid.x);
  const int m0_base = e < band ? M / BM * BM : (e - band) * BM;
  const int n0_base = e < band ? e * BN : N / BN * BN;
  const int m0 = m0_base + int(sg >> 1) * 32;
  const int n0 = n0_base + int(sg & 1) * 64;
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
I8MM(bf16, bfloat)
I8MM(f16, half)
I8MM(f32, float)
"""

# Small-M INT8 GEMV (M=1) and narrow-tile matmul2d (M <= 192): compiled lazily on first small-M call.
# Saturates GPU cores and memory bandwidth when M is too small for 64x128 tiles (1.3-2.6x faster).
_MSL_SMALL = r"""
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
I8SMALL(bf16, bfloat)
I8SMALL(f16, half)
I8SMALL(f32, float)
"""

# Single-pass register-buffered activation + rotate + int8 quantize for ops.linear_input_act
# (gelu_tanh and swiglu): 1.5-2.0x faster than activation + rotq and skips allocating the intermediate
# bf16/f16 tensor when the linear has no bypass hook. Compiled lazily on first eligible call.
_MSL_ACT = r"""
#include <metal_stdlib>
using namespace metal;
""" + ROWQ_MSL + r"""
inline float4 gelu_tanh4(float4 x) {
  // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
  // = x / (1 + exp2(-2 * log2(e) * sqrt(2/pi) * (x + 0.044715 * x^3)))
  const float4 u2 = (x + 0.044715f * x * x * x) * (-2.30220660949f);
  return x / (1.0f + fast::exp2(u2));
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

#define ACT_ONE(ACT, IMPL, S, T, RS, ROT, OS, WOUT, NSG, MAXG) \
kernel void ACT##_##NSG##_##S##_##RS##_##OS(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], \
                                            device char* q [[buffer(2)]], device float* scale [[buffer(3)]], \
                                            constant uint& K [[buffer(4)]], uint row [[threadgroup_position_in_grid]], \
                                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSG]; \
  IMPL<T, ROT, WOUT, NSG, MAXG>(x, out, q, scale, K, row, sg, lane, red); \
}
#define ACT_WOUT(ACT, IMPL, S, T, RS, ROT) \
ACT_ONE(ACT, IMPL, S, T, RS, ROT, n, false, 8, 4) \
ACT_ONE(ACT, IMPL, S, T, RS, ROT, o, true,  8, 4) \
ACT_ONE(ACT, IMPL, S, T, RS, ROT, n, false, 16, 4) \
ACT_ONE(ACT, IMPL, S, T, RS, ROT, o, true,  16, 4)
#define ACT_T(S, T) \
ACT_WOUT(gelu_rotq, gelu_tanh_rotq_impl, S, T, r, true) \
ACT_WOUT(gelu_rotq, gelu_tanh_rotq_impl, S, T, n, false) \
ACT_WOUT(swiglu_rotq, swiglu_rotq_impl, S, T, r, true) \
ACT_WOUT(swiglu_rotq, swiglu_rotq_impl, S, T, n, false)
ACT_T(bf16, bfloat)
ACT_T(f16, half)
"""

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
_ACT_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}


def _get_small_lib():
    global _lib_small
    if _lib_small is None:
        _lib_small = torch.mps.compile_shader(_MSL_SMALL)
    return _lib_small


def _get_act_lib():
    global _lib_act
    if _lib_act is None:
        _lib_act = torch.mps.compile_shader(_MSL_ACT)
    return _lib_act


def _quantize_activation(x2d, rotate):
    """Rotate (ConvRot Hadamard, group 256) and per-row int8-quantize, in one pass."""
    M, K = x2d.shape
    q = torch.empty(M, K, device=x2d.device, dtype=torch.int8)
    scale = torch.empty(M, device=x2d.device, dtype=torch.float32)
    suf = f"{_SUFFIX[x2d.dtype]}_{'r' if rotate else 'n'}"
    if K >= 2048:
        getattr(_lib, "rotq8_" + suf)(x2d, q, scale, K, threads=(M * 256, 1, 1), group_size=(256, 1, 1))
    elif K >= 1024:
        getattr(_lib, "rotq4_" + suf)(x2d, q, scale, K, threads=(M * 128, 1, 1), group_size=(128, 1, 1))
    else:
        getattr(_lib, "rotq1_" + suf)(x2d, q, scale, M, K, threads=(M * 32, 1, 1), group_size=(256, 1, 1))
    return q, scale


def _int8_matmul(a8, a_scale, w8, w_scale, bias, out_dtype):
    M, K = a8.shape
    N = w8.shape[0]
    out = torch.empty(M, N, device=a8.device, dtype=out_dtype)
    name = f"{_SUFFIX[out_dtype]}_{'n' if w_scale.numel() > 1 else 't'}{'' if bias is None else 'b'}"
    args = (a8, w8, out, a_scale, w_scale, out if bias is None else bias, M, N, K)
    if M <= 192:
        slib = _get_small_lib()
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
    full_m, full_n = M // 64, N // 128
    if full_m and full_n:
        getattr(_lib, "i8mm_" + name)(*args, threads=(full_m * full_n * 128, 1, 1), group_size=(128, 1, 1))
    edge = (-(-N // 128) if M % 64 else 0) + (full_m if N % 128 else 0)
    if edge:
        getattr(_lib, "i8mme_" + name)(*args, threads=(edge * 128, 1, 1), group_size=(128, 1, 1))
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
    if bias is not None and bias.dtype != out_dtype:
        bias = bias.to(out_dtype)
    ws = weight_scale.reshape(-1)
    if ws.dtype != torch.float32:
        ws = ws.float()
    out = _int8_matmul(q, scale, weight, ws, bias, out_dtype)
    return out.reshape(*out_shape, weight.shape[0])


def _fused_act_rotq(x, act, convrot, write_out):
    """Single-pass activation (gelu_tanh | swiglu) + rotate + int8 quantize for K_out <= 16384."""
    K_in = x.shape[-1]
    K_out = K_in // 2 if act == "swiglu" else K_in
    x2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, K_in).contiguous()
    M = x2d.shape[0]
    nsg = 8 if K_out <= 8192 else 16
    prefix = "swiglu_rotq" if act == "swiglu" else "gelu_rotq"
    kname = f"{prefix}_{nsg}_{_ACT_SUFFIX[x.dtype]}_{'r' if convrot else 'n'}_{'o' if write_out else 'n'}"
    q = torch.empty(M, K_out, device=x.device, dtype=torch.int8)
    scale = torch.empty(M, device=x.device, dtype=torch.float32)
    out = torch.empty(*x.shape[:-1], K_out, device=x.device, dtype=x.dtype) if write_out else x2d
    getattr(_get_act_lib(), kname)(x2d, out, q, scale, K_out, threads=(M * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return (out if write_out else None), q, scale


def _verify_act():
    """The fused gelu_tanh / swiglu + rotate + quantize kernels against the activation computed
    in fp32 (rounded once to bf16) followed by the separate rotq pass: both thread counts (K <= 8192
    and above), both rotation settings, and the write-out variant agreeing with the other one.
    The int8 values may differ by one level where the bf16 activation rounds differently."""
    if not _int8_ready():
        return False
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(2)
    for K in (512, 8448):
        x = (torch.randn(5, 2 * K, generator=g) * 2).to(torch.bfloat16)
        refs = {"gelu_tanh": (x[:, :K], F.gelu(x[:, :K].float(), approximate="tanh")),
                "swiglu": (x, F.silu(x[:, :K].float()) * x[:, K:].float())}
        for act, (inp, want) in refs.items():
            want = want.to(torch.bfloat16).to("mps")
            for rot in (True, False):
                out, q, s = _fused_act_rotq(inp.contiguous().to("mps"), act, rot, True)
                _, q2, s2 = _fused_act_rotq(inp.contiguous().to("mps"), act, rot, False)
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
    """The contract _caps.kernel_ready expects: build the library, then check numerics
    (rotation and GEMM, full/edge/small-M/GEMV paths included) against a float reference."""
    global _lib
    try:
        _lib = torch.mps.compile_shader(_MSL)
    except Exception as e:
        print(f"{TAG} int8 shader did not compile; using comfy's int8 path: {e!r}")
        return False
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
    g = torch.Generator().manual_seed(0)
    H = _build_hadamard(256, dtype=torch.float32)
    # every GEMM path: full + edge tiles (M=200), GEMV (M=1), the thin tiles (M=16: t16, 40: t32,
    # 140: t32x64), and every rotq width (K=512: rotq1, 1024: rotq4, 2048: rotq8)
    for M, N, K in ((200, 200, 512), (1, 200, 2048), (16, 200, 512), (40, 200, 1024), (140, 200, 512)):
        x = torch.randn(M, K, generator=g).to(torch.bfloat16)
        w = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
        xr = _rotate_activation(x.float(), H, 256)
        ref = xr @ (w.float() * 0.01).t()
        q, scale = _quantize_activation(x.to("mps"), True)
        out = _int8_matmul(q, scale, w.to("mps"), torch.tensor([0.01], device="mps"), None, torch.float32).cpu()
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

    params = w._params
    # the kernel reads row-major (N, K) codes: not transposed, not comfy-kitchen's tiled order
    if getattr(params, "transposed", False) or getattr(params, "tiled", False):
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
            and w.device.type == "mps" and isinstance(x, torch.Tensor) and x.device.type == "mps"
            and x.dtype in _SUFFIX and not getattr(linear, "_full_precision_mm_config", False)):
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
        if getattr(self, "_full_precision_mm", False):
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
            def linear_input_act(linear, x, input_act, act_weight=None, act_eps=0.0,
                                 residual=None, residual_scale=None):
                if _dequant_enabled():
                    _maybe_dequant_weight(linear, x)
                if _kernel_owns(linear, x):
                    if (input_act in ("gelu_tanh", "swiglu") and _lib is not None
                            and x.dtype in _ACT_SUFFIX and x.numel() > 0 and fused_ok()):
                        K_in = x.shape[-1]
                        K_out = K_in // 2 if input_act == "swiglu" else K_in
                        if (K_out > 0 and K_out <= 16384 and K_out % 256 == 0
                                and (input_act != "swiglu" or K_in % 2 == 0)):
                            kp = _kernel_params(linear, x if K_out == K_in else x[..., :K_out])
                            if kp is not None and kp[0].shape[1] == K_out and _act_ready():
                                w, convrot = kp
                                out = act_out = None
                                try:
                                    if can_direct_int8(linear):
                                        _, q, scale = _fused_act_rotq(x, input_act, convrot, write_out=False)
                                        out = _int8_linear_from_q(q, scale, w._qdata, w._params.scale,
                                                                  linear.bias, x.shape[:-1], x.dtype)
                                    else:
                                        act_out, q, scale = _fused_act_rotq(x, input_act, convrot, write_out=True)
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
