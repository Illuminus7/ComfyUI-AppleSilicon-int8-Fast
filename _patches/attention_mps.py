"""Patch: back ComfyUI's optimized attention on MPS with a Neural-Accelerator flash kernel.

On MPS ComfyUI selects attention_sub_quad (chunked baddbmm + softmax, ~23 TFLOPS on an
M5 Max). This shader runs S = QK^T and O += PV as matmul2d on the tensor units with the
online softmax in threadgroup memory (~47 TFLOPS at Krea2/Flux shapes), never forms the
score matrix, and reads GQA k/v heads in place. Masked or otherwise unsupported calls go
to the attention function ComfyUI picked. DEFAULT ON where the shader builds and passes
its self-check; ASFP8_ATTENTION=off disables.
"""

import contextvars
import functools
import sys

import torch

TAG = "[AppleSilicon-int8-Fast/attention]"

_installed = False
_libs = {}

# BQ query rows x BKV keys per step, 4 simdgroups: the fastest tiling on M5 Max at
# Krea2/Flux shapes; S (fp32) + P (fp16) use 24 KB of threadgroup memory
_MSL = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BQ = 32, BKV = 128, NSG = 4, D = @D@;
constant constexpr int TPR = NSG * 32 / BQ, CPT = BKV / TPR;  // threads per row, columns per thread
constant constexpr int OCAP = BQ * D / (NSG * 32);           // O elements per thread

// q/k/v: [B, H, L, D], any batch/head/row strides (D contiguous); o: [B, Lq, H, D].
// P = {Lq, Lk, H, gqa, q strides (b, h, l), k strides, v strides}
template <typename T, bool CAUSAL>
inline void attn(device T* Q, device T* K, device T* V, device T* O, constant long* P, float scale,
                 uint3 tgid, uint tid, threadgroup float* Ss, threadgroup half* Ps, threadgroup float* rowbuf,
                 threadgroup uint* rescale) {
  const int Lq = P[0], Lk = P[1], H = P[2], gqa = P[3];
  // x enumerates (kv head, q tile, q head in its GQA group) so the q heads sharing a k/v
  // tile run back to back and hit it in cache
  const int b = tgid.z, tiles = (Lq + BQ - 1) / BQ, grp = int(tgid.x) % (tiles * gqa);
  const int h = int(tgid.x) / (tiles * gqa) * gqa + grp % gqa, q0 = grp / gqa * BQ;
  const int qr = min(BQ, Lq - q0);
  device T* Qp = Q + b * P[4] + h * P[5] + q0 * P[6];
  device T* Kp = K + b * P[7] + (h / gqa) * P[8];
  device T* Vp = V + b * P[10] + (h / gqa) * P[11];
  const int qsl = P[6], ksl = P[9], vsl = P[12];

  constexpr auto dqk = matmul2d_descriptor(BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto tQ = tensor(Qp, dextents<int, 2>{D, qr}, array<int, 2>{1, qsl});
  auto tS = tensor(Ss, dextents<int, 2>{BKV, BQ}, array<int, 2>{1, BKV});
  auto tP0 = tensor(Ps, dextents<int, 2>{BKV, BQ}, array<int, 2>{1, BKV});
  auto tV0 = tensor(Vp, dextents<int, 2>{D, BKV}, array<int, 2>{1, vsl});
  using PT = __tensor_ops_detail::__remove_addrspace_t<decltype(tP0)>;
  using VT = __tensor_ops_detail::__remove_addrspace_t<decltype(tV0)>;
  auto Oc = pv.get_destination_cooperative_tensor<PT, VT, float>();
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0.0f;
  // the element -> row map is fixed for the kernel, so look it up once
  ushort orow[OCAP];
  for (uint16_t i = 0; i < OCAP; ++i) orow[i] = Oc.get_multidimensional_index(i)[1];

  const int row = tid / TPR, c0 = (tid % TPR) * CPT;
  float m = -FLT_MAX, l = 0.0f;
  const float sl2 = scale * M_LOG2E_F;
  const int Lk_eff = CAUSAL ? min(Lk, q0 + qr) : Lk;
  if (tid == 0) rescale[0] = 0;
  for (int kb = 0, it = 0; kb < Lk_eff; kb += BKV, ++it) {
    const int kr = min(BKV, Lk_eff - kb);
    auto tK = tensor(Kp + long(kb) * ksl, dextents<int, 2>{D, kr}, array<int, 2>{1, ksl});
    qk.run(tQ, tK, tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) rescale[(it + 1) & 1] = 0;   // last read in the previous block, before this barrier
    const threadgroup float4* sr = (const threadgroup float4*)(Ss + row * BKV + c0);
    float sv[CPT];
    for (int j = 0; j < CPT / 4; ++j) {
      const float4 t = sr[j] * sl2;
      sv[4 * j] = t.x; sv[4 * j + 1] = t.y; sv[4 * j + 2] = t.z; sv[4 * j + 3] = t.w;
    }
    const int lim = CAUSAL ? min(kr, q0 + row - kb + 1) : kr;
    if (lim < BKV) for (int j = 0; j < CPT; ++j) if (c0 + j >= lim) sv[j] = -FLT_MAX;
    float bm = -FLT_MAX;
    for (int j = 0; j < CPT; ++j) bm = max(bm, sv[j]);
    for (int o = 1; o < TPR; o <<= 1) bm = max(bm, simd_shuffle_xor(bm, ushort(o)));
    // keep the stale max unless the block's beats it by 2^8: p <= 256 still fits P, O and l share
    // the offset so the result is unchanged, and most blocks then skip rescaling O
    const bool moved = bm > m + 8.0f;
    const float mn = moved ? bm : m;
    const float alpha = moved ? fast::exp2(m - mn) : 1.0f;
    m = mn;
    float bs = 0.0f;
    threadgroup half4* pr = (threadgroup half4*)(Ps + row * BKV + c0);
    if (lim < BKV) {
      for (int j = 0; j < CPT / 4; ++j) {
        const int base_c = c0 + 4 * j;
        const bool4 mc = int4(base_c, base_c + 1, base_c + 2, base_c + 3) < lim;
        const float4 p = select(float4(0.0f),
                                float4(fast::exp2(sv[4 * j] - mn), fast::exp2(sv[4 * j + 1] - mn),
                                       fast::exp2(sv[4 * j + 2] - mn), fast::exp2(sv[4 * j + 3] - mn)),
                                mc);
        bs += p.x + p.y + p.z + p.w;
        pr[j] = half4(p);
      }
    } else {
      for (int j = 0; j < CPT / 4; ++j) {
        const float4 p = float4(fast::exp2(sv[4 * j] - mn), fast::exp2(sv[4 * j + 1] - mn),
                                fast::exp2(sv[4 * j + 2] - mn), fast::exp2(sv[4 * j + 3] - mn));
        bs += p.x + p.y + p.z + p.w;
        pr[j] = half4(p);
      }
    }
    for (int o = 1; o < TPR; o <<= 1) bs += simd_shuffle_xor(bs, ushort(o));
    l = l * alpha + bs;
    if (tid % TPR == 0) {
      rowbuf[row] = alpha;
      if (moved) rescale[it & 1] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rescale[it & 1]) for (uint16_t i = 0; i < OCAP; ++i) Oc[i] *= rowbuf[orow[i]];
    // the next block's first barrier also orders this PV read of Ps before Ps is rewritten
    auto tP = tensor(Ps, dextents<int, 2>{kr, BQ}, array<int, 2>{1, BKV});
    auto tV = tensor(Vp + long(kb) * vsl, dextents<int, 2>{D, kr}, array<int, 2>{1, vsl});
    pv.run(tP, tV, Oc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid % TPR == 0) rowbuf[row] = 1.0f / max(l, 1e-30f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device T* Op = O + (long(b) * Lq + q0) * H * D + h * D;
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
    if (!Oc.is_valid_element(i)) continue;
    auto idx = Oc.get_multidimensional_index(i);
    if (idx[1] < qr) Op[long(idx[1]) * H * D + idx[0]] = T(Oc[i] * rowbuf[idx[1]]);
  }
}

#define ATTN(NAME, T, CAUSAL) \
kernel void NAME(device T* Q [[buffer(0)]], device T* K [[buffer(1)]], device T* V [[buffer(2)]], \
                 device T* O [[buffer(3)]], constant long* P [[buffer(4)]], constant float& scale [[buffer(5)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup float Ss[BQ * BKV]; \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float rowbuf[BQ]; \
  threadgroup uint rescale[2]; \
  attn<T, CAUSAL>(Q, K, V, O, P, scale, tgid, tid, Ss, Ps, rowbuf, rescale); \
}
ATTN(attn_bf16, bfloat, false)
ATTN(attn_f16, half, false)
ATTN(attn_bf16_causal, bfloat, true)
ATTN(attn_f16_causal, half, true)
"""

# Optimized D=128 BF16/F16 flash attention: keeps QK^T scores Sc register-resident (eliminating the
# 16 KB Si threadgroup buffer), stages Q into Qs (zero-padded static slice), rescales Oc directly in
# registers, defers cross-SG l reduction until after the K loop, and writes Ps/O vectorized.
# Supports both non-causal and lossless causal masking (skipping upper-triangle key blocks).
# Automatically falls back to _MSL if _verify(128) ever sees a layout mismatch on future hardware.
_MSL_REGS_D128 = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BQ = 32, BKV = 128, NSG = 4, D = 128, SG_COL = 4;

template <typename T, bool CAUSAL>
inline void attn_regs_d128(device T* Q, device T* K, device T* V, device T* O,
                           constant long* P, float scale, uint3 tgid, uint tid, uint sg, uint lane,
                           threadgroup half* Ps, threadgroup float* red, threadgroup T* Qs) {
  const int Lq = P[0], Lk = P[1], H = P[2], gqa = P[3];
  const int b = tgid.z, tiles = (Lq + BQ - 1) / BQ, grp = int(tgid.x) % (tiles * gqa);
  const int h = int(tgid.x) / (tiles * gqa) * gqa + grp % gqa, q0 = grp / gqa * BQ;
  const int qr = min(BQ, Lq - q0);
  device T* Qp = Q + b * P[4] + h * P[5] + q0 * P[6];
  device T* Kp = K + b * P[7] + (h / gqa) * P[8];
  device T* Vp = V + b * P[10] + (h / gqa) * P[11];
  const int qsl = P[6], ksl = P[9], vsl = P[12];
  const bool q_aligned = ((P[4] | P[5] | P[6]) & 3) == 0;

  for (uint i = tid; i < (BQ * D) / 4; i += NSG * 32) {
    const int r = int(i / (D / 4)), c = int(i % (D / 4)) * 4;
    vec<T, 4> qv = vec<T, 4>(0);
    if (r < qr) {
      if (q_aligned) qv = *(const device vec<T, 4>*)(Qp + long(r) * qsl + c);
      else {
        const device T* rowp = Qp + long(r) * qsl + c;
        qv = vec<T, 4>(rowp[0], rowp[1], rowp[2], rowp[3]);
      }
    }
    *(threadgroup vec<T, 4>*)(Qs + r * D + c) = qv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto dqk = matmul2d_descriptor(BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto tQ = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(Qs, dextents<int32_t, 2>(D, BQ)).template slice<D, BQ>(0, 0);
  auto tK_full = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Kp, dextents<int32_t, 2>(D, max(Lk, BKV)), array<int32_t, 2>{1, ksl});
  auto tK_s0 = tK_full.template slice<D, BKV>(0, 0);
  auto tP_static = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ps, dextents<int32_t, 2>(BKV, BQ)).slice<BKV, BQ>(0, 0);
  auto tV_full = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Vp, dextents<int32_t, 2>(D, max(Lk, BKV)), array<int32_t, 2>{1, vsl});
  auto tV_s0 = tV_full.template slice<D, BKV>(0, 0);

  auto Sc = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_s0), float>();
  auto Oc = pv.template get_destination_cooperative_tensor<decltype(tP_static), decltype(tV_s0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0.0f;

  const int r0 = Sc.get_multidimensional_index(ushort(0))[1];
  const int r1 = Sc.get_multidimensional_index(ushort(4))[1];
  const int r2 = Sc.get_multidimensional_index(ushort(16))[1];
  const int r3 = Sc.get_multidimensional_index(ushort(20))[1];
  const int c0 = Sc.get_multidimensional_index(ushort(0))[0];
  const int c1 = Sc.get_multidimensional_index(ushort(8))[0];

  const float sl2 = scale * M_LOG2E_F;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
  const int sg_col = int(sg);
  const bool is_row_leader = ((lane & 9) == 0);

  const int Lk_eff = CAUSAL ? min(Lk, q0 + qr) : Lk;
  const int Lk_full = CAUSAL ? min(Lk_eff / BKV, (q0 + 1) / BKV) * BKV : (Lk_eff / BKV) * BKV;
  for (int kb = 0; kb < Lk_full; kb += BKV) {
    auto tK_s = tK_full.template slice<D, BKV>(0, kb);
    qk.run(tQ, tK_s, Sc);

    float4 s00 = float4(Sc[0],  Sc[1],  Sc[2],  Sc[3])  * sl2;
    float4 s10 = float4(Sc[4],  Sc[5],  Sc[6],  Sc[7])  * sl2;
    float4 s01 = float4(Sc[8],  Sc[9],  Sc[10], Sc[11]) * sl2;
    float4 s11 = float4(Sc[12], Sc[13], Sc[14], Sc[15]) * sl2;
    float4 s20 = float4(Sc[16], Sc[17], Sc[18], Sc[19]) * sl2;
    float4 s30 = float4(Sc[20], Sc[21], Sc[22], Sc[23]) * sl2;
    float4 s21 = float4(Sc[24], Sc[25], Sc[26], Sc[27]) * sl2;
    float4 s31 = float4(Sc[28], Sc[29], Sc[30], Sc[31]) * sl2;

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (simd_any(mv0 || mv1 || mv2 || mv3)) {
      if (mv0) { Oc[0]*=a0; Oc[1]*=a0; Oc[2]*=a0; Oc[3]*=a0; Oc[8]*=a0; Oc[9]*=a0; Oc[10]*=a0; Oc[11]*=a0; }
      if (mv1) { Oc[4]*=a1; Oc[5]*=a1; Oc[6]*=a1; Oc[7]*=a1; Oc[12]*=a1; Oc[13]*=a1; Oc[14]*=a1; Oc[15]*=a1; }
      if (mv2) { Oc[16]*=a2; Oc[17]*=a2; Oc[18]*=a2; Oc[19]*=a2; Oc[24]*=a2; Oc[25]*=a2; Oc[26]*=a2; Oc[27]*=a2; }
      if (mv3) { Oc[20]*=a3; Oc[21]*=a3; Oc[22]*=a3; Oc[23]*=a3; Oc[28]*=a3; Oc[29]*=a3; Oc[30]*=a3; Oc[31]*=a3; }
    }

    float4 p00 = fast::exp2(s00 - mn0), p01 = fast::exp2(s01 - mn0);
    float4 p10 = fast::exp2(s10 - mn1), p11 = fast::exp2(s11 - mn1);
    float4 p20 = fast::exp2(s20 - mn2), p21 = fast::exp2(s21 - mn2);
    float4 p30 = fast::exp2(s30 - mn3), p31 = fast::exp2(s31 - mn3);
    *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p00); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p01);
    *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p10); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p11);
    *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p20); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p21);
    *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p30); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p31);
    float4 sp0 = p00 + p01, sp1 = p10 + p11, sp2 = p20 + p21, sp3 = p30 + p31;
    l0 = l0 * a0 + (sp0.x + sp0.y + sp0.z + sp0.w);
    l1 = l1 * a1 + (sp1.x + sp1.y + sp1.z + sp1.w);
    l2 = l2 * a2 + (sp2.x + sp2.y + sp2.z + sp2.w);
    l3 = l3 * a3 + (sp3.x + sp3.y + sp3.z + sp3.w);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tV_s = tV_full.template slice<D, BKV>(0, kb);
    pv.run(tP_static, tV_s, Oc);
  }
  for (int kb = Lk_full; kb < Lk_eff; kb += BKV) {
    const int kr = min(BKV, Lk_eff - kb);
    auto tK_tail = tensor(Kp + long(kb) * ksl, dextents<int, 2>{D, kr}, array<int, 2>{1, ksl});
    qk.run(tQ, tK_tail, Sc);

    const int4 cv0 = int4(c0, c0 + 1, c0 + 2, c0 + 3);
    const int4 cv1 = int4(c1, c1 + 1, c1 + 2, c1 + 3);
    const int lim0 = CAUSAL ? min(kr, q0 + r0 - kb + 1) : kr;
    const int lim1 = CAUSAL ? min(kr, q0 + r1 - kb + 1) : kr;
    const int lim2 = CAUSAL ? min(kr, q0 + r2 - kb + 1) : kr;
    const int lim3 = CAUSAL ? min(kr, q0 + r3 - kb + 1) : kr;
    const bool4 m00 = cv0 < lim0, m01 = cv1 < lim0;
    const bool4 m10 = cv0 < lim1, m11 = cv1 < lim1;
    const bool4 m20 = cv0 < lim2, m21 = cv1 < lim2;
    const bool4 m30 = cv0 < lim3, m31 = cv1 < lim3;
    float4 s00 = select(float4(-FLT_MAX), float4(Sc[0],  Sc[1],  Sc[2],  Sc[3])  * sl2, m00);
    float4 s10 = select(float4(-FLT_MAX), float4(Sc[4],  Sc[5],  Sc[6],  Sc[7])  * sl2, m10);
    float4 s01 = select(float4(-FLT_MAX), float4(Sc[8],  Sc[9],  Sc[10], Sc[11]) * sl2, m01);
    float4 s11 = select(float4(-FLT_MAX), float4(Sc[12], Sc[13], Sc[14], Sc[15]) * sl2, m11);
    float4 s20 = select(float4(-FLT_MAX), float4(Sc[16], Sc[17], Sc[18], Sc[19]) * sl2, m20);
    float4 s30 = select(float4(-FLT_MAX), float4(Sc[20], Sc[21], Sc[22], Sc[23]) * sl2, m30);
    float4 s21 = select(float4(-FLT_MAX), float4(Sc[24], Sc[25], Sc[26], Sc[27]) * sl2, m21);
    float4 s31 = select(float4(-FLT_MAX), float4(Sc[28], Sc[29], Sc[30], Sc[31]) * sl2, m31);

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (simd_any(mv0 || mv1 || mv2 || mv3)) {
      if (mv0) { Oc[0]*=a0; Oc[1]*=a0; Oc[2]*=a0; Oc[3]*=a0; Oc[8]*=a0; Oc[9]*=a0; Oc[10]*=a0; Oc[11]*=a0; }
      if (mv1) { Oc[4]*=a1; Oc[5]*=a1; Oc[6]*=a1; Oc[7]*=a1; Oc[12]*=a1; Oc[13]*=a1; Oc[14]*=a1; Oc[15]*=a1; }
      if (mv2) { Oc[16]*=a2; Oc[17]*=a2; Oc[18]*=a2; Oc[19]*=a2; Oc[24]*=a2; Oc[25]*=a2; Oc[26]*=a2; Oc[27]*=a2; }
      if (mv3) { Oc[20]*=a3; Oc[21]*=a3; Oc[22]*=a3; Oc[23]*=a3; Oc[28]*=a3; Oc[29]*=a3; Oc[30]*=a3; Oc[31]*=a3; }
    }

    float4 p00 = select(float4(0.0f), fast::exp2(s00 - mn0), m00), p01 = select(float4(0.0f), fast::exp2(s01 - mn0), m01);
    float4 p10 = select(float4(0.0f), fast::exp2(s10 - mn1), m10), p11 = select(float4(0.0f), fast::exp2(s11 - mn1), m11);
    float4 p20 = select(float4(0.0f), fast::exp2(s20 - mn2), m20), p21 = select(float4(0.0f), fast::exp2(s21 - mn2), m21);
    float4 p30 = select(float4(0.0f), fast::exp2(s30 - mn3), m30), p31 = select(float4(0.0f), fast::exp2(s31 - mn3), m31);
    *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p00); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p01);
    *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p10); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p11);
    *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p20); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p21);
    *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p30); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p31);
    float4 sp0 = p00 + p01, sp1 = p10 + p11, sp2 = p20 + p21, sp3 = p30 + p31;
    l0 = l0 * a0 + (sp0.x + sp0.y + sp0.z + sp0.w);
    l1 = l1 * a1 + (sp1.x + sp1.y + sp1.z + sp1.w);
    l2 = l2 * a2 + (sp2.x + sp2.y + sp2.z + sp2.w);
    l3 = l3 * a3 + (sp3.x + sp3.y + sp3.z + sp3.w);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tP_tail = tensor(Ps, dextents<int, 2>{kr, BQ}, array<int, 2>{1, BKV});
    auto tV_tail = tensor(Vp + long(kb) * vsl, dextents<int, 2>{D, kr}, array<int, 2>{1, vsl});
    pv.run(tP_tail, tV_tail, Oc);
  }

  l0 += simd_shuffle_xor(l0, ushort(1)); l0 += simd_shuffle_xor(l0, ushort(8));
  l1 += simd_shuffle_xor(l1, ushort(1)); l1 += simd_shuffle_xor(l1, ushort(8));
  l2 += simd_shuffle_xor(l2, ushort(1)); l2 += simd_shuffle_xor(l2, ushort(8));
  l3 += simd_shuffle_xor(l3, ushort(1)); l3 += simd_shuffle_xor(l3, ushort(8));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_row_leader) {
    red[sg_col * BQ + r0] = l0; red[sg_col * BQ + r1] = l1;
    red[sg_col * BQ + r2] = l2; red[sg_col * BQ + r3] = l3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float il0 = 1.0f / max(red[r0] + red[BQ + r0] + red[2*BQ + r0] + red[3*BQ + r0], 1e-30f);
  float il1 = 1.0f / max(red[r1] + red[BQ + r1] + red[2*BQ + r1] + red[3*BQ + r1], 1e-30f);
  float il2 = 1.0f / max(red[r2] + red[BQ + r2] + red[2*BQ + r2] + red[3*BQ + r2], 1e-30f);
  float il3 = 1.0f / max(red[r3] + red[BQ + r3] + red[2*BQ + r3] + red[3*BQ + r3], 1e-30f);

  device T* Op = O + (long(b) * Lq + q0) * H * D + h * D;
  const long ostride = long(H) * D;
  if (r0 < qr) {
    *(device vec<T, 4>*)(Op + r0 * ostride + c0) = vec<T, 4>(float4(Oc[0], Oc[1], Oc[2], Oc[3]) * il0);
    *(device vec<T, 4>*)(Op + r0 * ostride + c1) = vec<T, 4>(float4(Oc[8], Oc[9], Oc[10], Oc[11]) * il0);
  }
  if (r1 < qr) {
    *(device vec<T, 4>*)(Op + r1 * ostride + c0) = vec<T, 4>(float4(Oc[4], Oc[5], Oc[6], Oc[7]) * il1);
    *(device vec<T, 4>*)(Op + r1 * ostride + c1) = vec<T, 4>(float4(Oc[12], Oc[13], Oc[14], Oc[15]) * il1);
  }
  if (r2 < qr) {
    *(device vec<T, 4>*)(Op + r2 * ostride + c0) = vec<T, 4>(float4(Oc[16], Oc[17], Oc[18], Oc[19]) * il2);
    *(device vec<T, 4>*)(Op + r2 * ostride + c1) = vec<T, 4>(float4(Oc[24], Oc[25], Oc[26], Oc[27]) * il2);
  }
  if (r3 < qr) {
    *(device vec<T, 4>*)(Op + r3 * ostride + c0) = vec<T, 4>(float4(Oc[20], Oc[21], Oc[22], Oc[23]) * il3);
    *(device vec<T, 4>*)(Op + r3 * ostride + c1) = vec<T, 4>(float4(Oc[28], Oc[29], Oc[30], Oc[31]) * il3);
  }
}

#define ATTN_REGS(NAME, T, CAUSAL) \
kernel void NAME(device T* Q [[buffer(0)]], device T* K [[buffer(1)]], device T* V [[buffer(2)]], \
                 device T* O [[buffer(3)]], constant long* P [[buffer(4)]], constant float& scale [[buffer(5)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float red[SG_COL * BQ]; \
  threadgroup T Qs[BQ * D]; \
  attn_regs_d128<T, CAUSAL>(Q, K, V, O, P, scale, tgid, tid, sg, lane, Ps, red, Qs); \
}
ATTN_REGS(attn_bf16, bfloat, false)
ATTN_REGS(attn_f16, half, false)
ATTN_REGS(attn_bf16_causal, bfloat, true)
ATTN_REGS(attn_f16_causal, half, true)
"""

# Optimized D=64 BF16/F16 flash attention (LTX 2.5 audio, MiniMax H3 VAE, SDXL/Wan small heads):
# Keeps QK^T scores Sc register-resident (eliminating 16 KB Ss), stages Q into Qs (4 KB), uses
# layout-agnostic Oc row indexing via arow (zero extra barriers), and supports lossless causal mode.
_MSL_REGS_D64 = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BQ = 32, BKV = 128, NSG = 4, D = 64, SG_COL = 4;
constant constexpr int OCAP = BQ * D / (NSG * 32);

template <typename T, bool CAUSAL>
inline void attn_regs_d64(device T* Q, device T* K, device T* V, device T* O,
                          constant long* P, float scale, uint3 tgid, uint tid, uint sg, uint lane,
                          threadgroup half* Ps, threadgroup float* red, threadgroup float* arow,
                          threadgroup uint* any_mv, threadgroup T* Qs) {
  const int Lq = P[0], Lk = P[1], H = P[2], gqa = P[3];
  const int b = tgid.z, tiles = (Lq + BQ - 1) / BQ, grp = int(tgid.x) % (tiles * gqa);
  const int h = int(tgid.x) / (tiles * gqa) * gqa + grp % gqa, q0 = grp / gqa * BQ;
  const int qr = min(BQ, Lq - q0);
  device T* Qp = Q + b * P[4] + h * P[5] + q0 * P[6];
  device T* Kp = K + b * P[7] + (h / gqa) * P[8];
  device T* Vp = V + b * P[10] + (h / gqa) * P[11];
  const int qsl = P[6], ksl = P[9], vsl = P[12];
  const bool q_aligned = ((P[4] | P[5] | P[6]) & 3) == 0;

  for (uint i = tid; i < (BQ * D) / 4; i += NSG * 32) {
    const int r = int(i / (D / 4)), c = int(i % (D / 4)) * 4;
    vec<T, 4> qv = vec<T, 4>(0);
    if (r < qr) {
      if (q_aligned) qv = *(const device vec<T, 4>*)(Qp + long(r) * qsl + c);
      else {
        const device T* rowp = Qp + long(r) * qsl + c;
        qv = vec<T, 4>(rowp[0], rowp[1], rowp[2], rowp[3]);
      }
    }
    *(threadgroup vec<T, 4>*)(Qs + r * D + c) = qv;
  }
  if (tid == 0) { any_mv[0] = 0; any_mv[1] = 0; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto dqk = matmul2d_descriptor(BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto tQ = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(Qs, dextents<int32_t, 2>(D, BQ)).template slice<D, BQ>(0, 0);
  auto tK_full = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Kp, dextents<int32_t, 2>(D, max(Lk, BKV)), array<int32_t, 2>{1, ksl});
  auto tK_s0 = tK_full.template slice<D, BKV>(0, 0);
  auto tP_static = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ps, dextents<int32_t, 2>(BKV, BQ)).slice<BKV, BQ>(0, 0);
  auto tV_full = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Vp, dextents<int32_t, 2>(D, max(Lk, BKV)), array<int32_t, 2>{1, vsl});
  auto tV_s0 = tV_full.template slice<D, BKV>(0, 0);

  auto Sc = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_s0), float>();
  auto Oc = pv.template get_destination_cooperative_tensor<decltype(tP_static), decltype(tV_s0), float>();
  ushort orow[OCAP];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < OCAP; ++i) {
    Oc[i] = 0.0f;
    orow[i] = Oc.get_multidimensional_index(i)[1];
  }

  const int r0 = Sc.get_multidimensional_index(ushort(0))[1];
  const int r1 = Sc.get_multidimensional_index(ushort(4))[1];
  const int r2 = Sc.get_multidimensional_index(ushort(16))[1];
  const int r3 = Sc.get_multidimensional_index(ushort(20))[1];
  const int c0 = Sc.get_multidimensional_index(ushort(0))[0];
  const int c1 = Sc.get_multidimensional_index(ushort(8))[0];

  const float sl2 = scale * M_LOG2E_F;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
  const int sg_col = int(sg);
  const bool is_row_leader = ((lane & 9) == 0);

  const int Lk_eff = CAUSAL ? min(Lk, q0 + qr) : Lk;
  const int Lk_full = CAUSAL ? min(Lk_eff / BKV, (q0 + 1) / BKV) * BKV : (Lk_eff / BKV) * BKV;
  int it = 0;
  for (int kb = 0; kb < Lk_full; kb += BKV, ++it) {
    auto tK_s = tK_full.template slice<D, BKV>(0, kb);
    qk.run(tQ, tK_s, Sc);

    float4 s00 = float4(Sc[0],  Sc[1],  Sc[2],  Sc[3])  * sl2;
    float4 s10 = float4(Sc[4],  Sc[5],  Sc[6],  Sc[7])  * sl2;
    float4 s01 = float4(Sc[8],  Sc[9],  Sc[10], Sc[11]) * sl2;
    float4 s11 = float4(Sc[12], Sc[13], Sc[14], Sc[15]) * sl2;
    float4 s20 = float4(Sc[16], Sc[17], Sc[18], Sc[19]) * sl2;
    float4 s30 = float4(Sc[20], Sc[21], Sc[22], Sc[23]) * sl2;
    float4 s21 = float4(Sc[24], Sc[25], Sc[26], Sc[27]) * sl2;
    float4 s31 = float4(Sc[28], Sc[29], Sc[30], Sc[31]) * sl2;

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    if (tid == 0) any_mv[(it + 1) & 1] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (is_row_leader && sg_col == 0) {
      arow[r0] = a0; arow[r1] = a1; arow[r2] = a2; arow[r3] = a3;
      if (mv0 || mv1 || mv2 || mv3) any_mv[it & 1] = 1;
    }

    float4 p00 = fast::exp2(s00 - mn0), p01 = fast::exp2(s01 - mn0);
    float4 p10 = fast::exp2(s10 - mn1), p11 = fast::exp2(s11 - mn1);
    float4 p20 = fast::exp2(s20 - mn2), p21 = fast::exp2(s21 - mn2);
    float4 p30 = fast::exp2(s30 - mn3), p31 = fast::exp2(s31 - mn3);
    *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p00); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p01);
    *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p10); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p11);
    *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p20); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p21);
    *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p30); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p31);
    float4 sp0 = p00 + p01, sp1 = p10 + p11, sp2 = p20 + p21, sp3 = p30 + p31;
    l0 = l0 * a0 + (sp0.x + sp0.y + sp0.z + sp0.w);
    l1 = l1 * a1 + (sp1.x + sp1.y + sp1.z + sp1.w);
    l2 = l2 * a2 + (sp2.x + sp2.y + sp2.z + sp2.w);
    l3 = l3 * a3 + (sp3.x + sp3.y + sp3.z + sp3.w);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any_mv[it & 1]) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < OCAP; ++i) Oc[i] *= arow[orow[i]];
    }
    auto tV_s = tV_full.template slice<D, BKV>(0, kb);
    pv.run(tP_static, tV_s, Oc);
  }
  for (int kb = Lk_full; kb < Lk_eff; kb += BKV, ++it) {
    const int kr = min(BKV, Lk_eff - kb);
    auto tK_tail = tensor(Kp + long(kb) * ksl, dextents<int, 2>{D, kr}, array<int, 2>{1, ksl});
    qk.run(tQ, tK_tail, Sc);

    const int4 cv0 = int4(c0, c0 + 1, c0 + 2, c0 + 3);
    const int4 cv1 = int4(c1, c1 + 1, c1 + 2, c1 + 3);
    const int lim0 = CAUSAL ? min(kr, q0 + r0 - kb + 1) : kr;
    const int lim1 = CAUSAL ? min(kr, q0 + r1 - kb + 1) : kr;
    const int lim2 = CAUSAL ? min(kr, q0 + r2 - kb + 1) : kr;
    const int lim3 = CAUSAL ? min(kr, q0 + r3 - kb + 1) : kr;
    const bool4 m00 = cv0 < lim0, m01 = cv1 < lim0;
    const bool4 m10 = cv0 < lim1, m11 = cv1 < lim1;
    const bool4 m20 = cv0 < lim2, m21 = cv1 < lim2;
    const bool4 m30 = cv0 < lim3, m31 = cv1 < lim3;
    float4 s00 = select(float4(-FLT_MAX), float4(Sc[0],  Sc[1],  Sc[2],  Sc[3])  * sl2, m00);
    float4 s10 = select(float4(-FLT_MAX), float4(Sc[4],  Sc[5],  Sc[6],  Sc[7])  * sl2, m10);
    float4 s01 = select(float4(-FLT_MAX), float4(Sc[8],  Sc[9],  Sc[10], Sc[11]) * sl2, m01);
    float4 s11 = select(float4(-FLT_MAX), float4(Sc[12], Sc[13], Sc[14], Sc[15]) * sl2, m11);
    float4 s20 = select(float4(-FLT_MAX), float4(Sc[16], Sc[17], Sc[18], Sc[19]) * sl2, m20);
    float4 s30 = select(float4(-FLT_MAX), float4(Sc[20], Sc[21], Sc[22], Sc[23]) * sl2, m30);
    float4 s21 = select(float4(-FLT_MAX), float4(Sc[24], Sc[25], Sc[26], Sc[27]) * sl2, m21);
    float4 s31 = select(float4(-FLT_MAX), float4(Sc[28], Sc[29], Sc[30], Sc[31]) * sl2, m31);

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    if (tid == 0) any_mv[(it + 1) & 1] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (is_row_leader && sg_col == 0) {
      arow[r0] = a0; arow[r1] = a1; arow[r2] = a2; arow[r3] = a3;
      if (mv0 || mv1 || mv2 || mv3) any_mv[it & 1] = 1;
    }

    float4 p00 = select(float4(0.0f), fast::exp2(s00 - mn0), m00), p01 = select(float4(0.0f), fast::exp2(s01 - mn0), m01);
    float4 p10 = select(float4(0.0f), fast::exp2(s10 - mn1), m10), p11 = select(float4(0.0f), fast::exp2(s11 - mn1), m11);
    float4 p20 = select(float4(0.0f), fast::exp2(s20 - mn2), m20), p21 = select(float4(0.0f), fast::exp2(s21 - mn2), m21);
    float4 p30 = select(float4(0.0f), fast::exp2(s30 - mn3), m30), p31 = select(float4(0.0f), fast::exp2(s31 - mn3), m31);
    *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p00); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p01);
    *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p10); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p11);
    *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p20); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p21);
    *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p30); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p31);
    float4 sp0 = p00 + p01, sp1 = p10 + p11, sp2 = p20 + p21, sp3 = p30 + p31;
    l0 = l0 * a0 + (sp0.x + sp0.y + sp0.z + sp0.w);
    l1 = l1 * a1 + (sp1.x + sp1.y + sp1.z + sp1.w);
    l2 = l2 * a2 + (sp2.x + sp2.y + sp2.z + sp2.w);
    l3 = l3 * a3 + (sp3.x + sp3.y + sp3.z + sp3.w);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any_mv[it & 1]) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < OCAP; ++i) Oc[i] *= arow[orow[i]];
    }
    auto tP_tail = tensor(Ps, dextents<int, 2>{kr, BQ}, array<int, 2>{1, BKV});
    auto tV_tail = tensor(Vp + long(kb) * vsl, dextents<int, 2>{D, kr}, array<int, 2>{1, vsl});
    pv.run(tP_tail, tV_tail, Oc);
  }

  l0 += simd_shuffle_xor(l0, ushort(1)); l0 += simd_shuffle_xor(l0, ushort(8));
  l1 += simd_shuffle_xor(l1, ushort(1)); l1 += simd_shuffle_xor(l1, ushort(8));
  l2 += simd_shuffle_xor(l2, ushort(1)); l2 += simd_shuffle_xor(l2, ushort(8));
  l3 += simd_shuffle_xor(l3, ushort(1)); l3 += simd_shuffle_xor(l3, ushort(8));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_row_leader) {
    red[sg_col * BQ + r0] = l0; red[sg_col * BQ + r1] = l1;
    red[sg_col * BQ + r2] = l2; red[sg_col * BQ + r3] = l3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_row_leader && sg_col == 0) {
    arow[r0] = 1.0f / max(red[r0] + red[BQ + r0] + red[2*BQ + r0] + red[3*BQ + r0], 1e-30f);
    arow[r1] = 1.0f / max(red[r1] + red[BQ + r1] + red[2*BQ + r1] + red[3*BQ + r1], 1e-30f);
    arow[r2] = 1.0f / max(red[r2] + red[BQ + r2] + red[2*BQ + r2] + red[3*BQ + r2], 1e-30f);
    arow[r3] = 1.0f / max(red[r3] + red[BQ + r3] + red[2*BQ + r3] + red[3*BQ + r3], 1e-30f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device T* Op = O + (long(b) * Lq + q0) * H * D + h * D;
  const long ostride = long(H) * D;
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
    if (!Oc.is_valid_element(i)) continue;
    auto idx = Oc.get_multidimensional_index(i);
    if (idx[1] < qr) Op[long(idx[1]) * ostride + idx[0]] = T(Oc[i] * arow[idx[1]]);
  }
}

#define ATTN_REGS64(NAME, T, CAUSAL) \
kernel void NAME(device T* Q [[buffer(0)]], device T* K [[buffer(1)]], device T* V [[buffer(2)]], \
                 device T* O [[buffer(3)]], constant long* P [[buffer(4)]], constant float& scale [[buffer(5)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float red[SG_COL * BQ]; \
  threadgroup float arow[BQ]; \
  threadgroup uint any_mv[2]; \
  threadgroup T Qs[BQ * D]; \
  attn_regs_d64<T, CAUSAL>(Q, K, V, O, P, scale, tgid, tid, sg, lane, Ps, red, arow, any_mv, Qs); \
}
ATTN_REGS64(attn_bf16, bfloat, false)
ATTN_REGS64(attn_f16, half, false)
ATTN_REGS64(attn_bf16_causal, bfloat, true)
ATTN_REGS64(attn_f16_causal, half, true)
"""

# Optimized D=256 BF16/F16 flash attention (Ideogram 4 / 4.6, 18 heads x 256):
# Keeps QK^T scores Sc register-resident (no 16 KB Ss), stages Q into Qs (16 KB), rescales
# Oc[0..63] directly by its 4-row cooperative layout (eliminating the 64-entry orow array that
# spilled registers), writes Ps row-by-row, and optionally applies a 1D [B, Lk] key-padding mask.
# Automatically falls back to _MSL if _verify(256) ever sees a layout mismatch on future hardware.
_MSL_REGS_D256 = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BQ = 32, BKV = 128, NSG = 4, D = 256, SG_COL = 4;

template <typename T, bool CAUSAL, bool KPAD>
inline void attn_regs_d256(device T* Q, device T* K, device T* V, device T* O,
                           constant long* P, float scale, const device uchar* kvalid,
                           uint3 tgid, uint tid, uint sg, uint lane,
                           threadgroup half* Ps, threadgroup float* red, threadgroup T* Qs) {
  const int Lq = P[0], Lk = P[1], H = P[2], gqa = P[3];
  const int b = tgid.z, tiles = (Lq + BQ - 1) / BQ, grp = int(tgid.x) % (tiles * gqa);
  const int h = int(tgid.x) / (tiles * gqa) * gqa + grp % gqa, q0 = grp / gqa * BQ;
  const int qr = min(BQ, Lq - q0);
  device T* Qp = Q + b * P[4] + h * P[5] + q0 * P[6];
  device T* Kp = K + b * P[7] + (h / gqa) * P[8];
  device T* Vp = V + b * P[10] + (h / gqa) * P[11];
  const int qsl = P[6], ksl = P[9], vsl = P[12];
  const bool q_aligned = ((P[4] | P[5] | P[6]) & 3) == 0;

  for (uint i = tid; i < (BQ * D) / 4; i += NSG * 32) {
    const int r = int(i / (D / 4)), c = int(i % (D / 4)) * 4;
    vec<T, 4> qv = vec<T, 4>(0);
    if (r < qr) {
      if (q_aligned) qv = *(const device vec<T, 4>*)(Qp + long(r) * qsl + c);
      else {
        const device T* rowp = Qp + long(r) * qsl + c;
        qv = vec<T, 4>(rowp[0], rowp[1], rowp[2], rowp[3]);
      }
    }
    *(threadgroup vec<T, 4>*)(Qs + r * D + c) = qv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto dqk = matmul2d_descriptor(BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto tQ = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(Qs, dextents<int32_t, 2>(D, BQ)).template slice<D, BQ>(0, 0);
  auto tK_full = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Kp, dextents<int32_t, 2>(D, max(Lk, BKV)), array<int32_t, 2>{1, ksl});
  auto tK_s0 = tK_full.template slice<D, BKV>(0, 0);
  auto tP_static = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ps, dextents<int32_t, 2>(BKV, BQ)).slice<BKV, BQ>(0, 0);
  auto tV_full = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Vp, dextents<int32_t, 2>(D, max(Lk, BKV)), array<int32_t, 2>{1, vsl});
  auto tV_s0 = tV_full.template slice<D, BKV>(0, 0);

  auto Sc = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_s0), float>();
  auto Oc = pv.template get_destination_cooperative_tensor<decltype(tP_static), decltype(tV_s0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0.0f;

  const int r0 = Sc.get_multidimensional_index(ushort(0))[1];
  const int r1 = Sc.get_multidimensional_index(ushort(4))[1];
  const int r2 = Sc.get_multidimensional_index(ushort(16))[1];
  const int r3 = Sc.get_multidimensional_index(ushort(20))[1];
  const int c0 = Sc.get_multidimensional_index(ushort(0))[0];
  const int c1 = Sc.get_multidimensional_index(ushort(8))[0];

  const float sl2 = scale * M_LOG2E_F;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
  const int sg_col = int(sg);
  const bool is_row_leader = ((lane & 9) == 0);

  const int Lk_eff = CAUSAL ? min(Lk, q0 + qr) : Lk;
  const int Lk_full = CAUSAL ? min(Lk_eff / BKV, (q0 + 1) / BKV) * BKV : (Lk_eff / BKV) * BKV;
  for (int kb = 0; kb < Lk_full; kb += BKV) {
    auto tK_s = tK_full.template slice<D, BKV>(0, kb);
    qk.run(tQ, tK_s, Sc);

    float4 s00 = float4(Sc[0],  Sc[1],  Sc[2],  Sc[3])  * sl2;
    float4 s01 = float4(Sc[8],  Sc[9],  Sc[10], Sc[11]) * sl2;
    float4 s10 = float4(Sc[4],  Sc[5],  Sc[6],  Sc[7])  * sl2;
    float4 s11 = float4(Sc[12], Sc[13], Sc[14], Sc[15]) * sl2;
    float4 s20 = float4(Sc[16], Sc[17], Sc[18], Sc[19]) * sl2;
    float4 s21 = float4(Sc[24], Sc[25], Sc[26], Sc[27]) * sl2;
    float4 s30 = float4(Sc[20], Sc[21], Sc[22], Sc[23]) * sl2;
    float4 s31 = float4(Sc[28], Sc[29], Sc[30], Sc[31]) * sl2;
    bool4 km0 = bool4(true), km1 = bool4(true);
    if constexpr (KPAD) {
      const device uchar* kv = kvalid + long(b) * Lk + kb;
      km0 = bool4(kv[c0] != 0, kv[c0 + 1] != 0, kv[c0 + 2] != 0, kv[c0 + 3] != 0);
      km1 = bool4(kv[c1] != 0, kv[c1 + 1] != 0, kv[c1 + 2] != 0, kv[c1 + 3] != 0);
      s00 = select(float4(-FLT_MAX), s00, km0); s01 = select(float4(-FLT_MAX), s01, km1);
      s10 = select(float4(-FLT_MAX), s10, km0); s11 = select(float4(-FLT_MAX), s11, km1);
      s20 = select(float4(-FLT_MAX), s20, km0); s21 = select(float4(-FLT_MAX), s21, km1);
      s30 = select(float4(-FLT_MAX), s30, km0); s31 = select(float4(-FLT_MAX), s31, km1);
    }

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (simd_any(mv0 || mv1 || mv2 || mv3)) {
      if (mv0) {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 32; g += 8) { Oc[g+0]*=a0; Oc[g+1]*=a0; Oc[g+2]*=a0; Oc[g+3]*=a0; }
      }
      if (mv1) {
        #pragma clang loop unroll(full)
        for (int g = 4; g < 32; g += 8) { Oc[g+0]*=a1; Oc[g+1]*=a1; Oc[g+2]*=a1; Oc[g+3]*=a1; }
      }
      if (mv2) {
        #pragma clang loop unroll(full)
        for (int g = 32; g < 64; g += 8) { Oc[g+0]*=a2; Oc[g+1]*=a2; Oc[g+2]*=a2; Oc[g+3]*=a2; }
      }
      if (mv3) {
        #pragma clang loop unroll(full)
        for (int g = 36; g < 64; g += 8) { Oc[g+0]*=a3; Oc[g+1]*=a3; Oc[g+2]*=a3; Oc[g+3]*=a3; }
      }
    }

    { float4 p0 = KPAD ? select(float4(0.0f), fast::exp2(s00 - mn0), km0) : fast::exp2(s00 - mn0);
      float4 p1 = KPAD ? select(float4(0.0f), fast::exp2(s01 - mn0), km1) : fast::exp2(s01 - mn0);
      *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l0 = l0 * a0 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = KPAD ? select(float4(0.0f), fast::exp2(s10 - mn1), km0) : fast::exp2(s10 - mn1);
      float4 p1 = KPAD ? select(float4(0.0f), fast::exp2(s11 - mn1), km1) : fast::exp2(s11 - mn1);
      *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l1 = l1 * a1 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = KPAD ? select(float4(0.0f), fast::exp2(s20 - mn2), km0) : fast::exp2(s20 - mn2);
      float4 p1 = KPAD ? select(float4(0.0f), fast::exp2(s21 - mn2), km1) : fast::exp2(s21 - mn2);
      *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l2 = l2 * a2 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = KPAD ? select(float4(0.0f), fast::exp2(s30 - mn3), km0) : fast::exp2(s30 - mn3);
      float4 p1 = KPAD ? select(float4(0.0f), fast::exp2(s31 - mn3), km1) : fast::exp2(s31 - mn3);
      *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l3 = l3 * a3 + (sp.x + sp.y + sp.z + sp.w); }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tV_s = tV_full.template slice<D, BKV>(0, kb);
    pv.run(tP_static, tV_s, Oc);
  }
  for (int kb = Lk_full; kb < Lk_eff; kb += BKV) {
    const int kr = min(BKV, Lk_eff - kb);
    auto tK_tail = tensor(Kp + long(kb) * ksl, dextents<int, 2>{D, kr}, array<int, 2>{1, ksl});
    qk.run(tQ, tK_tail, Sc);

    const int4 cv0 = int4(c0, c0 + 1, c0 + 2, c0 + 3);
    const int4 cv1 = int4(c1, c1 + 1, c1 + 2, c1 + 3);
    const int lim0 = CAUSAL ? min(kr, q0 + r0 - kb + 1) : kr;
    const int lim1 = CAUSAL ? min(kr, q0 + r1 - kb + 1) : kr;
    const int lim2 = CAUSAL ? min(kr, q0 + r2 - kb + 1) : kr;
    const int lim3 = CAUSAL ? min(kr, q0 + r3 - kb + 1) : kr;
    bool4 km0 = bool4(true), km1 = bool4(true);
    if constexpr (KPAD) {
      const device uchar* kv = kvalid + long(b) * Lk + kb;
      km0 = bool4(c0+0 < kr && kv[c0+0] != 0, c0+1 < kr && kv[c0+1] != 0, c0+2 < kr && kv[c0+2] != 0, c0+3 < kr && kv[c0+3] != 0);
      km1 = bool4(c1+0 < kr && kv[c1+0] != 0, c1+1 < kr && kv[c1+1] != 0, c1+2 < kr && kv[c1+2] != 0, c1+3 < kr && kv[c1+3] != 0);
    }
    const bool4 m00 = (cv0 < lim0) && km0, m01 = (cv1 < lim0) && km1;
    const bool4 m10 = (cv0 < lim1) && km0, m11 = (cv1 < lim1) && km1;
    const bool4 m20 = (cv0 < lim2) && km0, m21 = (cv1 < lim2) && km1;
    const bool4 m30 = (cv0 < lim3) && km0, m31 = (cv1 < lim3) && km1;
    float4 s00 = select(float4(-FLT_MAX), float4(Sc[0],  Sc[1],  Sc[2],  Sc[3])  * sl2, m00);
    float4 s01 = select(float4(-FLT_MAX), float4(Sc[8],  Sc[9],  Sc[10], Sc[11]) * sl2, m01);
    float4 s10 = select(float4(-FLT_MAX), float4(Sc[4],  Sc[5],  Sc[6],  Sc[7])  * sl2, m10);
    float4 s11 = select(float4(-FLT_MAX), float4(Sc[12], Sc[13], Sc[14], Sc[15]) * sl2, m11);
    float4 s20 = select(float4(-FLT_MAX), float4(Sc[16], Sc[17], Sc[18], Sc[19]) * sl2, m20);
    float4 s21 = select(float4(-FLT_MAX), float4(Sc[24], Sc[25], Sc[26], Sc[27]) * sl2, m21);
    float4 s30 = select(float4(-FLT_MAX), float4(Sc[20], Sc[21], Sc[22], Sc[23]) * sl2, m30);
    float4 s31 = select(float4(-FLT_MAX), float4(Sc[28], Sc[29], Sc[30], Sc[31]) * sl2, m31);

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (simd_any(mv0 || mv1 || mv2 || mv3)) {
      if (mv0) {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 32; g += 8) { Oc[g+0]*=a0; Oc[g+1]*=a0; Oc[g+2]*=a0; Oc[g+3]*=a0; }
      }
      if (mv1) {
        #pragma clang loop unroll(full)
        for (int g = 4; g < 32; g += 8) { Oc[g+0]*=a1; Oc[g+1]*=a1; Oc[g+2]*=a1; Oc[g+3]*=a1; }
      }
      if (mv2) {
        #pragma clang loop unroll(full)
        for (int g = 32; g < 64; g += 8) { Oc[g+0]*=a2; Oc[g+1]*=a2; Oc[g+2]*=a2; Oc[g+3]*=a2; }
      }
      if (mv3) {
        #pragma clang loop unroll(full)
        for (int g = 36; g < 64; g += 8) { Oc[g+0]*=a3; Oc[g+1]*=a3; Oc[g+2]*=a3; Oc[g+3]*=a3; }
      }
    }

    { float4 p0 = select(float4(0.0f), fast::exp2(s00 - mn0), m00), p1 = select(float4(0.0f), fast::exp2(s01 - mn0), m01);
      *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l0 = l0 * a0 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = select(float4(0.0f), fast::exp2(s10 - mn1), m10), p1 = select(float4(0.0f), fast::exp2(s11 - mn1), m11);
      *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l1 = l1 * a1 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = select(float4(0.0f), fast::exp2(s20 - mn2), m20), p1 = select(float4(0.0f), fast::exp2(s21 - mn2), m21);
      *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l2 = l2 * a2 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = select(float4(0.0f), fast::exp2(s30 - mn3), m30), p1 = select(float4(0.0f), fast::exp2(s31 - mn3), m31);
      *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l3 = l3 * a3 + (sp.x + sp.y + sp.z + sp.w); }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tP_tail = tensor(Ps, dextents<int, 2>{kr, BQ}, array<int, 2>{1, BKV});
    auto tV_tail = tensor(Vp + long(kb) * vsl, dextents<int, 2>{D, kr}, array<int, 2>{1, vsl});
    pv.run(tP_tail, tV_tail, Oc);
  }

  l0 += simd_shuffle_xor(l0, ushort(1)); l0 += simd_shuffle_xor(l0, ushort(8));
  l1 += simd_shuffle_xor(l1, ushort(1)); l1 += simd_shuffle_xor(l1, ushort(8));
  l2 += simd_shuffle_xor(l2, ushort(1)); l2 += simd_shuffle_xor(l2, ushort(8));
  l3 += simd_shuffle_xor(l3, ushort(1)); l3 += simd_shuffle_xor(l3, ushort(8));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_row_leader) {
    red[sg_col * BQ + r0] = l0; red[sg_col * BQ + r1] = l1;
    red[sg_col * BQ + r2] = l2; red[sg_col * BQ + r3] = l3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float il0 = 1.0f / max(red[r0] + red[BQ + r0] + red[2*BQ + r0] + red[3*BQ + r0], 1e-30f);
  float il1 = 1.0f / max(red[r1] + red[BQ + r1] + red[2*BQ + r1] + red[3*BQ + r1], 1e-30f);
  float il2 = 1.0f / max(red[r2] + red[BQ + r2] + red[2*BQ + r2] + red[3*BQ + r2], 1e-30f);
  float il3 = 1.0f / max(red[r3] + red[BQ + r3] + red[2*BQ + r3] + red[3*BQ + r3], 1e-30f);

  device T* Op = O + (long(b) * Lq + q0) * H * D + h * D;
  const long ostride = long(H) * D;
  const int oc0 = Oc.get_multidimensional_index(ushort(0))[0];
  const int oc1 = Oc.get_multidimensional_index(ushort(8))[0];
  const int oc2 = Oc.get_multidimensional_index(ushort(16))[0];
  const int oc3 = Oc.get_multidimensional_index(ushort(24))[0];
  if (r0 < qr) {
    *(device vec<T, 4>*)(Op + r0 * ostride + oc0) = vec<T, 4>(float4(Oc[0],  Oc[1],  Oc[2],  Oc[3])  * il0);
    *(device vec<T, 4>*)(Op + r0 * ostride + oc1) = vec<T, 4>(float4(Oc[8],  Oc[9],  Oc[10], Oc[11]) * il0);
    *(device vec<T, 4>*)(Op + r0 * ostride + oc2) = vec<T, 4>(float4(Oc[16], Oc[17], Oc[18], Oc[19]) * il0);
    *(device vec<T, 4>*)(Op + r0 * ostride + oc3) = vec<T, 4>(float4(Oc[24], Oc[25], Oc[26], Oc[27]) * il0);
  }
  if (r1 < qr) {
    *(device vec<T, 4>*)(Op + r1 * ostride + oc0) = vec<T, 4>(float4(Oc[4],  Oc[5],  Oc[6],  Oc[7])  * il1);
    *(device vec<T, 4>*)(Op + r1 * ostride + oc1) = vec<T, 4>(float4(Oc[12], Oc[13], Oc[14], Oc[15]) * il1);
    *(device vec<T, 4>*)(Op + r1 * ostride + oc2) = vec<T, 4>(float4(Oc[20], Oc[21], Oc[22], Oc[23]) * il1);
    *(device vec<T, 4>*)(Op + r1 * ostride + oc3) = vec<T, 4>(float4(Oc[28], Oc[29], Oc[30], Oc[31]) * il1);
  }
  if (r2 < qr) {
    *(device vec<T, 4>*)(Op + r2 * ostride + oc0) = vec<T, 4>(float4(Oc[32], Oc[33], Oc[34], Oc[35]) * il2);
    *(device vec<T, 4>*)(Op + r2 * ostride + oc1) = vec<T, 4>(float4(Oc[40], Oc[41], Oc[42], Oc[43]) * il2);
    *(device vec<T, 4>*)(Op + r2 * ostride + oc2) = vec<T, 4>(float4(Oc[48], Oc[49], Oc[50], Oc[51]) * il2);
    *(device vec<T, 4>*)(Op + r2 * ostride + oc3) = vec<T, 4>(float4(Oc[56], Oc[57], Oc[58], Oc[59]) * il2);
  }
  if (r3 < qr) {
    *(device vec<T, 4>*)(Op + r3 * ostride + oc0) = vec<T, 4>(float4(Oc[36], Oc[37], Oc[38], Oc[39]) * il3);
    *(device vec<T, 4>*)(Op + r3 * ostride + oc1) = vec<T, 4>(float4(Oc[44], Oc[45], Oc[46], Oc[47]) * il3);
    *(device vec<T, 4>*)(Op + r3 * ostride + oc2) = vec<T, 4>(float4(Oc[52], Oc[53], Oc[54], Oc[55]) * il3);
    *(device vec<T, 4>*)(Op + r3 * ostride + oc3) = vec<T, 4>(float4(Oc[60], Oc[61], Oc[62], Oc[63]) * il3);
  }
}

#define ATTN_REGS256(NAME, T, CAUSAL) \
kernel void NAME(device T* Q [[buffer(0)]], device T* K [[buffer(1)]], device T* V [[buffer(2)]], \
                 device T* O [[buffer(3)]], constant long* P [[buffer(4)]], constant float& scale [[buffer(5)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float red[SG_COL * BQ]; \
  threadgroup T Qs[BQ * D]; \
  attn_regs_d256<T, CAUSAL, false>(Q, K, V, O, P, scale, nullptr, tgid, tid, sg, lane, Ps, red, Qs); \
}
#define ATTN_REGS256_KPAD(NAME, T) \
kernel void NAME(device T* Q [[buffer(0)]], device T* K [[buffer(1)]], device T* V [[buffer(2)]], \
                 device T* O [[buffer(3)]], constant long* P [[buffer(4)]], constant float& scale [[buffer(5)]], \
                 const device uchar* kvalid [[buffer(6)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float red[SG_COL * BQ]; \
  threadgroup T Qs[BQ * D]; \
  attn_regs_d256<T, false, true>(Q, K, V, O, P, scale, kvalid, tgid, tid, sg, lane, Ps, red, Qs); \
}
ATTN_REGS256(attn_bf16, bfloat, false)
ATTN_REGS256(attn_f16, half, false)
ATTN_REGS256(attn_bf16_causal, bfloat, true)
ATTN_REGS256(attn_f16_causal, half, true)
ATTN_REGS256_KPAD(attn_bf16_kpad, bfloat)
ATTN_REGS256_KPAD(attn_f16_kpad, half)
"""

# int8 attention, on by default (INT8_ATTENTION=off disables it), slightly lossy: S = QK^T runs as int8
# matmul2d, the rest is the bf16 kernel (fp16 P, PV on the input dtype). Q and K are rotated by
# the normalized Hadamard H128 ((QH)(KH)^T = QK^T, outliers spread over the head) and quantized
# per row, K minus its sequence mean first (softmax is unchanged by that per-query constant).
# int8 P instead lost 4-22% of the output on Krea2's long-tailed attention; this costs ~0.5%.
_MSL_I8 = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BQ = 32, BKV = 128, NSG = 4, D = @D@, E = D / 32;
constant constexpr int TPR = NSG * 32 / BQ, CPT = BKV / TPR;
constant constexpr int OCAP = BQ * D / (NSG * 32);

// One simdgroup per row r of x [B, H, L, D] (P = {L, H, strides b, h, l}): x8 = int8 of
// (x - mu[b, h] when has_mu) H_D / sqrt(D), contiguous [B, H, L, D], with the row's scale in xs.
// Lane t holds elements t*E..t*E+E-1: H_D = H_E (x) H_32, H_E in lane, H_32 across lanes.
template <typename T>
inline void quant8(const device T* x, device int8_t* x8, device float* xs, const device float* mu,
                   constant long* P, uint has_mu, uint r, uint lane) {
  const long L = P[0], H = P[1], l = r % L, h = (r / L) % H, b = r / (L * H);
  const device T* xr = x + b * P[2] + h * P[3] + l * P[4] + lane * E;
  const long mb = (b * H + h) * D + lane * E;
  float v[E];
  for (int e = 0; e < E; ++e) v[e] = float(xr[e]) - (has_mu ? mu[mb + e] : 0.0f);
  for (int s = 1; s < E; s <<= 1)
    for (int e = 0; e < E; ++e) {
      if (!(e & s)) {
        const float a = v[e], c = v[e + s];
        v[e] = a + c;
        v[e + s] = a - c;
      }
    }
  for (ushort s = 1; s < 32; s <<= 1)
    for (int e = 0; e < E; ++e) { const float o = simd_shuffle_xor(v[e], s); v[e] = (lane & s) ? o - v[e] : v[e] + o; }
  float amax = 0.0f;
  for (int e = 0; e < E; ++e) { v[e] *= rsqrt(float(D)); amax = max(amax, fabs(v[e])); }
  amax = simd_max(amax);
  const float s = max(amax / 127.0f, 1e-30f), inv = 1.0f / s;
  if (lane == 0) xs[r] = s;
  for (int e = 0; e < E; ++e) x8[long(r) * D + lane * E + e] = int8_t(clamp(rint(v[e] * inv), -127.0f, 127.0f));
}

// The bf16 kernel (attention_mps._MSL) with S = (q8 k8^T) * qs[row] * ks[key]: q8 [B, H, Lq, D],
// k8 [B, Hk, Lk, D] contiguous, qs [B, H, Lq], ks [B, Hk, Lk]; v [B, Hk, Lk, D] any strides,
// o [B, Lq, H, D]. P = {Lq, Lk, H, gqa, v strides (b, h, l)}
template <typename T>
inline void attn_qk8(device int8_t* Q, device int8_t* K, device T* V, device T* O, const device float* qs,
                     const device float* ks, constant long* P, float scale, uint3 tgid, uint tid,
                     threadgroup int* Si, threadgroup half* Ps, threadgroup float* rowbuf, threadgroup uint* rescale) {
  const int Lq = P[0], Lk = P[1], H = P[2], gqa = P[3], Hk = H / gqa;
  const int b = tgid.z, tiles = (Lq + BQ - 1) / BQ, grp = int(tgid.x) % (tiles * gqa);
  const int h = int(tgid.x) / (tiles * gqa) * gqa + grp % gqa, q0 = grp / gqa * BQ, hk = h / gqa;
  const int qr = min(BQ, Lq - q0);
  device int8_t* Qp = Q + ((long(b) * H + h) * Lq + q0) * D;
  device int8_t* Kp = K + (long(b) * Hk + hk) * Lk * D;
  device T* Vp = V + b * P[4] + hk * P[5];
  const int vsl = P[6];
  const device float* ksp = ks + (long(b) * Hk + hk) * Lk;

  constexpr auto dqk = matmul2d_descriptor(BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto tQ = tensor(Qp, dextents<int, 2>{D, qr}, array<int, 2>{1, D});
  auto tS = tensor(Si, dextents<int, 2>{BKV, BQ}, array<int, 2>{1, BKV});
  auto tP0 = tensor(Ps, dextents<int, 2>{BKV, BQ}, array<int, 2>{1, BKV});
  auto tV0 = tensor(Vp, dextents<int, 2>{D, BKV}, array<int, 2>{1, vsl});
  using PT = __tensor_ops_detail::__remove_addrspace_t<decltype(tP0)>;
  using VT = __tensor_ops_detail::__remove_addrspace_t<decltype(tV0)>;
  auto Oc = pv.get_destination_cooperative_tensor<PT, VT, float>();
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0.0f;
  ushort orow[OCAP];
  for (uint16_t i = 0; i < OCAP; ++i) orow[i] = Oc.get_multidimensional_index(i)[1];

  const int row = tid / TPR, c0 = (tid % TPR) * CPT;
  const float qsl = (row < qr ? qs[(long(b) * H + h) * Lq + q0 + row] : 0.0f) * scale * M_LOG2E_F;
  float m = -FLT_MAX, l = 0.0f;
  if (tid == 0) rescale[0] = 0;
  for (int kb = 0, it = 0; kb < Lk; kb += BKV, ++it) {
    const int kr = min(BKV, Lk - kb);
    auto tK = tensor(Kp + long(kb) * D, dextents<int, 2>{D, kr}, array<int, 2>{1, D});
    qk.run(tQ, tK, tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) rescale[(it + 1) & 1] = 0;   // last read in the previous block, before this barrier
    float sv[CPT];
    float bm = -FLT_MAX;
    if (kr == BKV) {
      const threadgroup int4* sr = (const threadgroup int4*)(Si + row * BKV + c0);
      const device float4* kq = (const device float4*)(ksp + kb + c0);
      for (int j = 0; j < CPT / 4; ++j) {
        const float4 t = float4(sr[j]) * qsl * kq[j];
        sv[4 * j] = t.x; sv[4 * j + 1] = t.y; sv[4 * j + 2] = t.z; sv[4 * j + 3] = t.w;
        bm = max(bm, max(max(t.x, t.y), max(t.z, t.w)));
      }
    } else {
      for (int j = 0; j < CPT; ++j) {
        sv[j] = c0 + j < kr ? float(Si[row * BKV + c0 + j]) * qsl * ksp[kb + c0 + j] : -FLT_MAX;
        bm = max(bm, sv[j]);
      }
    }
    for (int o = 1; o < TPR; o <<= 1) bm = max(bm, simd_shuffle_xor(bm, ushort(o)));
    // the bf16 kernel's lazy max: p <= 256 fits fp16 P, and most blocks skip rescaling O
    const bool moved = bm > m + 8.0f;
    const float mn = moved ? bm : m;
    const float alpha = fast::exp2(m - mn);
    m = mn;
    float bs = 0.0f;
    threadgroup half4* pr = (threadgroup half4*)(Ps + row * BKV + c0);
    for (int j = 0; j < CPT / 4; ++j) {
      const float4 p = float4(fast::exp2(sv[4 * j] - mn), fast::exp2(sv[4 * j + 1] - mn),
                              fast::exp2(sv[4 * j + 2] - mn), fast::exp2(sv[4 * j + 3] - mn));
      bs += p.x + p.y + p.z + p.w;
      pr[j] = half4(p);
    }
    for (int o = 1; o < TPR; o <<= 1) bs += simd_shuffle_xor(bs, ushort(o));
    l = l * alpha + bs;
    if (tid % TPR == 0) {
      rowbuf[row] = alpha;
      if (moved) rescale[it & 1] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rescale[it & 1]) for (uint16_t i = 0; i < OCAP; ++i) Oc[i] *= rowbuf[orow[i]];
    auto tP = tensor(Ps, dextents<int, 2>{kr, BQ}, array<int, 2>{1, BKV});
    auto tV = tensor(Vp + long(kb) * vsl, dextents<int, 2>{D, kr}, array<int, 2>{1, vsl});
    pv.run(tP, tV, Oc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid % TPR == 0) rowbuf[row] = 1.0f / l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device T* Op = O + (long(b) * Lq + q0) * H * D + h * D;
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
    if (!Oc.is_valid_element(i)) continue;
    auto idx = Oc.get_multidimensional_index(i);
    if (idx[1] < qr) Op[long(idx[1]) * H * D + idx[0]] = T(Oc[i] * rowbuf[idx[1]]);
  }
}

#define KERNELS(S, T) \
kernel void quant8_##S(const device T* x [[buffer(0)]], device int8_t* x8 [[buffer(1)]], device float* xs [[buffer(2)]], \
                       const device float* mu [[buffer(3)]], constant long* P [[buffer(4)]], constant uint& has_mu [[buffer(5)]], \
                       uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  quant8<T>(x, x8, xs, mu, P, has_mu, t / 32, lane); \
} \
kernel void attn_qk8_##S(device int8_t* Q [[buffer(0)]], device int8_t* K [[buffer(1)]], device T* V [[buffer(2)]], \
                         device T* O [[buffer(3)]], const device float* qs [[buffer(4)]], const device float* ks [[buffer(5)]], \
                         constant long* P [[buffer(6)]], constant float& scale [[buffer(7)]], \
                         uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup int Si[BQ * BKV]; \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float rowbuf[BQ]; \
  threadgroup uint rescale[2]; \
  attn_qk8<T>(Q, K, V, O, qs, ks, P, scale, tgid, tid, Si, Ps, rowbuf, rescale); \
}
KERNELS(bf16, bfloat)
KERNELS(f16, half)
"""

# Optimized D=128 INT8 attention: vectorized quant8 + 2-stage parallel Metal K-mean +
# register-resident Sc / staged-Q flash kernel (12.7 KB TG mem -> ~1.16x faster, ~72 TFLOPS).
# Automatically falls back to _MSL_I8 if _verify_i8(128) ever fails on future hardware.
_MSL_I8_REGS_D128 = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BQ = 32, BKV = 128, NSG = 4, D = 128, SG_COL = 4;

template <typename T>
inline void k_mean_p1_impl(const device T* x, device float* part_out, constant long* P, uint CHUNKS,
                           uint3 tgid, uint sg, uint lane, threadgroup float4 (*part)[32]) {
  const long L = P[0], H = P[1];
  const long bh = tgid.x / CHUNKS, ch = tgid.x % CHUNKS;
  const long b = bh / H, h = bh % H;
  const long start = ch * L / CHUNKS, stop = (ch + 1) * L / CHUNKS;
  const device T* base = x + b * P[2] + h * P[3] + lane * 4;
  const long sl = P[4];
  float4 sum = float4(0.0f);
  for (long l = start + sg; l < stop; l += 8) {
    sum += float4(*(const device vec<T, 4>*)(base + l * sl));
  }
  part[sg][lane] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float4 tot = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]
               + part[4][lane] + part[5][lane] + part[6][lane] + part[7][lane];
    *(device float4*)(part_out + (bh * CHUNKS + ch) * 128 + lane * 4) = tot;
  }
}

kernel void k_mean_p2(const device float* part_in [[buffer(0)]], device float* mu [[buffer(1)]],
                      constant uint& CHUNKS [[buffer(2)]], constant float& invL [[buffer(3)]],
                      uint bh [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float4 tot = float4(0.0f);
  for (uint ch = 0; ch < CHUNKS; ++ch) {
    tot += *(const device float4*)(part_in + (long(bh) * CHUNKS + ch) * 128 + lane * 4);
  }
  *(device float4*)(mu + long(bh) * 128 + lane * 4) = tot * invL;
}

template <typename T>
inline void quant8_d128(const device T* x, device int8_t* x8, device float* xs, const device float* mu,
                        constant long* P, uint has_mu, uint r, uint lane) {
  const long L = P[0], H = P[1], l = r % L, h = (r / L) % H, b = r / (L * H);
  const device T* xr = x + b * P[2] + h * P[3] + l * P[4] + lane * 4;
  float4 v;
  if (((P[2] | P[3] | P[4]) & 3) == 0) {
    v = float4(*(const device vec<T, 4>*)xr);
  } else {
    v = float4(float(xr[0]), float(xr[1]), float(xr[2]), float(xr[3]));
  }
  if (has_mu) v -= *(const device float4*)(mu + (b * H + h) * 128 + lane * 4);
  const float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
  v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
  #pragma clang loop unroll(full)
  for (ushort s = 1; s < 32; s <<= 1) {
    const float4 o = simd_shuffle_xor(v, s);
    v = (lane & s) ? (o - v) : (v + o);
  }
  const float4 av = fabs(v);
  const float amax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
  const float rsq = rsqrt(128.0f);
  const float s = max(amax * rsq / 127.0f, 1e-30f), inv = rsq / s;
  if (lane == 0) xs[r] = s;
  *(device char4*)(x8 + long(r) * 128 + lane * 4) = char4(clamp(rint(v * inv), -127.0f, 127.0f));
}

template <typename T>
inline void attn_qk8_d128(device int8_t* Q, device int8_t* K, device T* V, device T* O,
                          const device float* qs, const device float* ks, constant long* P, float scale,
                          uint3 tgid, uint tid, uint sg, uint lane,
                          threadgroup half* Ps, threadgroup float* red, threadgroup int8_t* Qs) {
  const int Lq = P[0], Lk = P[1], H = P[2], gqa = P[3], Hk = H / gqa;
  const int b = tgid.z, tiles = (Lq + BQ - 1) / BQ, grp = int(tgid.x) % (tiles * gqa);
  const int h = int(tgid.x) / (tiles * gqa) * gqa + grp % gqa, q0 = grp / gqa * BQ, hk = h / gqa;
  const int qr = min(BQ, Lq - q0);
  device int8_t* Qp = Q + ((long(b) * H + h) * Lq + q0) * D;
  device int8_t* Kp = K + (long(b) * Hk + hk) * Lk * D;
  device T* Vp = V + b * P[4] + hk * P[5];
  const int vsl = P[6];
  const device float* ksp = ks + (long(b) * Hk + hk) * Lk;
  const device float* qsp = qs + (long(b) * H + h) * Lq + q0;

  for (uint i = tid; i < (BQ * D) / 16; i += NSG * 32) {
    const int r = int(i / (D / 16)), c = int(i % (D / 16)) * 16;
    *(threadgroup int4*)(Qs + r * D + c) = (r < qr) ? *(const device int4*)(Qp + r * D + c) : int4(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto dqk = matmul2d_descriptor(BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto tQ = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(Qs, dextents<int32_t, 2>(D, BQ)).slice<D, BQ>(0, 0);
  auto tK_full = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(Kp, dextents<int32_t, 2>(D, max(Lk, BKV)));
  auto tK_s0 = tK_full.slice<D, BKV>(0, 0);
  auto tP_static = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ps, dextents<int32_t, 2>(BKV, BQ)).slice<BKV, BQ>(0, 0);
  auto tV_full = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Vp, dextents<int32_t, 2>(D, max(Lk, BKV)), array<int32_t, 2>{1, vsl});
  auto tV_s0 = tV_full.template slice<D, BKV>(0, 0);

  auto Sc = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_s0), int>();
  auto Oc = pv.template get_destination_cooperative_tensor<decltype(tP_static), decltype(tV_s0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0.0f;

  const int r0 = Sc.get_multidimensional_index(ushort(0))[1];
  const int r1 = Sc.get_multidimensional_index(ushort(4))[1];
  const int r2 = Sc.get_multidimensional_index(ushort(16))[1];
  const int r3 = Sc.get_multidimensional_index(ushort(20))[1];
  const int c0 = Sc.get_multidimensional_index(ushort(0))[0];
  const int c1 = Sc.get_multidimensional_index(ushort(8))[0];

  const float sl2 = scale * M_LOG2E_F;
  const float q0s = (r0 < qr ? qsp[r0] : 0.0f) * sl2;
  const float q1s = (r1 < qr ? qsp[r1] : 0.0f) * sl2;
  const float q2s = (r2 < qr ? qsp[r2] : 0.0f) * sl2;
  const float q3s = (r3 < qr ? qsp[r3] : 0.0f) * sl2;

  float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
  const int sg_col = int(sg);
  const bool is_row_leader = ((lane & 9) == 0);

  const int Lk_full = (Lk / BKV) * BKV;
  for (int kb = 0; kb < Lk_full; kb += BKV) {
    auto tK_s = tK_full.slice<D, BKV>(0, kb);
    qk.run(tQ, tK_s, Sc);

    const float4 ks0 = *(const device float4*)(ksp + kb + c0);
    const float4 ks1 = *(const device float4*)(ksp + kb + c1);

    float4 s00 = float4(float(Sc[0]),  float(Sc[1]),  float(Sc[2]),  float(Sc[3]))  * (q0s * ks0);
    float4 s10 = float4(float(Sc[4]),  float(Sc[5]),  float(Sc[6]),  float(Sc[7]))  * (q1s * ks0);
    float4 s01 = float4(float(Sc[8]),  float(Sc[9]),  float(Sc[10]), float(Sc[11])) * (q0s * ks1);
    float4 s11 = float4(float(Sc[12]), float(Sc[13]), float(Sc[14]), float(Sc[15])) * (q1s * ks1);
    float4 s20 = float4(float(Sc[16]), float(Sc[17]), float(Sc[18]), float(Sc[19])) * (q2s * ks0);
    float4 s30 = float4(float(Sc[20]), float(Sc[21]), float(Sc[22]), float(Sc[23])) * (q3s * ks0);
    float4 s21 = float4(float(Sc[24]), float(Sc[25]), float(Sc[26]), float(Sc[27])) * (q2s * ks1);
    float4 s31 = float4(float(Sc[28]), float(Sc[29]), float(Sc[30]), float(Sc[31])) * (q3s * ks1);

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (simd_any(mv0 || mv1 || mv2 || mv3)) {
      if (mv0) { Oc[0]*=a0; Oc[1]*=a0; Oc[2]*=a0; Oc[3]*=a0; Oc[8]*=a0; Oc[9]*=a0; Oc[10]*=a0; Oc[11]*=a0; }
      if (mv1) { Oc[4]*=a1; Oc[5]*=a1; Oc[6]*=a1; Oc[7]*=a1; Oc[12]*=a1; Oc[13]*=a1; Oc[14]*=a1; Oc[15]*=a1; }
      if (mv2) { Oc[16]*=a2; Oc[17]*=a2; Oc[18]*=a2; Oc[19]*=a2; Oc[24]*=a2; Oc[25]*=a2; Oc[26]*=a2; Oc[27]*=a2; }
      if (mv3) { Oc[20]*=a3; Oc[21]*=a3; Oc[22]*=a3; Oc[23]*=a3; Oc[28]*=a3; Oc[29]*=a3; Oc[30]*=a3; Oc[31]*=a3; }
    }

    float4 p00 = fast::exp2(s00 - mn0), p01 = fast::exp2(s01 - mn0);
    float4 p10 = fast::exp2(s10 - mn1), p11 = fast::exp2(s11 - mn1);
    float4 p20 = fast::exp2(s20 - mn2), p21 = fast::exp2(s21 - mn2);
    float4 p30 = fast::exp2(s30 - mn3), p31 = fast::exp2(s31 - mn3);
    *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p00); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p01);
    *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p10); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p11);
    *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p20); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p21);
    *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p30); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p31);
    float4 sp0 = p00 + p01, sp1 = p10 + p11, sp2 = p20 + p21, sp3 = p30 + p31;
    l0 = l0 * a0 + (sp0.x + sp0.y + sp0.z + sp0.w);
    l1 = l1 * a1 + (sp1.x + sp1.y + sp1.z + sp1.w);
    l2 = l2 * a2 + (sp2.x + sp2.y + sp2.z + sp2.w);
    l3 = l3 * a3 + (sp3.x + sp3.y + sp3.z + sp3.w);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tV_s = tV_full.template slice<D, BKV>(0, kb);
    pv.run(tP_static, tV_s, Oc);
  }
  if (Lk_full < Lk) {
    const int kb = Lk_full, kr = Lk - kb;
    auto tK_tail = tensor(Kp + long(kb) * D, dextents<int, 2>{D, kr}, array<int, 2>{1, D});
    qk.run(tQ, tK_tail, Sc);

    const bool4 mc0 = int4(c0, c0 + 1, c0 + 2, c0 + 3) < kr;
    const bool4 mc1 = int4(c1, c1 + 1, c1 + 2, c1 + 3) < kr;
    const float4 ks0 = float4(mc0.x ? ksp[kb + c0 + 0] : 0.0f, mc0.y ? ksp[kb + c0 + 1] : 0.0f,
                              mc0.z ? ksp[kb + c0 + 2] : 0.0f, mc0.w ? ksp[kb + c0 + 3] : 0.0f);
    const float4 ks1 = float4(mc1.x ? ksp[kb + c1 + 0] : 0.0f, mc1.y ? ksp[kb + c1 + 1] : 0.0f,
                              mc1.z ? ksp[kb + c1 + 2] : 0.0f, mc1.w ? ksp[kb + c1 + 3] : 0.0f);

    float4 s00 = select(float4(-FLT_MAX), float4(float(Sc[0]),  float(Sc[1]),  float(Sc[2]),  float(Sc[3]))  * (q0s * ks0), mc0);
    float4 s10 = select(float4(-FLT_MAX), float4(float(Sc[4]),  float(Sc[5]),  float(Sc[6]),  float(Sc[7]))  * (q1s * ks0), mc0);
    float4 s01 = select(float4(-FLT_MAX), float4(float(Sc[8]),  float(Sc[9]),  float(Sc[10]), float(Sc[11])) * (q0s * ks1), mc1);
    float4 s11 = select(float4(-FLT_MAX), float4(float(Sc[12]), float(Sc[13]), float(Sc[14]), float(Sc[15])) * (q1s * ks1), mc1);
    float4 s20 = select(float4(-FLT_MAX), float4(float(Sc[16]), float(Sc[17]), float(Sc[18]), float(Sc[19])) * (q2s * ks0), mc0);
    float4 s30 = select(float4(-FLT_MAX), float4(float(Sc[20]), float(Sc[21]), float(Sc[22]), float(Sc[23])) * (q3s * ks0), mc0);
    float4 s21 = select(float4(-FLT_MAX), float4(float(Sc[24]), float(Sc[25]), float(Sc[26]), float(Sc[27])) * (q2s * ks1), mc1);
    float4 s31 = select(float4(-FLT_MAX), float4(float(Sc[28]), float(Sc[29]), float(Sc[30]), float(Sc[31])) * (q3s * ks1), mc1);

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (simd_any(mv0 || mv1 || mv2 || mv3)) {
      if (mv0) { Oc[0]*=a0; Oc[1]*=a0; Oc[2]*=a0; Oc[3]*=a0; Oc[8]*=a0; Oc[9]*=a0; Oc[10]*=a0; Oc[11]*=a0; }
      if (mv1) { Oc[4]*=a1; Oc[5]*=a1; Oc[6]*=a1; Oc[7]*=a1; Oc[12]*=a1; Oc[13]*=a1; Oc[14]*=a1; Oc[15]*=a1; }
      if (mv2) { Oc[16]*=a2; Oc[17]*=a2; Oc[18]*=a2; Oc[19]*=a2; Oc[24]*=a2; Oc[25]*=a2; Oc[26]*=a2; Oc[27]*=a2; }
      if (mv3) { Oc[20]*=a3; Oc[21]*=a3; Oc[22]*=a3; Oc[23]*=a3; Oc[28]*=a3; Oc[29]*=a3; Oc[30]*=a3; Oc[31]*=a3; }
    }

    float4 p00 = select(float4(0.0f), fast::exp2(s00 - mn0), mc0), p01 = select(float4(0.0f), fast::exp2(s01 - mn0), mc1);
    float4 p10 = select(float4(0.0f), fast::exp2(s10 - mn1), mc0), p11 = select(float4(0.0f), fast::exp2(s11 - mn1), mc1);
    float4 p20 = select(float4(0.0f), fast::exp2(s20 - mn2), mc0), p21 = select(float4(0.0f), fast::exp2(s21 - mn2), mc1);
    float4 p30 = select(float4(0.0f), fast::exp2(s30 - mn3), mc0), p31 = select(float4(0.0f), fast::exp2(s31 - mn3), mc1);
    *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p00); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p01);
    *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p10); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p11);
    *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p20); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p21);
    *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p30); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p31);
    float4 sp0 = p00 + p01, sp1 = p10 + p11, sp2 = p20 + p21, sp3 = p30 + p31;
    l0 = l0 * a0 + (sp0.x + sp0.y + sp0.z + sp0.w);
    l1 = l1 * a1 + (sp1.x + sp1.y + sp1.z + sp1.w);
    l2 = l2 * a2 + (sp2.x + sp2.y + sp2.z + sp2.w);
    l3 = l3 * a3 + (sp3.x + sp3.y + sp3.z + sp3.w);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tP_tail = tensor(Ps, dextents<int, 2>{kr, BQ}, array<int, 2>{1, BKV});
    auto tV_tail = tensor(Vp + long(kb) * vsl, dextents<int, 2>{D, kr}, array<int, 2>{1, vsl});
    pv.run(tP_tail, tV_tail, Oc);
  }

  l0 += simd_shuffle_xor(l0, ushort(1)); l0 += simd_shuffle_xor(l0, ushort(8));
  l1 += simd_shuffle_xor(l1, ushort(1)); l1 += simd_shuffle_xor(l1, ushort(8));
  l2 += simd_shuffle_xor(l2, ushort(1)); l2 += simd_shuffle_xor(l2, ushort(8));
  l3 += simd_shuffle_xor(l3, ushort(1)); l3 += simd_shuffle_xor(l3, ushort(8));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_row_leader) {
    red[sg_col * BQ + r0] = l0; red[sg_col * BQ + r1] = l1;
    red[sg_col * BQ + r2] = l2; red[sg_col * BQ + r3] = l3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float il0 = 1.0f / (red[r0] + red[BQ + r0] + red[2*BQ + r0] + red[3*BQ + r0]);
  float il1 = 1.0f / (red[r1] + red[BQ + r1] + red[2*BQ + r1] + red[3*BQ + r1]);
  float il2 = 1.0f / (red[r2] + red[BQ + r2] + red[2*BQ + r2] + red[3*BQ + r2]);
  float il3 = 1.0f / (red[r3] + red[BQ + r3] + red[2*BQ + r3] + red[3*BQ + r3]);

  device T* Op = O + (long(b) * Lq + q0) * H * D + h * D;
  const long ostride = long(H) * D;
  if (r0 < qr) {
    *(device vec<T, 4>*)(Op + r0 * ostride + c0) = vec<T, 4>(float4(Oc[0], Oc[1], Oc[2], Oc[3]) * il0);
    *(device vec<T, 4>*)(Op + r0 * ostride + c1) = vec<T, 4>(float4(Oc[8], Oc[9], Oc[10], Oc[11]) * il0);
  }
  if (r1 < qr) {
    *(device vec<T, 4>*)(Op + r1 * ostride + c0) = vec<T, 4>(float4(Oc[4], Oc[5], Oc[6], Oc[7]) * il1);
    *(device vec<T, 4>*)(Op + r1 * ostride + c1) = vec<T, 4>(float4(Oc[12], Oc[13], Oc[14], Oc[15]) * il1);
  }
  if (r2 < qr) {
    *(device vec<T, 4>*)(Op + r2 * ostride + c0) = vec<T, 4>(float4(Oc[16], Oc[17], Oc[18], Oc[19]) * il2);
    *(device vec<T, 4>*)(Op + r2 * ostride + c1) = vec<T, 4>(float4(Oc[24], Oc[25], Oc[26], Oc[27]) * il2);
  }
  if (r3 < qr) {
    *(device vec<T, 4>*)(Op + r3 * ostride + c0) = vec<T, 4>(float4(Oc[20], Oc[21], Oc[22], Oc[23]) * il3);
    *(device vec<T, 4>*)(Op + r3 * ostride + c1) = vec<T, 4>(float4(Oc[28], Oc[29], Oc[30], Oc[31]) * il3);
  }
}

#define KERNELS_I8_D128(S, T) \
kernel void k_mean_p1_##S(const device T* x [[buffer(0)]], device float* part_out [[buffer(1)]], \
                          constant long* P [[buffer(2)]], constant uint& CHUNKS [[buffer(3)]], \
                          uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                          uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 part[8][32]; \
  k_mean_p1_impl<T>(x, part_out, P, CHUNKS, tgid, sg, lane, part); \
} \
kernel void quant8_##S(const device T* x [[buffer(0)]], device int8_t* x8 [[buffer(1)]], device float* xs [[buffer(2)]], \
                       const device float* mu [[buffer(3)]], constant long* P [[buffer(4)]], constant uint& has_mu [[buffer(5)]], \
                       uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  quant8_d128<T>(x, x8, xs, mu, P, has_mu, t >> 5, lane); \
} \
kernel void attn_qk8_##S(device int8_t* Q [[buffer(0)]], device int8_t* K [[buffer(1)]], device T* V [[buffer(2)]], \
                         device T* O [[buffer(3)]], const device float* qs [[buffer(4)]], const device float* ks [[buffer(5)]], \
                         constant long* P [[buffer(6)]], constant float& scale [[buffer(7)]], \
                         uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float red[SG_COL * BQ]; \
  threadgroup int8_t Qs[BQ * D]; \
  attn_qk8_d128<T>(Q, K, V, O, qs, ks, P, scale, tgid, tid, sg, lane, Ps, red, Qs); \
}
KERNELS_I8_D128(bf16, bfloat)
KERNELS_I8_D128(f16, half)
"""

# Optimized D=256 INT8 attention (Ideogram 4 / 4.6 calibrated layers): vectorized quant8_d256 +
# 2-stage parallel Metal K-mean + low-register register-resident Sc / staged-Q flash kernel
# (16.5 KB TG mem, zero orow[64] spill -> ~68-69 TFLOPS vs ~50-52 TFLOPS generic).
# Also provides 1D key-padding mask kernels (attn_qk8_*_kpad).
# Automatically falls back to _MSL_I8 if _verify_i8(256) ever fails on future hardware.
_MSL_I8_REGS_D256 = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BQ = 32, BKV = 128, NSG = 4, D = 256, SG_COL = 4;

template <typename T>
inline void k_mean_p1_d256_impl(const device T* x, device float* part_out, constant long* P, uint CHUNKS,
                                uint3 tgid, uint sg, uint lane, threadgroup float4 (*part)[64]) {
  const long L = P[0], H = P[1];
  const long bh = tgid.x / CHUNKS, ch = tgid.x % CHUNKS;
  const long b = bh / H, h = bh % H;
  const long start = ch * L / CHUNKS, stop = (ch + 1) * L / CHUNKS;
  const device T* base = x + b * P[2] + h * P[3] + lane * 8;
  const long sl = P[4];
  float4 s0 = float4(0.0f), s1 = float4(0.0f);
  for (long l = start + sg; l < stop; l += 8) {
    const device vec<T, 4>* p = (const device vec<T, 4>*)(base + l * sl);
    s0 += float4(p[0]);
    s1 += float4(p[1]);
  }
  part[sg][lane * 2 + 0] = s0;
  part[sg][lane * 2 + 1] = s1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float4 t0 = part[0][lane*2]   + part[1][lane*2]   + part[2][lane*2]   + part[3][lane*2]
              + part[4][lane*2]   + part[5][lane*2]   + part[6][lane*2]   + part[7][lane*2];
    float4 t1 = part[0][lane*2+1] + part[1][lane*2+1] + part[2][lane*2+1] + part[3][lane*2+1]
              + part[4][lane*2+1] + part[5][lane*2+1] + part[6][lane*2+1] + part[7][lane*2+1];
    device float4* op = (device float4*)(part_out + (bh * CHUNKS + ch) * 256 + lane * 8);
    op[0] = t0; op[1] = t1;
  }
}

kernel void k_mean_p2(const device float* part_in [[buffer(0)]], device float* mu [[buffer(1)]],
                      constant uint& CHUNKS [[buffer(2)]], constant float& invL [[buffer(3)]],
                      uint bh [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float4 t0 = float4(0.0f), t1 = float4(0.0f);
  for (uint ch = 0; ch < CHUNKS; ++ch) {
    const device float4* ip = (const device float4*)(part_in + (long(bh) * CHUNKS + ch) * 256 + lane * 8);
    t0 += ip[0]; t1 += ip[1];
  }
  device float4* op = (device float4*)(mu + long(bh) * 256 + lane * 8);
  op[0] = t0 * invL; op[1] = t1 * invL;
}

template <typename T>
inline void quant8_d256(const device T* x, device int8_t* x8, device float* xs, const device float* mu,
                        constant long* P, uint has_mu, uint r, uint lane) {
  const long L = P[0], H = P[1], l = r % L, h = (r / L) % H, b = r / (L * H);
  const device T* xr = x + b * P[2] + h * P[3] + l * P[4] + lane * 8;
  float4 v0, v1;
  if (((P[2] | P[3] | P[4]) & 3) == 0) {
    const device vec<T, 4>* p = (const device vec<T, 4>*)xr;
    v0 = float4(p[0]); v1 = float4(p[1]);
  } else {
    v0 = float4(float(xr[0]), float(xr[1]), float(xr[2]), float(xr[3]));
    v1 = float4(float(xr[4]), float(xr[5]), float(xr[6]), float(xr[7]));
  }
  if (has_mu) {
    const device float4* mp = (const device float4*)(mu + (b * H + h) * 256 + lane * 8);
    v0 -= mp[0]; v1 -= mp[1];
  }
  // H_8 in-lane (H_4 on v0 and v1, then butterfly), followed by H_32 across lanes -> H_256
  {
    const float a0 = v0.x + v0.y, a1 = v0.x - v0.y, a2 = v0.z + v0.w, a3 = v0.z - v0.w;
    v0 = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    const float b0 = v1.x + v1.y, b1 = v1.x - v1.y, b2 = v1.z + v1.w, b3 = v1.z - v1.w;
    v1 = float4(b0 + b2, b1 + b3, b0 - b2, b1 - b3);
    const float4 t0 = v0 + v1, t1 = v0 - v1;
    v0 = t0; v1 = t1;
  }
  #pragma clang loop unroll(full)
  for (ushort s = 1; s < 32; s <<= 1) {
    const float4 o0 = simd_shuffle_xor(v0, s);
    const float4 o1 = simd_shuffle_xor(v1, s);
    v0 = (lane & s) ? (o0 - v0) : (v0 + o0);
    v1 = (lane & s) ? (o1 - v1) : (v1 + o1);
  }
  const float4 av = max(fabs(v0), fabs(v1));
  const float amax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
  const float rsq = 0.0625f;
  const float s = max(amax * rsq / 127.0f, 1e-30f), inv = rsq / s;
  if (lane == 0) xs[r] = s;
  device char4* op = (device char4*)(x8 + long(r) * 256 + lane * 8);
  op[0] = char4(clamp(rint(v0 * inv), -127.0f, 127.0f));
  op[1] = char4(clamp(rint(v1 * inv), -127.0f, 127.0f));
}

template <typename T, bool KPAD>
inline void attn_qk8_d256(device int8_t* Q, device int8_t* K, device T* V, device T* O,
                          const device float* qs, const device float* ks, constant long* P, float scale,
                          const device uchar* kvalid, uint3 tgid, uint tid, uint sg, uint lane,
                          threadgroup half* Ps, threadgroup float* red, threadgroup int8_t* Qs) {
  const int Lq = P[0], Lk = P[1], H = P[2], gqa = P[3], Hk = H / gqa;
  const int b = tgid.z, tiles = (Lq + BQ - 1) / BQ, grp = int(tgid.x) % (tiles * gqa);
  const int h = int(tgid.x) / (tiles * gqa) * gqa + grp % gqa, q0 = grp / gqa * BQ, hk = h / gqa;
  const int qr = min(BQ, Lq - q0);
  device int8_t* Qp = Q + ((long(b) * H + h) * Lq + q0) * D;
  device int8_t* Kp = K + (long(b) * Hk + hk) * Lk * D;
  device T* Vp = V + b * P[4] + hk * P[5];
  const int vsl = P[6];
  const device float* ksp = ks + (long(b) * Hk + hk) * Lk;
  const device float* qsp = qs + (long(b) * H + h) * Lq + q0;

  for (uint i = tid; i < (BQ * D) / 16; i += NSG * 32) {
    const int r = int(i / (D / 16)), c = int(i % (D / 16)) * 16;
    *(threadgroup int4*)(Qs + r * D + c) = (r < qr) ? *(const device int4*)(Qp + r * D + c) : int4(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto dqk = matmul2d_descriptor(BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto tQ = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(Qs, dextents<int32_t, 2>(D, BQ)).slice<D, BQ>(0, 0);
  auto tK_full = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(Kp, dextents<int32_t, 2>(D, max(Lk, BKV)));
  auto tK_s0 = tK_full.slice<D, BKV>(0, 0);
  auto tP_static = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ps, dextents<int32_t, 2>(BKV, BQ)).slice<BKV, BQ>(0, 0);
  auto tV_full = tensor<device T, dextents<int32_t, 2>, tensor_inline>(Vp, dextents<int32_t, 2>(D, max(Lk, BKV)), array<int32_t, 2>{1, vsl});
  auto tV_s0 = tV_full.template slice<D, BKV>(0, 0);

  auto Sc = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_s0), int>();
  auto Oc = pv.template get_destination_cooperative_tensor<decltype(tP_static), decltype(tV_s0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) if (Oc.is_valid_element(i)) Oc[i] = 0.0f;

  const int r0 = Sc.get_multidimensional_index(ushort(0))[1];
  const int r1 = Sc.get_multidimensional_index(ushort(4))[1];
  const int r2 = Sc.get_multidimensional_index(ushort(16))[1];
  const int r3 = Sc.get_multidimensional_index(ushort(20))[1];
  const int c0 = Sc.get_multidimensional_index(ushort(0))[0];
  const int c1 = Sc.get_multidimensional_index(ushort(8))[0];

  const float sl2 = scale * M_LOG2E_F;
  const float q0s = (r0 < qr ? qsp[r0] : 0.0f) * sl2;
  const float q1s = (r1 < qr ? qsp[r1] : 0.0f) * sl2;
  const float q2s = (r2 < qr ? qsp[r2] : 0.0f) * sl2;
  const float q3s = (r3 < qr ? qsp[r3] : 0.0f) * sl2;

  float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
  const int sg_col = int(sg);
  const bool is_row_leader = ((lane & 9) == 0);

  const int Lk_full = (Lk / BKV) * BKV;
  for (int kb = 0; kb < Lk_full; kb += BKV) {
    auto tK_s = tK_full.slice<D, BKV>(0, kb);
    qk.run(tQ, tK_s, Sc);

    const float4 ks0 = *(const device float4*)(ksp + kb + c0);
    const float4 ks1 = *(const device float4*)(ksp + kb + c1);

    float4 s00 = float4(float(Sc[0]),  float(Sc[1]),  float(Sc[2]),  float(Sc[3]))  * (q0s * ks0);
    float4 s01 = float4(float(Sc[8]),  float(Sc[9]),  float(Sc[10]), float(Sc[11])) * (q0s * ks1);
    float4 s10 = float4(float(Sc[4]),  float(Sc[5]),  float(Sc[6]),  float(Sc[7]))  * (q1s * ks0);
    float4 s11 = float4(float(Sc[12]), float(Sc[13]), float(Sc[14]), float(Sc[15])) * (q1s * ks1);
    float4 s20 = float4(float(Sc[16]), float(Sc[17]), float(Sc[18]), float(Sc[19])) * (q2s * ks0);
    float4 s21 = float4(float(Sc[24]), float(Sc[25]), float(Sc[26]), float(Sc[27])) * (q2s * ks1);
    float4 s30 = float4(float(Sc[20]), float(Sc[21]), float(Sc[22]), float(Sc[23])) * (q3s * ks0);
    float4 s31 = float4(float(Sc[28]), float(Sc[29]), float(Sc[30]), float(Sc[31])) * (q3s * ks1);
    bool4 km0 = bool4(true), km1 = bool4(true);
    if constexpr (KPAD) {
      const device uchar* kv = kvalid + long(b) * Lk + kb;
      km0 = bool4(kv[c0] != 0, kv[c0 + 1] != 0, kv[c0 + 2] != 0, kv[c0 + 3] != 0);
      km1 = bool4(kv[c1] != 0, kv[c1 + 1] != 0, kv[c1 + 2] != 0, kv[c1 + 3] != 0);
      s00 = select(float4(-FLT_MAX), s00, km0); s01 = select(float4(-FLT_MAX), s01, km1);
      s10 = select(float4(-FLT_MAX), s10, km0); s11 = select(float4(-FLT_MAX), s11, km1);
      s20 = select(float4(-FLT_MAX), s20, km0); s21 = select(float4(-FLT_MAX), s21, km1);
      s30 = select(float4(-FLT_MAX), s30, km0); s31 = select(float4(-FLT_MAX), s31, km1);
    }

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (simd_any(mv0 || mv1 || mv2 || mv3)) {
      if (mv0) {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 32; g += 8) { Oc[g+0]*=a0; Oc[g+1]*=a0; Oc[g+2]*=a0; Oc[g+3]*=a0; }
      }
      if (mv1) {
        #pragma clang loop unroll(full)
        for (int g = 4; g < 32; g += 8) { Oc[g+0]*=a1; Oc[g+1]*=a1; Oc[g+2]*=a1; Oc[g+3]*=a1; }
      }
      if (mv2) {
        #pragma clang loop unroll(full)
        for (int g = 32; g < 64; g += 8) { Oc[g+0]*=a2; Oc[g+1]*=a2; Oc[g+2]*=a2; Oc[g+3]*=a2; }
      }
      if (mv3) {
        #pragma clang loop unroll(full)
        for (int g = 36; g < 64; g += 8) { Oc[g+0]*=a3; Oc[g+1]*=a3; Oc[g+2]*=a3; Oc[g+3]*=a3; }
      }
    }

    { float4 p0 = KPAD ? select(float4(0.0f), fast::exp2(s00 - mn0), km0) : fast::exp2(s00 - mn0);
      float4 p1 = KPAD ? select(float4(0.0f), fast::exp2(s01 - mn0), km1) : fast::exp2(s01 - mn0);
      *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l0 = l0 * a0 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = KPAD ? select(float4(0.0f), fast::exp2(s10 - mn1), km0) : fast::exp2(s10 - mn1);
      float4 p1 = KPAD ? select(float4(0.0f), fast::exp2(s11 - mn1), km1) : fast::exp2(s11 - mn1);
      *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l1 = l1 * a1 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = KPAD ? select(float4(0.0f), fast::exp2(s20 - mn2), km0) : fast::exp2(s20 - mn2);
      float4 p1 = KPAD ? select(float4(0.0f), fast::exp2(s21 - mn2), km1) : fast::exp2(s21 - mn2);
      *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l2 = l2 * a2 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = KPAD ? select(float4(0.0f), fast::exp2(s30 - mn3), km0) : fast::exp2(s30 - mn3);
      float4 p1 = KPAD ? select(float4(0.0f), fast::exp2(s31 - mn3), km1) : fast::exp2(s31 - mn3);
      *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l3 = l3 * a3 + (sp.x + sp.y + sp.z + sp.w); }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tV_s = tV_full.template slice<D, BKV>(0, kb);
    pv.run(tP_static, tV_s, Oc);
  }
  if (Lk_full < Lk) {
    const int kb = Lk_full, kr = Lk - kb;
    auto tK_tail = tensor(Kp + long(kb) * D, dextents<int, 2>{D, kr}, array<int, 2>{1, D});
    qk.run(tQ, tK_tail, Sc);

    bool4 mc0 = int4(c0, c0 + 1, c0 + 2, c0 + 3) < kr;
    bool4 mc1 = int4(c1, c1 + 1, c1 + 2, c1 + 3) < kr;
    const float4 ks0 = float4(mc0.x ? ksp[kb + c0 + 0] : 0.0f, mc0.y ? ksp[kb + c0 + 1] : 0.0f,
                              mc0.z ? ksp[kb + c0 + 2] : 0.0f, mc0.w ? ksp[kb + c0 + 3] : 0.0f);
    const float4 ks1 = float4(mc1.x ? ksp[kb + c1 + 0] : 0.0f, mc1.y ? ksp[kb + c1 + 1] : 0.0f,
                              mc1.z ? ksp[kb + c1 + 2] : 0.0f, mc1.w ? ksp[kb + c1 + 3] : 0.0f);
    if constexpr (KPAD) {
      const device uchar* kv = kvalid + long(b) * Lk + kb;
      mc0 = mc0 && bool4(mc0.x && kv[c0+0] != 0, mc0.y && kv[c0+1] != 0, mc0.z && kv[c0+2] != 0, mc0.w && kv[c0+3] != 0);
      mc1 = mc1 && bool4(mc1.x && kv[c1+0] != 0, mc1.y && kv[c1+1] != 0, mc1.z && kv[c1+2] != 0, mc1.w && kv[c1+3] != 0);
    }

    float4 s00 = select(float4(-FLT_MAX), float4(float(Sc[0]),  float(Sc[1]),  float(Sc[2]),  float(Sc[3]))  * (q0s * ks0), mc0);
    float4 s01 = select(float4(-FLT_MAX), float4(float(Sc[8]),  float(Sc[9]),  float(Sc[10]), float(Sc[11])) * (q0s * ks1), mc1);
    float4 s10 = select(float4(-FLT_MAX), float4(float(Sc[4]),  float(Sc[5]),  float(Sc[6]),  float(Sc[7]))  * (q1s * ks0), mc0);
    float4 s11 = select(float4(-FLT_MAX), float4(float(Sc[12]), float(Sc[13]), float(Sc[14]), float(Sc[15])) * (q1s * ks1), mc1);
    float4 s20 = select(float4(-FLT_MAX), float4(float(Sc[16]), float(Sc[17]), float(Sc[18]), float(Sc[19])) * (q2s * ks0), mc0);
    float4 s21 = select(float4(-FLT_MAX), float4(float(Sc[24]), float(Sc[25]), float(Sc[26]), float(Sc[27])) * (q2s * ks1), mc1);
    float4 s30 = select(float4(-FLT_MAX), float4(float(Sc[20]), float(Sc[21]), float(Sc[22]), float(Sc[23])) * (q3s * ks0), mc0);
    float4 s31 = select(float4(-FLT_MAX), float4(float(Sc[28]), float(Sc[29]), float(Sc[30]), float(Sc[31])) * (q3s * ks1), mc1);

    float4 mx0 = max(s00, s01), mx1 = max(s10, s11), mx2 = max(s20, s21), mx3 = max(s30, s31);
    float bm0 = max(max(mx0.x, mx0.y), max(mx0.z, mx0.w));
    float bm1 = max(max(mx1.x, mx1.y), max(mx1.z, mx1.w));
    float bm2 = max(max(mx2.x, mx2.y), max(mx2.z, mx2.w));
    float bm3 = max(max(mx3.x, mx3.y), max(mx3.z, mx3.w));
    bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(1))); bm0 = max(bm0, simd_shuffle_xor(bm0, ushort(8)));
    bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(1))); bm1 = max(bm1, simd_shuffle_xor(bm1, ushort(8)));
    bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(1))); bm2 = max(bm2, simd_shuffle_xor(bm2, ushort(8)));
    bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(1))); bm3 = max(bm3, simd_shuffle_xor(bm3, ushort(8)));

    if (is_row_leader) {
      red[sg_col * BQ + r0] = bm0; red[sg_col * BQ + r1] = bm1;
      red[sg_col * BQ + r2] = bm2; red[sg_col * BQ + r3] = bm3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bm0 = max(max(red[r0], red[BQ + r0]), max(red[2*BQ + r0], red[3*BQ + r0]));
    bm1 = max(max(red[r1], red[BQ + r1]), max(red[2*BQ + r1], red[3*BQ + r1]));
    bm2 = max(max(red[r2], red[BQ + r2]), max(red[2*BQ + r2], red[3*BQ + r2]));
    bm3 = max(max(red[r3], red[BQ + r3]), max(red[2*BQ + r3], red[3*BQ + r3]));

    const bool mv0 = bm0 > m0 + 8.0f, mv1 = bm1 > m1 + 8.0f, mv2 = bm2 > m2 + 8.0f, mv3 = bm3 > m3 + 8.0f;
    const float mn0 = mv0 ? bm0 : m0, mn1 = mv1 ? bm1 : m1, mn2 = mv2 ? bm2 : m2, mn3 = mv3 ? bm3 : m3;
    const float a0 = mv0 ? fast::exp2(m0 - mn0) : 1.0f;
    const float a1 = mv1 ? fast::exp2(m1 - mn1) : 1.0f;
    const float a2 = mv2 ? fast::exp2(m2 - mn2) : 1.0f;
    const float a3 = mv3 ? fast::exp2(m3 - mn3) : 1.0f;
    m0 = mn0; m1 = mn1; m2 = mn2; m3 = mn3;

    if (simd_any(mv0 || mv1 || mv2 || mv3)) {
      if (mv0) {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 32; g += 8) { Oc[g+0]*=a0; Oc[g+1]*=a0; Oc[g+2]*=a0; Oc[g+3]*=a0; }
      }
      if (mv1) {
        #pragma clang loop unroll(full)
        for (int g = 4; g < 32; g += 8) { Oc[g+0]*=a1; Oc[g+1]*=a1; Oc[g+2]*=a1; Oc[g+3]*=a1; }
      }
      if (mv2) {
        #pragma clang loop unroll(full)
        for (int g = 32; g < 64; g += 8) { Oc[g+0]*=a2; Oc[g+1]*=a2; Oc[g+2]*=a2; Oc[g+3]*=a2; }
      }
      if (mv3) {
        #pragma clang loop unroll(full)
        for (int g = 36; g < 64; g += 8) { Oc[g+0]*=a3; Oc[g+1]*=a3; Oc[g+2]*=a3; Oc[g+3]*=a3; }
      }
    }

    { float4 p0 = select(float4(0.0f), fast::exp2(s00 - mn0), mc0), p1 = select(float4(0.0f), fast::exp2(s01 - mn0), mc1);
      *(threadgroup half4*)(Ps + r0 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r0 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l0 = l0 * a0 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = select(float4(0.0f), fast::exp2(s10 - mn1), mc0), p1 = select(float4(0.0f), fast::exp2(s11 - mn1), mc1);
      *(threadgroup half4*)(Ps + r1 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r1 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l1 = l1 * a1 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = select(float4(0.0f), fast::exp2(s20 - mn2), mc0), p1 = select(float4(0.0f), fast::exp2(s21 - mn2), mc1);
      *(threadgroup half4*)(Ps + r2 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r2 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l2 = l2 * a2 + (sp.x + sp.y + sp.z + sp.w); }
    { float4 p0 = select(float4(0.0f), fast::exp2(s30 - mn3), mc0), p1 = select(float4(0.0f), fast::exp2(s31 - mn3), mc1);
      *(threadgroup half4*)(Ps + r3 * BKV + c0) = half4(p0); *(threadgroup half4*)(Ps + r3 * BKV + c1) = half4(p1);
      float4 sp = p0 + p1; l3 = l3 * a3 + (sp.x + sp.y + sp.z + sp.w); }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tP_tail = tensor(Ps, dextents<int, 2>{kr, BQ}, array<int, 2>{1, BKV});
    auto tV_tail = tensor(Vp + long(kb) * vsl, dextents<int, 2>{D, kr}, array<int, 2>{1, vsl});
    pv.run(tP_tail, tV_tail, Oc);
  }

  l0 += simd_shuffle_xor(l0, ushort(1)); l0 += simd_shuffle_xor(l0, ushort(8));
  l1 += simd_shuffle_xor(l1, ushort(1)); l1 += simd_shuffle_xor(l1, ushort(8));
  l2 += simd_shuffle_xor(l2, ushort(1)); l2 += simd_shuffle_xor(l2, ushort(8));
  l3 += simd_shuffle_xor(l3, ushort(1)); l3 += simd_shuffle_xor(l3, ushort(8));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_row_leader) {
    red[sg_col * BQ + r0] = l0; red[sg_col * BQ + r1] = l1;
    red[sg_col * BQ + r2] = l2; red[sg_col * BQ + r3] = l3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float il0 = 1.0f / max(red[r0] + red[BQ + r0] + red[2*BQ + r0] + red[3*BQ + r0], 1e-30f);
  float il1 = 1.0f / max(red[r1] + red[BQ + r1] + red[2*BQ + r1] + red[3*BQ + r1], 1e-30f);
  float il2 = 1.0f / max(red[r2] + red[BQ + r2] + red[2*BQ + r2] + red[3*BQ + r2], 1e-30f);
  float il3 = 1.0f / max(red[r3] + red[BQ + r3] + red[2*BQ + r3] + red[3*BQ + r3], 1e-30f);

  device T* Op = O + (long(b) * Lq + q0) * H * D + h * D;
  const long ostride = long(H) * D;
  const int oc0 = Oc.get_multidimensional_index(ushort(0))[0];
  const int oc1 = Oc.get_multidimensional_index(ushort(8))[0];
  const int oc2 = Oc.get_multidimensional_index(ushort(16))[0];
  const int oc3 = Oc.get_multidimensional_index(ushort(24))[0];
  if (r0 < qr) {
    *(device vec<T, 4>*)(Op + r0 * ostride + oc0) = vec<T, 4>(float4(Oc[0],  Oc[1],  Oc[2],  Oc[3])  * il0);
    *(device vec<T, 4>*)(Op + r0 * ostride + oc1) = vec<T, 4>(float4(Oc[8],  Oc[9],  Oc[10], Oc[11]) * il0);
    *(device vec<T, 4>*)(Op + r0 * ostride + oc2) = vec<T, 4>(float4(Oc[16], Oc[17], Oc[18], Oc[19]) * il0);
    *(device vec<T, 4>*)(Op + r0 * ostride + oc3) = vec<T, 4>(float4(Oc[24], Oc[25], Oc[26], Oc[27]) * il0);
  }
  if (r1 < qr) {
    *(device vec<T, 4>*)(Op + r1 * ostride + oc0) = vec<T, 4>(float4(Oc[4],  Oc[5],  Oc[6],  Oc[7])  * il1);
    *(device vec<T, 4>*)(Op + r1 * ostride + oc1) = vec<T, 4>(float4(Oc[12], Oc[13], Oc[14], Oc[15]) * il1);
    *(device vec<T, 4>*)(Op + r1 * ostride + oc2) = vec<T, 4>(float4(Oc[20], Oc[21], Oc[22], Oc[23]) * il1);
    *(device vec<T, 4>*)(Op + r1 * ostride + oc3) = vec<T, 4>(float4(Oc[28], Oc[29], Oc[30], Oc[31]) * il1);
  }
  if (r2 < qr) {
    *(device vec<T, 4>*)(Op + r2 * ostride + oc0) = vec<T, 4>(float4(Oc[32], Oc[33], Oc[34], Oc[35]) * il2);
    *(device vec<T, 4>*)(Op + r2 * ostride + oc1) = vec<T, 4>(float4(Oc[40], Oc[41], Oc[42], Oc[43]) * il2);
    *(device vec<T, 4>*)(Op + r2 * ostride + oc2) = vec<T, 4>(float4(Oc[48], Oc[49], Oc[50], Oc[51]) * il2);
    *(device vec<T, 4>*)(Op + r2 * ostride + oc3) = vec<T, 4>(float4(Oc[56], Oc[57], Oc[58], Oc[59]) * il2);
  }
  if (r3 < qr) {
    *(device vec<T, 4>*)(Op + r3 * ostride + oc0) = vec<T, 4>(float4(Oc[36], Oc[37], Oc[38], Oc[39]) * il3);
    *(device vec<T, 4>*)(Op + r3 * ostride + oc1) = vec<T, 4>(float4(Oc[44], Oc[45], Oc[46], Oc[47]) * il3);
    *(device vec<T, 4>*)(Op + r3 * ostride + oc2) = vec<T, 4>(float4(Oc[52], Oc[53], Oc[54], Oc[55]) * il3);
    *(device vec<T, 4>*)(Op + r3 * ostride + oc3) = vec<T, 4>(float4(Oc[60], Oc[61], Oc[62], Oc[63]) * il3);
  }
}

#define KERNELS_I8_D256(S, T) \
kernel void k_mean_p1_##S(const device T* x [[buffer(0)]], device float* part_out [[buffer(1)]], \
                          constant long* P [[buffer(2)]], constant uint& CHUNKS [[buffer(3)]], \
                          uint3 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                          uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 part[8][64]; \
  k_mean_p1_d256_impl<T>(x, part_out, P, CHUNKS, tgid, sg, lane, part); \
} \
kernel void quant8_##S(const device T* x [[buffer(0)]], device int8_t* x8 [[buffer(1)]], device float* xs [[buffer(2)]], \
                       const device float* mu [[buffer(3)]], constant long* P [[buffer(4)]], constant uint& has_mu [[buffer(5)]], \
                       uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  quant8_d256<T>(x, x8, xs, mu, P, has_mu, t >> 5, lane); \
} \
kernel void attn_qk8_##S(device int8_t* Q [[buffer(0)]], device int8_t* K [[buffer(1)]], device T* V [[buffer(2)]], \
                         device T* O [[buffer(3)]], const device float* qs [[buffer(4)]], const device float* ks [[buffer(5)]], \
                         constant long* P [[buffer(6)]], constant float& scale [[buffer(7)]], \
                         uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float red[SG_COL * BQ]; \
  threadgroup int8_t Qs[BQ * D]; \
  attn_qk8_d256<T, false>(Q, K, V, O, qs, ks, P, scale, nullptr, tgid, tid, sg, lane, Ps, red, Qs); \
} \
kernel void attn_qk8_##S##_kpad(device int8_t* Q [[buffer(0)]], device int8_t* K [[buffer(1)]], device T* V [[buffer(2)]], \
                                device T* O [[buffer(3)]], const device float* qs [[buffer(4)]], const device float* ks [[buffer(5)]], \
                                constant long* P [[buffer(6)]], constant float& scale [[buffer(7)]], \
                                const device uchar* kvalid [[buffer(8)]], \
                                uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup float red[SG_COL * BQ]; \
  threadgroup int8_t Qs[BQ * D]; \
  attn_qk8_d256<T, true>(Q, K, V, O, qs, ks, P, scale, kvalid, tgid, tid, sg, lane, Ps, red, Qs); \
}
KERNELS_I8_D256(bf16, bfloat)
KERNELS_I8_D256(f16, half)
"""
_libs_i8 = {}
_use_i8 = False
# Set while a layer whose checkpoint asks for full-precision attention runs (see int8_allowed_by).
_full_precision = contextvars.ContextVar("asfp8_attention_full_precision", default=False)


def int8_allowed_by(config):
    """Whether a layer's ComfyAttention.config lets QK^T run in int8. A checkpoint can list per
    layer the attention it was calibrated for ({"attention": "comfy_kitchen_int8"}); a layer it
    gives a config without that entry (Ideogram 4.6 keeps 7 of its 34 that way) runs the default,
    full-precision attention on CUDA, so it does here too. No config: no opinion, int8 allowed."""
    if config is None:
        return True
    configs = config if isinstance(config, list) else [config]
    return any(isinstance(c, dict) and c.get("attention") == "comfy_kitchen_int8" for c in configs)

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}


def _cap_ready(key, check):
    from . import _caps
    r = _caps._kernel_ready.get(key)
    if r is True:
        return True
    if r is False:
        return False
    return _caps.kernel_ready(key, check)


def will_use_i8(H, Lq, Hk, Lk, D, *, full_precision=False, fused_q=False):
    """True when _flash will dispatch to the int8 QK^T kernel for these dimensions."""
    if not _use_i8 or full_precision or _full_precision.get():
        return False
    if not (D % 32 == 0 and D & (D // 32 - 1) == 0):
        return False
    if D == 128:
        thresh = 1792
    elif D == 256:
        thresh = 2560 if fused_q else 3072
    else:
        thresh = 4096
    if H * Lq * Lk < thresh * (H * Lq + Hk * Lk):
        return False
    return _cap_ready(f"attention_i8_d{D}", lambda: _verify_i8(D))


def _flash(q, k, v, scale, is_causal=False, kvalid=None):
    """q: [B, H, Lq, D], k/v: [B, Hkv, Lk, D] (any strides, D contiguous) -> [B, Lq, H, D].
    Optional kvalid: uint8 [B, Lk] (1=valid key, 0=padded) for D=256 key-padding masks."""
    D = q.shape[-1]
    if not is_causal and will_use_i8(q.shape[1], q.shape[2], k.shape[1], k.shape[2], D):
        if kvalid is None:
            return _flash_i8(q, k, v, scale)
        if hasattr(_libs_i8[D], f"attn_qk8_{_SUFFIX[q.dtype]}_kpad"):
            return _flash_i8(q, k, v, scale, kvalid=kvalid)
    if is_causal:
        return _flash_bf16(q, k, v, scale, is_causal=True)
    if kvalid is not None:
        return _flash_bf16(q, k, v, scale, kvalid=kvalid)
    return _flash_bf16(q, k, v, scale)


def _flash_bf16(q, k, v, scale, is_causal=False, kvalid=None):
    B, H, Lq, D = q.shape
    Hk, Lk = k.shape[1], k.shape[2]
    if D in (64, 128, 256) and q.storage_offset() % 4 != 0:
        q = q.contiguous()
    o = torch.empty(B, Lq, H, D, device=q.device, dtype=q.dtype)
    P = [Lq, Lk, H, H // Hk, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3]]
    if kvalid is not None:
        kv = kvalid if (kvalid.dtype == torch.uint8 and kvalid.is_contiguous()) else kvalid.to(dtype=torch.uint8).contiguous()
        kname = f"attn_{_SUFFIX[q.dtype]}_kpad"
        getattr(_libs[D], kname)(
            q, k, v, o, P, float(scale), kv, threads=(-(-Lq // 32) * H * 128, 1, B), group_size=(128, 1, 1))
        return o
    kname = f"attn_{_SUFFIX[q.dtype]}{'_causal' if is_causal else ''}"
    getattr(_libs[D], kname)(
        q, k, v, o, P, float(scale), threads=(-(-Lq // 32) * H * 128, 1, B), group_size=(128, 1, 1))
    return o


def _k_mean_i8(lib, sfx, k, kvalid=None):
    B, Hk, Lk, D = k.shape
    dev = k.device
    if kvalid is not None:
        kv_f = kvalid.to(device=dev, dtype=torch.float32)
        denom = kv_f.sum(dim=1, keepdim=True).clamp_min(1.0).view(B, 1, 1)
        return ((k.float() * kv_f.view(B, 1, Lk, 1)).sum(dim=2) / denom).contiguous()
    k_strides = k.stride()[:3]
    if (D in (128, 256) and Lk >= 256 and hasattr(lib, "k_mean_p1_" + sfx)
            and k.storage_offset() % 4 == 0
            and (k_strides[0] | k_strides[1] | k_strides[2]) & 3 == 0):
        chunks = min(16, max(1, Lk // 256))
        part = torch.empty(B * Hk, chunks, D, device=dev, dtype=torch.float32)
        mk = torch.empty(B, Hk, D, device=dev, dtype=torch.float32)
        getattr(lib, "k_mean_p1_" + sfx)(k, part, [Lk, Hk, *k_strides], chunks,
                                         threads=(B * Hk * chunks * 256, 1, 1), group_size=(256, 1, 1))
        lib.k_mean_p2(part, mk, chunks, float(1.0 / Lk), threads=(B * Hk * 32, 1, 1), group_size=(32, 1, 1))
        return mk
    return k.mean(2, dtype=torch.float32).contiguous()


def _flash_i8_from_q(q8, qs, k, v, scale, kvalid=None):
    """Run int8 QK^T attention using pre-quantized Q (q8 [B,H,Lq,D] int8, qs [B,H,Lq] fp32)."""
    B, H, Lq, D = q8.shape
    Hk, Lk = k.shape[1], k.shape[2]
    lib, sfx, dev = _libs_i8[D], _SUFFIX[v.dtype], v.device
    if D in (128, 256) and k.storage_offset() % 4 != 0:
        k = k.contiguous()
    mk = _k_mean_i8(lib, sfx, k, kvalid=kvalid)
    k8 = torch.empty(B, Hk, Lk, D, device=dev, dtype=torch.int8)
    ks = torch.empty(B, Hk, Lk, device=dev)
    getattr(lib, "quant8_" + sfx)(k, k8, ks, mk, [Lk, Hk, *k.stride()[:3]], 1,
                                  threads=(B * Hk * Lk * 32, 1, 1), group_size=(256, 1, 1))
    o = torch.empty(B, Lq, H, D, device=dev, dtype=v.dtype)
    P = [Lq, Lk, H, H // Hk, *v.stride()[:3]]
    if kvalid is not None:
        kv = kvalid if (kvalid.dtype == torch.uint8 and kvalid.is_contiguous()) else kvalid.to(dtype=torch.uint8).contiguous()
        getattr(lib, f"attn_qk8_{sfx}_kpad")(q8, k8, v, o, qs, ks, P, float(scale), kv,
                                             threads=(-(-Lq // 32) * H * 128, 1, B), group_size=(128, 1, 1))
    else:
        getattr(lib, "attn_qk8_" + sfx)(q8, k8, v, o, qs, ks, P, float(scale),
                                        threads=(-(-Lq // 32) * H * 128, 1, B), group_size=(128, 1, 1))
    return o


def _flash_i8(q, k, v, scale, kvalid=None):
    """_flash with S = QK^T as int8 matmul2d (see _MSL_I8 / _MSL_I8_REGS_D128 / _MSL_I8_REGS_D256)."""
    B, H, Lq, D = q.shape
    Hk, Lk = k.shape[1], k.shape[2]
    lib, sfx, dev = _libs_i8[D], _SUFFIX[q.dtype], q.device
    if D in (128, 256):
        if q.storage_offset() % 4 != 0:
            q = q.contiguous()
        if k.storage_offset() % 4 != 0:
            k = k.contiguous()
    mk = _k_mean_i8(lib, sfx, k, kvalid=kvalid)
    q8 = torch.empty(B, H, Lq, D, device=dev, dtype=torch.int8)
    k8 = torch.empty(B, Hk, Lk, D, device=dev, dtype=torch.int8)
    qs = torch.empty(B, H, Lq, device=dev)
    ks = torch.empty(B, Hk, Lk, device=dev)
    quant = getattr(lib, "quant8_" + sfx)
    quant(q, q8, qs, mk, [Lq, H, *q.stride()[:3]], 0, threads=(B * H * Lq * 32, 1, 1), group_size=(256, 1, 1))
    quant(k, k8, ks, mk, [Lk, Hk, *k.stride()[:3]], 1, threads=(B * Hk * Lk * 32, 1, 1), group_size=(256, 1, 1))
    o = torch.empty(B, Lq, H, D, device=dev, dtype=q.dtype)
    P = [Lq, Lk, H, H // Hk, *v.stride()[:3]]
    if kvalid is not None:
        kv = kvalid if (kvalid.dtype == torch.uint8 and kvalid.is_contiguous()) else kvalid.to(dtype=torch.uint8).contiguous()
        getattr(lib, f"attn_qk8_{sfx}_kpad")(q8, k8, v, o, qs, ks, P, float(scale), kv,
                                             threads=(-(-Lq // 32) * H * 128, 1, B), group_size=(128, 1, 1))
    else:
        getattr(lib, "attn_qk8_" + sfx)(q8, k8, v, o, qs, ks, P, float(scale),
                                        threads=(-(-Lq // 32) * H * 128, 1, B), group_size=(128, 1, 1))
    return o


def _check_i8_numerics(D):
    g = torch.Generator().manual_seed(0)
    cases = ((70, 150), (1, 33), (128, 256)) if D in (128, 256) else ((70, 150),)
    for Lq, Lk in cases:
        q = torch.randn(1, 4, Lq, D, generator=g).to(torch.bfloat16)
        k, v = (torch.randn(1, 2, Lk, D, generator=g).to(torch.bfloat16) for _ in range(2))
        k = k + 3.0   # a large shared component, which the K-centering must absorb
        out = _flash_i8(q.to("mps"), k.to("mps"), v.to("mps"), D ** -0.5).cpu().float().transpose(1, 2)
        kr, vr = k.float().repeat_interleave(2, 1), v.float().repeat_interleave(2, 1)
        ref = torch.softmax(q.float() @ kr.transpose(-1, -2) * D ** -0.5, -1) @ vr
        err = ((out - ref).norm() / ref.norm()).item()
        if not err < 0.02:
            return err
    if D == 256 and hasattr(_libs_i8[D], "attn_qk8_bf16_kpad"):
        q = torch.randn(2, 4, 70, D, generator=g).to(torch.bfloat16)
        k, v = (torch.randn(2, 2, 150, D, generator=g).to(torch.bfloat16) for _ in range(2))
        kv = torch.ones(2, 150, dtype=torch.uint8)
        kv[0, :15] = 0
        kv[1, 100:] = 0
        out = _flash_i8(q.to("mps"), k.to("mps"), v.to("mps"), D ** -0.5, kvalid=kv.to("mps")).cpu().float().transpose(1, 2)
        kr, vr = k.float().repeat_interleave(2, 1), v.float().repeat_interleave(2, 1)
        sc = q.float() @ kr.transpose(-1, -2) * (D ** -0.5)
        sc = sc.masked_fill(kv[:, None, None, :] == 0, float("-inf"))
        ref = torch.softmax(sc, -1) @ vr
        err = ((out - ref).norm() / ref.norm()).item()
        if not err < 0.02:
            return err
    return 0.0


def _verify_i8(D):
    reg_src = _MSL_I8_REGS_D128 if D == 128 else (_MSL_I8_REGS_D256 if D == 256 else None)
    if reg_src is not None:
        try:
            _libs_i8[D] = torch.mps.compile_shader(reg_src)
            err = _check_i8_numerics(D)
            if err == 0.0:
                return True
            print(f"{TAG} int8 attention D={D} regS self-check mismatch (rel err {err:.3g}); falling back to generic shader.")
        except Exception as e:
            print(f"{TAG} int8 attention D={D} regS shader did not compile; falling back to generic shader: {e!r}")
    try:
        _libs_i8[D] = torch.mps.compile_shader(_MSL_I8.replace("@D@", str(D)))
    except Exception as e:
        print(f"{TAG} int8 attention head_dim {D} shader did not compile; using the bf16 kernel: {e!r}")
        return False
    err = _check_i8_numerics(D)
    if err != 0.0:
        print(f"{TAG} int8 attention head_dim {D} self-check mismatch (rel err {err:.3g}); using the bf16 kernel.")
        return False
    return True


def _check_bf16_numerics(D):
    g = torch.Generator().manual_seed(0)
    # 2 kv heads for 4 q heads, ragged and full lengths: covers GQA, Lk < BKV, Lq < BQ, full tiles, and causal
    cases = ((70, 150, False), (1, 33, False), (128, 256, False), (160, 160, True), (70, 150, True)) if D in (64, 128, 256) else ((70, 150, False), (70, 70, True))
    for Lq, Lk, causal in cases:
        q = torch.randn(1, 4, Lq, D, generator=g).to(torch.bfloat16)
        k, v = (torch.randn(1, 2, Lk, D, generator=g).to(torch.bfloat16) for _ in range(2))
        out = _flash_bf16(q.to("mps"), k.to("mps"), v.to("mps"), D ** -0.5, is_causal=causal).cpu().float().transpose(1, 2)
        kr, vr = k.float().repeat_interleave(2, 1), v.float().repeat_interleave(2, 1)
        scores = q.float() @ kr.transpose(-1, -2) * (D ** -0.5)
        if causal:
            mask = torch.ones(Lq, Lk, dtype=torch.bool).tril()
            scores = scores.masked_fill(~mask, float("-inf"))
        ref = torch.softmax(scores, -1) @ vr
        err = ((out - ref).norm() / ref.norm()).item()
        if not err < 0.01:
            return err
    if D == 256 and hasattr(_libs[D], "attn_bf16_kpad"):
        q = torch.randn(2, 4, 70, D, generator=g).to(torch.bfloat16)
        k, v = (torch.randn(2, 2, 150, D, generator=g).to(torch.bfloat16) for _ in range(2))
        kv = torch.ones(2, 150, dtype=torch.uint8)
        kv[0, :15] = 0
        kv[1, 100:] = 0
        out = _flash_bf16(q.to("mps"), k.to("mps"), v.to("mps"), D ** -0.5, kvalid=kv.to("mps")).cpu().float().transpose(1, 2)
        kr, vr = k.float().repeat_interleave(2, 1), v.float().repeat_interleave(2, 1)
        sc = q.float() @ kr.transpose(-1, -2) * (D ** -0.5)
        sc = sc.masked_fill(kv[:, None, None, :] == 0, float("-inf"))
        ref = torch.softmax(sc, -1) @ vr
        err = ((out - ref).norm() / ref.norm()).item()
        if not err < 0.01:
            return err
    return 0.0


def _verify(D):
    reg_src = _MSL_REGS_D128 if D == 128 else (_MSL_REGS_D64 if D == 64 else (_MSL_REGS_D256 if D == 256 else None))
    if reg_src is not None:
        try:
            _libs[D] = torch.mps.compile_shader(reg_src)
            err = _check_bf16_numerics(D)
            if err == 0.0:
                return True
            print(f"{TAG} head_dim {D} regS self-check mismatch (rel err {err:.3g}); falling back to generic shader.")
        except Exception as e:
            print(f"{TAG} head_dim {D} regS shader did not compile; falling back to generic shader: {e!r}")
    try:
        _libs[D] = torch.mps.compile_shader(_MSL.replace("@D@", str(D)))
    except Exception as e:
        print(f"{TAG} head_dim {D} shader did not compile; using ComfyUI's attention for it: {e!r}")
        return False
    err = _check_bf16_numerics(D)
    if err != 0.0:
        print(f"{TAG} head_dim {D} self-check mismatch (rel err {err:.3g}); using ComfyUI's attention for it.")
        return False
    return True


def _make_attention(orig):
    from comfy.ldm.modules.attention import wrap_attn

    @wrap_attn
    def attention_mps(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                      skip_output_reshape=False, **kwargs):
        if mask is None and attn_precision != torch.float32 and q.device.type == "mps":
            if skip_reshape:
                qh, kh, vh = q, k, v
            elif heads > 0 and q.shape[-1] % heads == 0:
                dh = q.shape[-1] // heads
                if dh > 0 and k.shape[-1] % dh == 0 and v.shape[-1] % dh == 0:
                    qh, kh, vh = (t.unflatten(-1, (-1, dh)).transpose(1, 2) for t in (q, k, v))
                else:
                    qh = kh = vh = None
            else:
                qh = kh = vh = None
            if qh is not None and _eligible(qh, kh, vh):
                scale = kwargs.get("scale")
                out = _flash(qh, kh, vh, qh.shape[-1] ** -0.5 if scale is None else scale)
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.view(out.shape[0], out.shape[1], -1)
        return orig(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape, **kwargs)

    # wrap_attn drops preferred_attention before attention_mps runs: read the layer's config here
    @functools.wraps(attention_mps)
    def attention_entry(*args, **kwargs):
        preferred = kwargs.get("preferred_attention")
        if (preferred is not None and getattr(preferred, "function", None) is None
                and not int8_allowed_by(getattr(preferred, "config", None))):
            token = _full_precision.set(True)
            try:
                return attention_mps(*args, **kwargs)
            finally:
                _full_precision.reset(token)
        return attention_mps(*args, **kwargs)

    return attention_entry


def _eligible(q, k, v):
    """Shapes/dtypes the kernel takes: [B, H, L, D] with D contiguous, GQA by head ratio."""
    D = q.shape[-1]
    return (q.device.type == "mps" and k.device == q.device and v.device == q.device
            and q.dim() == 4 and k.dim() == 4 and v.dim() == 4
            and q.numel() > 0 and k.numel() > 0 and v.numel() > 0
            and q.dtype in _SUFFIX and k.dtype == q.dtype and v.dtype == q.dtype
            and D % 16 == 0 and 16 <= D <= 256 and k.shape[-1] == D and v.shape[-1] == D
            and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
            and q.shape[0] == k.shape[0] == v.shape[0] and k.shape[1] == v.shape[1] and k.shape[2] == v.shape[2]
            and q.shape[1] % k.shape[1] == 0
            and _cap_ready(f"attention_d{D}", lambda: _verify(D)))


def _make_sdpa(orig):
    """F.scaled_dot_product_attention on MPS: unmasked (causal or non-causal) calls go to the kernel.
    This is the seam ComfyUI's "pytorch attention" (attention_pytorch, ModelAttentionBackend)
    and custom nodes reach, which the optimized_attention rebinding above never sees."""
    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kwargs):
        if (attn_mask is None and not dropout_p and not kwargs
                and (enable_gqa or query.shape[1] == key.shape[1]) and _eligible(query, key, value)):
            out = _flash(query, key, value, scale if scale is not None else query.shape[-1] ** -0.5,
                         is_causal=bool(is_causal))
            return out.transpose(1, 2)
        return orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                    scale=scale, enable_gqa=enable_gqa, **kwargs)
    return sdpa


def install():
    global _installed
    if _installed or sys.platform != "darwin":
        return
    from . import _caps
    if not _caps.resolve("ASFP8_ATTENTION", default_on=True, cap=_caps.shader_gate):
        return
    try:
        import comfy.ldm.modules.attention as attention
    except Exception as e:
        print(f"{TAG} could not import comfy attention: {e!r}")
        return

    # model modules and custom nodes bind these by name at import
    from ._common import rebind_everywhere
    fn = attention.optimized_attention
    rebind_everywhere(fn, _make_attention(fn))
    if attention.optimized_attention_masked is not attention.optimized_attention:
        fn = attention.optimized_attention_masked
        rebind_everywhere(fn, _make_attention(fn))

    torch.nn.functional.scaled_dot_product_attention = _make_sdpa(torch.nn.functional.scaled_dot_product_attention)

    global _use_i8
    _use_i8 = _caps.resolve("INT8_ATTENTION", default_on=True, cap=_caps.shader_gate)
    if _use_i8:
        print(f"{TAG} int8 attention on: QK^T as int8 matmul2d, slightly lossy (INT8_ATTENTION=off disables it).")

    _installed = True
    print(f"{TAG} ComfyUI attention and F.scaled_dot_product_attention on MPS -> matmul2d flash "
          f"kernel (unmasked calls; the shader compiles and runs its self-check on first use, per head_dim).")
