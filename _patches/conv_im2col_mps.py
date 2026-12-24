"""Patch #18: VAE conv on MPS via tiled im2col + a matmul2d tensor-op GEMM.

im2col gather -> NT matmul2d + fused bias, looping over output-pixel tiles so the
lowered patch buffer stays under ASFP8_CONV_TILE_MB. conv3d is ON by default; conv2d
is not (stock conv2d is already at roofline). ASFP8_CONV_IM2COL=off kills it, =2d or
=2d,3d opts conv2d in. Any compile/kernel/shape failure falls back to stock conv.

With ASFP8_CONV_IM2COL unset, multi-frame conv3d skips im2col on torch >= 2.14, whose MPS
conv3d is ~10x faster than 2.13's for the 3x3x3 and 3x1x1 kernels video VAEs use (Wan 2.1
VAE decode, 21 frames 480x832, M5 Max: 2.2 s vs 9 s with im2col; on torch 2.13 im2col still
wins, 9 s vs 16 s). Every other kernel is still slow there, so those run as one conv2d with
the time taps folded into channels (_folded_conv3d). Only measured on M5 Max. Setting the
variable explicitly forces im2col, on chips that can run it.
Calls that need autograd (grad enabled and an operand requiring grad) always go to
stock: the Metal kernels' outputs have no grad_fn.
"""

import torch
import torch.nn.functional as F
from . import _env

TAG = "[AppleSilicon-int8-Fast/conv]"

def _tile_mb():
    # parsed at import, before the install guards run, so it must never raise
    try:
        return max(1, int(_env.get("ASFP8_CONV_TILE_MB", "384")))
    except (TypeError, ValueError):
        return 384


_TILE_BYTES = _tile_mb() * 1024 * 1024

# the im2col kernels index with 32-bit thread ids, so one tile holds < 2^31 elements
_MAX_TILE_ELEMS = 2 ** 31 - 1


def _tile_rows(P, K, elsize):
    return max(1, min(P, _TILE_BYTES // (K * elsize), _MAX_TILE_ELEMS // K))

# operand dtypes the fp32-accumulate matmul2d is verified correct for
_DT = {
    torch.float16: "half",
    torch.bfloat16: "bfloat",
    torch.float32: "float",
}

# ---------------------------------------------------------------------------
# Metal sources
# ---------------------------------------------------------------------------

_IM2COL_2D_SRC = r"""
#include <metal_stdlib>
using namespace metal;
kernel void im2col_2d(
    device const @T@*  X     [[buffer(0)]],
    device @T@*        Atile [[buffer(1)]],
    constant long*     PRM   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const int Cin=int(PRM[1]), H=int(PRM[2]), W=int(PRM[3]), kh=int(PRM[4]), kw=int(PRM[5]);
    const int sH=int(PRM[6]), sW=int(PRM[7]), pH=int(PRM[8]), pW=int(PRM[9]);
    const int Hout=int(PRM[10]), Wout=int(PRM[11]), K=int(PRM[12]), p0=int(PRM[13]), rows=int(PRM[14]);
    // 32-bit index math: 64-bit div/mod per element made this gather ~3x slower, and the
    // host caps rows*K below 2^31 (gid is a 32-bit uint anyway)
    const uint total = uint(rows) * uint(K);
    if (gid >= total) return;
    const int r=int(gid/uint(K)), kk=int(gid%uint(K)), pix=p0+r;
    const int ow=pix%Wout, oh=(pix/Wout)%Hout, n=pix/(Wout*Hout);
    const int kj=kk%kw, ki=(kk/kw)%kh, c=kk/(kh*kw);
    const int ih=oh*sH+ki-pH, iw=ow*sW+kj-pW;
    @T@ v=@T@(0);
    if (ih>=0 && ih<H && iw>=0 && iw<W)
        v = X[(((ulong(n)*Cin + c)*H + ih)*W + iw)];
    Atile[gid]=v;
}
"""

_GEMM_SRC = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant constexpr int BM = 64, BN = 64, NSG = 4, GM = 32;

inline void conv_swizzle(int tgid_x, int M, int N, thread int& m0, thread int& n0) {
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int per = GM * tiles_n;
    const int first = (tgid_x / per) * GM;
    const int t = tgid_x % per;
    const int gsz = min(GM, tiles_m - first);
    n0 = (t / gsz) * BN;
    m0 = (first + t % gsz) * BM;
}

kernel void gemm_nt_bias(
    device @T@*         A    [[buffer(0)]],
    device @T@*         Bw   [[buffer(1)]],
    device const float* BIAS [[buffer(2)]],
    device @T@*         OUT  [[buffer(3)]],
    constant long*      PRM  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const int M=int(PRM[0]), N=int(PRM[1]), K=int(PRM[2]), has_bias=int(PRM[3]);
    int m0, n0;
    conv_swizzle(int(tgid.x), M, N, m0, n0);
    if (m0>=M || n0>=N) return;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tensor<device @T@, dextents<int,2>, tensor_inline>(
                  A  + ulong(m0)*K, dextents<int,2>{K, min(BM, M-m0)}, array<int,2>{1, K});
    auto mB = tensor<device @T@, dextents<int,2>, tensor_inline>(
                  Bw + ulong(n0)*K, dextents<int,2>{K, min(BN, N-n0)}, array<int,2>{1, K});
    using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>;
    using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>;
    auto cC = op.get_destination_cooperative_tensor<AT, BT, float>();
    op.run(mA, mB, cC);
    if (has_bias) {
        #pragma clang loop unroll(full)
        for (uint16_t i=0;i<cC.get_capacity();++i){
            if(!cC.is_valid_element(i)) continue;
            auto idx=cC.get_multidimensional_index(i);
            const int r=int(idx[1]), c=int(idx[0]);
            if(m0+r>=M || n0+c>=N) continue;
            cC[i] += BIAS[n0+c];
        }
    }
    device @T@* __restrict Cb = OUT + ulong(m0)*N + n0;
    #pragma clang loop unroll(full)
    for (uint16_t i=0;i<cC.get_capacity();++i){
        if(!cC.is_valid_element(i)) continue;
        auto idx=cC.get_multidimensional_index(i);
        const int r=int(idx[1]), c=int(idx[0]);
        if(m0+r>=M || n0+c>=N) continue;
        Cb[ulong(r)*N + c] = @T@(cC[i]);
    }
}

// gemm_nt_bias_scatter: like gemm_nt_bias but the store epilogue writes the result
// DIRECTLY into channel-major OUT[N,Cout,(Dout,)Hout,Wout], removing the out_flat[P,Cout]
// staging buffer + the .permute().contiguous() copy. Unifies 2D/3D: for 2D pass Dout=1.
// PRM: [M, N, K, has_bias, p0, Cout, Dout, Hout, Wout]
kernel void gemm_nt_bias_scatter(
    device @T@*         A    [[buffer(0)]],
    device @T@*         Bw   [[buffer(1)]],
    device const float* BIAS [[buffer(2)]],
    device @T@*         OUT  [[buffer(3)]],
    constant long*      PRM  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const int M=int(PRM[0]), N=int(PRM[1]), K=int(PRM[2]), has_bias=int(PRM[3]);
    const int p0=int(PRM[4]), Cout=int(PRM[5]), Dout=int(PRM[6]), Hout=int(PRM[7]), Wout=int(PRM[8]);
    int m0, n0;
    conv_swizzle(int(tgid.x), M, N, m0, n0);
    if (m0>=M || n0>=N) return;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tensor<device @T@, dextents<int,2>, tensor_inline>(
                  A  + ulong(m0)*K, dextents<int,2>{K, min(BM, M-m0)}, array<int,2>{1, K});
    auto mB = tensor<device @T@, dextents<int,2>, tensor_inline>(
                  Bw + ulong(n0)*K, dextents<int,2>{K, min(BN, N-n0)}, array<int,2>{1, K});
    using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>;
    using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>;
    auto cC = op.get_destination_cooperative_tensor<AT, BT, float>();
    op.run(mA, mB, cC);
    if (has_bias) {
        #pragma clang loop unroll(full)
        for (uint16_t i=0;i<cC.get_capacity();++i){
            if(!cC.is_valid_element(i)) continue;
            auto idx=cC.get_multidimensional_index(i);
            const int r=int(idx[1]), col=int(idx[0]);
            if(m0+r>=M || n0+col>=N) continue;
            cC[i] += BIAS[n0+col];
        }
    }
    const int HW = Hout*Wout, DHW = Dout*HW;
    #pragma clang loop unroll(full)
    for (uint16_t i=0;i<cC.get_capacity();++i){
        if(!cC.is_valid_element(i)) continue;
        auto idx=cC.get_multidimensional_index(i);
        const int r=int(idx[1]), col=int(idx[0]);
        if(m0+r>=M || n0+col>=N) continue;
        const int pix = p0 + (m0 + r);
        const int ow = pix % Wout;
        const int oh = (pix / Wout) % Hout;
        const int od = (pix / HW) % Dout;
        const int n  = pix / DHW;
        const int c  = n0 + col;
        OUT[ ((((ulong(n)*Cout + c)*Dout + od)*Hout + oh)*Wout + ow) ] = @T@(cC[i]);
    }
}
"""

_IM2COL_3D_SRC = r"""
#include <metal_stdlib>
using namespace metal;
kernel void im2col_3d(
    device const @T@*  X     [[buffer(0)]],
    device @T@*        Atile [[buffer(1)]],
    constant long*     PRM   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const int Cin=int(PRM[1]), D=int(PRM[2]), H=int(PRM[3]), W=int(PRM[4]);
    const int kd=int(PRM[5]), kh=int(PRM[6]), kw=int(PRM[7]);
    const int sD=int(PRM[8]), sH=int(PRM[9]), sW=int(PRM[10]);
    const int pD=int(PRM[11]), pH=int(PRM[12]), pW=int(PRM[13]);
    const int Dout=int(PRM[14]), Hout=int(PRM[15]), Wout=int(PRM[16]);
    const int K=int(PRM[17]), p0=int(PRM[18]), rows=int(PRM[19]);
    // 32-bit index math: 64-bit div/mod per element made this gather ~3x slower, and the
    // host caps rows*K below 2^31 (gid is a 32-bit uint anyway)
    const uint total = uint(rows) * uint(K);
    if (gid >= total) return;
    const int r=int(gid/uint(K)), kk=int(gid%uint(K)), pix=p0+r;
    const int ow=pix%Wout, oh=(pix/Wout)%Hout, od=(pix/(Wout*Hout))%Dout;
    const int n=pix/(Wout*Hout*Dout);
    const int kj=kk%kw, ki=(kk/kw)%kh, kt=(kk/(kw*kh))%kd, c=kk/(kd*kh*kw);
    const int id_=od*sD+kt-pD, ih=oh*sH+ki-pH, iw=ow*sW+kj-pW;
    @T@ v=@T@(0);
    if (id_>=0 && id_<D && ih>=0 && ih<H && iw>=0 && iw<W)
        v = X[((((ulong(n)*Cin + c)*D + id_)*H + ih)*W + iw)];
    Atile[gid]=v;
}
"""

# fragments; _lib() assembles and compiles the per-dtype source
_ALL_SRC = [_IM2COL_2D_SRC, _IM2COL_3D_SRC, _GEMM_SRC]


def _src(dtype_key):
    return "\n".join(_ALL_SRC).replace("@T@", dtype_key)


_libs = {}  # dtype-key -> compiled lib


def _lib(dtype):
    key = _DT[dtype]
    lib = _libs.get(key)
    if lib is None:
        lib = torch.mps.compile_shader(_src(key))
        _libs[key] = lib
    return lib


def _grid1d(total, tg=256):
    return (((total + tg - 1) // tg) * tg, 1, 1), (tg, 1, 1)


def _out_hw(H, W, kh, kw, s, p):
    Hout = (H + 2 * p[0] - kh) // s[0] + 1
    Wout = (W + 2 * p[1] - kw) // s[1] + 1
    return Hout, Wout


def _im2col_2d_tile(x, A_tile, kh, kw, s, p, Hout, Wout, p0, rows):
    N, Cin, H, W = x.shape
    K = Cin * kh * kw
    prm = [int(N), int(Cin), int(H), int(W), int(kh), int(kw),
           int(s[0]), int(s[1]), int(p[0]), int(p[1]),
           int(Hout), int(Wout), int(K), int(p0), int(rows)]
    total = rows * K
    threads, group = _grid1d(total)
    _lib(x.dtype).im2col_2d(x.contiguous(), A_tile, prm, threads=threads, group_size=group)


def _out_dhw(D, H, W, kd, kh, kw, s, p):
    Dout = (D + 2 * p[0] - kd) // s[0] + 1
    Hout = (H + 2 * p[1] - kh) // s[1] + 1
    Wout = (W + 2 * p[2] - kw) // s[2] + 1
    return Dout, Hout, Wout


def _im2col_3d_tile(x, A_tile, kd, kh, kw, s, p, Dout, Hout, Wout, p0, rows):
    N, Cin, D, H, W = x.shape
    K = Cin * kd * kh * kw
    prm = [int(N), int(Cin), int(D), int(H), int(W), int(kd), int(kh), int(kw),
           int(s[0]), int(s[1]), int(s[2]), int(p[0]), int(p[1]), int(p[2]),
           int(Dout), int(Hout), int(Wout), int(K), int(p0), int(rows)]
    total = rows * K
    threads, group = _grid1d(total)
    _lib(x.dtype).im2col_3d(x.contiguous(), A_tile, prm, threads=threads, group_size=group)


def _im2col_2d_full(x, kh, kw, s, p):
    s = (s, s) if isinstance(s, int) else tuple(s)
    p = (p, p) if isinstance(p, int) else tuple(p)
    N, Cin, H, W = x.shape
    Hout, Wout = _out_hw(H, W, kh, kw, s, p)
    P, K = N * Hout * Wout, Cin * kh * kw
    A = torch.empty(P, K, device=x.device, dtype=x.dtype)
    _im2col_2d_tile(x, A, kh, kw, s, p, Hout, Wout, 0, P)
    return A


def _prep_bias(bias, device):
    if bias is None:
        return None
    if bias.device != device or bias.dtype != torch.float32:
        return bias.to(device=device, dtype=torch.float32).contiguous()
    return bias if bias.is_contiguous() else bias.contiguous()


def _gemm_nt_bias(A, Bw, bias, out=None):
    """OUT[M,N] = A[M,K] @ Bw[N,K]^T + bias, into `out` if given, else a fresh tensor."""
    M, K = A.shape
    N = Bw.shape[0]
    if out is None:
        out = torch.empty(M, N, device=A.device, dtype=A.dtype)
    has_bias = 1 if bias is not None else 0
    bias_buf = _prep_bias(bias, A.device) if bias is not None else A
    prm = [int(M), int(N), int(K), int(has_bias)]
    BM = BN = 64
    NSG = 4
    ntiles = ((M + BM - 1) // BM) * ((N + BN - 1) // BN)
    _lib(A.dtype).gemm_nt_bias(
        A.contiguous(), Bw.contiguous(), bias_buf, out, prm,
        threads=(ntiles * NSG * 32, 1, 1), group_size=(NSG * 32, 1, 1),
    )
    return out


def _scatter_on():
    return _env.get("ASFP8_CONV_SCATTER", "1").lower() in ("1", "on", "true")


def _gemm_nt_bias_scatter(A, Bw, bias, out, p0, Cout, Dout, Hout, Wout):
    """As _gemm_nt_bias, but scattered straight into the channel-major destination.

    Every element is stored exactly once and all of them are covered across tiles, so
    `out` needs no pre-zeroing. Pass Dout=1 for 2D.
    """
    M, K = A.shape
    N = Bw.shape[0]
    has_bias = 1 if bias is not None else 0
    bias_buf = _prep_bias(bias, A.device) if bias is not None else A
    prm = [int(M), int(N), int(K), int(has_bias),
           int(p0), int(Cout), int(Dout), int(Hout), int(Wout)]
    BM = BN = 64
    NSG = 4
    ntiles = ((M + BM - 1) // BM) * ((N + BN - 1) // BN)
    _lib(A.dtype).gemm_nt_bias_scatter(
        A.contiguous(), Bw.contiguous(), bias_buf, out, prm,
        threads=(ntiles * NSG * 32, 1, 1), group_size=(NSG * 32, 1, 1),
    )
    return out


# ---------------------------------------------------------------------------
# Public conv driver (tiled) + fallback contract
# ---------------------------------------------------------------------------

def _supported(x, weight, dilation, groups, dtype):
    dil = dilation if isinstance(dilation, tuple) else (dilation,)
    return (x.device.type == "mps" and weight.device.type == "mps"
            and dtype in _DT and weight.dtype == dtype
            and groups == 1 and all(d == 1 for d in dil))


def _fallback_conv(x, weight, bias, stride, padding, dilation, groups):
    """Single named seam for the stock-conv fallback.

    MUST call the captured originals: going through F.conv2d/F.conv3d after install()
    re-enters our own wrapper and recurses forever.
    """
    if weight.dim() == 4:
        fn = _orig_conv2d if _orig_conv2d is not None else F.conv2d
    else:
        fn = _orig_conv3d if _orig_conv3d is not None else F.conv3d
    return fn(x, weight, bias, stride, padding, dilation, groups)


def _needs_autograd(x, weight, bias):
    """True when the caller is building a graph through this conv. The Metal kernels write
    into fresh buffers with no grad_fn, so routing such a call to them would silently drop
    its gradients. ComfyUI runs prompts under inference_mode, where this is always False."""
    return torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))


def conv_im2col(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    # total and never-raising, so direct callers need no guard of their own
    rank = weight.dim() - 2          # 2 -> conv2d, 3 -> conv3d
    if (rank not in (2, 3) or isinstance(padding, str) or _needs_autograd(x, weight, bias)
            or not _supported(x, weight, dilation, groups, x.dtype)):
        return _fallback_conv(x, weight, bias, stride, padding, dilation, groups)
    try:
        if rank == 2:
            return _conv2d_im2col_checked(x, weight, bias, stride, padding, dilation, groups)
        return _conv3d_im2col_checked(x, weight, bias, stride, padding, dilation, groups)
    except Exception as e:      # never raise into the caller
        print(f"{TAG} conv{rank}d kernel error, falling back ({e!r})")
        return _fallback_conv(x, weight, bias, stride, padding, dilation, groups)


def _conv2d_im2col_checked(x, weight, bias, stride, padding, dilation, groups):
    # re-asserted for direct callers: the output-size math below assumes both
    assert groups == 1 and weight.dim() == 4 and not isinstance(padding, str)
    s = (stride, stride) if isinstance(stride, int) else tuple(stride)
    p = (padding, padding) if isinstance(padding, int) else tuple(padding)
    dil = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
    assert all(d == 1 for d in dil), "dilation!=1 not supported"
    N, Cin, H, W = x.shape
    Cout, Cin_w, kh, kw = weight.shape
    assert Cin == Cin_w, "channel mismatch"
    Hout, Wout = _out_hw(H, W, kh, kw, s, p)   # dilation==1, so the formula omits it
    assert Hout >= 0 and Wout >= 0, "invalid output size"
    P, K = N * Hout * Wout, Cin * kh * kw
    if P == 0 or Cout == 0:
        return torch.empty(N, Cout, Hout, Wout, device=x.device, dtype=x.dtype)
    xc = x.contiguous()
    Wmat = weight.reshape(Cout, K).contiguous()
    bias_f = _prep_bias(bias, x.device)
    tile_p = _tile_rows(P, K, x.element_size())
    A_tile = torch.empty(tile_p, K, device=x.device, dtype=x.dtype)
    if _scatter_on():
        out = torch.empty(N, Cout, Hout, Wout, device=x.device, dtype=x.dtype)
        for p0 in range(0, P, tile_p):
            rows = min(tile_p, P - p0)
            view = A_tile[:rows]
            _im2col_2d_tile(xc, view, kh, kw, s, p, Hout, Wout, p0, rows)
            _gemm_nt_bias_scatter(view, Wmat, bias_f, out, p0, Cout, 1, Hout, Wout)
        return out
    out_flat = torch.empty(P, Cout, device=x.device, dtype=x.dtype)
    for p0 in range(0, P, tile_p):
        rows = min(tile_p, P - p0)
        view = A_tile[:rows]
        _im2col_2d_tile(xc, view, kh, kw, s, p, Hout, Wout, p0, rows)
        _gemm_nt_bias(view, Wmat, bias_f, out=out_flat[p0:p0 + rows])
    # [P,Cout] -> [N,Hout,Wout,Cout] -> [N,Cout,Hout,Wout]
    return out_flat.reshape(N, Hout, Wout, Cout).permute(0, 3, 1, 2).contiguous()


def _conv3d_im2col_checked(x, weight, bias, stride, padding, dilation, groups):
    assert groups == 1 and weight.dim() == 5 and not isinstance(padding, str)
    s = (stride,) * 3 if isinstance(stride, int) else tuple(stride)
    p = (padding,) * 3 if isinstance(padding, int) else tuple(padding)
    dil = (dilation,) * 3 if isinstance(dilation, int) else tuple(dilation)
    assert all(d == 1 for d in dil), "dilation!=1 not supported"
    N, Cin, D, H, W = x.shape
    Cout, Cin_w, kd, kh, kw = weight.shape
    assert Cin == Cin_w, "channel mismatch"
    Dout, Hout, Wout = _out_dhw(D, H, W, kd, kh, kw, s, p)
    assert Dout >= 0 and Hout >= 0 and Wout >= 0, "invalid output size"
    P, K = N * Dout * Hout * Wout, Cin * kd * kh * kw
    if P == 0 or Cout == 0:
        return torch.empty(N, Cout, Dout, Hout, Wout, device=x.device, dtype=x.dtype)
    xc = x.contiguous()
    Wmat = weight.reshape(Cout, K).contiguous()
    bias_f = _prep_bias(bias, x.device)
    tile_p = _tile_rows(P, K, x.element_size())
    A_tile = torch.empty(tile_p, K, device=x.device, dtype=x.dtype)
    if _scatter_on():
        out = torch.empty(N, Cout, Dout, Hout, Wout, device=x.device, dtype=x.dtype)
        for p0 in range(0, P, tile_p):
            rows = min(tile_p, P - p0)
            view = A_tile[:rows]
            _im2col_3d_tile(xc, view, kd, kh, kw, s, p, Dout, Hout, Wout, p0, rows)
            _gemm_nt_bias_scatter(view, Wmat, bias_f, out, p0, Cout, Dout, Hout, Wout)
        return out
    out_flat = torch.empty(P, Cout, device=x.device, dtype=x.dtype)
    for p0 in range(0, P, tile_p):
        rows = min(tile_p, P - p0)
        view = A_tile[:rows]
        _im2col_3d_tile(xc, view, kd, kh, kw, s, p, Dout, Hout, Wout, p0, rows)
        _gemm_nt_bias(view, Wmat, bias_f, out=out_flat[p0:p0 + rows])
    # [P,Cout] -> [N,Dout,Hout,Wout,Cout] -> [N,Cout,Dout,Hout,Wout]
    return out_flat.reshape(N, Dout, Hout, Wout, Cout).permute(0, 4, 1, 2, 3).contiguous()


# ---------------------------------------------------------------------------
# Guarded install (never fatal). Mirrors flash_attn_mtl.py.
# ---------------------------------------------------------------------------

# per-rank, not a single bool, so a later =3d after a =2d still installs conv3d
_installed_ranks = set()   # subset of {2, 3}
_orig_conv2d = None
_orig_conv3d = None


_CONV_OFF = ("off", "0", "false", "none", "no")
_CONV_BOTH = ("1", "on", "true", "all", "both", "2d,3d", "3d,2d")


def _mode():
    return _env.get("ASFP8_CONV_IM2COL", "3d").strip().lower()


def _torch_at_least(major, minor):
    # numeric major.minor, so 2.14 nightlies (2.14.0.devYYYYMMDD) count as 2.14
    try:
        parts = str(torch.__version__).split("+")[0].split(".")
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except Exception:
        return False


# torch 2.14 made MPS conv3d ~10x faster in every dtype (Wan VAE 96ch 4x480x832 3x3x3 bf16:
# 88 ms on 2.13, 9 ms on 2.14/2.15, im2col 67 ms), so stock beats im2col there. Only for
# some kernels: see _stock_conv3d_slow
_STOCK_CONV3D_FAST = _torch_at_least(2, 14)


def _im2col_allowed(rank=3):
    # an explicit mode uses im2col even where stock is faster, but never skips the chip
    # check: M1-M4 compile the matmul2d shader and return garbage
    if _env.get("ASFP8_CONV_IM2COL") is None and rank == 3 and _STOCK_CONV3D_FAST:
        return False
    from . import _caps
    return _caps.has_tensor_ops_matmul2d()


def _gate():
    return _mode() not in _CONV_OFF


def _wanted_ranks():
    m = _mode()
    if m in _CONV_OFF:
        return set()
    if m in _CONV_BOTH:
        return {2, 3}
    if m == "2d":
        return {2}
    return {3}   # "3d", the default, and anything unrecognized


def _single_frame_conv3d(x, weight, bias, stride, padding, dilation, groups):
    """conv3d producing one frame with no temporal padding, as a sum of conv2d over the
    kernel's time taps (one for comfy's causal_zero single-image decode): MPS conv2d runs
    these ~10x faster than conv3d, or than the im2col path at full VAE resolution."""
    s, p, d = ((v,) * 3 if isinstance(v, int) else tuple(v) for v in (stride, padding, dilation))
    conv2d = _orig_conv2d if _orig_conv2d is not None else F.conv2d
    out = None
    for t in range(weight.shape[2]):
        # contiguous: MPS conv2d returns garbage for a few-output-channel weight that is a
        # strided view at a storage offset, which is what comfy's causal_zero slice passes
        y = conv2d(x[:, :, t], weight[:, :, t].contiguous(), bias if t == 0 else None, s[1:], p[1:], d[1:], groups)
        out = y if out is None else out.add_(y)
    return out.unsqueeze(2)


def _kt1_conv3d(x, weight, bias, stride, padding, dilation, groups):
    """Multi-frame conv3d with temporal kernel kt == 1 and no temporal padding -> batched MPS conv2d.
    Exact across all Apple Silicon chips (M1-M5), groups, and spatial dilations."""
    s, p, d = ((v,) * 3 if isinstance(v, int) else tuple(v) for v in (stride, padding, dilation))
    conv2d = _orig_conv2d if _orig_conv2d is not None else F.conv2d
    xt = x[:, :, ::s[0]] if s[0] > 1 else x
    N, Cin, T_out, H, W = xt.shape
    x2 = xt.permute(0, 2, 1, 3, 4).reshape(N * T_out, Cin, H, W)
    y2 = conv2d(x2, weight[:, :, 0].contiguous(), bias, s[1:], p[1:], d[1:], groups)
    _, Cout, Hout, Wout = y2.shape
    return y2.reshape(N, T_out, Cout, Hout, Wout).permute(0, 2, 1, 3, 4).contiguous()


# (kernel, stride) pairs torch >= 2.14's MPS conv3d runs at full speed, 10-23 TMAC/s on M5 Max.
# The 30 others measured, 2x1x1 to 5x5x5 and 4x8x8, were all slower than _folded_conv3d,
# most of them at 2-3 TMAC/s. Video VAEs only use the fast ones.
_STOCK_CONV3D_FAST_CASES = {
    ((3, 3, 3), (1, 1, 1)), ((3, 3, 3), (1, 2, 2)), ((3, 3, 3), (2, 2, 2)),
    ((3, 1, 1), (1, 1, 1)), ((3, 1, 1), (2, 1, 1)),
}


def _stock_conv3d_slow(kernel, stride):
    # a time kernel of 1 has its own conv2d path above
    return kernel[0] > 1 and (kernel, stride) not in _STOCK_CONV3D_FAST_CASES


def _folded_conv3d(x, weight, bias, stride, padding):
    """conv3d as one conv2d per output frame, its kt input frames stacked as channels. Same sums
    as conv3d, and MPS conv2d runs them at full speed: 768>2048 ch 4x3x3 on 10x90x160 takes
    113 ms, stock conv3d 1311, im2col 339 (M5 Max, bf16)."""
    s, p = ((v,) * 3 if isinstance(v, int) else tuple(v) for v in (stride, padding))
    conv2d = _orig_conv2d if _orig_conv2d is not None else F.conv2d
    if p[0]:
        x = F.pad(x, (0, 0, 0, 0, p[0], p[0]))
    N, Cin, _, H, W = x.shape
    Cout, _, kt, kh, kw = weight.shape
    w2 = weight.reshape(Cout, Cin * kt, kh, kw).contiguous()
    taps = x.unfold(2, kt, s[0])                # [N, Cin, Tout, H, W, kt], a view of x
    Tout = taps.shape[2]
    # stacking repeats the input kt times, so go a few frames at a time under the tile cap
    step = max(1, _TILE_BYTES // (N * Cin * kt * H * W * x.element_size()))
    out = None
    for t in range(0, Tout, step):
        part = taps[:, :, t:t + step]
        n = part.shape[2]
        y = conv2d(part.permute(0, 2, 1, 5, 3, 4).reshape(N * n, Cin * kt, H, W), w2, bias, s[1:], p[1:])
        y = y.reshape(N, n, *y.shape[1:]).transpose(1, 2)
        if n == Tout:
            return y.contiguous()
        if out is None:
            out = y.new_empty(N, Cout, Tout, *y.shape[-2:])
        out[:, :, t:t + n] = y
    return out


def _use_folded_conv3d(x, weight, stride, padding, dilation, groups):
    if not (_STOCK_CONV3D_FAST and x.device.type == "mps" and x.dim() == 5 and weight.dim() == 5
            and groups == 1 and not isinstance(padding, str) and x.dtype in _DT):
        return False
    s, p, d = ((v,) * 3 if isinstance(v, int) else tuple(v) for v in (stride, padding, dilation))
    return (d == (1, 1, 1) and x.shape[2] + 2 * p[0] >= weight.shape[2]
            and _stock_conv3d_slow(tuple(weight.shape[2:]), s))


def _make_wrap(orig, rank):
    """Module-level so fallback tests can build the wrapper closure without MPS/install()."""
    def conv(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        try:
            if (rank == 3 and x.device.type == "mps" and x.dim() == 5 and weight.dim() == 5
                    and not isinstance(padding, str)
                    and (padding if isinstance(padding, int) else padding[0]) == 0
                    and (dilation if isinstance(dilation, int) else dilation[0]) == 1):
                if x.shape[2] == weight.shape[2]:
                    return _single_frame_conv3d(x, weight, bias, stride, padding, dilation, groups)
                if weight.shape[2] == 1 and x.shape[2] > 0:
                    return _kt1_conv3d(x, weight, bias, stride, padding, dilation, groups)
            if (weight.dim() - 2 == rank and _im2col_allowed(rank)
                    and _supported(x, weight, dilation, groups, x.dtype)):
                return conv_im2col(x, weight, bias, stride, padding, dilation, groups)
            if rank == 3 and _use_folded_conv3d(x, weight, stride, padding, dilation, groups):
                return _folded_conv3d(x, weight, bias, stride, padding)
        except Exception as e:
            print(f"{TAG} conv{rank}d fell back ({e!r})")
        return orig(x, weight, bias, stride, padding, dilation, groups)
    return conv


def install():
    global _orig_conv2d, _orig_conv3d
    import sys
    if sys.platform != "darwin" or not _gate():
        return
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    if _orig_conv2d is None:
        _orig_conv2d, _orig_conv3d = F.conv2d, F.conv3d   # capture true originals once
    want = _wanted_ranks()
    if 2 in want and 2 not in _installed_ranks:
        F.conv2d = _make_wrap(_orig_conv2d, 2)
        _installed_ranks.add(2)
    if 3 in want and 3 not in _installed_ranks:
        F.conv3d = _make_wrap(_orig_conv3d, 3)
        _installed_ranks.add(3)
    # not _im2col_allowed(): that runs the matmul2d self-check, which stays lazy
    stock3d = (3 in _installed_ranks and _STOCK_CONV3D_FAST
               and _env.get("ASFP8_CONV_IM2COL") is None)
    print(f"{TAG} conv im2col+matmul2d active on MPS (ranks={sorted(_installed_ranks)}, "
          f"tile={_TILE_BYTES // 1024**2}MB"
          + (f"; multi-frame conv3d skips im2col, faster on torch {torch.__version__})." if stock3d else ")."))
