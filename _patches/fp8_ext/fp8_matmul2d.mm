// fp8-native matmul2d torch MPS extension (EXPERIMENTAL probe).
//
// Compiles a Metal 4.1 kernel (half activations x metal_fp8_e4m3_format weights ->
// float) via newLibraryWithSource:options: with languageVersion 4.1 — the version
// torch.mps.compile_shader can't request, where __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__
// turns on. Dispatches on torch's own MPS stream (getCurrentMPSStream) using the
// MTLBuffers backing the input tensors (zero-copy).
//
// Kernel body mirrors the proven na_gemm matmul2d structure (cooperative tensors,
// 64x64x64 tile, 4 simdgroups), with the right operand = fp8.

#include <torch/extension.h>
#include <sstream>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

using namespace at::mps;

static const char* kSrc = R"MTL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BM = 64, BN = 64, NSG = 4, GM = 32;

inline void swizzle_tile(int tgid_x, int M, int N, thread int& m0, thread int& n0) {
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int per = GM * tiles_n;
    const int first = (tgid_x / per) * GM;
    const int t = tgid_x % per;
    const int gsz = min(GM, tiles_m - first);
    n0 = (t / gsz) * BN;
    m0 = (first + t % gsz) * BM;
}

kernel void gemm_fp8(
    device half*  A [[buffer(0)]],                       // [M,K] half
    device uchar* B [[buffer(1)]],                       // [K,N] fp8 e4m3 bytes (1 B/elem)
    device float* C [[buffer(2)]],                       // [M,N] f32
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    int m0, n0;
    swizzle_tile(int(tgid.x), M, N, m0, n0);
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, false, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    using fp8_t = metal::metal_fp8_e4m3_format;
    auto mA = tensor(A + ulong(m0)*K, dextents<int,2>{K, min(BM, M - m0)}, array<int,2>{1, K});
    auto mB = tensor<device fp8_t, dextents<int,2>, tensor_inline>(
                  B + n0, dextents<int,2>{min(BN, N - n0), K}, array<int,2>{1, N});
    using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>;
    using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>;
    auto cC = op.get_destination_cooperative_tensor<AT, BT, float>();
    op.run(mA, mB, cC);

    device float* __restrict Cb = C + ulong(m0)*N + n0;
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (!cC.is_valid_element(i)) continue;
        auto idx = cC.get_multidimensional_index(i);
        const int r = int(idx[1]), c = int(idx[0]);
        if (m0 + r >= M || n0 + c >= N) continue;
        Cb[ulong(r)*N + c] = cC[i];
    }
}

// NT variant for nn.Linear: W stored [N=out, K=in] fp8; transpose_right=true so the
// op computes A[M,K] @ Wᵀ -> [M,N] reading W as stored (no fp8 transpose needed).
kernel void gemm_fp8_nt(
    device half*  A [[buffer(0)]],                       // [M,K] half
    device uchar* B [[buffer(1)]],                       // [N,K] fp8 e4m3 bytes (W as stored)
    device float* C [[buffer(2)]],                       // [M,N] f32
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    int m0, n0;
    swizzle_tile(int(tgid.x), M, N, m0, n0);
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    using fp8_t = metal::metal_fp8_e4m3_format;
    auto mA = tensor(A + ulong(m0)*K, dextents<int,2>{K, min(BM, M - m0)}, array<int,2>{1, K});
    auto mB = tensor<device fp8_t, dextents<int,2>, tensor_inline>(
                  B + ulong(n0)*K, dextents<int,2>{K, min(BN, N - n0)}, array<int,2>{1, K});
    using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>;
    using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>;
    auto cC = op.get_destination_cooperative_tensor<AT, BT, float>();
    op.run(mA, mB, cC);

    device float* __restrict Cb = C + ulong(m0)*N + n0;
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (!cC.is_valid_element(i)) continue;
        auto idx = cC.get_multidimensional_index(i);
        const int r = int(idx[1]), c = int(idx[0]);
        if (m0 + r >= M || n0 + c >= N) continue;
        Cb[ulong(r)*N + c] = cC[i];
    }
}

// Fused NT linear epilogue: OutT( (A[M,K] half @ Wᵀ[N,K] fp8) * w_scale[0 or n] + bias[n] ).
// Eliminates the intermediate [M,N] f32 tensor and separate scale/bias/cast dispatches.
template <typename OutT>
inline void gemm_fp8_fused_nt_impl(
    device half*  A,
    device uchar* B,
    device OutT*  C,
    const device float* w_scale,
    const device float* bias,
    int M, int N, int K,
    int per_n, int has_bias,
    uint3 tgid)
{
    int m0, n0;
    swizzle_tile(int(tgid.x), M, N, m0, n0);
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    using fp8_t = metal::metal_fp8_e4m3_format;
    auto mA = tensor(A + ulong(m0)*K, dextents<int,2>{K, min(BM, M - m0)}, array<int,2>{1, K});
    auto mB = tensor<device fp8_t, dextents<int,2>, tensor_inline>(
                  B + ulong(n0)*K, dextents<int,2>{K, min(BN, N - n0)}, array<int,2>{1, K});
    using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>;
    using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>;
    auto cC = op.get_destination_cooperative_tensor<AT, BT, float>();
    op.run(mA, mB, cC);

    const float ws0 = per_n ? 0.0f : w_scale[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (!cC.is_valid_element(i)) continue;
        auto idx = cC.get_multidimensional_index(i);
        const int r = int(idx[1]), c = int(idx[0]);
        if (m0 + r >= M || n0 + c >= N) continue;
        float y = cC[i] * (per_n ? w_scale[n0 + c] : ws0);
        if (has_bias) y += bias[n0 + c];
        cC[i] = y;
    }
    device OutT* __restrict Cb = C + ulong(m0)*N + n0;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (!cC.is_valid_element(i)) continue;
        auto idx = cC.get_multidimensional_index(i);
        const int r = int(idx[1]), c = int(idx[0]);
        if (m0 + r >= M || n0 + c >= N) continue;
        Cb[ulong(r)*N + c] = OutT(cC[i]);
    }
}

#define FP8_FUSED_K(S, T) \
kernel void gemm_fp8_fused_nt_##S( \
    device half*  A [[buffer(0)]], \
    device uchar* B [[buffer(1)]], \
    device T*     C [[buffer(2)]], \
    const device float* w_scale [[buffer(3)]], \
    const device float* bias [[buffer(4)]], \
    constant int& M [[buffer(5)]], \
    constant int& N [[buffer(6)]], \
    constant int& K [[buffer(7)]], \
    constant int& per_n [[buffer(8)]], \
    constant int& has_bias [[buffer(9)]], \
    uint3 tgid [[threadgroup_position_in_grid]]) { \
    gemm_fp8_fused_nt_impl<T>(A, B, C, w_scale, bias, M, N, K, per_n, has_bias, tgid); \
}
FP8_FUSED_K(bf16, bfloat)
FP8_FUSED_K(f16, half)
FP8_FUSED_K(f32, float)

// fp8 x fp8 NT (both operands fp8): A[M,K] fp8, W[N,K] fp8 -> [M,N] f32 (pre-scale).
// For the scaled-fp8 (_scaled_mm) path; caller applies scale_a/scale_b after.
kernel void gemm_fp8fp8_nt(
    device uchar* A [[buffer(0)]],                       // [M,K] fp8 e4m3 bytes
    device uchar* B [[buffer(1)]],                       // [N,K] fp8 e4m3 bytes (W as stored)
    device float* C [[buffer(2)]],                       // [M,N] f32 (unscaled)
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    int m0, n0;
    swizzle_tile(int(tgid.x), M, N, m0, n0);
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    using fp8_t = metal::metal_fp8_e4m3_format;
    auto mA = tensor<device fp8_t, dextents<int,2>, tensor_inline>(
                  A + ulong(m0)*K, dextents<int,2>{K, min(BM, M - m0)}, array<int,2>{1, K});
    auto mB = tensor<device fp8_t, dextents<int,2>, tensor_inline>(
                  B + ulong(n0)*K, dextents<int,2>{K, min(BN, N - n0)}, array<int,2>{1, K});
    using AT = __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>;
    using BT = __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>;
    auto cC = op.get_destination_cooperative_tensor<AT, BT, float>();
    op.run(mA, mB, cC);

    device float* __restrict Cb = C + ulong(m0)*N + n0;
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (!cC.is_valid_element(i)) continue;
        auto idx = cC.get_multidimensional_index(i);
        const int r = int(idx[1]), c = int(idx[0]);
        if (m0 + r >= M || n0 + c >= N) continue;
        Cb[ulong(r)*N + c] = cC[i];
    }
}
)MTL";

static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_pso = nil;
static id<MTLComputePipelineState> g_pso_nt = nil;
static id<MTLComputePipelineState> g_pso_ff_nt = nil;
static id<MTLComputePipelineState> g_pso_fused_bf16 = nil;
static id<MTLComputePipelineState> g_pso_fused_f16 = nil;
static id<MTLComputePipelineState> g_pso_fused_f32 = nil;
static std::string g_compile_error;
// Latch failure too, not just success: the library is compiled on first dispatch,
// so a toolchain that rejects it would otherwise recompile on every call (issue #13).
static bool g_compile_failed = false;

// Latch every deterministic failure, not just the library compile. A missing
// function or a rejected pipeline state repeats identically on the next call, so
// leaving them bare would just move issue #13's retry storm one stage later.
#define ASFP8_LATCH_CHECK(cond, ...)                    \
  do {                                                  \
    if (!(cond)) {                                      \
      std::ostringstream _oss;                          \
      _oss << __VA_ARGS__;                              \
      g_compile_error = _oss.str();                     \
      g_compile_failed = true;                          \
      TORCH_CHECK(false, g_compile_error);              \
    }                                                   \
  } while (0)

static id<MTLLibrary> get_lib() {
    if (g_lib) return g_lib;
    TORCH_CHECK(!g_compile_failed,
                "fp8 Metal library compile failed (cached): ", g_compile_error);
    id<MTLDevice> dev = MPSDevice::getInstance()->device();
    MTLCompileOptions* opts = [MTLCompileOptions new];
    // Metal 4.1 enables __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__. Use the numeric enum value
    // ((4 << 16) + 1) so this compiles cleanly even against macOS 26 SDK headers where
    // MTLLanguageVersion4_1 is not declared (fails cleanly at runtime if unsupported).
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) + 1);
    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kSrc];
    g_lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!g_lib) {
        g_compile_error = err ? std::string(err.localizedDescription.UTF8String) : "unknown";
        g_compile_failed = true;
        TORCH_CHECK(false, "fp8 Metal library compile failed: ", g_compile_error);
    }
    return g_lib;
}

static id<MTLComputePipelineState> get_pso_named(const char* name,
                                                 id<MTLComputePipelineState>* slot) {
    if (*slot) return *slot;
    TORCH_CHECK(!g_compile_failed,
                "fp8 Metal library compile failed (cached): ", g_compile_error);
    id<MTLDevice> dev = MPSDevice::getInstance()->device();
    NSError* err = nil;
    id<MTLFunction> fn = [get_lib() newFunctionWithName:[NSString stringWithUTF8String:name]];
    ASFP8_LATCH_CHECK(fn, name << " function not found in compiled library");
    *slot = [dev newComputePipelineStateWithFunction:fn error:&err];
    ASFP8_LATCH_CHECK(*slot, name << " pipeline state creation failed: "
                << (err ? err.localizedDescription.UTF8String : "unknown"));
    return *slot;
}

static void dispatch_basic(id<MTLComputePipelineState> pso,
                           torch::Tensor a, torch::Tensor w_u8, torch::Tensor C,
                           int M, int N, int K) {
    MPSStream* stream = getCurrentMPSStream();
    id<MTLBuffer> aBuf = __builtin_bit_cast(id<MTLBuffer>, a.storage().data());
    id<MTLBuffer> bBuf = __builtin_bit_cast(id<MTLBuffer>, w_u8.storage().data());
    id<MTLBuffer> cBuf = __builtin_bit_cast(id<MTLBuffer>, C.storage().data());
    const NSUInteger aOff = a.storage_offset() * a.element_size();
    const NSUInteger bOff = w_u8.storage_offset() * w_u8.element_size();
    const NSUInteger cOff = C.storage_offset() * C.element_size();
    const int BM = 64, BN = 64, NSG = 4;
    const NSUInteger ntiles = (NSUInteger)((M + BM - 1) / BM) * (NSUInteger)((N + BN - 1) / BN);
    dispatch_sync(stream->queue(), ^(){
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            [enc setComputePipelineState:pso];
            [enc setBuffer:aBuf offset:aOff atIndex:0];
            [enc setBuffer:bBuf offset:bOff atIndex:1];
            [enc setBuffer:cBuf offset:cOff atIndex:2];
            [enc setBytes:&M length:sizeof(int) atIndex:3];
            [enc setBytes:&N length:sizeof(int) atIndex:4];
            [enc setBytes:&K length:sizeof(int) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ntiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(NSG * 32, 1, 1)];
        }
    });
    // Encoded directly on torch's MPS stream (no COMMIT_AND_WAIT stall).
}

// C[M,N] f32 (unscaled) = A[M,K] fp8 @ Wᵀ where W is [N,K] fp8. Caller applies scales.
torch::Tensor fp8fp8_matmul2d_nt(torch::Tensor a_u8, torch::Tensor w_u8, int64_t K, int64_t N) {
    TORCH_CHECK(a_u8.is_mps() && w_u8.is_mps(), "inputs must be on mps");
    TORCH_CHECK(a_u8.is_contiguous() && w_u8.is_contiguous(), "inputs must be contiguous");
    const int M = (int)a_u8.size(0);
    if (M == 0 || N == 0) {
        return torch::empty({(long)M, (long)N}, a_u8.options().dtype(torch::kFloat32));
    }
    if (K == 0) {
        return torch::zeros({(long)M, (long)N}, a_u8.options().dtype(torch::kFloat32));
    }
    auto C = torch::empty({(long)M, (long)N}, a_u8.options().dtype(torch::kFloat32));
    dispatch_basic(get_pso_named("gemm_fp8fp8_nt", &g_pso_ff_nt), a_u8, w_u8, C, M, (int)N, (int)K);
    return C;
}

// C[M,N] f32 = A[M,K] half @ W[K,N] fp8(e4m3, passed as uint8 bytes).
torch::Tensor fp8_matmul2d(torch::Tensor a, torch::Tensor w_u8, int64_t N) {
    TORCH_CHECK(a.is_mps() && w_u8.is_mps(), "inputs must be on mps");
    TORCH_CHECK(a.scalar_type() == torch::kHalf, "activations must be half");
    TORCH_CHECK(a.is_contiguous() && w_u8.is_contiguous(), "inputs must be contiguous");
    const int M = (int)a.size(0), K = (int)a.size(1);
    if (M == 0 || N == 0) {
        return torch::empty({(long)M, (long)N}, a.options().dtype(torch::kFloat32));
    }
    if (K == 0) {
        return torch::zeros({(long)M, (long)N}, a.options().dtype(torch::kFloat32));
    }
    auto C = torch::empty({(long)M, (long)N}, a.options().dtype(torch::kFloat32));
    dispatch_basic(get_pso_named("gemm_fp8", &g_pso), a, w_u8, C, M, (int)N, K);
    return C;
}

// C[M,N] f32 = A[M,K] half @ Wᵀ where W is [N,K] fp8 (e4m3 bytes). For nn.Linear.
torch::Tensor fp8_matmul2d_nt(torch::Tensor a, torch::Tensor w_u8, int64_t N) {
    TORCH_CHECK(a.is_mps() && w_u8.is_mps(), "inputs must be on mps");
    TORCH_CHECK(a.scalar_type() == torch::kHalf, "activations must be half");
    TORCH_CHECK(a.is_contiguous() && w_u8.is_contiguous(), "inputs must be contiguous");
    const int M = (int)a.size(0), K = (int)a.size(1);
    if (M == 0 || N == 0) {
        return torch::empty({(long)M, (long)N}, a.options().dtype(torch::kFloat32));
    }
    if (K == 0) {
        return torch::zeros({(long)M, (long)N}, a.options().dtype(torch::kFloat32));
    }
    auto C = torch::empty({(long)M, (long)N}, a.options().dtype(torch::kFloat32));
    dispatch_basic(get_pso_named("gemm_fp8_nt", &g_pso_nt), a, w_u8, C, M, (int)N, K);
    return C;
}

// C[M,N] out_dtype = OutT((A[M,K] half @ Wᵀ[N,K] fp8) * w_scale[0 or n] + bias[n]).
// out_dtype_code: 0 = bfloat16, 1 = float16, 2 = float32.
torch::Tensor fp8_linear_fused_nt(torch::Tensor a, torch::Tensor w_u8,
                                  torch::Tensor w_scale,
                                  c10::optional<torch::Tensor> bias,
                                  int64_t out_dtype_code, int64_t N) {
    TORCH_CHECK(a.is_mps() && w_u8.is_mps() && w_scale.is_mps(), "inputs must be on mps");
    TORCH_CHECK(a.scalar_type() == torch::kHalf, "activations must be half");
    TORCH_CHECK(w_scale.scalar_type() == torch::kFloat, "w_scale must be float32");
    TORCH_CHECK(a.is_contiguous() && w_u8.is_contiguous() && w_scale.is_contiguous(),
                "inputs must be contiguous");
    const int M = (int)a.size(0), K = (int)a.size(1);
    const int per_n = (w_scale.numel() > 1) ? 1 : 0;
    TORCH_CHECK(w_scale.numel() == 1 || w_scale.numel() == N, "w_scale numel must be 1 or N");

    torch::ScalarType out_st;
    id<MTLComputePipelineState> pso;
    if (out_dtype_code == 0) {
        out_st = torch::kBFloat16;
        pso = get_pso_named("gemm_fp8_fused_nt_bf16", &g_pso_fused_bf16);
    } else if (out_dtype_code == 1) {
        out_st = torch::kHalf;
        pso = get_pso_named("gemm_fp8_fused_nt_f16", &g_pso_fused_f16);
    } else if (out_dtype_code == 2) {
        out_st = torch::kFloat32;
        pso = get_pso_named("gemm_fp8_fused_nt_f32", &g_pso_fused_f32);
    } else {
        TORCH_CHECK(false, "unsupported out_dtype_code: ", out_dtype_code);
    }

    torch::Tensor b;
    const int has_bias = bias.has_value() ? 1 : 0;
    if (has_bias) {
        b = bias.value();
        TORCH_CHECK(b.is_mps() && b.scalar_type() == torch::kFloat && b.is_contiguous(),
                    "bias must be contiguous float32 on mps");
        TORCH_CHECK(b.numel() == N, "bias shape mismatch");
    } else {
        b = w_scale;  // placeholder binding, never read (has_bias=0)
    }

    if (M == 0 || N == 0) {
        return torch::empty({(long)M, (long)N}, a.options().dtype(out_st));
    }
    if (K == 0) {
        auto Z = torch::zeros({(long)M, (long)N}, a.options().dtype(torch::kFloat32));
        if (has_bias) Z.add_(b.view({1, (long)N}));
        return Z.to(out_st);
    }

    auto C = torch::empty({(long)M, (long)N}, a.options().dtype(out_st));
    MPSStream* stream = getCurrentMPSStream();
    id<MTLBuffer> aBuf = __builtin_bit_cast(id<MTLBuffer>, a.storage().data());
    id<MTLBuffer> bBuf = __builtin_bit_cast(id<MTLBuffer>, w_u8.storage().data());
    id<MTLBuffer> cBuf = __builtin_bit_cast(id<MTLBuffer>, C.storage().data());
    id<MTLBuffer> wsBuf = __builtin_bit_cast(id<MTLBuffer>, w_scale.storage().data());
    id<MTLBuffer> biBuf = __builtin_bit_cast(id<MTLBuffer>, b.storage().data());
    const NSUInteger aOff = a.storage_offset() * a.element_size();
    const NSUInteger bOff = w_u8.storage_offset() * w_u8.element_size();
    const NSUInteger cOff = C.storage_offset() * C.element_size();
    const NSUInteger wsOff = w_scale.storage_offset() * w_scale.element_size();
    const NSUInteger biOff = b.storage_offset() * b.element_size();
    int Mi = M, Ni = (int)N, Ki = K, pn = per_n, hb = has_bias;
    const int BM = 64, BN = 64, NSG = 4;
    const NSUInteger ntiles = (NSUInteger)((M + BM - 1) / BM) * (NSUInteger)((N + BN - 1) / BN);
    dispatch_sync(stream->queue(), ^(){
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            [enc setComputePipelineState:pso];
            [enc setBuffer:aBuf offset:aOff atIndex:0];
            [enc setBuffer:bBuf offset:bOff atIndex:1];
            [enc setBuffer:cBuf offset:cOff atIndex:2];
            [enc setBuffer:wsBuf offset:wsOff atIndex:3];
            [enc setBuffer:biBuf offset:biOff atIndex:4];
            [enc setBytes:&Mi length:sizeof(int) atIndex:5];
            [enc setBytes:&Ni length:sizeof(int) atIndex:6];
            [enc setBytes:&Ki length:sizeof(int) atIndex:7];
            [enc setBytes:&pn length:sizeof(int) atIndex:8];
            [enc setBytes:&hb length:sizeof(int) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ntiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(NSG * 32, 1, 1)];
        }
    });
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fp8_matmul2d", &fp8_matmul2d, "fp8 e4m3 matmul2d (half x fp8[K,N] -> f32) on MPS");
    m.def("fp8_matmul2d_nt", &fp8_matmul2d_nt, "NT fp8 matmul (half x Wᵀ, W=[N,K] fp8) on MPS");
    m.def("fp8_linear_fused_nt", &fp8_linear_fused_nt,
          "NT fp8 linear with fused scale + bias + cast epilogue (half x Wᵀ fp8 -> bf16/f16/f32) on MPS");
    m.def("fp8fp8_matmul2d_nt", &fp8fp8_matmul2d_nt, "NT fp8xfp8 matmul (A,W both fp8 -> unscaled f32)");
    m.def("warmup", []() {
        get_lib();
        get_pso_named("gemm_fp8", &g_pso);
        get_pso_named("gemm_fp8_nt", &g_pso_nt);
        get_pso_named("gemm_fp8fp8_nt", &g_pso_ff_nt);
        get_pso_named("gemm_fp8_fused_nt_bf16", &g_pso_fused_bf16);
        return true;
    }, "compile + build pipelines");
}
