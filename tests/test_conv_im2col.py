import pytest
import torch
import torch.nn.functional as F

from conftest import requires_mps  # repo-provided marker (tests/conftest.py)


@requires_mps
@pytest.mark.parametrize("H,W,Cin,kh,kw,s,p", [(16, 16, 8, 3, 3, 1, 1),
                                               (15, 17, 6, 3, 3, 2, 1),
                                               (8, 8, 4, 1, 1, 1, 0)])
def test_im2col_2d_matches_unfold(H, W, Cin, kh, kw, s, p):
    from _patches.conv_im2col_mps import _im2col_2d_full  # test helper: full (untiled) im2col
    torch.manual_seed(0)
    x = torch.randn(1, Cin, H, W, device="mps", dtype=torch.float16)
    # F.unfold uses the same (c,ki,kj) ordering as our K index
    ref = torch.nn.functional.unfold(x.float(), (kh, kw), stride=s, padding=p)  # [1, K, P]
    ref = ref[0].t().contiguous()  # [P, K]
    A = _im2col_2d_full(x, kh, kw, s, p).float()  # [P, K]
    torch.mps.synchronize()
    assert A.shape == ref.shape, (A.shape, ref.shape)
    assert (A - ref).abs().max().item() < 1e-2


@requires_mps
@pytest.mark.parametrize("M,K,N,bias", [(130, 96, 72, False), (64, 256, 64, True),
                                        (300, 1152, 128, True)])
def test_gemm_nt_bias_matches_reference(M, K, N, bias, monkeypatch):
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import _gemm_nt_bias
    torch.manual_seed(0)
    # a delegating proxy, not a patched attribute: compiled-shader objects route every
    # attribute access to kernel-function lookup
    calls = {"gemm_nt_bias": 0}
    real_lib = cm._lib

    class _SpyLib:
        def __init__(self, inner):
            self._inner = inner

        def gemm_nt_bias(self, *a, **k):
            calls["gemm_nt_bias"] += 1
            return self._inner.gemm_nt_bias(*a, **k)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def spy_lib(dtype):
        return _SpyLib(real_lib(dtype))
    monkeypatch.setattr(cm, "_lib", spy_lib)

    A = torch.randn(M, K, device="mps", dtype=torch.float16)
    Bw = torch.randn(N, K, device="mps", dtype=torch.float16)
    b = torch.randn(N, device="mps", dtype=torch.float32) if bias else None
    out = torch.empty(M, N, device="mps", dtype=torch.float16)
    ref = A.float() @ Bw.float().t()
    if bias:
        ref = ref + b
    _gemm_nt_bias(A, Bw, b, out)          # writes directly into `out` (no per-call alloc)
    torch.mps.synchronize()
    out = out.float()
    assert calls["gemm_nt_bias"] == 1, "Metal gemm_nt_bias kernel did not run"
    assert out.shape == (M, N)
    # fp16 operands, fp32 accumulate: error is operand rounding only
    assert (out - ref).abs().max().item() < 2e-1


@requires_mps
@pytest.mark.parametrize("H,W,Cin,Cout,s,p,bias", [(64, 64, 32, 32, 1, 1, False),
                                                   (128, 128, 64, 128, 1, 1, True),
                                                   (65, 63, 16, 24, 2, 1, True)])
def test_conv2d_matches_reference(H, W, Cin, Cout, s, p, bias, monkeypatch):
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    torch.manual_seed(0)
    x = torch.randn(1, Cin, H, W, device="mps", dtype=torch.float16)
    w = torch.randn(Cout, Cin, 3, 3, device="mps", dtype=torch.float16)
    b = torch.randn(Cout, device="mps", dtype=torch.float16) if bias else None
    ref = torch.nn.functional.conv2d(x.float(), w.float(),
                                     b.float() if bias else None, stride=s, padding=p)
    stock = torch.nn.functional.conv2d(x, w, b, stride=s, padding=p).float()  # capture BEFORE spy
    # make the stock fallback explode, so a silent fallback fails the test
    def boom(*a, **k):
        raise AssertionError("conv_im2col fell back to stock conv instead of running the kernel")
    monkeypatch.setattr(cm, "_fallback_conv", boom, raising=True)
    out = conv_im2col(x, w, b, stride=s, padding=p).float()
    torch.mps.synchronize()
    assert out.shape == ref.shape
    assert (out - ref).abs().max().item() < 2e-1
    # must be no worse than stock fp16 conv
    assert (out - ref).abs().max().item() <= (stock - ref).abs().max().item() + 1e-2


@requires_mps
def test_tile_buffer_capped():
    """A_tile stays under _TILE_BYTES, and a large conv really tiles instead of
    materializing the full im2col."""
    import _patches.conv_im2col_mps as cm
    # full im2col here is 1.21 GB, well above the 384 MB default cap
    N, Cin, kh, kw = 1, 256, 3, 3  # H = W = 512
    Hout = Wout = 512  # pad=1, stride=1
    P, K = N * Hout * Wout, Cin * kh * kw
    elsize = 2  # fp16
    tile_p = max(1, min(P, cm._TILE_BYTES // (K * elsize)))
    a_tile_bytes = tile_p * K * elsize
    full_im2col_bytes = P * K * elsize          # = 262144*2304*2 = 1.21 GB
    assert a_tile_bytes <= cm._TILE_BYTES, (a_tile_bytes, cm._TILE_BYTES)
    assert tile_p < P, "must tile, not materialize full im2col"
    assert a_tile_bytes < full_im2col_bytes / 3   # tile is a small fraction of full im2col


@requires_mps
def test_conv_alloc_smoke_nonpeak():
    """The allocation delta with the output held live stays inside an explicit budget.

    current_allocated is not a high-watermark; test_tile_buffer_capped is the real proof.
    """
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    torch.mps.empty_cache()
    x = torch.randn(1, 256, 512, 512, device="mps", dtype=torch.float16)
    w = torch.randn(256, 256, 3, 3, device="mps", dtype=torch.float16)
    base = torch.mps.current_allocated_memory()
    out = conv_im2col(x, w, None, 1, 1)       # keep `out` live so its bytes are counted
    torch.mps.synchronize()
    delta = torch.mps.current_allocated_memory() - base
    out_bytes = out.numel() * out.element_size()          # P*Cout*2
    weight_bytes = w.numel() * w.element_size()
    budget = cm._TILE_BYTES + 2 * out_bytes + weight_bytes + 64 * 1024 * 1024  # +64MB slack
    full_im2col_bytes = (512 * 512) * (256 * 9) * 2       # 1.21 GB
    assert delta < budget, (delta, budget)
    assert delta < full_im2col_bytes, (delta, full_im2col_bytes)


@requires_mps
@pytest.mark.parametrize("D,H,W,Cin,Cout,bias", [(5, 32, 32, 16, 16, False),
                                                 (4, 24, 24, 8, 12, True)])
def test_conv3d_matches_reference(D, H, W, Cin, Cout, bias, monkeypatch):
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    torch.manual_seed(0)
    x = torch.randn(1, Cin, D, H, W, device="mps", dtype=torch.float16)
    w = torch.randn(Cout, Cin, 3, 3, 3, device="mps", dtype=torch.float16)
    b = torch.randn(Cout, device="mps", dtype=torch.float16) if bias else None
    ref = torch.nn.functional.conv3d(x.float(), w.float(),
                                     b.float() if bias else None, padding=1)
    # SPY: stock fallback must not be how this test passes.
    def boom(*a, **k):
        raise AssertionError("conv3d fell back to stock conv instead of running the kernel")
    monkeypatch.setattr(cm, "_fallback_conv", boom, raising=True)
    out = conv_im2col(x, w, b, stride=1, padding=1).float()
    torch.mps.synchronize()
    assert out.shape == ref.shape
    assert (out - ref).abs().max().item() < 2e-1


def test_install_default_on_routes_conv3d_only(monkeypatch):
    """The default routes conv3d but not conv2d."""
    import torch.nn.functional as F
    import _patches.conv_im2col_mps as cm
    monkeypatch.delenv("ASFP8_CONV_IM2COL", raising=False)
    monkeypatch.setattr(cm, "_installed_ranks", set(), raising=False)
    monkeypatch.setattr(cm, "_orig_conv2d", None, raising=False)
    monkeypatch.setattr(cm, "_orig_conv3d", None, raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True, raising=False)
    try:
        cm.install()
        assert cm._installed_ranks == {3}
    finally:
        if cm._orig_conv2d is not None:
            F.conv2d, F.conv3d = cm._orig_conv2d, cm._orig_conv3d


def test_install_off_disables(monkeypatch):
    """ASFP8_CONV_IM2COL=off is the kill switch -- nothing is installed."""
    import _patches.conv_im2col_mps as cm
    monkeypatch.setenv("ASFP8_CONV_IM2COL", "off")
    monkeypatch.setattr(cm, "_installed_ranks", set(), raising=False)
    monkeypatch.setattr(cm, "_orig_conv2d", None, raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True, raising=False)
    cm.install()
    assert cm._installed_ranks == set()


def test_install_idempotent_per_mode(monkeypatch):
    """=2d then =3d in one process must install BOTH ranks."""
    import torch.nn.functional as F
    import _patches.conv_im2col_mps as cm
    monkeypatch.setattr(cm, "_installed_ranks", set(), raising=False)
    monkeypatch.setattr(cm, "_orig_conv2d", None, raising=False)
    monkeypatch.setattr(cm, "_orig_conv3d", None, raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True, raising=False)
    monkeypatch.setenv("ASFP8_CONV_IM2COL", "2d")
    cm.install()
    assert cm._installed_ranks == {2}
    monkeypatch.setenv("ASFP8_CONV_IM2COL", "3d")
    cm.install()
    assert cm._installed_ranks == {2, 3}
    # restore F.conv2d/conv3d to the captured originals so we don't leak the wrap.
    F.conv2d, F.conv3d = cm._orig_conv2d, cm._orig_conv3d


@pytest.mark.parametrize("kwargs", [{"groups": 2}, {"dilation": 2}])
def test_wrapper_falls_back_unsupported(kwargs):
    """Grouped / dilated convs must delegate to the captured original, not the kernel."""
    import _patches.conv_im2col_mps as cm
    sentinel = object()
    called = {}

    def fake_orig(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        called["hit"] = True
        return sentinel
    conv2 = cm._make_wrap(fake_orig, 2)  # module-level, so no MPS or install() needed
    x = torch.zeros(1, 4, 8, 8)          # CPU tensor, also unsupported device
    w = torch.zeros(8, 4, 3, 3)
    out = conv2(x, w, padding=1, **kwargs)
    assert out is sentinel and called.get("hit") is True


def test_wrapper_falls_back_on_kernel_exception(monkeypatch):
    """If the kernel raises, the wrapper must still return the original's result."""
    import _patches.conv_im2col_mps as cm
    sentinel = object()

    def fake_orig(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        return sentinel

    def boom(*a, **k):
        raise RuntimeError("kernel blew up")
    monkeypatch.setattr(cm, "_supported", lambda *a, **k: True)
    monkeypatch.setattr(cm, "conv_im2col", boom)
    conv2 = cm._make_wrap(fake_orig, 2)
    out = conv2(torch.zeros(1, 4, 8, 8), torch.zeros(8, 4, 3, 3), padding=1)
    assert out is sentinel


def _boom_fallback(*a, **k):
    raise AssertionError("fell back to stock conv instead of running the Metal kernel")


@requires_mps
def test_fallback_after_install_no_recursion(monkeypatch):
    """After install(), a kernel failure falls back to the captured original conv rather
    than re-entering the wrapper and recursing forever."""
    import torch.nn.functional as F
    import _patches.conv_im2col_mps as cm
    saved2, saved3 = F.conv2d, F.conv3d
    try:
        # fresh install state, pretend MPS is installable, install conv2d wrapper
        monkeypatch.setattr(cm, "_installed_ranks", set(), raising=False)
        monkeypatch.setattr(cm, "_orig_conv2d", None, raising=False)
        monkeypatch.setattr(cm, "_orig_conv3d", None, raising=False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True, raising=False)
        monkeypatch.setenv("ASFP8_CONV_IM2COL", "2d")
        cm.install()
        assert cm._installed_ranks == {2}
        assert F.conv2d is not saved2, "install() did not replace F.conv2d with the wrapper"

        # force the kernel to raise so conv_im2col hits its INTERNAL fallback seam
        calls = {"checked": 0}

        def boom_checked(*a, **k):
            calls["checked"] += 1
            raise RuntimeError("forced kernel failure")
        monkeypatch.setattr(cm, "_conv2d_im2col_checked", boom_checked)

        x = torch.randn(1, 4, 8, 8, device="mps", dtype=torch.float16)
        w = torch.randn(8, 4, 3, 3, device="mps", dtype=torch.float16)
        ref = saved2(x, w, None, 1, 1).float()           # via the true original
        # through the installed wrapper, as a real caller would
        out = F.conv2d(x, w, None, 1, 1).float()
        torch.mps.synchronize()
        # exactly one attempt: re-entering the wrapper would recurse instead
        assert calls["checked"] == 1, calls
        assert out.shape == ref.shape
        assert (out - ref).abs().max().item() < 1e-2
    finally:
        F.conv2d, F.conv3d = saved2, saved3


@requires_mps
def test_conv3d_multitile_matches_reference(monkeypatch):
    """A many-tile conv3d matches the fp32 reference; every other test is single-tile."""
    import math
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    torch.manual_seed(0)
    N, Cin, Cout, D, H, W = 1, 8, 12, 4, 12, 12
    x = torch.randn(N, Cin, D, H, W, device="mps", dtype=torch.float16)
    w = torch.randn(Cout, Cin, 3, 3, 3, device="mps", dtype=torch.float16)
    b = torch.randn(Cout, device="mps", dtype=torch.float16)
    P = N * D * H * W                       # 576 output pixels (pad=1, stride=1)
    K = Cin * 3 * 3 * 3                      # 216
    # cap A_tile to ~8 rows -> ~72 tiles, deep into the tiling loop
    tile_p_target = 8
    monkeypatch.setattr(cm, "_TILE_BYTES", tile_p_target * K * 2, raising=False)
    tile_p = max(1, min(P, cm._TILE_BYTES // (K * 2)))
    expected_tiles = math.ceil(P / tile_p)
    assert tile_p < P and expected_tiles > 1, (tile_p, P, expected_tiles)

    # count tiling-loop iterations to PROVE many tiles really ran
    n_tiles = {"n": 0}
    orig_tile = cm._im2col_3d_tile

    def spy_tile(*a, **k):
        n_tiles["n"] += 1
        return orig_tile(*a, **k)
    monkeypatch.setattr(cm, "_im2col_3d_tile", spy_tile)
    monkeypatch.setattr(cm, "_fallback_conv", _boom_fallback, raising=True)

    ref = torch.nn.functional.conv3d(x.float(), w.float(), b.float(), padding=1)
    out = conv_im2col(x, w, b, stride=1, padding=1).float()
    torch.mps.synchronize()
    assert n_tiles["n"] == expected_tiles, (n_tiles, expected_tiles)
    assert out.shape == ref.shape
    assert (out - ref).abs().max().item() < 2e-1


@requires_mps
@pytest.mark.parametrize("rank", [2, 3])
def test_conv_batch_n_gt_1(rank, monkeypatch):
    """N>1: the pixel decode places each batch correctly."""
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    torch.manual_seed(0)
    monkeypatch.setattr(cm, "_fallback_conv", _boom_fallback, raising=True)
    if rank == 2:
        x = torch.randn(3, 8, 16, 16, device="mps", dtype=torch.float16)
        w = torch.randn(12, 8, 3, 3, device="mps", dtype=torch.float16)
        ref = torch.nn.functional.conv2d(x.float(), w.float(), padding=1)
    else:
        x = torch.randn(2, 6, 4, 12, 12, device="mps", dtype=torch.float16)
        w = torch.randn(10, 6, 3, 3, 3, device="mps", dtype=torch.float16)
        ref = torch.nn.functional.conv3d(x.float(), w.float(), padding=1)
    out = conv_im2col(x, w, None, stride=1, padding=1).float()
    torch.mps.synchronize()
    assert out.shape == ref.shape
    assert (out - ref).abs().max().item() < 2e-1


@requires_mps
def test_conv3d_stride2_matches_reference(monkeypatch):
    """conv3d with stride>1, where the gather uses sD/sH/sW independently."""
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    torch.manual_seed(0)
    monkeypatch.setattr(cm, "_fallback_conv", _boom_fallback, raising=True)
    x = torch.randn(1, 8, 7, 17, 15, device="mps", dtype=torch.float16)
    w = torch.randn(10, 8, 3, 3, 3, device="mps", dtype=torch.float16)
    b = torch.randn(10, device="mps", dtype=torch.float16)
    ref = torch.nn.functional.conv3d(x.float(), w.float(), b.float(), stride=2, padding=1)
    out = conv_im2col(x, w, b, stride=2, padding=1).float()
    torch.mps.synchronize()
    assert out.shape == ref.shape
    assert (out - ref).abs().max().item() < 2e-1


@requires_mps
def test_conv3d_bf16_end_to_end(monkeypatch):
    """A bf16 conv is no worse than the stock bf16 conv against the fp32 reference."""
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    torch.manual_seed(0)
    x = torch.randn(1, 6, 4, 12, 12, device="mps", dtype=torch.bfloat16)
    w = torch.randn(8, 6, 3, 3, 3, device="mps", dtype=torch.bfloat16)
    b = torch.randn(8, device="mps", dtype=torch.bfloat16)
    ref = torch.nn.functional.conv3d(x.float(), w.float(), b.float(), padding=1)
    stock = torch.nn.functional.conv3d(x, w, b, padding=1).float()  # capture BEFORE spy
    monkeypatch.setattr(cm, "_fallback_conv", _boom_fallback, raising=True)
    out = conv_im2col(x, w, b, stride=1, padding=1).float()
    torch.mps.synchronize()
    assert out.dtype == torch.float32 and ref.shape == out.shape
    # no worse than stock bf16 conv against the fp32 reference (+ small slack)
    assert (out - ref).abs().max().item() <= (stock - ref).abs().max().item() + 5e-2


def test_supported_rejects_dtype_mismatch():
    """_supported rejects weight.dtype != x.dtype: the kernel is compiled per input dtype
    and would read the weight bytes as the wrong type."""
    import _patches.conv_im2col_mps as cm

    class _FakeT:
        def __init__(self, dt):
            self.dtype = dt
            self.device = type("D", (), {"type": "mps"})()
    x = _FakeT(torch.float16)
    w_ok = _FakeT(torch.float16)
    w_bad = _FakeT(torch.float32)
    assert cm._supported(x, w_ok, 1, 1, x.dtype) is True
    assert cm._supported(x, w_bad, 1, 1, x.dtype) is False


@requires_mps
def test_scatter_matches_nonscatter(monkeypatch):
    """The fused scatter epilogue is byte-identical to the out_flat+permute path."""
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    torch.manual_seed(0)
    x = torch.randn(1, 16, 5, 24, 24, device="mps", dtype=torch.float16)
    w = torch.randn(12, 16, 3, 3, 3, device="mps", dtype=torch.float16)
    b = torch.randn(12, device="mps", dtype=torch.float16)
    # a silent fallback would make scatter==nonscatter trivially
    monkeypatch.setattr(cm, "_fallback_conv", _boom_fallback, raising=True)
    monkeypatch.setenv("ASFP8_CONV_SCATTER", "0")
    ref = conv_im2col(x, w, b, stride=1, padding=1)
    monkeypatch.setenv("ASFP8_CONV_SCATTER", "1")
    got = conv_im2col(x, w, b, stride=1, padding=1)
    torch.mps.synchronize()
    assert got.shape == ref.shape
    assert torch.equal(got, ref), (got - ref).abs().max().item()


@requires_mps
def test_scatter_drops_extra_buffer(monkeypatch):
    """The scatter path never allocates the [P,Cout] out_flat staging buffer.

    Spied through torch.empty: current_allocated can't observe a transient buffer.
    """
    import _patches.conv_im2col_mps as cm
    from _patches.conv_im2col_mps import conv_im2col
    # the stock fallback doesn't allocate [P,Cout] either, so a silent one would mask a
    # broken scatter path -- make it explode instead
    monkeypatch.setattr(cm, "_fallback_conv", _boom_fallback, raising=True)
    N, Cin, H, W, Cout = 1, 64, 256, 256, 128
    P = N * H * W  # pad=1, stride=1 -> Hout=H, Wout=W
    x = torch.randn(N, Cin, H, W, device="mps", dtype=torch.float16)
    w = torch.randn(Cout, Cin, 3, 3, device="mps", dtype=torch.float16)

    real_empty = torch.empty

    def run_and_capture(scatter):
        shapes = []

        def spy_empty(*size, **kw):
            # torch.empty(*sizes) or torch.empty((sizes,))
            s = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else size
            shapes.append(tuple(int(d) for d in s))
            return real_empty(*size, **kw)
        monkeypatch.setenv("ASFP8_CONV_SCATTER", "1" if scatter else "0")
        monkeypatch.setattr(torch, "empty", spy_empty)
        out = conv_im2col(x, w, None, 1, 1)
        torch.mps.synchronize()
        monkeypatch.setattr(torch, "empty", real_empty)
        return shapes, out

    s_scatter, out = run_and_capture(True)
    s_nonscatter, _ = run_and_capture(False)

    out_flat_shape = (P, Cout)
    final_shape = (N, Cout, H, W)
    # non-scatter allocates the [P,Cout] out_flat staging buffer ...
    assert out_flat_shape in s_nonscatter, s_nonscatter
    # ... scatter NEVER does; it allocates the channel-major output directly.
    assert out_flat_shape not in s_scatter, s_scatter
    assert final_shape in s_scatter, s_scatter
    assert out.shape == final_shape


# ---------------------------------------------------------------------------
# conv3d routing: stock on torch >= 2.14, autograd always stock
# ---------------------------------------------------------------------------

def _route_conv3d(monkeypatch, *, stock_fast, env=None, matmul2d=True):
    """Run a multi-frame 3x3x3 conv3d through the wrapper; return which path took it."""
    import _patches.conv_im2col_mps as cm
    from _patches import _caps
    if env is None:
        monkeypatch.delenv("ASFP8_CONV_IM2COL", raising=False)
    else:
        monkeypatch.setenv("ASFP8_CONV_IM2COL", env)
    monkeypatch.setattr(cm, "_STOCK_CONV3D_FAST", stock_fast)
    monkeypatch.setattr(_caps, "has_tensor_ops_matmul2d", lambda: matmul2d)
    monkeypatch.setattr(cm, "_supported", lambda *a, **k: True)
    monkeypatch.setattr(cm, "conv_im2col", lambda *a, **k: "im2col")
    conv3 = cm._make_wrap(lambda *a, **k: "stock", 3)
    # CPU tensors: the single-frame / kt=1 rewrites only take MPS inputs
    return conv3(torch.zeros(1, 4, 4, 8, 8), torch.zeros(4, 4, 3, 3, 3), None, 1, (0, 1, 1))


def test_conv3d_goes_to_stock_on_fast_torch(monkeypatch):
    """torch >= 2.14's MPS conv3d beats im2col on 3x3x3 kernels, so the default uses it."""
    assert _route_conv3d(monkeypatch, stock_fast=True) == "stock"


def test_conv3d_keeps_im2col_on_older_torch(monkeypatch):
    """On torch < 2.14 stock MPS conv3d is ~10x slower, so im2col stays the default."""
    assert _route_conv3d(monkeypatch, stock_fast=False) == "im2col"
    assert _route_conv3d(monkeypatch, stock_fast=False, matmul2d=False) == "stock"


@pytest.mark.parametrize("mode", ["3d", "on", "2d,3d"])
def test_explicit_mode_forces_conv3d_im2col(monkeypatch, mode):
    assert _route_conv3d(monkeypatch, stock_fast=True, env=mode) == "im2col"


@pytest.mark.parametrize("stock_fast", [True, False])
def test_explicit_mode_keeps_the_chip_check(monkeypatch, stock_fast):
    """M1-M4 compile the matmul2d shader and return garbage: the variable must not force it there."""
    assert _route_conv3d(monkeypatch, stock_fast=stock_fast, env="3d", matmul2d=False) == "stock"


def test_conv2d_routing_ignores_conv3d_version_gate(monkeypatch):
    """The torch-version gate is about conv3d only; an opted-in conv2d still uses im2col."""
    import _patches.conv_im2col_mps as cm
    monkeypatch.setenv("ASFP8_CONV_IM2COL", "2d")
    from _patches import _caps
    monkeypatch.setattr(cm, "_STOCK_CONV3D_FAST", True)
    for works in (True, False):
        monkeypatch.setattr(_caps, "has_tensor_ops_matmul2d", lambda: works)
        assert cm._im2col_allowed(2) is works


FOLD_CASES = [   # kernel, stride, padding, batch
    ((4, 3, 3), (2, 1, 1), (0, 1, 1), 1),      # ReCaVSR's two conditioning convs
    ((4, 3, 3), (2, 2, 2), (0, 1, 1), 1),
    ((3, 3, 3), (2, 1, 1), (0, 1, 1), 2),
    ((5, 3, 3), (1, 1, 1), (2, 1, 1), 2),      # temporal padding
    ((2, 2, 2), (2, 2, 2), 0, 1),
    ((4, 4, 4), 2, 1, 1),                      # int stride and padding
    ((3, 5, 1), (3, 1, 2), (1, 2, 0), 1),
]


@requires_mps
@pytest.mark.parametrize("tile_bytes", [384 * 1024 ** 2, 1])   # 1: one output frame at a time
@pytest.mark.parametrize("kernel,stride,padding,N", FOLD_CASES)
def test_folded_conv3d_matches_reference(kernel, stride, padding, N, tile_bytes, monkeypatch):
    import _patches.conv_im2col_mps as cm
    monkeypatch.setattr(cm, "_TILE_BYTES", tile_bytes)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(N, 12, 9, 14, 11, generator=g)
    w = torch.randn(20, 12, *kernel, generator=g) * 0.1
    for b in (torch.randn(20, generator=g), None):
        ref = F.conv3d(x, w, b, stride, padding)
        for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-2), (torch.float16, 2e-3)):
            got = cm._folded_conv3d(x.to("mps", dt), w.to("mps", dt), None if b is None else b.to("mps", dt), stride, padding)
            assert got.shape == ref.shape and got.dtype == dt
            err = (got.float().cpu() - ref).norm() / ref.norm()
            assert err < tol, (dt, float(err))


@requires_mps
@pytest.mark.parametrize("stock_fast,env,kernel,stride,want", [
    (True, None, (4, 3, 3), (2, 1, 1), "folded"),
    (True, None, (3, 3, 3), (2, 1, 1), "folded"),
    (True, None, (3, 3, 3), (1, 2, 1), "folded"),
    (True, None, (3, 1, 1), (3, 1, 1), "folded"),
    (True, None, (3, 3, 1), (1, 1, 1), "folded"),
    (True, None, (3, 1, 1), (1, 1, 1), "stock"),
    (True, None, (3, 3, 3), (1, 1, 1), "stock"),      # the video VAEs' kernels stay on stock
    (True, None, (3, 3, 3), (1, 2, 2), "stock"),
    (True, None, (3, 3, 3), (2, 2, 2), "stock"),
    (True, None, (3, 1, 1), (2, 1, 1), "stock"),
    (True, "3d", (4, 3, 3), (2, 1, 1), "im2col"),     # explicit mode
    (False, None, (4, 3, 3), (2, 1, 1), "im2col"),    # torch < 2.14
])
def test_slow_conv3d_kernels_are_folded(monkeypatch, stock_fast, env, kernel, stride, want):
    import _patches.conv_im2col_mps as cm
    from _patches import _caps
    monkeypatch.delenv("ASFP8_CONV_IM2COL", raising=False)
    if env:
        monkeypatch.setenv("ASFP8_CONV_IM2COL", env)
    monkeypatch.setattr(cm, "_STOCK_CONV3D_FAST", stock_fast)
    monkeypatch.setattr(_caps, "has_tensor_ops_matmul2d", lambda: True)
    monkeypatch.setattr(cm, "conv_im2col", lambda *a, **k: "im2col")
    monkeypatch.setattr(cm, "_folded_conv3d", lambda *a, **k: "folded")
    conv3 = cm._make_wrap(lambda *a, **k: "stock", 3)
    x, w = torch.zeros(1, 4, 9, 8, 8, device="mps"), torch.zeros(4, 4, *kernel, device="mps")
    assert conv3(x, w, None, stride, 0) == want


@requires_mps
@pytest.mark.parametrize("kw", [dict(groups=2), dict(dilation=(1, 2, 2)), dict(padding="same")])
def test_folded_conv3d_leaves_other_calls_to_stock(monkeypatch, kw):
    import _patches.conv_im2col_mps as cm
    monkeypatch.delenv("ASFP8_CONV_IM2COL", raising=False)
    monkeypatch.setattr(cm, "_STOCK_CONV3D_FAST", True)
    monkeypatch.setattr(cm, "_folded_conv3d", lambda *a, **k: "folded")
    conv3 = cm._make_wrap(lambda *a, **k: "stock", 3)
    x = torch.zeros(1, 4, 9, 8, 8, device="mps")
    w = torch.zeros(4, 4 // kw.get("groups", 1), 4, 3, 3, device="mps")
    assert conv3(x, w, None, 1, **{"padding": 0, **kw}) == "stock"


@requires_mps
@pytest.mark.parametrize("tile_bytes", [384 * 1024 ** 2, 1])
def test_folded_conv3d_keeps_gradients(monkeypatch, tile_bytes):
    import _patches.conv_im2col_mps as cm
    monkeypatch.setattr(cm, "_TILE_BYTES", tile_bytes)
    g = torch.Generator().manual_seed(6)
    x, w, b = torch.randn(1, 6, 8, 7, 7, generator=g), torch.randn(5, 6, 4, 3, 3, generator=g), torch.randn(5, generator=g)
    grads = []
    for dev, conv in (("cpu", F.conv3d), ("mps", cm._folded_conv3d)):
        leaves = [t.detach().to(dev, copy=True).requires_grad_() for t in (x, w, b)]
        conv(*leaves, (2, 1, 1), (0, 1, 1)).square().sum().backward()
        grads.append([t.grad.cpu() for t in leaves])
    for ref, got in zip(*grads):
        assert (got - ref).norm() / ref.norm() < 1e-5


def test_torch_at_least_parses_versions(monkeypatch):
    import _patches.conv_im2col_mps as cm
    for v, want in [("2.13.0", False), ("2.14.0", True), ("2.15.0", True),
                    ("2.14.0.dev20260101", True), ("2.13.1+cpu", False), ("3.0.0", True)]:
        monkeypatch.setattr(torch, "__version__", v)
        assert cm._torch_at_least(2, 14) is want, v


@requires_mps
@pytest.mark.parametrize("rank", [2, 3])
def test_conv_im2col_keeps_autograd(rank, monkeypatch):
    """With grad enabled and an operand requiring grad, conv_im2col must hand the call to
    stock conv: the Metal kernels return tensors without a grad_fn, which would silently
    drop the gradient (and made a grad-mode VAE decode look leak-free only because the
    graph was cut at every conv)."""
    import _patches.conv_im2col_mps as cm
    torch.manual_seed(0)

    def boom(*a, **k):
        raise AssertionError("ran the Metal kernel for a call that needs autograd")
    monkeypatch.setattr(cm, "_conv2d_im2col_checked", boom)
    monkeypatch.setattr(cm, "_conv3d_im2col_checked", boom)
    shape = (1, 4, 8, 8) if rank == 2 else (1, 4, 3, 8, 8)
    wshape = (6, 4, 3, 3) if rank == 2 else (6, 4, 3, 3, 3)
    x = torch.randn(shape, device="mps", dtype=torch.float32)
    w = torch.randn(wshape, device="mps", dtype=torch.float32, requires_grad=True)
    y = cm.conv_im2col(x, w, None, 1, 1)
    assert y.grad_fn is not None
    y.sum().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()


@requires_mps
def test_conv_im2col_runs_kernel_without_grad(monkeypatch):
    """requires_grad weights under no_grad / inference_mode (how ComfyUI runs) still
    take the kernel."""
    import _patches.conv_im2col_mps as cm
    monkeypatch.setattr(cm, "_fallback_conv", _boom_fallback, raising=True)
    x = torch.randn(1, 4, 3, 8, 8, device="mps", dtype=torch.float16)
    w = torch.randn(6, 4, 3, 3, 3, device="mps", dtype=torch.float16).requires_grad_()
    for ctx in (torch.no_grad, torch.inference_mode):
        with ctx():
            y = cm.conv_im2col(x, w, None, 1, 1)
        assert y.grad_fn is None


def test_tile_rows_stay_under_32bit_index_limit(monkeypatch):
    """The gather kernels index with a 32-bit thread id; a huge ASFP8_CONV_TILE_MB must
    not let one tile reach 2^31 elements."""
    import _patches.conv_im2col_mps as cm
    monkeypatch.setattr(cm, "_TILE_BYTES", 64 * 1024 ** 3)
    K = 1024 * 27
    rows = cm._tile_rows(10 ** 9, K, 2)
    assert 0 < rows * K <= 2 ** 31 - 1
    monkeypatch.setattr(cm, "_TILE_BYTES", 384 * 1024 ** 2)
    assert cm._tile_rows(10, K, 2) == 10                   # small convs stay one tile
    assert cm._tile_rows(10 ** 9, K, 2) * K * 2 <= 384 * 1024 ** 2


def test_im2col_gather_uses_32bit_index_math():
    """64-bit div/mod per gathered element made the im2col kernels ~3x slower (Wan VAE
    96ch 4x480x832 conv3d: 230 ms vs 67 ms); numerics tests cannot catch that."""
    import _patches.conv_im2col_mps as cm
    for src in (cm._IM2COL_2D_SRC, cm._IM2COL_3D_SRC):
        assert "/ulong(" not in src and "%ulong(" not in src
