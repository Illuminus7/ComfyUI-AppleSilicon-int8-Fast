"""Tests for the 1.4.0 kernels: the small-M int8 GEMM paths, the rotq widths, the fused
activation / norm / gating -> int8 kernels, the register-softmax attention kernels and their
length crossover, and the fallback that keeps a failing fused path from ending a run."""
import importlib
import os
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from conftest import requires_mps

from _patches import _caps
from _patches import attention_mps as A
from _patches import int8_linear_kernel_mps as I

COMFY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_MEMO = ("int8", "int8_act", "int8_fused", "krea2", "krea2_q", "minimax_h3", "minimax_h3_q",
         "attention_d128", "attention_i8_d128")


@pytest.fixture(autouse=True)
def _clear_memo():
    """kernel_ready memoises per process; each test starts from a clean slate."""
    saved = {k: _caps._kernel_ready.pop(k, None) for k in _MEMO}
    yield
    for k in _MEMO:
        _caps._kernel_ready.pop(k, None)
        if saved[k] is not None:
            _caps._kernel_ready[k] = saved[k]


@pytest.fixture(scope="module")
def comfy():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        importlib.import_module("comfy.ldm.krea2.model")
        importlib.import_module("comfy.ldm.minimax.model")
        import comfy.ops  # noqa: F401
        import comfy.quant_ops  # noqa: F401
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")


def _err(a, ref):
    a, ref = a.cpu().float(), ref.cpu().float()
    return ((a - ref).norm() / ref.norm()).item()


def _rot_ref(x):
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
    return _rotate_activation(x.float(), _build_hadamard(256, dtype=torch.float32), 256)


# --- int8 GEMM / rotq -----------------------------------------------------------------------

@requires_mps
@pytest.mark.parametrize("M", [1, 16, 40, 140, 192, 200])
@pytest.mark.parametrize("per_channel, bias", [(False, False), (True, True)])
def test_every_gemm_path_matches_float(M, per_channel, bias):
    """GEMV (M=1), the thin tiles (16, 40, 140/192) and the full + edge tiles (200) all give the
    float result on the rotated activation; N=200 leaves a partial column tile everywhere."""
    assert I._verify()
    g = torch.Generator().manual_seed(M)
    K, N = 1024, 200
    x = torch.randn(M, K, generator=g).to(torch.bfloat16)
    w = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
    ws = torch.rand(N if per_channel else 1, generator=g) * 0.01 + 0.001
    b = torch.randn(N, generator=g).to(torch.bfloat16) if bias else None
    ref = _rot_ref(x) @ (w.float() * ws.reshape(-1, 1)).t() + (b.float() if bias else 0)
    out = I._int8_linear_kernel(x.to("mps"), w.to("mps"), ws.to("mps"), b.to("mps") if bias else None, True)
    assert out.shape == (M, N) and _err(out, ref) < 0.02


@requires_mps
@pytest.mark.parametrize("K", [512, 1024, 2048, 6144])
@pytest.mark.parametrize("rotate", [True, False])
def test_rotq_widths_quantize_like_a_float_reference(K, rotate):
    """rotq1 (K < 1024), rotq4 and rotq8: per-row scale = amax / 127 of the (rotated) row, and the
    int8 values off a float reference by at most one level, rarely (summation order only)."""
    assert I._verify()
    x = torch.randn(33, K, generator=torch.Generator().manual_seed(K)).to(torch.bfloat16)
    v = _rot_ref(x) if rotate else x.float()
    s_ref = (v.abs().amax(1) / 127).clamp_min(1e-30)
    q_ref = (v / s_ref[:, None]).round().clamp(-127, 127).to(torch.int32)
    q, s = I._quantize_activation(x.to("mps"), rotate)
    dq = (q.cpu().int() - q_ref).abs()
    assert dq.max().item() <= 1 and (dq > 0).float().mean().item() < 1e-3
    assert torch.allclose(s.cpu(), s_ref, rtol=1e-5)


@requires_mps
def test_fused_activation_quantize_passes_its_self_check():
    assert I._verify() and I._verify_act()


@requires_mps
@pytest.mark.parametrize("act", ["gelu_tanh", "swiglu"])
def test_fused_activation_quantize_matches_eager_then_rotq(act):
    """The linear_input_act fast path: its int8 input equals rotq of the activation computed in
    fp32 and rounded once, to within one level where that bf16 rounding differs."""
    assert I._verify()
    K = 2560
    x = (torch.randn(20, 2 * K, generator=torch.Generator().manual_seed(9)) * 2).to(torch.bfloat16)
    inp = x[:, :K] if act == "gelu_tanh" else x
    want = (F.gelu(x[:, :K].float(), approximate="tanh") if act == "gelu_tanh"
            else F.silu(x[:, :K].float()) * x[:, K:].float()).to(torch.bfloat16).to("mps")
    _, q, s = I._fused_act_rotq(inp.contiguous().to("mps"), act, True, False)
    qr, sr = I._quantize_activation(want, True)
    dq = (q.int() - qr.int()).abs()
    assert dq.max().item() <= 1 and (dq > 0).float().mean().item() < 0.1
    assert ((s - sr).abs() / sr).max().item() < 0.02


def test_fused_failure_latches_the_fused_paths_off(capsys):
    assert I.fused_ok()
    I.fused_failed("a test", RuntimeError("boom"))
    I.fused_failed("a test", RuntimeError("boom again"))
    assert not I.fused_ok()
    assert capsys.readouterr().out.count("fused int8 path failed") == 1
    assert I.direct_int8_target(torch.zeros(1), object()) is None


# --- Krea2 ----------------------------------------------------------------------------------

def _krea2():
    from _patches import krea2_mps as K
    import comfy.ldm.krea2.model as km
    for c in (km.RMSNorm, km.SwiGLU, km.Attention, km.SingleStreamBlock, km.LastLayer):
        K._orig.setdefault(c.__name__, c.forward)
    return K, km


@requires_mps
@pytest.mark.parametrize("D", [256, 2560, 16384])
@pytest.mark.parametrize("rot", [True, False])
def test_krea2_q_kernels_are_bit_exact_with_rotq(comfy, D, rot):
    """norm_mod_q / silu_mul_q / sigmoid_mul_q quantize exactly like rotq on their own output,
    with or without writing it out, and that output is the plain kernel's."""
    K, km = _krea2()
    assert K._verify() and I._verify()
    assert _caps._kernel_ready.get("krea2_q") is not False
    g = torch.Generator().manual_seed(D)
    a, b = ((torch.randn(1, 21, D, generator=g) * 2).to("mps", torch.bfloat16) for _ in range(2))
    sc, sh = ((torch.randn(1, 1, D, generator=g) * 0.1).to("mps", torch.bfloat16) for _ in range(2))
    norm = types.SimpleNamespace(scale=torch.randn(D, generator=g) * 0.1, eps=1e-6)
    out, (_, q, s) = K._norm_mod_q_run(a, norm, sc, sh, rot)
    cases = [(out, q, s, K._norm_mod(a, norm, sc, sh), 0.01)]
    for fn, plain in ((K._silu_mul_q, K._silu_mul(a, b)), (K._sigmoid_mul_q, K._sigmoid_mul(a, b))):
        o, q, s = fn(a, b, rot, True)
        _, q2, s2 = fn(a, b, rot, False)
        assert torch.equal(q, q2) and torch.equal(s, s2)
        cases.append((o, q, s, plain, 0.0))
    for o, q, s, plain, tol in cases:
        assert _err(o, plain) <= tol
        qr, sr = I._quantize_activation(o.reshape(-1, D).contiguous(), rot)
        assert torch.equal(q, qr) and torch.equal(s, sr)


@requires_mps
def test_krea2_swiglu_falls_back_when_the_fused_kernel_fails(comfy, monkeypatch, capsys):
    """A failing fused kernel in the SwiGLU's direct int8 path returns the stock result and turns
    the fused paths off, instead of ending the run."""
    K, km = _krea2()
    import comfy.ops
    assert _caps.kernel_ready("krea2", K._verify)   # memoised, so the broken kernel below isn't re-checked
    torch.manual_seed(0)
    mlp = km.SwiGLU(384, 2, False, operations=comfy.ops.disable_weight_init)   # hidden 512: a multiple of 256
    for p in mlp.parameters():
        p.data.normal_(0, 0.05)
    mlp = mlp.to("mps", torch.bfloat16)
    x = torch.randn(1, 30, 384, device="mps", dtype=torch.bfloat16)
    monkeypatch.setattr(K, "direct_int8_target", lambda *a: (None, True))
    monkeypatch.setattr(K, "_silu_mul_q", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kernel died")))
    with torch.inference_mode():
        got = K._swiglu_forward(mlp, x)
        want = K._orig["SwiGLU"](mlp, x)
    assert _err(got, want) < 0.01
    assert not I.fused_ok() and "Krea2 SwiGLU" in capsys.readouterr().out


@requires_mps
def test_krea2_norm_mod_q_falls_back_when_the_fused_kernel_fails(comfy, monkeypatch):
    K, _ = _krea2()
    assert K._verify()
    monkeypatch.setattr(K, "quant_target", lambda *a: True)
    monkeypatch.setattr(K, "_norm_mod_q_run", lambda *a: (_ for _ in ()).throw(RuntimeError("kernel died")))
    x = torch.randn(1, 9, 512, device="mps", dtype=torch.bfloat16)
    norm = types.SimpleNamespace(scale=torch.zeros(512), eps=1e-6)
    out, quantized = K._norm_mod_q(x, norm, None, None, object())
    assert quantized is None and torch.equal(out, K._norm_mod(x, norm)) and not I.fused_ok()


# --- MiniMax H3 -------------------------------------------------------------------------------

def _h3():
    from _patches import minimax_h3_mps as H
    import comfy.ldm.minimax.model as hm
    import comfy.ops
    import comfy.quant_ops
    H._orig.setdefault("rms_rope_split_half_", comfy.quant_ops.ck.rms_rope_split_half_)
    H._orig.setdefault("_mod_scale_shift", hm._mod_scale_shift)
    H._orig.setdefault("swiglu", comfy.ops.INPUT_ACT_EAGER["swiglu"])
    H._orig.setdefault("MLP", hm.MLP.forward)
    return H, hm


@requires_mps
def test_h3_swiglu_q_passes_its_bit_exact_self_check(comfy):
    """_verify_q covers the 8- and 16-simdgroup single-pass kernels and the rowq path above 16384."""
    H, _ = _h3()
    assert I._verify() and H._verify()
    assert _caps._kernel_ready.get("minimax_h3_q") is not False


@requires_mps
def test_h3_mlp_falls_back_when_the_fused_kernel_fails(comfy, monkeypatch, capsys):
    H, hm = _h3()
    import comfy.ops
    assert _caps.kernel_ready("minimax_h3", H._verify)   # memoised, as above
    torch.manual_seed(0)
    mlp = hm.MLP(256, 512, operations=comfy.ops.disable_weight_init)
    for p in mlp.parameters():
        p.data.normal_(0, 0.05)
    mlp = mlp.to("mps", torch.bfloat16)
    x = torch.randn(40, 256, device="mps", dtype=torch.bfloat16)
    monkeypatch.setattr(H, "direct_int8_target", lambda *a: (None, True))
    monkeypatch.setattr(H, "_swiglu_q_run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kernel died")))
    with torch.inference_mode():
        got = H._mlp_forward(mlp, x)
        want = H._orig["MLP"](mlp, x)
    assert _err(got, want) < 0.01
    assert not I.fused_ok() and "MiniMax H3 MLP" in capsys.readouterr().out


# --- attention --------------------------------------------------------------------------------

def _attn_ref(q, k, v):
    gqa = q.shape[1] // k.shape[1]
    kr, vr = (t.float().repeat_interleave(gqa, 1) for t in (k, v))
    return (torch.softmax(q.float() @ kr.transpose(-1, -2) * q.shape[-1] ** -0.5, -1) @ vr).transpose(1, 2)


@requires_mps
@pytest.mark.parametrize("Lq, Lk", [(300, 1000), (33, 129), (256, 128)])
def test_register_softmax_attention_kernels_match_softmax(Lq, Lk):
    """The D=128 register-softmax kernels (bf16 and int8 QK^T) pass their self-checks, are the
    ones selected, and match float attention with GQA, ragged q tiles and a ragged k tail."""
    assert A._verify(128) and A._verify_i8(128)
    assert hasattr(A._libs_i8[128], "k_mean_p1_bf16"), "int8 attention fell back to the generic shader"
    g = torch.Generator().manual_seed(Lq + Lk)
    q = torch.randn(1, 8, Lq, 128, generator=g).to("mps", torch.bfloat16)
    k = (torch.randn(1, 2, Lk, 128, generator=g) + 1.0).to("mps", torch.bfloat16)
    v = torch.randn(1, Lk, 2 * 128, generator=g).to("mps", torch.bfloat16).unflatten(-1, (2, 128)).transpose(1, 2)
    ref = _attn_ref(q, k, v)
    assert _err(A._flash_bf16(q, k, v, 128 ** -0.5), ref) < 0.01
    assert _err(A._flash_i8(q, k, v, 128 ** -0.5), ref) < 0.02


@requires_mps
@pytest.mark.parametrize("D", [32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attention_kernels_are_right_on_every_call(D, dtype):
    """The same large input 40 times: the D=64 kernel used to clear its "rescale" flag before the
    barrier that orders it, so about half of such calls had a few rows off by a large factor
    (stray blocks in videos decoded with the MiniMax H3 VAE)."""
    assert A._verify(D)
    g = torch.Generator().manual_seed(1)
    H = 2048 // D
    q, k, v = (torch.randn(4, H, 1797, D, generator=g).to("mps", dtype) for _ in range(3))
    q, k = q * 2, k * 2   # peaked scores: the running maximum moves often
    ref = _attn_ref(q, k, v)
    errs = torch.stack([(A._flash_bf16(q, k, v, D ** -0.5).float() - ref).abs().amax() for _ in range(40)])
    assert errs.max().item() < 0.05 * ref.abs().max().item()


@requires_mps
def test_parallel_k_mean_matches_torch():
    """The 2-stage k-mean the int8 kernel centres K with (used from Lk >= 256)."""
    assert A._verify_i8(128)
    lib = A._libs_i8[128]
    k = torch.randn(2, 3, 1000, 128, generator=torch.Generator().manual_seed(4)).to("mps", torch.bfloat16)
    chunks = min(16, max(1, 1000 // 256))
    part = torch.empty(6, chunks, 128, device="mps")
    mk = torch.empty(2, 3, 128, device="mps")
    lib.k_mean_p1_bf16(k, part, [1000, 3, *k.stride()[:3]], chunks, threads=(6 * chunks * 256, 1, 1), group_size=(256, 1, 1))
    lib.k_mean_p2(part, mk, chunks, 1.0 / 1000, threads=(6 * 32, 1, 1), group_size=(32, 1, 1))
    assert torch.allclose(mk, k.float().mean(2), atol=1e-4)


@requires_mps
@pytest.mark.parametrize("L, want", [(64, "bf16"), (16403, "i8")])
def test_int8_attention_only_above_the_length_crossover(monkeypatch, L, want):
    calls = []
    monkeypatch.setattr(A, "_use_i8", True)
    monkeypatch.setattr(A, "_flash_i8", lambda *a: calls.append("i8"))
    monkeypatch.setattr(A, "_flash_bf16", lambda *a: calls.append("bf16"))
    monkeypatch.setattr(A, "_cap_ready", lambda *a: True)
    q = torch.empty(1, 48, L, 128, device="mps", dtype=torch.bfloat16)
    k = torch.empty(1, 12, L, 128, device="mps", dtype=torch.bfloat16)
    A._flash(q, k, k, 1.0)
    assert calls == [want]
