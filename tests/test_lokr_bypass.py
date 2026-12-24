"""Tests for bypass-mode LoKr LoRAs (lora_bypass_mps): w1 applied to the input, w2 added in place.
Each compares against float32 and against ComfyUI's own LoKrAdapter.h."""
import gc
import os
import sys

import pytest
import torch

from conftest import requires_mps

COMFY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
pytestmark = requires_mps


@pytest.fixture(scope="module")
def LB():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        import comfy.weight_adapter.bypass  # noqa: F401
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")
    from _patches import lora_bypass_mps as LB
    LB.install()
    if not LB._installed:
        pytest.skip("patch not installable here")
    return LB


def _err(a, ref):
    a, ref = a.detach().cpu().float(), ref.detach().cpu().float()
    return ((a - ref).norm() / ref.norm()).item()


def _setup(l=4, m=4, k=48, n=32, dtype=torch.bfloat16, lora_dtype=None, rank1=0, rank2=0, alpha=None, strength=0.8,
           shape=(2, 21), t2=None, dora=None):
    """(layer with the LoKr injected, x, float32 result, ComfyUI's result, calls of the adapter's h, hook)"""
    from comfy.weight_adapter.bypass import BypassForwardHook
    from comfy.weight_adapter.lokr import LoKrAdapter
    g = torch.Generator().manual_seed(3)
    r = lambda *s: torch.randn(*s, generator=g)
    w1, w1_a, w1_b = (None, r(l, rank1), r(rank1, m) * 0.5) if rank1 else (r(l, m), None, None)
    w2, w2_a, w2_b = (None, r(k, rank2) * 0.1, r(rank2, n)) if rank2 else (r(k, n) * 0.1, None, None)
    weights = [w1, w2, alpha, w1_a, w1_b, w2_a, w2_b, t2, dora]
    weights = tuple(t.to("mps", lora_dtype or dtype) if isinstance(t, torch.Tensor) else t for t in weights)
    lin = torch.nn.Linear(m * n, l * k, bias=False).to("mps", dtype)
    x = r(*shape, m * n).to("mps", dtype)
    adapter = LoKrAdapter(set(), weights)
    hook = BypassForwardHook(lin, adapter, multiplier=strength)
    with torch.no_grad():
        base = lin(x)
        f = [None if t is None or not isinstance(t, torch.Tensor) else t.float() for t in weights]
        scale = strength
        if alpha is not None and (rank1 or rank2):
            scale *= alpha / (rank1 or rank2)
        a, b = f[0] if f[0] is not None else f[3] @ f[4], f[1] if f[1] is not None else f[5] @ f[6]
        ref = base.float() + scale * (x.float() @ torch.kron(a.contiguous(), b.contiguous()).T)
        stock = base + adapter.h(x, base)
    calls, real = [], adapter.h
    adapter.h = lambda *args: calls.append(1) or real(*args)
    hook.inject()
    adapter.weights = weights                # the file's dtype, as on an int8 layer
    return lin, x, ref, stock, calls, hook


@pytest.mark.parametrize("kw", [
    {}, {"l": 2, "m": 2}, {"l": 8, "m": 8, "n": 4}, {"l": 16, "m": 16}, {"l": 8, "m": 4}, {"l": 3, "m": 12}, {"l": 1, "m": 1},
    {"alpha": 2.0}, {"rank2": 6, "alpha": 3.0}, {"rank1": 2, "alpha": 3.0}, {"rank1": 2, "rank2": 6, "alpha": 3.0},
    {"rank2": 6}, {"shape": (1, 1)}, {"shape": (5,)}, {"shape": (2, 3, 7)}, {"strength": -0.4}, {"strength": 0.0},
    {"dtype": torch.float16}, {"dtype": torch.float32}, {"lora_dtype": torch.float32}, {"lora_dtype": torch.float16, "rank2": 6, "alpha": 3.0},
], ids=str)
def test_lokr_matches_float32_at_least_as_well_as_stock(LB, kw):
    lin, x, ref, stock, calls, hook = _setup(**kw)
    before = x.clone()
    try:
        with torch.no_grad():
            got = lin(x)
            again = lin(x)
    finally:
        hook.eject()
    assert not calls, "took ComfyUI's path"
    assert got.shape == stock.shape and got.dtype == stock.dtype and torch.equal(got, again) and torch.equal(x, before)
    assert _err(got, ref) <= _err(stock, ref) * 1.1 + 1e-6


def test_lokr_on_views_of_a_larger_tensor(LB):
    """An input that starts at an odd offset or isn't contiguous."""
    lin, x, _, _, calls, hook = _setup()
    big = torch.zeros(2, 21, 2 * 128 + 1, device="mps", dtype=x.dtype)
    big[..., 1:129] = x
    flat = torch.zeros(x.numel() + 1, device="mps", dtype=x.dtype)
    flat[1:] = x.reshape(-1)
    try:
        with torch.no_grad():
            want = lin(x)
            assert torch.equal(lin(big[..., 1:129]), want)
            assert torch.equal(lin(flat[1:].view_as(x)), want)
    finally:
        hook.eject()
    assert not calls


@pytest.mark.parametrize("kw", [{"n": 30}, {"l": 32, "m": 32}, {"l": 12, "m": 4}, {"dora": torch.ones(192, 1)}], ids=["n not a multiple of 4", "large w1", "tall w1", "dora"])
def test_other_lokrs_keep_comfyuis_path(LB, kw):
    lin, x, _, stock, calls, hook = _setup(**kw)
    try:
        with torch.no_grad():
            got = lin(x)
    finally:
        hook.eject()
    assert calls == [1] and torch.equal(got, stock)


def test_input_with_gradients_keeps_comfyuis_path(LB):
    """The shader has no backward pass."""
    lin, x, _, stock, calls, hook = _setup()
    try:
        x.requires_grad_(True)
        got = lin(x)
        got.float().sum().backward()
    finally:
        hook.eject()
    assert calls == [1] and torch.equal(got.detach(), stock) and x.grad is not None


def test_failing_shader_falls_back_and_stays_off(LB, monkeypatch):
    from _patches import _caps
    lin, x, _, stock, calls, hook = _setup()
    assert LB._mix_ready()
    monkeypatch.setitem(_caps._kernel_ready, "lokr_mix", True)
    tries = []

    def broken(*a):
        tries.append(1)
        raise RuntimeError("test")
    monkeypatch.setattr(LB, "_mix", broken)
    try:
        with torch.no_grad():
            assert torch.equal(lin(x), stock) and torch.equal(lin(x), stock)
    finally:
        hook.eject()
    assert calls == [1, 1] and tries == [1]


def test_casts_are_kept_between_steps_and_freed_with_the_lora(LB):
    before = set(LB._cast_cache)
    lin, x, _, _, _, hook = _setup(lora_dtype=torch.float32)
    try:
        with torch.no_grad():
            lin(x)
            new = set(LB._cast_cache) - before
            ptr = {u: LB._cast_cache[u][2].data_ptr() for u in new}
            lin(x)
            assert len(new) == 1 and {u: LB._cast_cache[u][2].data_ptr() for u in new} == ptr
    finally:
        hook.eject()
    del hook, lin
    gc.collect()
    assert not new & set(LB._cast_cache)
    before = set(LB._cast_cache)
    lin, x, _, _, _, hook = _setup()                # already in the compute dtype: nothing to keep
    with torch.no_grad():
        lin(x)
    hook.eject()
    assert set(LB._cast_cache) == before


def test_stacked_lokrs_add_up(LB):
    from comfy.weight_adapter.bypass import BypassForwardHook
    from comfy.weight_adapter.lokr import LoKrAdapter
    lin, x, ref, _, calls, hook = _setup()
    w1, w2 = hook.adapter.weights[:2]
    second = BypassForwardHook(lin, LoKrAdapter(set(), (w1 * 0.5, w2, None, None, None, None, None, None, None)), multiplier=1.0)
    second.inject()
    try:
        with torch.no_grad():
            got = lin(x)
    finally:
        second.eject()
        hook.eject()
    want = ref + 0.5 * (x.float() @ torch.kron(w1.float(), w2.float()).T)
    assert not calls and _err(got, want) < 0.01


def test_known_upstream_version(LB):
    from comfy.weight_adapter.lokr import LoKrAdapter
    from _patches import _upstream
    assert _upstream.fingerprint(LoKrAdapter.h) in _upstream.KNOWN["comfy.weight_adapter.lokr:LoKrAdapter.h"]
