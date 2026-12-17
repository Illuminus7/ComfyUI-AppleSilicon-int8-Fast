"""Tests for the VAE slice_attention fix: slices stay below MPSGraph's INT_MAX element limit,
uneven slice counts still slice, and an INT_MAX error shrinks the slices instead of failing."""
import importlib
import os
import sys

import pytest
import torch

from conftest import requires_mps

COMFY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


@pytest.fixture(scope="module")
def V():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        dm = importlib.import_module("comfy.ldm.modules.diffusionmodules.model")
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")
    from _patches import vae_slice_attn_mps as V
    if V._orig_slice_attention is None:
        V._orig_slice_attention = dm.slice_attention
    return V


def _qkv(B, n, C, device="mps", seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, n, C, generator=g)
    k = torch.randn(B, C, n, generator=g)
    v = torch.randn(B, C, n, generator=g)
    return q.to(device), k.to(device), v.to(device)


def _ref(q, k, v):
    s = torch.softmax(q.cpu().double() @ k.cpu().double() * q.shape[-1] ** -0.5, dim=2)
    return (v.cpu().double() @ s.transpose(1, 2)).float()


@requires_mps
@pytest.mark.parametrize("cap_bytes", [1 << 30, 64 * 1000 * 4, 3000])
def test_slices_match_full_attention(V, monkeypatch, cap_bytes):
    """Any slice cap gives the same attention, including q lengths no slice count divides."""
    import comfy.model_management as mm
    monkeypatch.setattr(mm, "get_free_memory", lambda *a, **k: 1 << 40)
    monkeypatch.setattr(V, "_MAX_SLICE_BYTES", cap_bytes)
    q, k, v = _qkv(2, 1000, 64)
    sizes = []
    real_bmm = torch.bmm
    # the score bmm is q slice [B, rows, C] @ k; the other is v [B, C, n] @ probabilities
    monkeypatch.setattr(torch, "bmm", lambda a, b: (sizes.append(a.shape[1]) if a.shape[2] == 64 else None) or real_bmm(a, b))
    out = V._slice_attention_mps(q, k, v)
    monkeypatch.setattr(torch, "bmm", real_bmm)
    assert torch.allclose(out.cpu(), _ref(q, k, v), atol=1e-4, rtol=1e-4)
    assert sum(sizes) == 1000
    if cap_bytes < 2 * 1000 * 1000 * 4:
        assert len(sizes) > 1


@requires_mps
def test_int_max_error_shrinks_slices(V, monkeypatch):
    """MPSGraph's INT_MAX refusal is not an OOM; it must retry with smaller slices, not raise."""
    import comfy.model_management as mm
    monkeypatch.setattr(mm, "get_free_memory", lambda *a, **k: 1 << 40)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda *a, **k: None)
    q, k, v = _qkv(1, 512, 32, seed=1)
    real_bmm = torch.bmm
    seen = []

    def bmm(a, b):
        if a.shape[2] == 32:                     # the score bmm (q slice [B, rows, C] @ k)
            seen.append(a.shape[1])
            if a.shape[1] > 128:
                raise RuntimeError("MPSGraph does not support tensor dims larger than INT_MAX")
        return real_bmm(a, b)

    monkeypatch.setattr(torch, "bmm", bmm)
    out = V._slice_attention_mps(q, k, v)
    monkeypatch.setattr(torch, "bmm", real_bmm)
    assert seen[0] == 512 and max(seen[-4:]) <= 128
    assert torch.allclose(out.cpu(), _ref(q, k, v), atol=1e-4, rtol=1e-4)


@requires_mps
def test_other_errors_still_raise(V, monkeypatch):
    import comfy.model_management as mm
    monkeypatch.setattr(mm, "get_free_memory", lambda *a, **k: 1 << 40)
    monkeypatch.setattr(torch, "bmm", lambda a, b: (_ for _ in ()).throw(RuntimeError("something else")))
    with pytest.raises(RuntimeError, match="something else"):
        V._slice_attention_mps(*_qkv(1, 64, 32))


def test_cpu_inputs_use_comfyui(V, monkeypatch):
    calls = []
    monkeypatch.setattr(V, "_orig_slice_attention", lambda q, k, v: calls.append(1) or "orig")
    assert V._slice_attention_mps(*_qkv(1, 16, 8, device="cpu")) == "orig" and calls == [1]


def test_cap_keeps_each_slice_below_int_max(V):
    """At 2048x2048 (65536 VAE tokens) every slice's score tensor stays far below INT_MAX."""
    n, elem = 65536, 2
    max_elems = V._MAX_SLICE_BYTES // elem
    steps = -(-n * n // max_elems)
    rows = -(-n // steps) // 128 * 128
    assert rows * n < 2 ** 31 - 1 and rows * n * elem <= V._MAX_SLICE_BYTES
