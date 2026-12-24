"""ComfyUI's Train LoRA node runs the model with autograd. The shaders have no backward pass, so every
replaced function that training can reach has to hand over to the stock one, with the same gradients."""
import os
import sys

import pytest
import torch

from conftest import requires_mps

COMFY = os.environ.get("ASFP8_COMFY_PATH") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BF = torch.bfloat16


@pytest.fixture(scope="module")
def mm():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        import comfy.model_management
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")
    return comfy.model_management


def _r(*shape, seed=0, dtype=BF):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to("mps", dtype)


def _grads(fn, *inputs):
    leaves = [t.detach().clone().requires_grad_(True) for t in inputs]
    out = fn(*[t * 1 for t in leaves])       # not leaves: some of these write in place
    out = out if isinstance(out, torch.Tensor) else torch.cat([o.flatten() for o in out])
    (out.float() * _r(*out.shape, seed=9, dtype=torch.float32)).sum().backward()
    return [out.detach().float().cpu()] + [t.grad.float().cpu() for t in leaves]


def _same(got, ref):
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        assert torch.equal(g, r)


def test_training_helper(mm, monkeypatch):
    from _patches._common import training
    x, p = torch.ones(2), torch.ones(2, requires_grad=True)
    monkeypatch.setattr(mm, "in_training", False)
    assert not training(x, None, 1.0) and training(x, p)
    with torch.no_grad():
        assert not training(p)
    with torch.inference_mode():
        assert not training(p)
    monkeypatch.setattr(mm, "in_training", True)
    assert training() and training(x)


@requires_mps
@pytest.mark.parametrize("flag", [True, False])
def test_attention_keeps_its_gradients(mm, monkeypatch, flag):
    from _patches import attention_mps as A
    monkeypatch.setattr(mm, "in_training", flag)
    stock = torch.nn.functional.scaled_dot_product_attention
    stock = getattr(stock, "__wrapped__", stock)
    q, k, v = (_r(1, 4, 600, 64, seed=i) for i in range(3))
    _same(_grads(A._make_sdpa(stock), q, k, v), _grads(stock, q, k, v))


@requires_mps
def test_rms_norm_keeps_its_gradients(mm, monkeypatch):
    from _patches import fused_norm_mps as N
    monkeypatch.setattr(mm, "in_training", False)      # requires_grad alone is enough
    if N._orig_rms_norm is None:
        monkeypatch.setattr(N, "_orig_rms_norm", torch.nn.functional.rms_norm)
    x, w = _r(2, 300, 256), _r(256, seed=1)
    _same(_grads(lambda x, w: N._rms_norm(x, (256,), w, 1e-6), x, w),
          _grads(lambda x, w: N._orig_rms_norm(x, (256,), w, 1e-6), x, w))


@requires_mps
@pytest.mark.parametrize("name", ["_mod_gate", "_mod_scale_shift"])
def test_minimax_modulation_keeps_its_gradients(mm, monkeypatch, name):
    """These write in place: with the shader the gradient was not lost but silently half of the right one."""
    hm = pytest.importorskip("comfy.ldm.minimax.model")
    from _patches import minimax_h3_mps as H
    stock = H._orig.get(name) or getattr(hm, name)
    monkeypatch.setitem(H._orig, name, stock)
    monkeypatch.setattr(mm, "in_training", True)
    segs = [(0, 25, 0), (25, 40, 1)]
    a, b, c = _r(40, 256), _r(2, 256, seed=1), _r(40 if name == "_mod_gate" else 2, 256, seed=2)
    _same(_grads(lambda *t: getattr(H, name)(*t, segs), a, b, c), _grads(lambda *t: stock(*t, segs), a, b, c))


@requires_mps
def test_rope_keeps_its_gradients(mm, monkeypatch):
    eager = pytest.importorskip("comfy_kitchen.backends.eager")
    from _patches import rope_fast_mps as R
    monkeypatch.setattr(mm, "in_training", False)
    R.install_for_test()
    try:
        a = _r(1, 1, 600, 32, seed=3, dtype=torch.float32)
        f = torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()], -1).view(1, 1, 600, 32, 2, 2)
        q, k = _r(1, 4, 600, 64), _r(1, 4, 600, 64, seed=1)
        _same(_grads(lambda q, k: eager.apply_rope(q, k, f), q, k), _grads(lambda q, k: R._orig["apply_rope"](q, k, f), q, k))
    finally:
        R.uninstall_for_test()


@requires_mps
def test_krea2_blocks_hand_over_in_training(mm, monkeypatch):
    """Every Krea 2 forward asks _fast(x) first and runs ComfyUI's own code when it says no."""
    from _patches import _caps, krea2_mps as K
    monkeypatch.setitem(_caps._kernel_ready, "krea2", True)
    x = _r(1, 40, 512)
    monkeypatch.setattr(mm, "in_training", True)
    assert not K._fast(x)
    monkeypatch.setattr(mm, "in_training", False)
    assert K._fast(x) and not K._fast(x.requires_grad_(True))
    with torch.inference_mode():
        assert K._fast(x)
