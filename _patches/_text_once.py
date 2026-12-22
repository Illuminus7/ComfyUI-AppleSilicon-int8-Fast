"""Run a model's text branch once per sampling run instead of on every step.

The layers that turn the prompt into tokens (Krea 2's txtfusion/txtmlp, Ideogram 4's llm_cond_norm/
llm_cond_proj) don't see the timestep, so every step computes the same tokens. pin() makes the model's
extra_conds hand the sampler a context that is already on the GPU, in the model's dtype and at the batch
size: ComfyUI then passes that very tensor to each step, and tokens() keeps what was made from it.
Anything that edits or replaces the context on the way gives other memory, which is computed as usual.
"""

import functools
import weakref

import torch

# address of a pinned context -> [weakref to it, weakref to the model or None, {token count: tokens}]
_pinned = {}


def _evict(addr, ref):
    entry = _pinned.get(addr)
    if entry is not None and entry[0] is ref:
        del _pinned[addr]


def pin(model, out, kwargs):
    """Pin out["c_crossattn"], for a BaseModel.extra_conds(**kwargs) that returned out. Hooks can change
    the weights between steps, so conds with hooks are left alone."""
    import comfy.conds
    import comfy.model_management
    import comfy.utils
    cond, noise, device = out.get("c_crossattn"), kwargs.get("noise"), kwargs.get("device")
    if (type(cond) is not comfy.conds.CONDRegular or kwargs.get("hooks") is not None or noise is None
            or torch.device(device or "cpu").type != "mps" or not torch.is_inference_mode_enabled()):
        return out
    ctx = comfy.model_management.cast_to_device(cond.cond, device, model.get_dtype_inference())
    ctx = comfy.utils.repeat_to_batch_size(ctx, noise.shape[0])
    ctx = ctx.view(ctx.shape)       # a tensor of this run's own, even when nothing above made one
    addr = ctx.data_ptr()
    _pinned[addr] = [weakref.ref(ctx, functools.partial(_evict, addr)), None, {}]
    out["c_crossattn"] = comfy.conds.CONDRegular(ctx)
    return out


def _entry(context):
    """The entry whose pinned context is context, or context without some of its last tokens."""
    entry = _pinned.get(context.data_ptr())
    ctx = entry[0]() if entry is not None else None
    if (ctx is None or context.dim() != 3 or ctx.dim() != 3 or context.dtype != ctx.dtype or context.device != ctx.device
            or context.stride() != ctx.stride() or context.shape[::2] != ctx.shape[::2] or context.shape[1] > ctx.shape[1]):
        return None
    return entry


def tokens(model, context, compute):
    """compute(), or what it returned for the same pinned context and model on an earlier step."""
    entry = _entry(context)
    if entry is None:
        return compute()
    if entry[1] is None or entry[1]() is not model:
        entry[1:] = weakref.ref(model), {}
    n = context.shape[1]
    out = entry[2].get(n)
    if out is None:
        out = entry[2][n] = compute()
    return out
