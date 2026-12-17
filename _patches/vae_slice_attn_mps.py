"""Patch: cap VAE slice_attention score slice below MPSGraph INT_MAX and use ceil slicing.

Stock comfy.ldm.modules.diffusionmodules.model.slice_attention fails on 4 MP+ MPS VAEs
(e.g. 2048x2048 -> 65536 tokens, score matrix 65536^2 = 4.29B > INT_MAX) with
"RuntimeError: MPSGraph does not support tensor dims larger than INT_MAX" whenever free
memory exceeds the estimated 24 GB score budget, and also falls back to a full unsliced
pass whenever q.shape[1] is not evenly divisible by the power-of-two step count.

On MPS, cap each slice's score tensor to stay safely under INT_MAX in both elements and
bytes, use ceiling division for slice sizes (aligned to 128 when chunked), and treat
MPSGraph INT_MAX RuntimeErrors as retryable slice-shrink triggers alongside OOM.
DEFAULT ON; ASFP8_VAE_SLICE_ATTN=off disables.
"""

import logging
import math
import sys

import torch

from . import _caps, _upstream

TAG = "[AppleSilicon-int8-Fast/vae_slice_attn]"
UPSTREAM_KEY = "comfy.ldm.modules.diffusionmodules.model:slice_attention"

# 1 GiB per score slice keeps s1 and s2 well below INT_MAX (2^31 - 1) in both element count
# and byte count across fp16/bf16 (512M elems) and fp32 (256M elems), while halving scratch VRAM.
_MAX_SLICE_BYTES = 1 << 30

_installed = False
_orig_slice_attention = None


def _is_int_max_error(exc):
    return isinstance(exc, RuntimeError) and "INT_MAX" in str(exc)


def _slice_attention_mps(q, k, v):
    if q.device.type != "mps" or q.shape[0] == 0 or q.shape[1] == 0 or k.shape[2] == 0:
        return _orig_slice_attention(q, k, v)

    import comfy.model_management as model_management

    r1 = torch.zeros_like(k, device=q.device)
    scale = int(q.shape[-1]) ** -0.5
    b, q_len = int(q.shape[0]), int(q.shape[1])
    k_len = int(k.shape[2])
    elem_bytes = max(int(q.element_size()), 1)

    mem_free_total = model_management.get_free_memory(q.device)
    tensor_bytes = b * q_len * k_len * elem_bytes
    modifier = 3 if elem_bytes == 2 else 2.5
    mem_required = tensor_bytes * modifier

    steps = 1
    if mem_required > mem_free_total > 0:
        steps = 1 << math.ceil(math.log2(mem_required / mem_free_total))

    max_elems = max(1, _MAX_SLICE_BYTES // elem_bytes)
    total_elems = b * q_len * k_len
    if total_elems > max_elems:
        steps = max(steps, math.ceil(total_elems / max_elems))

    slice_size = max(1, math.ceil(q_len / steps))
    if steps > 1 and slice_size > 128:
        slice_size = (slice_size // 128) * 128

    while True:
        try:
            for i in range(0, q_len, slice_size):
                end = min(i + slice_size, q_len)
                s1 = torch.bmm(q[:, i:end], k) * scale
                s2 = torch.nn.functional.softmax(s1, dim=2).permute(0, 2, 1)
                del s1
                r1[:, :, i:end] = torch.bmm(v, s2)
                del s2
            return r1
        except Exception as e:
            if not _is_int_max_error(e):
                model_management.raise_non_oom(e)
            model_management.soft_empty_cache(True)
            if slice_size <= 1:
                raise
            slice_size = max(1, slice_size // 2)
            logging.warning("slice_attention MPS memory/INT_MAX limit hit, retrying with slice_size=%d", slice_size)


def install():
    global _installed, _orig_slice_attention
    if _installed or sys.platform != "darwin":
        return
    if not _caps.resolve("ASFP8_VAE_SLICE_ATTN", default_on=True, cap=_caps.is_mps):
        return
    try:
        import comfy.ldm.modules.diffusionmodules.model as dm
    except Exception:
        return
    orig = getattr(dm, "slice_attention", None)
    if orig is None or orig is _slice_attention_mps:
        return
    if not _upstream.allow(UPSTREAM_KEY, orig, TAG):
        return
    _orig_slice_attention = orig
    dm.slice_attention = _slice_attention_mps
    _installed = True
    print(f"{TAG} VAE slice_attention capped at 1 GiB/slice with ceil slicing on MPS (4 MP+ INT_MAX fix).")
