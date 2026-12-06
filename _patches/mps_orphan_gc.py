"""Fix: switching workflows leaves the previous model's weights on MPS, and the next one swaps.

When a workflow switch drops a model from ComfyUI's cache, the model object goes, but its
weights can stay alive in reference cycles until Python's cyclic garbage collector happens
to run. ComfyUI only forces a collection when the model object itself survives, so the
weights of, say, a 20 GB video model stay on the GPU while the next workflow loads another
20 GB model, and the Mac swaps for minutes.

Before ComfyUI frees memory for a load, compare what MPS holds with what its loaded models
account for. When more than a couple of GiB is unaccounted for, run the collector once.

  APPLESILICON_MPS_ORPHAN_GC=off      disable
"""

import gc
import sys
import threading

import torch
from . import _env

TAG = "[AppleSilicon-int8-Fast/mps_orphan_gc]"

_THRESHOLD = 2 << 30   # bytes held beyond the loaded models before a collection is worth it

_installed = False
_baseline = 0          # unaccounted bytes a collection could not free; not collected for again
_loading = threading.local()  # stack of incoming model lists during load_models_gpu


def _incoming_mps_bytes(seen_ids):
    """Bytes held on MPS by models currently entering load_models_gpu.

    On Apple Silicon (VRAMState.SHARED), ComfyUI loads a model's weights onto MPS before
    load_models_gpu appends it to current_loaded_models. Counting those incoming models here
    prevents _collect_if_orphaned from mistaking them for uncollectable garbage and poisoning
    _baseline for later loads.
    """
    stack = getattr(_loading, "stack", None)
    if not stack:
        return 0
    total = 0
    for models in stack:
        for p in models:
            if p is None or id(p) in seen_ids:
                continue
            try:
                dev = p.current_loaded_device()
                if getattr(dev, "type", None) != "mps":
                    continue
                seen_ids.add(id(p))
                total += max(p.loaded_size(), p.model_size())
            except Exception:
                pass
    return total


def _unaccounted(mm):
    """Bytes MPS tensors hold beyond what ComfyUI's loaded (and incoming) models account for."""
    loaded = 0
    seen_ids = set()
    for lm in list(mm.current_loaded_models):
        try:
            if lm.model is not None and getattr(lm.device, "type", None) == "mps":
                seen_ids.add(id(lm.model))
                loaded += lm.model.loaded_size()
        except Exception:
            pass
    loaded += _incoming_mps_bytes(seen_ids)
    return max(0, torch.mps.current_allocated_memory() - loaded)


def _collect_if_orphaned(mm):
    """Collect cyclic garbage when MPS holds much more than the loaded models."""
    global _baseline
    extra = _unaccounted(mm)
    if extra < _THRESHOLD:
        if extra < _baseline:
            _baseline = max(0, extra)
        return 0
    # Skip only if extra is still near the uncollectable baseline from a prior collection.
    # If extra dropped by >= _THRESHOLD (e.g. a large live tensor freed while a dropped
    # QuantizedTensor model left cyclic garbage behind), re-check instead of latching the leak.
    if _baseline - _THRESHOLD <= extra < _baseline + _THRESHOLD:
        if extra < _baseline:
            _baseline = max(0, extra)
        return 0
    gc.collect()
    torch.mps.empty_cache()
    after = _unaccounted(mm)
    _baseline = max(0, after)
    freed = extra - after
    if freed >= 1 << 30:
        print(f"{TAG} freed {freed / 2**30:.1f} GiB a dropped model left on the GPU.", flush=True)
    return freed


def incoming_models():
    """Every model (and model patch) in the load_models_gpu() calls running on this thread."""
    stack = getattr(_loading, "stack", None)
    return [p for models in stack for p in models if p is not None] if stack else []


def _expand_incoming(models):
    expanded = []
    for m in models:
        expanded.append(m)
        try:
            expanded.extend(m.model_patches_models())
        except Exception:
            pass
    return expanded


def install():
    global _installed
    if _installed:
        return
    if sys.platform != "darwin":
        return
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    if _env.get("APPLESILICON_MPS_ORPHAN_GC", "auto").lower() in ("off", "0", "false"):
        print(f"{TAG} disabled by APPLESILICON_MPS_ORPHAN_GC.")
        return
    try:
        import comfy.model_management as mm
    except Exception:
        return

    orig_free = mm.free_memory

    def free_memory(memory_required, device, *args, **kwargs):
        if getattr(device, "type", None) == "mps":
            try:
                _collect_if_orphaned(mm)
            except Exception:
                pass
        return orig_free(memory_required, device, *args, **kwargs)

    mm.free_memory = free_memory

    orig_load = getattr(mm, "load_models_gpu", None)
    if callable(orig_load):
        def load_models_gpu(models, *args, **kwargs):
            models = list(models)
            stack = getattr(_loading, "stack", None)
            if stack is None:
                stack = []
                _loading.stack = stack
            stack.append(_expand_incoming(models))
            try:
                return orig_load(models, *args, **kwargs)
            finally:
                stack.pop()

        mm.load_models_gpu = load_models_gpu

    _installed = True
    print(f"{TAG} weights a dropped model leaves on MPS are collected before the next load.")
