import gc
import sys
import types

import pytest
import torch

from conftest import requires_mps

from _patches import mps_orphan_gc

GIB = 2**30


class _Loaded:
    def __init__(self, size):
        self.device = torch.device("mps")
        self.model = types.SimpleNamespace(loaded_size=lambda: size)


@pytest.fixture
def mm(monkeypatch):
    """A stand-in comfy.model_management with one 10 GiB model loaded."""
    mod = types.ModuleType("comfy.model_management")
    mod.current_loaded_models = [_Loaded(10 * GIB)]
    mod.calls = []
    mod.free_memory = lambda memory_required, device, *a, **k: mod.calls.append(memory_required) or []
    comfy = types.ModuleType("comfy")
    comfy.model_management = mod
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mod)
    monkeypatch.setattr(mps_orphan_gc, "_installed", False)
    monkeypatch.setattr(mps_orphan_gc, "_baseline", 0)
    monkeypatch.delenv("APPLESILICON_MPS_ORPHAN_GC", raising=False)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    return mod


def _fake_gc(monkeypatch, held, after):
    """MPS holds `held` GiB until a collection, then `after`."""
    state = {"held": held * GIB, "collections": 0}
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: state["held"])

    def collect():
        state["collections"] += 1
        state["held"] = after * GIB
        return 0
    monkeypatch.setattr(gc, "collect", collect)
    return state


@requires_mps
def test_orphaned_weights_are_collected_before_a_load(mm, monkeypatch):
    state = _fake_gc(monkeypatch, held=30, after=10)       # 20 GiB beyond the loaded model
    mps_orphan_gc.install()

    mm.free_memory(5 * GIB, torch.device("mps"))

    assert state["collections"] == 1
    assert mm.calls == [5 * GIB]                           # ComfyUI's own free_memory still runs


@requires_mps
def test_no_collection_when_memory_is_accounted_for(mm, monkeypatch):
    state = _fake_gc(monkeypatch, held=11, after=11)       # 1 GiB of activations: under the bar
    mps_orphan_gc.install()

    mm.free_memory(5 * GIB, torch.device("mps"))

    assert state["collections"] == 0


@requires_mps
def test_memory_a_collection_cannot_free_is_not_collected_for_again(mm, monkeypatch):
    state = _fake_gc(monkeypatch, held=15, after=15)       # 5 GiB held by something live
    mps_orphan_gc.install()

    mm.free_memory(GIB, torch.device("mps"))
    mm.free_memory(GIB, torch.device("mps"))

    assert state["collections"] == 1
    state["held"] = 18 * GIB                               # another 3 GiB on top: collect again
    mm.free_memory(GIB, torch.device("mps"))
    assert state["collections"] == 2


@requires_mps
def test_other_devices_and_the_off_switch(mm, monkeypatch):
    state = _fake_gc(monkeypatch, held=30, after=10)
    mps_orphan_gc.install()
    mm.free_memory(GIB, torch.device("cpu"))
    assert state["collections"] == 0

    monkeypatch.setattr(mps_orphan_gc, "_installed", False)
    monkeypatch.setenv("APPLESILICON_MPS_ORPHAN_GC", "off")
    plain = types.ModuleType("comfy.model_management")
    plain.free_memory = orig = lambda *a, **k: []
    plain.current_loaded_models = []
    monkeypatch.setitem(sys.modules, "comfy.model_management", plain)
    sys.modules["comfy"].model_management = plain
    mps_orphan_gc.install()
    assert plain.free_memory is orig


@requires_mps
def test_incoming_shared_vram_model_does_not_poison_baseline(mm, monkeypatch):
    """On VRAMState.SHARED, a freshly loaded model sits on MPS before load_models_gpu registers
    it in current_loaded_models. It must not poison _baseline and suppress GC when later dropped."""
    mm.current_loaded_models = []
    state = {"held": 14 * GIB, "collections": 0, "after": 14 * GIB}
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: state["held"])

    def collect():
        state["collections"] += 1
        state["held"] = state["after"]
        return 0

    monkeypatch.setattr(gc, "collect", collect)

    def fake_load_models_gpu(models, *a, **k):
        mm.free_memory(15 * GIB, torch.device("mps"))
        for m in models:
            mm.current_loaded_models.append(
                types.SimpleNamespace(device=torch.device("mps"), model=m)
            )

    mm.load_models_gpu = fake_load_models_gpu
    mps_orphan_gc.install()

    incoming = types.SimpleNamespace(
        loaded_size=lambda: 0,
        model_size=lambda: 14 * GIB,
        current_loaded_device=lambda: torch.device("mps"),
        model_patches_models=lambda: [],
    )
    mm.load_models_gpu([incoming])
    # Incoming model accounted for -> zero wasted GC, _baseline stays 0
    assert state["collections"] == 0
    assert mps_orphan_gc._baseline == 0

    # Later the model is dropped leaving 8.3 GiB of cyclic QuantizedTensor garbage on MPS
    mm.current_loaded_models = []
    state["held"] = int(8.3 * GIB)
    state["after"] = 0
    mm.free_memory(1e30, torch.device("mps"))
    assert state["collections"] == 1
    assert state["held"] == 0


@requires_mps
def test_baseline_drop_still_collects_remaining_orphan_garbage(mm, monkeypatch):
    """If a large live baseline shrinks by >= _THRESHOLD while leaving >= _THRESHOLD behind,
    re-collect instead of silently clamping _baseline to the leaked amount."""
    mm.current_loaded_models = []
    state = {"held": 14 * GIB, "collections": 0, "after": 14 * GIB}
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: state["held"])

    def collect():
        state["collections"] += 1
        state["held"] = state["after"]
        return 0

    monkeypatch.setattr(gc, "collect", collect)
    mps_orphan_gc.install()

    # Live uncollectable 14 GiB sets _baseline = 14 GiB
    mm.free_memory(GIB, torch.device("mps"))
    assert state["collections"] == 1
    assert mps_orphan_gc._baseline == 14 * GIB

    # Live allocation replaced by 8.3 GiB of collectable cyclic garbage
    state["held"] = int(8.3 * GIB)
    state["after"] = 0
    mm.free_memory(GIB, torch.device("mps"))
    assert state["collections"] == 2
    assert state["held"] == 0
    assert mps_orphan_gc._baseline == 0
