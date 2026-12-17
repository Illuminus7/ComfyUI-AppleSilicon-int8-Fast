"""The pack changes as little of the process environment as it can.

Only the extension builds touch it: torch runs `ninja` from PATH, so when only the pip
`ninja` package has it, its folder goes on PATH for the build and comes off afterwards.
The old node's setting names are read, never copied onto the new names.
"""
import importlib
import os
import sys
import types

import pytest
import torch

from _patches import _env, _extbuild


def _fake_ninja(tmp_path, monkeypatch):
    bin_dir = tmp_path / "ninja_bin"
    bin_dir.mkdir()
    exe = bin_dir / "ninja"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setitem(sys.modules, "ninja", types.SimpleNamespace(BIN_DIR=str(bin_dir)))
    return str(bin_dir)


def _which_without_path_ninja(cmd, path=None):
    """shutil.which, except that ninja is on no folder of PATH itself."""
    import shutil
    if cmd == "ninja" and path is None:
        return None
    return shutil.which(cmd, path=path)


def test_find_ninja_leaves_path_alone(tmp_path, monkeypatch):
    bin_dir = _fake_ninja(tmp_path, monkeypatch)
    before = os.environ.get("PATH")
    assert _extbuild.find_ninja("[t]", "x", which=lambda cmd, path=None: "/usr/bin/ninja") == ""
    assert _extbuild.find_ninja("[t]", "x", which=_which_without_path_ninja) == bin_dir
    assert os.environ.get("PATH") == before


def test_find_ninja_without_any_ninja_turns_the_build_off(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "ninja", types.SimpleNamespace(BIN_DIR=str(tmp_path / "missing")))
    assert _extbuild.find_ninja("[t]", "x-native", which=lambda cmd, path=None: None) is None
    assert "x-native disabled" in capsys.readouterr().out


def test_temporary_path_is_undone(monkeypatch):
    monkeypatch.setenv("PATH", "/a:/b")
    undo = _env.prepend_path_temporarily("/ninja")
    assert os.environ["PATH"] == "/ninja" + os.pathsep + "/a:/b"
    undo()
    assert os.environ["PATH"] == "/a:/b"


def test_temporary_path_keeps_a_later_change(monkeypatch):
    monkeypatch.setenv("PATH", "/a")
    undo = _env.prepend_path_temporarily("/ninja")
    os.environ["PATH"] = "/someone/else:/a"
    undo()
    assert os.environ["PATH"] == "/someone/else:/a"


def test_ninja_on_path_is_a_no_op_when_ninja_is_already_there(monkeypatch):
    monkeypatch.setenv("PATH", "/a")
    _extbuild.ninja_on_path("")()
    assert os.environ["PATH"] == "/a"


@pytest.mark.parametrize("name", ["_patches.fp8_ext.loader", "_patches.int4_ext.loader"])
def test_loaders_put_ninja_on_path_only_while_building(name, tmp_path, monkeypatch):
    loader = importlib.import_module(name)
    from _patches import _caps
    import torch.utils.cpp_extension as cpp

    bin_dir = _fake_ninja(tmp_path, monkeypatch)
    monkeypatch.setattr(loader, "_mod", None)
    monkeypatch.setattr(loader, "_tried", False)
    monkeypatch.setattr(loader, "_NOSPACE_ROOT", str(tmp_path / "build"))
    monkeypatch.setattr(loader, "find_ninja", lambda tag, label, which=None: bin_dir)
    monkeypatch.setattr(_caps, "resolve", lambda *a, **k: True)
    monkeypatch.setenv("ASFP8_INT4_EXT", "1")
    monkeypatch.setenv("ASFP8_EXT_BUILD_TIMEOUT", "0")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    seen = {}

    def fake_load(**kwargs):
        seen["path"] = os.environ["PATH"]
        return "built"

    monkeypatch.setattr(cpp, "load", fake_load)
    assert loader.module() == "built"
    assert seen["path"].split(os.pathsep)[0] == bin_dir
    assert os.environ["PATH"] == "/usr/bin:/bin"


# ---- the old node's names for mtlflashattn's settings ----

@pytest.fixture
def mfa(monkeypatch):
    """A stand-in mtlflashattn that records how its SDPA patch was installed."""
    calls = []
    sdpa = types.SimpleNamespace(install=lambda **kw: calls.append(kw) or True)
    shim = types.SimpleNamespace(install=lambda: False)
    pkg = types.ModuleType("metal_flash_attn")
    pkg._shim, pkg.sdpa = shim, sdpa
    monkeypatch.setitem(sys.modules, "metal_flash_attn", pkg)
    monkeypatch.setitem(sys.modules, "metal_flash_attn._shim", shim)
    monkeypatch.setitem(sys.modules, "metal_flash_attn.sdpa", sdpa)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    for n in ("MTLFLASHATTN_SDPA", "MTLFLASHATTN_SDPA_MIN_GB", "APPLESILICON_FP8_SDPA",
              "APPLESILICON_FP8_SDPA_MIN_GB"):
        monkeypatch.delenv(n, raising=False)
    from _patches import flash_attn_mtl
    return flash_attn_mtl, calls


def _run(mod):
    before = dict(os.environ)
    mod.install()
    assert dict(os.environ) == before, "flash_attn_mtl changed the environment"


def test_no_old_names_installs_with_mtlflashattn_defaults(mfa):
    mod, calls = mfa
    _run(mod)
    assert calls == [{}]


def test_old_off_switch_still_turns_sdpa_off(mfa, monkeypatch):
    mod, calls = mfa
    monkeypatch.setenv("APPLESILICON_FP8_SDPA", "off")
    _run(mod)
    assert calls == []


def test_old_threshold_is_passed_to_mtlflashattn(mfa, monkeypatch):
    mod, calls = mfa
    monkeypatch.setenv("APPLESILICON_FP8_SDPA_MIN_GB", "20")
    _run(mod)
    assert calls == [{"min_score_gb": 20.0}]


def test_new_names_win_over_old_ones(mfa, monkeypatch):
    """mtlflashattn reads the new names itself, so the old ones are ignored."""
    mod, calls = mfa
    monkeypatch.setenv("MTLFLASHATTN_SDPA", "auto")
    monkeypatch.setenv("APPLESILICON_FP8_SDPA", "off")
    monkeypatch.setenv("MTLFLASHATTN_SDPA_MIN_GB", "8")
    monkeypatch.setenv("APPLESILICON_FP8_SDPA_MIN_GB", "20")
    _run(mod)
    assert calls == [{}]


def test_shader_code_is_one_statement_per_line():
    """Dense lines read as minified code, to people and to the Comfy Registry's scanner."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dense = []
    for base, dirs, files in os.walk(os.path.join(root, "_patches")):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(base, f)
                for i, line in enumerate(open(p, encoding="utf-8"), 1):
                    if line.count(";") >= 5:
                        dense.append(f"{os.path.relpath(p, root)}:{i}")
    assert not dense, dense
