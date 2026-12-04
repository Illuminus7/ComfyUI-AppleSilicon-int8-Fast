"""The upstream-drift check: fingerprints ignore formatting, catch real changes, and every
function the pack replaces matches the installed ComfyUI."""
import importlib
import os
import sys

import pytest

from _patches import _upstream

COMFY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _fn(src):
    ns = {}
    exec(src, ns)
    return ns["f"]


def test_fingerprint_ignores_comments_docstrings_and_formatting(tmp_path, monkeypatch):
    a = tmp_path / "a.py"
    a.write_text("def f(x):\n    return x + 1\n")
    b = tmp_path / "b.py"
    b.write_text('def f(x):\n    """doc"""\n    # comment\n    return (x\n            + 1)\n')
    c = tmp_path / "c.py"
    c.write_text("def f(x):\n    return x + 2\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    fa, fb, fc = (importlib.import_module(m).f for m in ("a", "b", "c"))
    assert _upstream.fingerprint(fa) == _upstream.fingerprint(fb)
    assert _upstream.fingerprint(fa) != _upstream.fingerprint(fc)


def test_changed_upstream_warns_once_and_strict_skips(tmp_path, monkeypatch, capsys):
    (tmp_path / "d.py").write_text("def f(x):\n    return x * 3\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    f = importlib.import_module("d").f
    monkeypatch.setitem(_upstream.KNOWN, "d:f", {"0000000000000000"})
    monkeypatch.setattr(_upstream, "_checked", {})
    monkeypatch.delenv("ASFP8_UPSTREAM_STRICT", raising=False)
    assert _upstream.allow("d:f", f) is True                  # default: warn, keep the override
    assert _upstream.allow("d:f", f) is True
    assert capsys.readouterr().out.count("differs from the version") == 1
    monkeypatch.setattr(_upstream, "_checked", {})
    monkeypatch.setenv("ASFP8_UPSTREAM_STRICT", "1")
    assert _upstream.allow("d:f", f) is False                 # strict: skip that override
    capsys.readouterr()
    monkeypatch.setitem(_upstream.KNOWN, "d:f", {_upstream.fingerprint(f)})
    monkeypatch.setattr(_upstream, "_checked", {})
    assert _upstream.allow("d:f", f) is True                  # known version: no warning
    assert "differs" not in capsys.readouterr().out


def test_installed_comfyui_matches_every_known_fingerprint():
    """Fails after a ComfyUI update that changed a replaced function: review that override
    against the upstream diff, then add the new fingerprint (tests/upstream_fingerprints.py).
    Reads the source files, so patches installed earlier in this process don't matter."""
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")
    from upstream_fingerprints import fingerprints
    root = os.path.dirname(os.path.abspath(list(comfy.__path__)[0]))   # comfy is a namespace package
    changed = {k: fp for k, fp in fingerprints(root).items() if fp is not None and fp not in _upstream.KNOWN[k]}
    assert not changed, f"upstream changed: {changed}"
