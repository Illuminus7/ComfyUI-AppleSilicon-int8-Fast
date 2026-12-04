"""Notice when an upstream ComfyUI function this pack replaces has changed.

Several patches replace an upstream forward with a fused version of the same logic. When
ComfyUI later changes that function, the replacement silently keeps the old behaviour: the
LTX VAE decoder override did this to ComfyUI's 4d988b64 (VAE Compute Dtype fix), which then
crashed with mismatched dtypes. Each patch fingerprints the functions it replaces and checks
them against the versions its replacement was written for.

The fingerprint hashes the function's syntax tree (docstrings dropped), so comments and
formatting don't matter. On a mismatch the patch prints one warning per function and stays
installed; with ASFP8_UPSTREAM_STRICT=1 that one override is skipped (stock code runs).

tests/upstream_fingerprints.py prints the fingerprints across a ComfyUI checkout's tags.
"""

import ast
import hashlib
import inspect
import textwrap

from . import _env

TAG = "[AppleSilicon-int8-Fast/upstream]"

# qualified name (module:qualname) -> fingerprints of the upstream versions the override matches.
# Generated with tests/upstream_fingerprints.py: unchanged from ComfyUI v0.43.0 to v0.47.1, except
# DiffusionNABlock.forward, which gained the scale_shift_table cast in v0.44.0.
KNOWN = {
    "comfy.ldm.krea2.model:RMSNorm.forward": {'9de5335870bc7ef3'},
    "comfy.ldm.krea2.model:SwiGLU.forward": {'fa3fc46c09e7a9d1'},
    "comfy.ldm.krea2.model:Attention.forward": {'05a94e0dc60db3a8'},
    "comfy.ldm.krea2.model:SingleStreamBlock.forward": {'6254b77193efd456'},
    "comfy.ldm.krea2.model:LastLayer.forward": {'9cfc62d01767b88e'},
    "comfy.ldm.minimax.model:_mod_scale_shift": {'309268ec0b06fab1'},
    "comfy.ldm.minimax.model:MLP.forward": {'cf1512bbf0916f85'},
    "comfy.ops:_swiglu_eager": {'3983c6a15df3a7b6'},
    "comfy.ldm.lightricks.model:CrossAttention.forward": {'fc82dcb312738efc'},
    "comfy.ldm.lightricks.vae.na_diffusion_decoder:NeighborhoodAttention3D.forward": {'870e5420cdbe83ad'},
    "comfy.ldm.lightricks.vae.na_diffusion_decoder:SwiGLU.forward": {'909b0b133674f945'},
    "comfy.ldm.lightricks.vae.na_diffusion_decoder:DiffusionNABlock.forward": {'1173a8bb8d481195', '5b8dab04b398a675'},
    "comfy.ldm.wan.vae:RMS_norm.forward": {'9ae84aadde95945f'},
    "comfy.ops:mixed_precision_ops.<locals>.MixedPrecisionOps.Linear.forward": {'b1d499908f0e74a2'},
}

_checked = {}


def _strip_docstrings(node):
    for n in ast.walk(node):
        body = getattr(n, "body", None)
        if (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            n.body = body[1:] or [ast.Pass()]
    return node


def fingerprint_node(node):
    """Fingerprint of a FunctionDef: its syntax tree without docstrings or positions."""
    return hashlib.sha256(ast.dump(_strip_docstrings(node)).encode()).hexdigest()[:16]


def fingerprint(fn):
    """Fingerprint of a live function, or None when its source is unavailable."""
    try:
        src = textwrap.dedent(inspect.getsource(fn))
        node = ast.parse(src).body[0]
    except (OSError, TypeError, SyntaxError, IndexError):
        return None
    return fingerprint_node(node)


def find_def(tree, qualname):
    """The (nested) def at qualname in a parsed module, e.g. 'f.<locals>.C.method', or None."""
    node = tree
    for part in qualname.split("."):
        if part == "<locals>":
            continue
        node = next((n for n in getattr(node, "body", [])
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == part), None)
        if node is None:
            return None
    return node


def matches(key, fn, patch_tag=TAG):
    """True when fn is an upstream version the override for key was written for. Otherwise warn
    (once per key) and return False; a function whose source can't be read counts as a match."""
    if key in _checked:
        return _checked[key]
    fp = fingerprint(fn)
    ok = fp is None or fp in KNOWN.get(key, ())
    _checked[key] = ok
    if not ok:
        what = "skipping its override (ASFP8_UPSTREAM_STRICT)" if strict() else "keeping the override"
        print(f"{patch_tag} upstream {key} differs from the version this pack's fused replacement was "
              f"written for (fingerprint {fp}); {what}. If results look wrong, update the node or "
              f"set ASFP8_UPSTREAM_STRICT=1.", flush=True)
    return ok


def strict():
    return _env.get("ASFP8_UPSTREAM_STRICT", "").strip().lower() in ("1", "on", "true", "yes")


def allow(key, fn, patch_tag=TAG):
    """Whether to install the override for key: always, unless strict mode and upstream changed."""
    return matches(key, fn, patch_tag) or not strict()
