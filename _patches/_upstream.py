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
# Generated with tests/upstream_fingerprints.py using ast.unparse (stable across Python 3.10-3.15+):
# spans ComfyUI v0.43.0 through v0.48.0.
KNOWN = {
    "comfy.ldm.krea2.model:RMSNorm.forward": {'af1174e2996630dc'},
    "comfy.ldm.ideogram4.model:Ideogram4Attention.forward": {'84b131ef3581e776'},  # 0.48
    "comfy.ldm.ideogram4.model:Ideogram4TransformerBlock.forward": {'05567622add2de7b'},  # 0.48
    "comfy.ldm.ideogram4.model:Ideogram4Transformer._backbone": {'cb05603b250b529c'},  # 0.49
    "comfy.model_base:BaseModel.memory_required": {'1850d442372ff336'},
    "comfy.ldm.krea2.model:SwiGLU.forward": {'1ede4eb191925113'},
    "comfy.ldm.krea2.model:Attention.forward": {'4037e7f9193b3948'},
    "comfy.ldm.krea2.model:SingleStreamBlock.forward": {'0cb68cd9418e5a42'},
    "comfy.ldm.krea2.model:SingleStreamDiT._forward": {'580d2d15a9e22d1b'},  # 0.49
    "comfy.ldm.krea2.model:LastLayer.forward": {'d81c3d92a429271a'},
    "comfy.ldm.minimax.model:_mod_scale_shift": {'063a0643a921f841'},
    "comfy.ldm.minimax.model:_mod_gate": {'6764ea5d6f2ac2aa', '93e12034c9ade6f4'},  # 0.50: clones x in training, where ours defers to it
    "comfy.ldm.minimax.model:DiTBlock.forward": {'ca90247f13b6f25e', 'b1fa4d333c286494', '62125478f8d6a93b'},  # 0.48: MLP chunked above MLP_CHUNK_TOKENS, mirrored; 0.50: not in training
    "comfy.ldm.minimax.model:MLP.forward": {'a6c5843e11cc93f8'},
    "comfy.ops:_swiglu_eager": {'2b605fc7d2923eba'},
    "comfy.ops:linear_input_act": {'90629ba3f2377d69', 'ceece72af1b2151a', '2895b1598e87b45b'},  # 0.49: quantized weight in another dtype takes linear(); our wrapper defers to it for layers it doesn't own
    "comfy.ops:cast_bias_weight": {'3087124193c2f60a', '6a143417babde174', 'fd9c0e228996d393'},
    "comfy.ops:mixed_precision_ops.<locals>.MixedPrecisionOps.Linear.forward": {'7983e1c0c6d27aca'},
    "comfy.weight_adapter.bypass:BypassForwardHook._bypass_forward": {'197b0d1c951fa50c'},
    "comfy.weight_adapter.lokr:LoKrAdapter.h": {'d93b461a4fa50c35'},
    "comfy.model_patcher:ModelPatcher.patch_weight_to_device": {'485f8d9f8b398639'},
    "comfy.float:stochastic_rounding": {'b51c5bee718bdae2'},
    "comfy.ldm.lightricks.model:CrossAttention.forward": {'c26b589aac094189'},
    "comfy.ldm.lightricks.av_model:BasicAVTransformerBlock.forward": {'69b8bdf2e14ae6e8'},
    "comfy.ldm.lightricks.vae.na_diffusion_decoder:NeighborhoodAttention3D.forward": {'decd8f4904412ba3'},
    "comfy.ldm.lightricks.vae.na_diffusion_decoder:SwiGLU.forward": {'8fbe0b2f59b37689'},
    "comfy.ldm.lightricks.vae.na_diffusion_decoder:DiffusionNABlock.forward": {'0dbcb3efaeb73767', 'a585b28873d94c39'},
    "comfy.ldm.wan.vae:RMS_norm.forward": {'40ae6661d891ae67'},
    "comfy.ldm.modules.diffusionmodules.model:slice_attention": {'7d17afd37dfc420e'},  # 0.49
    "comfy.text_encoders.llama:TransformerBlock.forward": {'6fcc8b75b6a54c00'},  # 0.48
    "comfy.text_encoders.llama:Attention.forward": {'68c849d4e39cccb1'},  # 0.48
    "comfy.text_encoders.llama:MLP.forward": {'a0a4b42a18303292'},  # 0.48
    "comfy.text_encoders.llama:BaseGenerate.logits": {'2ca767bd65c6fe49', '5d30209fffd6fc63'},  # 0.49; 0.50 moves the body to _logits
    "comfy.text_encoders.llama:BaseGenerate._logits": {'02ebc7377e4c5c0c'},  # 0.50
    "comfy.text_encoders.llama:BaseQwen3.logits": {'9276de558e9c427b'},  # 0.49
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
    """Fingerprint of a FunctionDef: canonicalized source via ast.unparse (docstrings and
    comments stripped, stable across Python versions unlike ast.dump)."""
    return hashlib.sha256(ast.unparse(_strip_docstrings(node)).encode()).hexdigest()[:16]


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
