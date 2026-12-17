"""Wire mtlflashattn into ComfyUI: a guarded `flash_attn` drop-in plus a rerouted
F.scaled_dot_product_attention on MPS.

Both integrations are independently guarded and never fatal; anything outside the SDPA
gate, and any kernel error, falls back to stock SDPA.

  MTLFLASHATTN_SDPA=off    disable the SDPA patch   (legacy: APPLESILICON_FP8_SDPA=off)
  MTLFLASHATTN_SHIM=off    disable the flash_attn shim
  MTLFLASHATTN_SDPA_MIN_SEQ / _FAST_MIN_SEQ / _MIN_GB   gate thresholds
"""
from __future__ import annotations

from . import _env

TAG = "[AppleSilicon-int8-Fast/flash]"

# the old node's names for mtlflashattn's settings, kept working; the new name wins
_LEGACY_ENV = {
    "MTLFLASHATTN_SDPA": "APPLESILICON_FP8_SDPA",
    "MTLFLASHATTN_SDPA_MIN_GB": "APPLESILICON_FP8_SDPA_MIN_GB",
}


def _legacy(name):
    """The old node's value for a setting mtlflashattn reads as `name`, when only the old name is set."""
    if _env.get(name) is not None:
        return None  # mtlflashattn reads the new name itself
    return _env.get(_LEGACY_ENV[name])


def install():
    try:
        import torch
    except Exception:
        return  # no torch -> nothing to patch
    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        return

    try:
        from metal_flash_attn import _shim
        from metal_flash_attn import sdpa as mfa_sdpa
    except Exception:
        print(
            f"{TAG} mtlflashattn not installed -- flash_attn drop-in and fast SDPA "
            f"are off. Install it with:  pip install mtlflashattn",
            flush=True,
        )
        return

    shim_on = False
    try:
        shim_on = _shim.install()
    except Exception as e:
        print(f"{TAG} flash_attn shim failed to install ({e})", flush=True)

    sdpa_on = False
    legacy_off = (_legacy("MTLFLASHATTN_SDPA") or "").lower() in ("off", "0", "false")
    legacy_gb = _legacy("MTLFLASHATTN_SDPA_MIN_GB")
    if not legacy_off:
        try:
            if legacy_gb is None:
                sdpa_on = mfa_sdpa.install()
            else:
                sdpa_on = mfa_sdpa.install(min_score_gb=float(legacy_gb))
        except Exception as e:
            print(f"{TAG} SDPA patch failed to install ({e})", flush=True)

    parts = []
    if shim_on:
        parts.append("flash_attn drop-in active")
    if sdpa_on:
        parts.append(
            "F.scaled_dot_product_attention -> mtlflashattn on MPS "
            f"(correctness>={_env.get('MTLFLASHATTN_SDPA_MIN_SEQ', '4096')} tok, "
            f"fast-tier>={_env.get('MTLFLASHATTN_SDPA_FAST_MIN_SEQ', '1024')} tok, "
            f"oom>={legacy_gb or _env.get('MTLFLASHATTN_SDPA_MIN_GB', '12')} GB)"
        )
    if parts:
        print(f"{TAG} {'; '.join(parts)}.", flush=True)
    else:
        # already active (the shim can auto-load via .pth) or killed by env
        print(
            f"{TAG} mtlflashattn present; flash_attn/SDPA already active or "
            f"disabled via env (MTLFLASHATTN_SHIM/MTLFLASHATTN_SDPA/APPLESILICON_FP8_SDPA).",
            flush=True,
        )
