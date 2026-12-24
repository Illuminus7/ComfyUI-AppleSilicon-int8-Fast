"""ComfyUI-AppleSilicon-int8-Fast: run FP8/INT8/INT4 quantized models on Apple Silicon (MPS).

ComfyUI imports this at startup and each patch installs itself, staying inert where it
isn't needed. See README.md for the patch list. MIT licensed.
"""

__version__ = "2.0.7"

# ComfyUI looks for these on every custom node; the patches below are side effects only.
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

if __spec__ is not None and __spec__.parent:
    # __spec__.parent is "" when imported directly (pytest --import-mode=importlib),
    # where the relative imports below would fail.
    from .nodes_lora import (
        NODE_CLASS_MAPPINGS as _LORA_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _LORA_NODE_DISPLAY_NAME_MAPPINGS,
    )
    NODE_CLASS_MAPPINGS.update(_LORA_NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_LORA_NODE_DISPLAY_NAME_MAPPINGS)
    try:
        from .nodes_streamer import (
            NODE_CLASS_MAPPINGS as _STREAMER_NODE_CLASS_MAPPINGS,
            NODE_DISPLAY_NAME_MAPPINGS as _STREAMER_NODE_DISPLAY_NAME_MAPPINGS,
        )
        NODE_CLASS_MAPPINGS.update(_STREAMER_NODE_CLASS_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(_STREAMER_NODE_DISPLAY_NAME_MAPPINGS)
    except Exception as _e:
        print(f"[AppleSilicon-int8-Fast] optional SSD streamer nodes unavailable ({_e}); skipping.", flush=True)

    from ._patches import attention_mps, comfykitchen_fp8, krea2_mps, minimax_h3_mps, ideogram4_mps, qwen3_decode_mps, sol_attn_mps, na3d_mps, ltx2_mps, linear_fp8, ops_bias_fp8, psutil_vmstat, rmsnorm_mps_large, scaled_mm_fp8, flash_attn_mtl, stochastic_round_fp8, tensor_to_fp8, mmap_load_mps, mps_free_memory, mps_orphan_gc, mps_te_offload, mps_fast_free, model_streamer_mps, wan_blockswap_mps, te_device_mps, lora_bypass_mps, int_mm_mps, int8_linear_mps, int8_linear_kernel_mps, int8_lora_merge_mps, fp8_linear_kernel_mps, conv_im2col_mps, vae_slice_attn_mps, wan_vae_norm_mps, mlx_textgen, fp8_mps_strided, rope_fast_mps, optrace, mps_profile, fused_norm_mps

    # optional patch: not present in every checkout
    try:
        from ._patches import int4_linear_mps
    except Exception as _e:
        int4_linear_mps = None
        print(f"[AppleSilicon-int8-Fast] int4_linear_mps not present ({_e}); skipping.", flush=True)

    # bisection switches, by patch module name; ENABLE_ONLY wins if both are set
    from ._patches import _env
    _only = {n.strip() for n in _env.get("ASFP8_ENABLE_ONLY", "").split(",") if n.strip()}
    _disabled = {n.strip() for n in _env.get("ASFP8_DISABLE", "").split(",") if n.strip()}

    try:
        from ._patches import _caps
        print(f"[AppleSilicon-int8-Fast] v{__version__} capabilities: {_caps.summary()}", flush=True)
    except Exception as _e:
        print(f"[AppleSilicon-int8-Fast] capability probe failed: {_e}", flush=True)

    # optrace installs last so it sees the seams every other patch wrapped
    for _patch in (psutil_vmstat, fp8_mps_strided, comfykitchen_fp8, scaled_mm_fp8, ops_bias_fp8, stochastic_round_fp8, tensor_to_fp8, mmap_load_mps, mps_free_memory, mps_orphan_gc, mps_te_offload, mps_fast_free, model_streamer_mps, wan_blockswap_mps, rmsnorm_mps_large, fused_norm_mps, flash_attn_mtl, attention_mps, sol_attn_mps, na3d_mps, krea2_mps, minimax_h3_mps, ideogram4_mps, qwen3_decode_mps, ltx2_mps, linear_fp8, te_device_mps, lora_bypass_mps, int_mm_mps, int8_linear_mps, int8_linear_kernel_mps, int8_lora_merge_mps, int4_linear_mps, fp8_linear_kernel_mps, conv_im2col_mps, vae_slice_attn_mps, wan_vae_norm_mps, mlx_textgen, rope_fast_mps, optrace, mps_profile):
        if _patch is None:   # optional patch absent from this checkout
            continue
        _short = _patch.__name__.rsplit(".", 1)[-1]
        if (_only and _short not in _only) or _short in _disabled:
            print(f"[AppleSilicon-int8-Fast] skipping {_short} (ASFP8_ENABLE_ONLY/ASFP8_DISABLE)")
            continue
        try:
            _patch.install()
        except Exception as _e:  # never take ComfyUI down because of us
            import traceback
            print(f"[AppleSilicon-int8-Fast] patch {_patch.__name__} failed: {_e}")
            traceback.print_exc()
