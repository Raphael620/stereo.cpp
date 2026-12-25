"""Fast-FoundationStereo GGUF schema.

This module is deliberately small and dependency-free.  The converter and the
native C++ loader use the same architecture string and metadata names.  Weight
names retain the upstream module path below the ``ffs.`` prefix; this keeps the
mapping auditable and avoids a lossy translation of the EdgeNeXt/cost-volume
module tree.
"""

ARCH = "fast-foundation-stereo"
PREFIX = ARCH + "."

KV = {
    "arch": PREFIX + "arch",
    "checkpoint_name": PREFIX + "checkpoint_name",
    "source": PREFIX + "source",
    "image_size": PREFIX + "image_size",
    "max_disp": PREFIX + "max_disp",
    "valid_iters": PREFIX + "valid_iters",
    "corr_levels": PREFIX + "corr_levels",
    "corr_radius": PREFIX + "corr_radius",
    "normalize": PREFIX + "normalize",
    "n_downsample": PREFIX + "n_downsample",
    "n_gru_layers": PREFIX + "n_gru_layers",
    "hidden_dims": PREFIX + "hidden_dims",
    "vit_size": PREFIX + "vit_size",
    "cv_group": PREFIX + "cv_group",
    "concat_channel": PREFIX + "concat_channel",
    "volume_dim": PREFIX + "volume_dim",
    "input_layout": PREFIX + "input_layout",
    "output_layout": PREFIX + "output_layout",
    "ggml_version": PREFIX + "ggml_version",
}


def tensor_name(state_name: str) -> str:
    """Return the stable GGUF tensor name for an upstream state_dict key."""
    # GGUF 0.22 stores names in a 64-byte field.  The serialized FFS module has
    # one transformer key that exceeds that limit after namespacing; abbreviate
    # only structural labels (the original key is still printed by the
    # converter) and keep the mapping deterministic for the C++ loader.
    short = state_name
    for source, target in (
        (".self_attn.", ".sa."), (".token_projection.", ".tok_proj."),
        ("update_block", "upd"), ("small_gru", "sg"), ("large_gru", "lg"),
        ("context_zqr_convs", "ctxzqr"), ("corr_feature_att", "corr_att"),
        ("feature_att", "fatt"), ("cost_agg", "agg"), ("upsample", "up"),
    ):
        short = short.replace(source, target)
    result = "ffs." + short
    if len(result) >= 64:
        raise ValueError(f"FFS tensor name remains too long for GGUF: {result}")
    return result
