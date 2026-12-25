#!/usr/bin/env python3
"""Convert a Fast-FoundationStereo serialized checkpoint to native GGUF.

The resulting file is intended for stereo.cpp's native ggml adapter.  It does
not contain an ONNX graph and it does not require ONNX Runtime at conversion or
inference time.  The upstream checkpoint is a serialized PyTorch module, so
conversion should be run in the FFS environment (which provides ``timm``).

Examples::

  python scripts/convert_ffs_to_gguf.py \
      --model ../Fast-FoundationStereo/weights/model_best_bp2_serialize_20_30_48.pth \
      --output models/fast-foundation-stereo/20_30_48/model.gguf \
      --config ../Fast-FoundationStereo/output_onnx/ffs_480x640.yaml

``--config`` is optional.  When omitted, values are read from the serialized
module's ``args`` object.  It is useful for selecting the fixed 480x640 export
configuration (max_disp=128) while using a checkpoint whose training args carry
max_disp=416.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
from typing import Any, Mapping

import numpy as np
import torch
import yaml

# Development convenience: the model environment and the existing DA3
# conversion environment may be different Python installs.  Append (do not
# prepend) an explicitly supplied pure-Python gguf package location only after
# numpy/torch have loaded from the active FFS environment.
if os.environ.get("STEREO_GGUF_PYTHON_PATH"):
    sys.path.append(os.environ["STEREO_GGUF_PYTHON_PATH"])

try:
    import gguf
except ImportError as exc:  # pragma: no cover - environment diagnostic
    raise SystemExit(
        "error: python-gguf is required; use the project's model-conversion environment"
    ) from exc

try:
    from . import ffs_gguf_keys as K
except ImportError:  # direct script invocation
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import ffs_gguf_keys as K


def _mapping(args: Any) -> Mapping[str, Any]:
    if args is None:
        return {}
    if isinstance(args, Mapping):
        return args
    if hasattr(args, "items"):
        return dict(args.items())
    if hasattr(args, "__dict__"):
        return vars(args)
    return {}


def _load_yaml(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"error: FFS config must be a mapping: {path}")
    return data


def _value(override: Mapping[str, Any], source: Mapping[str, Any], key: str, default: Any) -> Any:
    return override[key] if key in override else source.get(key, default)


def _as_int(value: Any, key: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"error: {key} must be an integer, got {value!r}") from exc


def _as_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    raise SystemExit(f"error: {key} must be boolean, got {value!r}")


def _write_scalar(w: Any, key: str, value: Any) -> None:
    """Write a scalar using an explicit GGUF type."""
    if isinstance(value, bool):
        w.add_bool(key, value)
    elif isinstance(value, int):
        w.add_int32(key, value)
    elif isinstance(value, float):
        w.add_float32(key, value)
    elif isinstance(value, str):
        w.add_string(key, value)
    else:
        raise TypeError(f"unsupported scalar for {key}: {type(value)!r}")


def convert(model_path: str, output_path: str, config_path: str | None = None,
            source: str = "Fast-FoundationStereo", print_tensors: bool = True) -> dict[str, int]:
    # This is an explicitly trusted, local checkpoint conversion operation.  The
    # official FFS files are serialized modules rather than weights-only files.
    checkpoint = pathlib.Path(model_path).resolve()
    # Official layout is <repo>/weights/<checkpoint>.pth. The pickle references
    # core.foundation_stereo, so make the repository importable during load.
    repo_root = checkpoint.parent.parent
    if (repo_root / "core" / "foundation_stereo.py").is_file():
        sys.path.insert(0, str(repo_root))
    net = torch.load(model_path, map_location="cpu", weights_only=False)
    if not hasattr(net, "state_dict"):
        raise SystemExit("error: checkpoint is not a serialized PyTorch module")
    state = net.state_dict()
    source_args = _mapping(getattr(net, "args", None))
    override = _load_yaml(config_path)

    hidden_dims = _value(override, source_args, "hidden_dims", [128])
    image_size = _value(override, source_args, "image_size", None)
    if image_size is not None:
        if len(image_size) != 2:
            raise SystemExit("error: image_size must contain [height, width]")
        image_size = [_as_int(image_size[0], "image_size[0]"), _as_int(image_size[1], "image_size[1]")]

    # Infer structural constants from the live module where possible.  These are
    # part of the graph contract and must not be silently guessed by the loader.
    feature = getattr(net, "feature", None)
    d_out = list(getattr(feature, "d_out", [224, 192, 320, 304]))
    cv_group = _as_int(_value(override, source_args, "cv_group", getattr(net, "cv_group", 8)), "cv_group")
    concat_channel = _as_int(getattr(net, "concat_channel", 24), "concat_channel")
    volume_dim = _as_int(getattr(net, "volume_dim", 28), "volume_dim")

    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(output_path, K.ARCH)
    # GGUFWriter stores the standard ``general.architecture`` discovery key;
    # the namespaced copy is the stable key consumed by stereo.cpp.
    writer.add_string(K.KV["arch"], K.ARCH)
    writer.add_string(K.KV["checkpoint_name"], os.path.basename(model_path))
    writer.add_string(K.KV["source"], source)
    writer.add_string(K.KV["ggml_version"], "0.22.0")
    writer.add_string(K.KV["input_layout"], "nchw-f32-rgb")
    writer.add_string(K.KV["output_layout"], "nchw-f32-disparity")
    writer.add_string(K.KV["vit_size"], str(_value(override, source_args, "vit_size", "vitl")))
    writer.add_int32(K.KV["max_disp"], _as_int(_value(override, source_args, "max_disp", 416), "max_disp"))
    writer.add_int32(K.KV["valid_iters"], _as_int(_value(override, source_args, "valid_iters", 8), "valid_iters"))
    writer.add_int32(K.KV["corr_levels"], _as_int(_value(override, source_args, "corr_levels", 2), "corr_levels"))
    writer.add_int32(K.KV["corr_radius"], _as_int(_value(override, source_args, "corr_radius", 4), "corr_radius"))
    writer.add_int32(K.KV["n_downsample"], _as_int(_value(override, source_args, "n_downsample", 2), "n_downsample"))
    writer.add_int32(K.KV["n_gru_layers"], _as_int(_value(override, source_args, "n_gru_layers", 1), "n_gru_layers"))
    writer.add_int32(K.KV["cv_group"], cv_group)
    writer.add_int32(K.KV["concat_channel"], concat_channel)
    writer.add_int32(K.KV["volume_dim"], volume_dim)
    writer.add_bool(K.KV["normalize"], _as_bool(_value(override, source_args, "normalize", True), "normalize"))
    writer.add_array(K.KV["hidden_dims"], [_as_int(v, "hidden_dims") for v in hidden_dims])
    if image_size is not None:
        writer.add_array(K.KV["image_size"], image_size)

    written = 0
    skipped = 0
    for name, tensor in state.items():
        # dx is a derived correlation offset buffer; the native graph creates it
        # from corr_radius. BatchNorm's bookkeeping counter is not inference data.
        if name == "dx" or name.endswith(".num_batches_tracked"):
            skipped += 1
            continue
        if not isinstance(tensor, torch.Tensor):
            raise SystemExit(f"error: state entry {name!r} is not a tensor")
        if tensor.dtype not in (torch.float16, torch.float32, torch.float64, torch.int8,
                                torch.int16, torch.int32, torch.int64, torch.uint8):
            raise SystemExit(f"error: unsupported dtype for {name}: {tensor.dtype}")
        array = np.ascontiguousarray(tensor.detach().cpu().numpy())
        # Native inference currently consumes F32 weights. Keep integer buffers
        # (if any) as integer tensors, and normalize all floating weights to F32.
        if array.dtype.kind == "f":
            array = array.astype(np.float32, copy=False)
        # ggml 0.22 (the pinned llama.cpp b10621 ABI) has GGML_MAX_DIMS=4.
        # Conv3d/ConvTranspose3d weights therefore use the ABI's documented
        # [OC*IC, KD, KH, KW] packing. The native graph supplies IC/OC when it
        # creates the op; element order is unchanged by flattening OC/IC.
        if array.ndim == 5:
            array = array.reshape(array.shape[0] * array.shape[1], *array.shape[2:])
        writer.add_tensor(K.tensor_name(name), array)
        written += 1
        if print_tensors:
            print(f"{name}\t{tuple(tensor.shape)}\t{tensor.dtype}")

    if written == 0:
        raise SystemExit("error: checkpoint contains no exportable tensors")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {output_path}: tensors={written} skipped={skipped} d_out={d_out}")
    return {"tensors": written, "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="serialized FFS .pth checkpoint")
    parser.add_argument("--output", required=True, help="native .gguf output path")
    parser.add_argument("--config", help="optional YAML graph override (image_size/max_disp/etc.)")
    parser.add_argument("--source", default="Fast-FoundationStereo")
    parser.add_argument("--quiet", action="store_true", help="do not print every state_dict key")
    args = parser.parse_args()
    convert(args.model, args.output, args.config, args.source, print_tensors=not args.quiet)


if __name__ == "__main__":
    main()
