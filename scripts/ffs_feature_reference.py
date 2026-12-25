#!/usr/bin/env python3
"""Generate a deterministic PyTorch reference for the native FFS feature graph.

The fixture is intentionally a small, dependency-free binary directory rather
than an ONNX artifact.  ``input.f32`` and ``feature*.f32`` use stereo.cpp's
``[W,H,C,N]`` float layout, so the C++ smoke test can compare values without a
Python/NumPy runtime.  The official checkpoint is only used here as an offline
golden reference; it is never loaded by the native engine.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch


def _ggml_layout(array: torch.Tensor) -> np.ndarray:
    """Convert PyTorch [N,C,H,W] to the engine's contiguous [W,H,C,N]."""
    return np.ascontiguousarray(array.detach().cpu().numpy().transpose(3, 2, 1, 0), dtype=np.float32)


def _input_pattern(batch: int, channels: int, height: int, width: int) -> torch.Tensor:
    # Keep values in the same range as an RGB image and make every channel,
    # pixel, and batch distinguishable.  This catches accidental N/C or H/W
    # permutations while remaining deterministic across Python versions.
    values = torch.arange(batch * channels * height * width, dtype=torch.float32)
    values = (values.remainder(251.0) / 250.0) * 255.0
    return values.reshape(batch, channels, height, width)


def generate(model_path: pathlib.Path, output_dir: pathlib.Path,
             height: int, width: int, batch: int, normalize: bool) -> None:
    repo_root = model_path.resolve().parent.parent
    if (repo_root / "core" / "foundation_stereo.py").is_file():
        sys.path.insert(0, str(repo_root))

    # The serialized upstream module is trusted local input. ``weights_only``
    # must remain false because this checkpoint contains the model object.
    net = torch.load(str(model_path), map_location="cpu", weights_only=False)
    net.eval()
    image = _input_pattern(batch, 3, height, width)
    if normalize:
        mean = image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        image = (image / 255.0 - mean) / std

    with torch.no_grad():
        # Keep both the EdgeNeXt backbone and the decoder outputs.  The former
        # makes a mismatch localizable to one stage instead of presenting only
        # the final 224-channel feature.
        feature = net.feature
        stem = feature.stem(image)
        stem_conv = feature.stem[0](image)
        backbone = [feature.stages[0](stem)]
        backbone.append(feature.stages[1](backbone[-1]))
        backbone.append(feature.stages[2](backbone[-1]))
        backbone.append(feature.stages[3](backbone[-1]))
        outputs = feature(image)
    if len(outputs) != 4:
        raise RuntimeError(f"unexpected feature count: {len(outputs)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    _ggml_layout(image).tofile(output_dir / "input.f32")
    _ggml_layout(stem_conv).tofile(output_dir / "stem_conv.f32")
    _ggml_layout(stem).tofile(output_dir / "stem.f32")
    metadata = {
        "height": height,
        "width": width,
        "batch": batch,
        "channels": 3,
        "input_normalized": bool(normalize),
        "layout": "[W,H,C,N] contiguous float32",
        "features": [],
    }
    for index, tensor in enumerate(outputs):
        if tensor.ndim != 4:
            raise RuntimeError(f"feature[{index}] is not NCHW: {tuple(tensor.shape)}")
        metadata["features"].append({
            "channels": int(tensor.shape[1]),
            "height": int(tensor.shape[2]),
            "width": int(tensor.shape[3]),
        })
        _ggml_layout(tensor).tofile(output_dir / f"feature{index}.f32")
    metadata["backbone"] = []
    for index, tensor in enumerate(backbone):
        metadata["backbone"].append({
            "channels": int(tensor.shape[1]),
            "height": int(tensor.shape[2]),
            "width": int(tensor.shape[3]),
        })
        _ggml_layout(tensor).tofile(output_dir / f"backbone{index}.f32")
    (output_dir / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--no-normalize", action="store_true",
                        help="use raw 0..255 input (for isolating preprocessing)")
    args = parser.parse_args()
    if min(args.height, args.width, args.batch) <= 0:
        parser.error("--height, --width and --batch must be positive")
    generate(args.model, args.output, args.height, args.width, args.batch,
             normalize=not args.no_normalize)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
