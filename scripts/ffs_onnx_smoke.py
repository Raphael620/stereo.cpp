#!/usr/bin/env python3
"""Inspect and optionally run a Fast-FoundationStereo single ONNX export.

This is a development/CI helper. It deliberately lives outside the C++ engine:
ONNX Runtime is an optional validation dependency, not a stereo.cpp runtime
requirement.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _normalise_rgb(path: Path, width: int, height: int) -> np.ndarray:
    from PIL import Image

    image = Image.open(path).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    return ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]


def _print_metadata(model_path: Path) -> None:
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    opsets = [(item.domain or "ai.onnx", item.version) for item in model.opset_import]
    nodes = sorted({(node.domain or "ai.onnx", node.op_type) for node in model.graph.node})
    print(f"model: {model_path}")
    print(f"ir_version: {model.ir_version}")
    print(f"opsets: {opsets}")
    print(f"nodes: {len(model.graph.node)}")
    for tensor in model.graph.input:
        dims = [dim.dim_value if dim.dim_value else dim.dim_param
                for dim in tensor.type.tensor_type.shape.dim]
        print(f"input {tensor.name}: {dims}")
    for tensor in model.graph.output:
        dims = [dim.dim_value if dim.dim_value else dim.dim_param
                for dim in tensor.type.tensor_type.shape.dim]
        print(f"output {tensor.name}: {dims}")
    print("operators:")
    print("  " + ", ".join(f"{domain}:{op}" for domain, op in nodes))


def _run(model_path: Path, left: Path, right: Path, width: int, height: int, threads: int) -> None:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if [item.name for item in inputs] != ["left_image", "right_image"]:
        raise RuntimeError(f"unexpected input names: {[item.name for item in inputs]}")
    if not outputs or outputs[0].name != "disparity":
        raise RuntimeError(f"unexpected output names: {[item.name for item in outputs]}")

    feed = {
        "left_image": _normalise_rgb(left, width, height),
        "right_image": _normalise_rgb(right, width, height),
    }
    disparity = np.asarray(session.run(["disparity"], feed)[0], dtype=np.float32)
    if disparity.ndim != 4 or tuple(disparity.shape[0:2]) != (1, 1):
        raise RuntimeError(f"unexpected disparity shape: {disparity.shape}")
    values = disparity.reshape(-1)
    print("cpu smoke: shape={} finite={} min={:.6f} max={:.6f} mean={:.6f}".format(
        tuple(disparity.shape), bool(np.isfinite(values).all()),
        float(np.nanmin(values)), float(np.nanmax(values)), float(np.nanmean(values))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--left", type=Path)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--run", action="store_true", help="run with ONNX Runtime CPU")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0 or args.threads <= 0:
        parser.error("--width, --height and --threads must be positive")
    _print_metadata(args.model)
    if args.run:
        if not args.left or not args.right:
            parser.error("--left and --right are required with --run")
        _run(args.model, args.left, args.right, args.width, args.height, args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
