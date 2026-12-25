# Optional backends

Model-specific accelerators live here and are kept out of the core engine ABI.
Each backend must provide a CPU reference path, a capability check, numerical
fixtures and an explicit CMake option before it becomes a release dependency.

The current implementation milestone is CPU ggml. Fast-FoundationStereo is
being integrated as a native GGML graph. ONNX Runtime and TensorRT are not
runtime backends; the official ONNX export is used only as an offline golden
reference while validating intermediate tensors. See
[`docs/models/fast-foundation-stereo.md`](../docs/models/fast-foundation-stereo.md).
