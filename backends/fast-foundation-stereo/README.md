# Fast-FoundationStereo native model boundary

This directory documents the model-specific adapter boundary. The adapter accepts
`StereoFrame`, produces `DisparityResult`, and leaves depth conversion and point
cloud export to the common engine utilities.

Implementation layout:

- `src/models/fast_foundation_stereo/`: native ggml graph and weight loader;
- `reference/`: offline ONNX/PyTorch fixtures used for numerical comparison;
- `gguf/`: converter and manifest notes.

No TensorRT or ONNX Runtime headers are included in the default build. Do not add
those dependencies to `stereo_engine`. They are not runtime backends. The model
adapter uses the process-wide ggml backend selected by `--device`.
