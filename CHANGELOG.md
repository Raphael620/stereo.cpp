# Changelog

## 0.1.0 — initial CPU release

* Added DA2-S encoder features and joint depth inference, LAS2-S stereo,
  calibrated geometry, GGUF conversion and numerical regression tests.
* Added Linux ARM64 cross-compilation and CUDA build presets.

* Added a CMake project with pre-built ggml 0.22.0 import support and an
  opt-in source build for CPU/CUDA/Metal/Vulkan backends.
* Ported Depth Anything 3/2 graph, GGUF loader, preprocessing, camera pose,
  multi-view, reconstruction and exporters from depth-anything.cpp.
* Added `stereo-cli`, `stereo::Engine`, `stereo_capi.h` and a model registry for
  future stereo/MVS models.
* Added conversion tooling, runtime/architecture/API documentation and CMake
  smoke tests.
