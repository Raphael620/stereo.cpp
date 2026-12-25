# Runtime bundle

This directory is for locally installed, pre-built runtime libraries. The
checked-in engine ABI is ggml 0.22.0 (llama.cpp b10621); the current Windows
bundle is expected at:

```text
runtime/llama-b10621-bin-win-cpu-x64/
  ggml-base.dll
  ggml.dll
  ggml-cpu-x64.dll
  libomp.dll                 # if supplied by the package
```

The CPU DLL is the verified default. Optional backend DLLs are installed here
only for explicit experiments. Select one globally with `stereo-cli --device
auto` or a registered device name; the selection is shared by all models and is
never inferred from model metadata. Replace the complete ABI-compatible bundle as a
unit when upgrading llama.cpp; see [`docs/runtime.md`](../docs/runtime.md).
