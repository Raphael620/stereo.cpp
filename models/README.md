# Model store

This directory contains model manifests and local development placeholders. Large
weights are deliberately not checked into the engine source tree.

Each model variant should use a separate directory with an explicit manifest:

```text
models/<model-id>/<variant>/
  model.gguf                 # ggml-native model, if available
  model.onnx                 # optional external backend model
  config.yaml                # graph/export configuration
  manifest.json              # hashes, ABI, source and preprocessing contract
```

Fast-FoundationStereo is integrated through the native ggml/GGUF path. The
official ONNX export is retained only as an offline numerical golden reference;
it is not a stereo.cpp runtime dependency or backend. Keep upstream ONNX/YAML
files outside version control or provide them through
the release package.
