# Notices

The Depth Anything graph implementation in `src/` is derived from
[depth-anything.cpp](https://github.com/mudler/depth-anything.cpp), released
under the MIT license by the LocalAI/depth-anything.cpp contributors. Its
model conversion scripts retain the original attribution and dependencies.

The `ggml/` directory and the llama.cpp runtime snapshot under `runtime/` are
upstream artifacts. Their licenses are distributed with those artifacts and remain
applicable to the corresponding binaries and source files.

The native LAS2-S port and its conversion and reference tools follow
LiteAnyStereo, Copyright (c) 2025 Junpeng Jing. The upstream MIT license is
included in [docs/LICENSE-LiteAnyStereo.txt](docs/LICENSE-LiteAnyStereo.txt).
Check the terms of each model checkpoint and evaluation dataset separately.

## Optional v0.1.0 model downloads

The [release](https://github.com/Raphael620/stereo.cpp/releases/tag/v0.1.0)
provides separate FP32 conversions by the stereo.cpp contributors.

- [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)
  uses [Apache 2.0](docs/LICENSE-DA2-S.txt). The conversion maps the original
  ViT-S relative depth tensors and metadata to the stereo.cpp GGUF schema.
- [LiteAnyStereo V2 Small](https://huggingface.co/tomtomtommi/LiteAnyStereoV2)
  uses [MIT](docs/LICENSE-LiteAnyStereo.txt). The conversion folds evaluation
  BatchNorm into convolutions before writing GGUF.

The release includes both licenses and original checkpoint hashes in
[MODEL-LICENSES.txt](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/MODEL-LICENSES.txt).
