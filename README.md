# stereo.cpp

C++17 spatial vision inference with GGUF weights and ggml 0.22.0. No Python
or PyTorch is needed to run a converted model.

**[中文使用、编译与验证指南](docs/da2-las2.md)** · [Architecture](docs/architecture.md) · [API](docs/api.md) · [Models](docs/models.md)

| Model | Input | Native output |
| --- | --- | --- |
| DA2-S relative | RGB image or normalized CHW | Relative inverse depth, four DINOv2 feature maps, or both in one encoder pass |
| LAS2-S | Rectified stereo pair | Pixel disparity. With calibration, derive metric depth and XYZ points |

The existing DA3 paths remain available for compatible checkpoints. FFS has
conversion and component tests. Neither is part of the DA2/LAS2 accuracy baseline.

[Download CPU binaries](https://github.com/Raphael620/stereo.cpp/releases/latest)
for Windows x64, Linux x64 and Linux ARM64. Download the model you need
separately and save it in the working directory used by the examples.
Use your own input images.

| Model | FP32 GGUF | Upstream checkpoint | License |
| --- | --- | --- | --- |
| DA2-S | [da2-s.gguf](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/da2-s.gguf) (94.6 MiB) | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) | Apache 2.0 |
| LAS2-S | [las2-s.gguf](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/las2-s.gguf) (23.0 MiB) | [LiteAnyStereo V2 Small](https://huggingface.co/tomtomtommi/LiteAnyStereoV2) | MIT |

See [model licenses and conversion details](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/MODEL-LICENSES.txt) and [SHA-256 checksums](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/SHA256SUMS.txt).

To convert other compatible checkpoints, see the [conversion scripts](scripts/README.md).

## Build and run

Use CMake 3.21+ and a C++17 compiler. Linux uses Make and the bundled ggml source.

```sh
cmake --preset linux-cpu
cmake --build --preset linux-cpu -j 4
ctest --preset linux-cpu
cli=tmp/builds/linux-cpu/examples/cli/stereo-cli
"$cli" --list-devices
"$cli" depth --model da2-s.gguf --input left.png --pfm relative.pfm
"$cli" stereo --model las2-s.gguf --left left.png --right right.png --pfm disp.pfm
```

Windows x64 with MinGW and Ninja builds the bundled ggml source by default on a fresh checkout.

```powershell
cmake --preset source-ggml -DBUILD_SHARED_LIBS=OFF
cmake --build --preset source-ggml -j 4
ctest --preset source-ggml
.\scripts\package-mingw.ps1
.\tmp\win-x64-cpu\stereo-cli.exe --version
```

The optional `windows-prebuilt` preset requires a separate llama.cpp b10621 CPU DLL bundle. See the
[platform guide](docs/da2-las2.md) for Windows packaging, Linux ARM64,
CUDA preparation and the optional `-C cmake/parity.cmake` model tests.
See [runtime.md](docs/runtime.md) for Windows DLL selection and ABI compatibility.

CPU is the default. Select a registered device explicitly with
`stereo-cli --device CUDA0 depth ...` after building the backend.
Use [scripts/](scripts/README.md) to create the weights and reference tensors.
The CLI and C++ library share the same graph code. The flat C API covers
the older Depth Anything surface.

## License and provenance

The Depth Anything implementation is derived from depth-anything.cpp.
See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for attribution and
the LiteAnyStereo license. ggml and llama.cpp retain their own licenses.
Model weights and datasets have separate terms.
