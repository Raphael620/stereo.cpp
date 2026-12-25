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

## Quick Start

### Run LAS2-S on a stereo pair

1. Download and extract the [CPU CLI for Windows x64, Linux x64 or Linux ARM64](https://github.com/Raphael620/stereo.cpp/releases/tag/v0.1.0).
2. Save [las2-s.gguf](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/las2-s.gguf) next to the executable.
3. Add your **rectified** left and right images as `left.png` and `right.png`.
   Use the same dimensions for both images. Width and height must each be a
   multiple of 32 and at most 2048 pixels. For example, 512 × 320 works.

Open a terminal in that directory. **LAS2-S needs no calibration parameters to
estimate disparity.** Corresponding points must already lie on the same row.
The CLI does not undistort, rectify or resize the pair.

**Windows PowerShell**

```powershell
.\stereo-cli.exe stereo --model las2-s.gguf --left left.png --right right.png --threads 4 --pfm disp.pfm
```

**Linux**

```sh
./stereo-cli stereo --model las2-s.gguf --left left.png --right right.png --threads 4 --pfm disp.pfm
```

`disp.pfm` stores floating-point **disparity in pixels** at the input resolution.
For each left-image pixel, `d = x_left - x_right`. Larger disparities generally
indicate closer objects. LAS2-S has a maximum disparity of 192 pixels.

### Optional metric depth and point cloud

Use `--calib fx,fy,cx,cy,baseline_m` with the rectified camera intrinsics
in pixels and the stereo baseline in metres. **Replace the example values
below with your calibration at the input resolution.**

**Windows PowerShell**

```powershell
.\stereo-cli.exe stereo --model las2-s.gguf `
  --left left.png --right right.png --threads 4 --pfm disp.pfm `
  --calib "500,500,255.5,159.5,0.06" --depth-pfm depth.pfm --ply cloud.ply
```

**Linux**

```sh
./stereo-cli stereo --model las2-s.gguf \
  --left left.png --right right.png --threads 4 --pfm disp.pfm \
  --calib "500,500,255.5,159.5,0.06" --depth-pfm depth.pfm --ply cloud.ply
```

The CLI uses calibration only after inference. It assumes the rectified
left and right principal points have the same horizontal coordinate.
`depth.pfm` stores optical-axis depth in metres (`Z = fx × baseline_m / d`).
For example, a 500 px focal length, a 0.06 m baseline and a 15 px disparity
give 2 m. `cloud.ply` contains XYZ points in the left camera frame, in metres.
If you resize or crop the images, adjust the intrinsics accordingly.

### Run DA2-S on a single image

Download [da2-s.gguf](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/da2-s.gguf)
into the same directory. DA2-S produces relative inverse depth from one image.

```powershell
.\stereo-cli.exe depth --model da2-s.gguf --input left.png --pfm relative.pfm
```

```sh
./stereo-cli depth --model da2-s.gguf --input left.png --pfm relative.pfm
```

## Model downloads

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
