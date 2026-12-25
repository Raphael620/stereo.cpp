# DA2-S 和 LAS2-S 开发与验证

本轮用 C++17、ggml 0.22.0 和 GGUF 实现单目特征、相对逆深度、双目视差和几何转换。已有 GGUF 就能直接运行。PyTorch 仅用于离线转换和生成参考值。

## 运行现成程序

从 [v0.1.0 Release](https://github.com/Raphael620/stereo.cpp/releases/tag/v0.1.0) 下载对应平台的 CLI，解压后按任务单独下载 FP32 模型。将模型放在运行命令的当前目录，或将 `--model` 改为实际路径。使用现成权重无需安装 Python 或 PyTorch。

- 单目相对逆深度使用 [da2-s.gguf](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/da2-s.gguf)（94.6 MiB，Apache 2.0）。
- 双目视差使用 [las2-s.gguf](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/las2-s.gguf)（23.0 MiB，MIT）。

参见[模型许可与转换说明](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/MODEL-LICENSES.txt)和 [SHA-256 校验值](https://github.com/Raphael620/stereo.cpp/releases/download/v0.1.0/SHA256SUMS.txt)。请自行准备输入图像。下方 Linux 示例从项目父目录开始，使用预编译程序时将 `cli` 设为解压后的可执行文件路径。

```bash
cd stereo.cpp
cli=tmp/builds/linux-cpu/examples/cli/stereo-cli
pair=eval512/Adirondack
"$cli" --list-devices
"$cli" depth --model da2-s.gguf --input "$pair/0.png" --threads 4 --pfm relative.pfm --png relative.png
"$cli" stereo --model las2-s.gguf --left "$pair/0.png" --right "$pair/1.png" --threads 4 --pfm disp.pfm
```

Windows 用户完成源码构建和打包后，在仓库根目录运行。直接下载 Release 时，将 `$cli` 改为解压后的可执行文件路径。

```powershell
$cli = '.\tmp\win-x64-cpu\stereo-cli.exe'
$pair = '.\eval512\Adirondack'
& $cli depth --model da2-s.gguf --input "$pair/0.png" --threads 4 --pfm tmp/relative.pfm
& $cli stereo --model las2-s.gguf --left "$pair/0.png" --right "$pair/1.png" --threads 4 --pfm tmp/disp.pfm
```

DA2 的 PFM 保存相对逆深度，通常越大越近。PNG 仅供观察。LAS2 的 PFM 保存左视图视差，单位为像素。若要得到米制点云，使用实际双目标定替换下面的演示参数。

```bash
"$cli" stereo --model las2-s.gguf --left "$pair/0.png" --right "$pair/1.png" \
  --threads 4 --calib 300,300,255.5,159.5,0.06 --pfm disp.pfm \
  --depth-pfm z.pfm --ply cloud.ply
```

`--calib` 参数依次为 fx、fy、cx、cy（像素）和基线 B（米）。假设双目已水平校正且主点一致，视差 d = xL − xR，光轴深度 Z = fx × B / d。主点不同需先修正 d。缩放或裁剪后须同步调整内参与视差单位。无效深度记为 0，导出点云时跳过。示例点云只用于验证公式。

## 编码器复用与几何接口

[单目接口](../include/stereo_engine.hpp) 可通过 `image_outputs()` 查询深度类型、置信度、天空、位姿和高斯头。DA2-S 相对模型输出 `RelativeInverse`。`predict_depth` 对齐上游 image2tensor，按短边 518 和 14 的倍数做一次浮点三次插值。512×320 输入得到 826×518 网络网格，叠回原图需另行插值。

直接传张量时，先将 RGB 除以 255，逐通道减去 (0.485,0.456,0.406)，再除以 (0.229,0.224,0.225)。使用连续 float32 CHW，高宽都应能被 14 整除。加载后可跨帧复用同一个引擎。

```cpp
#include "stereo_engine.hpp"

bool infer(stereo::Engine& engine, const std::vector<float>& chw, int h, int w,
           stereo::DepthMap& depth, stereo::PatchFeatures& patches) {
    return engine.predict_da2_chw(chw, h, w, depth, patches);
}
// auto engine = stereo::Engine::load("da2-s.gguf", 4, "cpu");
// 检查 engine 非空后再传入 *engine。
```

| 需求 | 调用 | 行为 |
| --- | --- | --- |
| 仅特征 | `encode_patches(chw,h,w,patches)` | 执行 DINOv2，跳过 DPT |
| 仅深度 | `predict_da2_chw(chw,h,w,depth)` | 默认同一张图直接传递四层特征给 DPT |
| 两者 | `predict_da2_chw(chw,h,w,depth,patches)` | 主干只运行一次，额外读回四层特征 |

当前仍加载完整 DA2-S GGUF。块编号从 0 开始，提取 2、5、8、11 层，应用最终归一化并移除 CLS。每层 384 通道，主机内存布局为 `values[i][(y*grid_width+x)*channels+c]`。下游接入需核对权重、归一化、层号与 CLS 需求。`DA_FUSED=0` 可切换分图调试。公开接口尚未提供跨模型设备张量句柄。

[双目接口](../include/stereo_stereo.hpp) 通过 `StereoEngine::load` 和 `predict` 接收等尺寸、已校正的 8 位灰度、RGB 或 RGBA 图。图像视图借用缓冲区直到调用结束，行步长按字节计。宽高各自为 32 的倍数且不超过 2048，无自动缩放，最大视差 192 px。结果 `disparity_px` 始终使用像素，传入 `StereoIntrinsics` 可同时得到 `depth_m`。LAS2-S 使用独立的 FasterNet-T0、FPN、相关体、聚合、softmax 期望与九邻域上采样。两条路径共享 ggml 后端和 F32 逐点卷积等实现。

[几何接口](../include/stereo_geometry.hpp) 接受外部深度图、点云或高斯场，无需加载模型。整数坐标对应像素中心，相机轴向为右、下、前。`w2c` 是行主序世界到相机的 3×4 刚体变换，米制路径的平移以米计。

| 输入 | 操作 | 输出与限制 |
| --- | --- | --- |
| 视差、内参、基线 | `metric_depth` | `DepthMap`，类型 `ZMeters` |
| 米制光轴深度、相机 | `unproject` | 世界坐标 XYZ，拒绝相对深度 |
| 米制点云、相机 | `project_depth` | 最近像素保留最近正 Z，空洞为 0 |
| 高斯场 | `gaussian_centers` | 保留场景尺度的中心点，无光栅化 |
| 米制点云 | `export_xyz_ply` | ASCII XYZ |
| 高斯场 | `export_gaussian_ply_dc` | 仅保存球谐直流颜色，无法还原高阶系数 |

新增能力通过 C++17 提供，既有 [C ABI](api.md) 尚未覆盖。DA2 和 LAS2 均不预测 3DGS 或位姿。

## 构建与验收

使用 CMake 3.21 或更新版本，预设默认 Release。全新目录省略 `-C cmake/parity.cmake` 可运行 8 项无权重测试。加上该参数会校验参考文件并启用全部 14 项。路径写入 CMake 缓存，更换数据时重新传入 `-C`。额外六项覆盖 DA2 分图和单图、真实图片、LAS2 相关体、解码、整图。

### Linux x64

准备 GCC、G++、Make、CMake 和 OpenMP。Debian/Ubuntu 可安装 `build-essential cmake libgomp1`。在仓库根目录运行。

```bash
cmake --preset linux-cpu -C cmake/parity.cmake
cmake --build --preset linux-cpu -j 4
ctest --preset linux-cpu
```

该预设静态链接 ggml。系统仍需 glibc、libstdc++、libgcc 和 libgomp，用 `ldd` 检查。`GGML_NATIVE=ON` 会根据本机选择指令集，换 CPU 时按目标重新构建并验证。

### Windows x64

准备 MinGW-w64、Ninja、CMake，将同一套工具链的 bin 加入 PATH。以下命令假设测试张量与 GGUF 已放入 `tmp`。推荐源码构建。预编译模式需要额外下载兼容的 ggml DLL，详见 [运行库说明](runtime.md)。

```powershell
$env:STEREO_FIXTURES = (Resolve-Path tmp).Path
$env:STEREO_PAIR = (Resolve-Path eval512/Adirondack).Path
cmake --preset source-ggml -DBUILD_SHARED_LIBS=OFF -C cmake/parity.cmake
cmake --build --preset source-ggml -j 4
ctest --preset source-ggml
.\scripts\package-mingw.ps1

cmake --preset windows-prebuilt -C cmake/parity.cmake
cmake --build --preset windows-prebuilt -j 4
ctest --preset windows-prebuilt
```

[打包脚本](../scripts/package-mingw.ps1) 适用于静态编入 ggml 的 MinGW CPU 版本。脚本从构建缓存定位编译器，复制 CLI 和候选运行库，在只保留系统路径的环境检查启动。模型单独存放。预编译模式参见 [DLL 说明](runtime.md)。

### Linux ARM64

原生 ARM64 Linux 可直接使用 `linux-cpu`。交叉编译使用 [工具链文件](../cmake/linux-aarch64.cmake)，默认采用 `aarch64-linux-gnu-gcc/g++`。Debian/Ubuntu 可安装 `gcc-aarch64-linux-gnu g++-aarch64-linux-gnu qemu-user-static`。

```bash
export AARCH64_PREFIX=aarch64-linux-gnu-
export QEMU_LD_PREFIX=/usr/aarch64-linux-gnu
cmake --preset linux-arm64 -DCMAKE_CROSSCOMPILING_EMULATOR=/usr/bin/qemu-aarch64-static -C cmake/parity.cmake
cmake --build --preset linux-arm64 -j 4
ctest --preset linux-arm64
```

交叉编译可使用 Arm GNU 10.3 SDK 和 QEMU。将上面两行 export 替换为以下内容，路径末尾保留短横线。

```bash
export AARCH64_PREFIX=/opt/aarch64-linux-gnu/bin/aarch64-none-linux-gnu-
export QEMU_LD_PREFIX="$("$AARCH64_PREFIX"gcc -print-sysroot)"
```

QEMU 下真实图片的计算量较大。`linux-arm64` 测试预设将单项超时设为 2400 秒，并让 OpenMP 线程在等待时休眠。若需单独复查真实图，使用 `ctest --preset linux-arm64 -R '^da2-image-parity$' -V`。

目标为 AArch64 Linux，基线 armv8-a。仅编译可省略模拟器和参考文件参数。上板需匹配 ELF、动态加载器、glibc 和 OpenMP 等运行库。QEMU 只能验证功能，不能估算板端速度。当前构建调用 CPU，未接入 RKNN。

### CUDA 待验收

准备 CUDA Toolkit、兼容的宿主编译器、CMake 和 Ninja。Windows 在 x64 MSVC 开发终端操作，Linux 使用与 Toolkit 匹配的 GCC。先用 `nvcc --version` 检查环境。示例中的 89 对应计算能力 8.9，按目标替换。没有显卡也可指定架构编译，运行测试需要启用设备和驱动。

```bash
cmake --preset cuda -DCMAKE_CUDA_ARCHITECTURES=89 -C cmake/parity.cmake
cmake --build --preset cuda -j 4
tmp/builds/cuda/examples/cli/stereo-cli --list-devices
STEREO_PROFILE=1 ctest --preset cuda -V
STEREO_STRICT_DEVICE=1 STEREO_PROFILE=1 ctest --preset cuda -V
```

Windows 用 `$env:STEREO_PROFILE='1'` 和 `$env:STEREO_STRICT_DEVICE='1'` 单独设置变量。预设启用 ggml CUDA，模型测试显式选择 `CUDA0`。先在普通模式核对结果，再用严格模式定位不支持的节点。普通模式容许 CPU 回退，严格模式遇到目标后端不支持的图节点会失败。DA2 GPU 相对 L1 暂定阈值 1e-2，需用目标显卡复核。当前环境未找到可调用的 nvcc，尚未完成 CUDA 编译或实测。

## 从上游权重生成 GGUF 和参考数据

使用独立的 Python 环境安装 `scripts/requirements.txt` 和对应上游版本所需依赖。`DA2_SRC` 指向含 `depth_anything_v2/dpt.py` 的目录。LAS2 使用上游目录下的 `checkpoints/LAS2_S.pth`，转换时折叠 eval 模式的 BN，共 112 组卷积权重和偏置，224 个 F32 张量。

```bash
python -m pip install -r scripts/requirements.txt
export DA2_SRC=/path/to/Depth-Anything-V2
ckpt=/path/to/depth_anything_v2_vits.pth
las=/path/to/LiteAnyStereo-main
pair=eval512/Adirondack
python scripts/convert_da2_to_gguf.py --encoder vits --ckpt "$ckpt" --output da2-s.gguf
python scripts/convert_las2_to_gguf.py "$las" las2-s.gguf
python scripts/da2_fixture.py "$ckpt" da2-16.bin --grid 16 --width 12
python scripts/da2_fixture.py "$ckpt" da2-image.bin --image "$pair/0.png"
python scripts/las2_fixture.py "$las" "$pair/0.png" "$pair/1.png" .
```

参考双目图必须为 512×320，左右分别命名为 `0.png` 和 `1.png`。文件入口校验使用同一张左图。`cmake/parity.cmake` 默认从仓库根目录找两个 GGUF、两个 DA2 bin、`corr.bin`、`decode.bin` 和 `eval512/Adirondack`。可用绝对路径环境变量 `STEREO_FIXTURES` 指定数据根，`STEREO_PAIR` 指定图像目录，两个 LAS2 bin 也可位于数据根的 `las2/`。生成的参考文件应和权重、原始图片配套保存。

## 验证范围

| 目标 | 结果 |
| --- | --- |
| Windows x64 MinGW 源码版 / 预编译 ggml | 各 14/14 通过，另用隔离 PATH 的源码版 CLI 跑通两种模型 |
| Linux x64 源码版 | 14/14 通过 |
| Linux ARM64 交叉编译与 QEMU | 首轮 13 项通过，真实图在 600 秒超时，同一程序与输入单独重跑通过，深度相对 L1 为 8.16e-7 |
| ARM64 真机、CUDA | 待验证，CUDA 也尚未编译 |

重跑命令如下，先按 ARM64 构建一节设置 QEMU_LD_PREFIX。

```bash
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 /usr/bin/qemu-aarch64-static \
  tmp/builds/linux-arm64/tests/stereo-da2-parity da2-s.gguf da2-image.bin cpu eval512/Adirondack/0.png
```

## 数值与性能记录

Linux x64 Intel N150，4 线程，Release，DA2-S 相对模型，参考由上游 PyTorch 生成。相对 L1 定义为绝对差之和除以参考绝对值之和，CPU 测试阈值为 1e-4。尺寸按宽×高表示。

| 输入 | 4 层特征相对 L1 | 深度相对 L1 |
| --- | --- | --- |
| 168×224 固定张量 | 1.95e-6 至 3.01e-6 | 3.51e-7 |
| 518×518 固定张量 | 2.71e-6 至 4.14e-6 | 6.07e-7 |
| Adirondack 左图，输出 826×518 | 只比较最终预测 | 9.04e-7 |

换用 F32 patch 投影和 F32 逐点卷积后，小网格深度偏差从 2.45e-4 降至 3.51e-7。文件路径改用 DA2 一次浮点缩放后，真实图偏差从 7.25e-3 降至 9.04e-7。这里度量实现与上游的一致性，真实场景的距离误差还需要标定与真值。

LAS2-S [六场逐项结果](las2-eval512.json) 中，相对参考预测的逐场 MAE 为 5.41e-6 至 1.023e-5 px，全体最大绝对差 1.259e-4 px。相对真实视差的逐场 EPE 为 0.624 至 1.064 px。整图回归门限为 MAE ≤ 1e-3 px 且最大误差 ≤ 0.05 px。`eval512/manifest.json` 按场景名提供 `input_size`，每场包含两张 PNG、`ref.npy` 和 `gt.npy`。只对有限且正的真值统计 EPE、Bad1 和 Bad3。评测只需 NumPy 和 CLI。

```bash
python scripts/eval_las2.py "$cli" las2-s.gguf eval512 --output eval-results.json
STEREO_PROFILE=1 "$cli" stereo --model las2-s.gguf --left "$pair/0.png" --right "$pair/1.png" --threads 4 --repeat 7 --pfm disp.pfm
STEREO_PROFILE=1 "$cli" depth --model da2-s.gguf --input "$pair/0.png" --threads 4 --repeat 5
```

Windows x64 Core Ultra 7 155H，MinGW Release，源码版 ggml，4 线程，Adirondack。LAS2-S 512×320 已读入双目图，7 次 predict 均值 407.7 ms。DA2-S 826×518 包含每轮读图和预处理，5 次中位数 1777.5 ms。两项均排除模型加载，未剔除首轮，深度重复模式不写文件。计时口径不同，不能直接用两者比值估算模型速度差。

`STEREO_PROFILE=1` 输出节点数、图分段数、计算时间、显式主机输入输出字节和 ggml 工作区。LAS2 主工作区 28,557,312 B，DA2 主工作区 163,183,616 B。工作区不含全部进程内存，主机字节统计不含权重和调度器内部搬运。

### 量化实验

以 `"$cli" quantize da2-s.gguf da2-q8.gguf q8_0` 或将量化类型换为 `f16` 重现。仅变更 48 个 attention 和 MLP 权重矩阵，190 个张量保留 F32。以下是单个 168×224 固定输入与上游 F32 结果的对照。

| 存储 | 大小约 MiB | 4 层相对 L1 最大值 | 深度相对 L1 |
| --- | --- | --- | --- |
| F32 | 95 | 3.01e-6 | 3.51e-7 |
| F16 混合 | 55 | 8.86e-4 | 5.07e-4 |
| Q8_0 混合 | 36 | 2.98e-2 | 2.07e-2 |

两种压缩均超过当前 F32 回归门限。这个小样本不能代表任务精度或 NPU INT8 效果。LAS2 仍用 F32。后续应在目标硬件测每种精度的实际内核、回退、访存和延迟，再用真实图和下游指标选择保留高精度的层。远距离视差小时，同样的像素误差会造成更大的深度误差。

## 后续开发顺序

1. 先让第二个真实下游头直接消费 DA2 设备特征，核对各层语义和权重，统计少回读的字节数。保留主机接口作为逐层校验入口。
2. 固定尺寸连续帧复用图、索引与工作区，分别测首帧、稳态中位数和 P90，核对动态尺寸切换。
3. LAS2 目前先计算整行两两相关再取视差带。按特征图 H、W 和视差档数 D，尝试把中间元素数从 H×W² 改为 H×W×D。保留通用矩阵乘基线，在各设备单独判断是否值得专用内核。
4. CUDA 先验证显式设备、严格模式和精度，再测注意力、卷积与相关体的热点。ARM64 真机先验指令集、运行库和逐层误差。量化按设备和任务设门限。
5. 多视图编码器、相机头和点图接入前，先明确视图顺序、世界坐标、尺度和置信度，再扩展 VGGT 类重建模型。DA3 新增功能和专有 NPU 后端暂缓。
