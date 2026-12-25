# Fast-FoundationStereo 集成调研与 native GGML 计划

本文记录对 `../Fast-FoundationStereo` 的源码、序列化
checkpoint 和 ONNX 导出的核对结果。FFS 是 `stereo.cpp` 早期调研的双目
模型，运行时路线是 GGUF 权重 + ggml 图；官方 ONNX 仅用于离线数值对照，
不进入核心运行时，也不改变全局 `--device` 后端语义。

## 1. 模型和输入输出

FFS 的 PyTorch 入口是 `core/foundation_stereo.py` 中的
`FastFoundationStereo`。它接收一对已经校正、去畸变且极线水平的 RGB 图像：

```text
left_image   [1, 3, H, W] float32
right_image  [1, 3, H, W] float32
```

官方单图 ONNX 导出可作为 native graph 的 golden reference：

| 文件 | 输入形状 | 输出形状 | 节点数 | opset |
| --- | --- | --- | ---: | ---: |
| `output_onnx/ffs_480x640.onnx` | `[1,3,480,640]` × 2 | `[1,1,480,640]` | 5600 | 17 |
| `output_onnx/ffs_dynamic.onnx` | `[1,3,height,width]` × 2 | `[1,1,height,width]` | 7489 | 17 |

输入名为 `left_image`、`right_image`，输出名为 `disparity`，类型为
float32；图中包含 `GridSample`、`Einsum`、5-D `Conv`/`ConvTranspose`。
这些文件只供 `scripts/ffs_onnx_smoke.py` 等离线工具使用，stereo.cpp 不
链接 ONNX Runtime。

视差单位是输入图像像素。深度转换使用双目标定参数：

```text
depth_m = fx * baseline_m / max(disparity, epsilon)
```

FFS 的 `K.txt` 约定为第一行按行展开的 3×3 内参矩阵，第二行 baseline（米）。
输入缩放时同步缩放 `fx/fy/cx/cy`；恢复到源图尺寸时，视差按横向缩放因子恢复。

## 2. 预处理和约束

1. 读取 RGB（灰度/IR 可复制成 3 通道），左右图保持原顺序。
2. resize 到 manifest 的 `image_size`；高、宽为 32 的倍数。
3. 转 float32、NCHW，执行 ImageNet 归一化：

   ```text
   (pixel / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
   ```

4. native graph 输出 `[H,W]` 视差，裁剪负值；公共后处理负责深度和导出。

FFS 依赖校正后的双目对。未校正、鱼眼畸变、左右图交换都会造成系统性错误；
这些检查应在 CLI/API 层给出明确错误或警告。

## 3. Checkpoint 与 GGUF 协议

已检查官方文件：

```text
weights/model_best_bp2_serialize_20_30_48.pth   616 state_dict entries
weights/model_best_bp2_serialize_unknow.pth      722 state_dict entries
```

两者都是序列化 `FastFoundationStereo` 模块。主模型的关键结构为
EdgeNeXt Feature、`proj_cmb`、GWC/concat cost volume、3-D hourglass、
classifier、ContextNet 和 Selective Conv-GRU。`20_30_48` 的默认 args 为
`vitl / max_disp=416 / valid_iters=8 / corr_levels=2 / corr_radius=4`；
固定 480×640 导出配置通过 YAML 覆盖为 `max_disp=128`、`normalize=true`。

转换命令：

```powershell
python scripts\convert_ffs_to_gguf.py `
  --model ../Fast-FoundationStereo\weights\model_best_bp2_serialize_20_30_48.pth `
  --output models\fast-foundation-stereo\20_30_48\model.gguf `
  --config ../Fast-FoundationStereo\output_onnx\ffs_480x640.yaml
```

GGUF 使用 `fast-foundation-stereo.*` 命名空间。所有推理权重（含 BatchNorm
running statistics）原样保留；`dx` 从 `corr_radius` 派生，
`num_batches_tracked` 是训练 bookkeeping，不写入文件。`--config` 只覆盖
图结构参数，不会静默丢弃权重。

模型目录：

```text
models/fast-foundation-stereo/<variant>/
  model.gguf                 # native ggml runtime input
  config.yaml                # graph/export configuration
  manifest.json               # hashes, source, ABI and preprocessing contract
  reference/                  # optional offline ONNX/PyTorch fixtures
```

## 4. Native GGML CPU 图（当前实现顺序）

按阶段验收，任何阶段都要和官方 PyTorch/ONNX fixture 对比：

1. 双输入 RGB 归一化、EdgeNeXt Feature backbone；
2. `proj_cmb`、GWC volume、concat volume；
3. 3-D `corr_stem`/hourglass/classifier 和 disparity regression；
4. context backbone、1-D correlation lookup、Selective Conv-GRU；
5. context upsample 输出全分辨率视差并接入 `StereoFrame`/`DisparityResult`。

ggml 0.22.0 已提供 2-D/3-D convolution、transpose convolution、pool、
upsample 等基础算子。FFS 仍需要专用的 GWC 构造和 1-D lookup（必要时先以
CPU 自定义 op 实现），不能把 ONNX 节点机械翻译成一串未验证的图。

## 5. 后端边界

设备由进程级 `--device` 统一选择，和 FFS/Depth Anything 模型无关。当前只
验收 CPU；CPU 数值和内存稳定后，再评估 BLAS、CUDA、Vulkan、WebGPU、
OpenVINO、OpenCL。后端覆盖矩阵见 [`../ggml-backends.md`](../ggml-backends.md)。

ONNX/TensorRT 可以继续作为离线研究工具或独立部署项目，但不添加到
`stereo_engine` 的运行时 ABI，也不作为 FFS 的“集成完成”判据。
