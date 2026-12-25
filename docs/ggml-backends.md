# ggml 后端适配备忘

这是 `stereo.cpp` 针对 ggml 0.22.0（llama.cpp b10621）后端的长期备忘。
它记录的是项目级决策和已经核对过的边界，后续实现优先查这里；只有当
ggml 升级或需要新增算子时，才回到对应后端源码重新确认。

## 当前策略

CPU 是唯一已验证的 FFS/Depth Anything 基线。普通构建默认只部署
`ggml-base.dll`、`ggml.dll` 和一个 CPU ISA DLL；GPU/加速器 DLL 需要显式
开启 `STEREO_DEPLOY_GGML_BACKENDS=ON` 或列出
`STEREO_GGML_BACKEND_DLLS`。引擎默认使用 CPU。设备选择是 CLI/运行时的
全局配置，使用
`--device auto`、`--device CUDA0` 等选项；模型类型不会改变后端，也没有模型
专用设备配置。`--list-devices` 可在不加载模型时枚举
ggml 注册设备。

FFS 的计算图包含 3-D cost volume/hourglass、3-D 卷积、相关性采样和 GRU
迭代。因此不能根据“后端能跑 Depth Anything”推断“后端能跑 FFS”；新
后端必须先通过逐算子覆盖率检查，再做数值 fixture 和性能对比。

## 后端矩阵（ggml 0.22.0）

| 后端 | 构建开关 | 已核对的适配事实 | 对 FFS 的结论 |
| --- | --- | --- | --- |
| CPU | `GGML_CPU=ON`（默认），可配 `GGML_OPENMP=ON`、ISA 变体 | 通用 CPU 调度器对未特殊限制的算子返回支持；源码覆盖 `IM2COL_3D`、`CONV_3D`、`CONV_TRANSPOSE_2D`、`POOL_2D`、`UPSCALE`、`PAD` 等。`MUL_MAT` 要求右侧类型为 F32 或 CPU 向量点积类型；`CONV_2D` 要求输入连续。 | 当前唯一验收后端。先完成 FFS CPU 图、内存峰值和数值基线。 |
| BLAS | `GGML_BLAS=ON`，需 CBLAS/BLAS vendor | 这是 CPU 上的覆盖层，不是完整算子后端；只接管满足尺寸、连续性和类型条件的 `MUL_MAT`，另有 `OUT_PROD`。不满足条件会回到 CPU fast path。 | 可作为后续 CPU matmul 优化；不能解决 FFS 的 cost volume/3-D 算子。 |
| CUDA | `GGML_CUDA=ON`，需 CUDA Toolkit | CUDA dispatch 覆盖 `IM2COL_3D`、`CONV_2D`、`CONV_2D_DW`、`CONV_TRANSPOSE_2D`、`POOL_2D`、`UPSCALE` 等；0.22.0 dispatch 中没有 FFS 所需的 `CONV_3D` 路径。 | 暂不作为 FFS 完整后端。需要自定义 3-D kernel 或接受 CPU fallback 后再评估。 |
| WebGPU | `GGML_WEBGPU=ON`，非 Emscripten 构建需 Dawn | 支持 F32/F16 基础逐元素、`MUL_MAT`、`ROPE`、`CONV_2D`、`CONV_2D_DW`、`UPSCALE` 等；不提供 FFS 需要的 3-D 卷积链路。受 storage-buffer 限制影响，大体积 volume 还要单独测。 | 作为浏览器/跨平台方向保留，不进入当前 FFS 实现。 |
| Vulkan | `GGML_VULKAN=ON`，需 Vulkan SDK/glslc/SPIR-V headers | shader/dispatch 覆盖 `IM2COL_3D`、`CONV_2D`、`CONV_TRANSPOSE_2D`、`CONV_3D`、`POOL_2D`、`UPSCALE`，并有算子支持检查和设备限制。 | 是后续最值得验证的 GPU 路径，但必须先补 FFS 图的 `GridSample`/动态 lookup 等覆盖测试。 |
| OpenVINO | `GGML_OPENVINO=ON`，需 OpenVINO Runtime + OpenCL | 以图转换/推理为主，0.22.0 `op_table` 主要覆盖 `GET_ROWS`、`MUL_MAT`、`ROPE`、归一化、逐元素等；没有本项目需要的 FFS 3-D 卷积实现。 | 作为 Intel CPU/NPU 的后续实验，不是当前 FFS 路线。 |
| OpenCL | `GGML_OPENCL=ON`，需 OpenCL + Python（可嵌入 kernel） | 支持逐元素、`MUL_MAT`、`CONV_2D`、`IM2COL`、`UPSCALE`、`PAD` 等；`supports_op` 明确没有 `CONV_3D`，并且部分量化/shape 会回退 CPU。 | 暂不支持 FFS 全图；后续可评估 2-D backbone 或自定义 3-D kernels。 |

表中的“没有”指该版本后端的 dispatch/`supports_op` 没有对应路径，不
代表理论上无法实现。任何自定义 op 都必须同时补 shape inference、CPU
reference kernel、后端实现、`supports_op` 和测试。

## CPU 验收顺序

1. 以 FFS 官方固定 ONNX（480×640）作为 golden 输入/输出，只验证图协议，
   不把 ONNX Runtime 引入核心库。
2. 将模型拆成 ggml 图时，先实现 2-D backbone 和预处理，再实现 GWC/concat
   volume；每一步都保存 F32 中间张量 fixture。
3. 接入 3-D aggregation/hourglass，记录每个阶段的 tensor shape、字节数和
   peak arena；禁止隐式创建无法回收的大临时张量。
4. 最后实现 correlation lookup、Selective Conv-GRU 和 upsample；与 ONNX
   输出比较相对误差、无效视差比例和深度误差。
5. CPU 通过后，再按 Vulkan → CUDA → WebGPU/OpenCL/OpenVINO 的顺序评估，
   每次只开启一个后端，并保留 CPU fallback 作为对照。

## 常用决策规则

* `supports_op == false` 时，优先让调度器明确回到 CPU；不要在模型代码中
  写后端名称分支。
* 需要后端特化的算子，放到 `backends/<model>/<backend>/`，公共图逻辑留在
  `src/`，并提供 CPU reference 实现。
* 只有通过数值 fixture 和性能数据后，才把后端从实验开关提升为发布支持。
* 升级 ggml 后先重新生成这张矩阵；不能把旧版本的覆盖结论带到新 ABI。
