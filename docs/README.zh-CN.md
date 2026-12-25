# stereo.cpp 中文文档

从 [DA2 与 LAS2 使用、编译与验证指南](da2-las2.md) 开始。当前主线是 x64 CPU 上的单目编码器、双目视差与重建几何，交叉编译 Linux ARM64，预留 CUDA 验收路径。

- [架构](architecture.md) 说明模型、后端和几何接口的边界。
- [模型](models.md) 和 [转换工具](../scripts/README.md) 说明 GGUF、上游源码和参考张量。
- [嵌入接口](api.md) 区分已有 C ABI 和新增 C++17 接口。
- [运行库](runtime.md) 记录 Windows 预编译 ggml 的选择方式。
- [六场双目误差](las2-eval512.json) 包含逐场指标和模型哈希。

推理仅使用 C++17 与 ggml 0.22.0。`ggml/` 为随仓库提供的源码，`runtime/llama-b10621-bin-win-cpu-x64/` 是可选 Windows x64 运行库的本地安装路径，需另行下载。构建目录位于 `tmp/builds/`。
