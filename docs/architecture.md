# Architecture

The CLI dispatches by task. Registry entries describe model families.
The concrete loader checks the GGUF metadata and tensor layout. Use the
loaded model's capabilities when deciding which outputs to request.

```text
image / normalized CHW  -> stereo::Engine       -> DA2 DINOv2 -> patches
                                                            -> DPT -> relative inverse depth
rectified image pair    -> stereo::StereoEngine -> LAS2-S    -> disparity in pixels
                              | shared loader, graph ops, backend and ggml scheduler
                              v
                        CPU / optional CUDA

disparity + calibration -> metric_depth -> ZMeters -> unproject -> metric XYZ
metric XYZ + camera     -> project_depth -> ZMeters
GaussianScene           -> gaussian_centers -> XYZ in the original scene scale
```

[Geometry](../include/stereo_geometry.hpp) is independent of model execution.
Callers can supply existing depth maps, point clouds and Gaussian scenes.
Each operation declares required scale, coordinate frame and pixel grid.
The API does not infer a metric scale from a filename or a tensor shape.

For DA2, `DinoBackbone::build_feats_graph` supplies four normalized token
tensors to DPT in one graph. Host feature capture is optional. Public
`PatchFeatures` owns host memory. The LAS2 graph uses its own FasterNet and
cost aggregation, sharing backend primitives with DA2. The CLI has no model
math. See the [API examples](da2-las2.md) for lifetimes and units.

## Adding a model

1. Register the architecture in [the registry](../include/stereo_model_registry.h)
   and document supported metadata, input normalization and output units.
2. Validate tensors and connect the appropriate facade. Reuse shared graph
   builders for compatible networks. Keep camera geometry outside the network.
3. Add deterministic upstream references for feature taps and final outputs.
   Test non-square inputs, invalid shapes and requested-device behavior.
4. Compare end-to-end accuracy, memory and latency on each supported device.
   Record any fallback and transfers before adding specialized kernels.

The [backend notes](ggml-backends.md) provide background. Coverage depends on
operator shapes and the actual hardware. The [validation guide](da2-las2.md)
lists the tested configurations.
