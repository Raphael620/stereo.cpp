# Model format and conversion

The engine reads GGUF. Use the [conversion tools](../scripts/README.md) and
[reference generation steps](da2-las2.md) from this repository. Preserve
checkpoint identity, converter version, hash and precision with each model.

- **Depth Anything V2 Small** uses the relative ViT-S/14 checkpoint. The
  DA2 conversion includes the backbone and DPT. The C++ encoder-only call
  skips DPT execution and still loads the full file.
- **LAS2-S** uses `general.architecture=las2-s`, `las2.version=1`,
  `las2.max_disp=192` and 224 float32 tensors. The converter folds inference
  batch normalization into convolution weights and biases. It expects
  FasterNet-T0 and the Small aggregation/upsampling heads.
- **Depth Anything 3** retains the existing graph and converter. Capabilities
  such as pose and Gaussian heads depend on the checkpoint.
- **Fast-FoundationStereo** has separate [conversion and component
  notes](models/fast-foundation-stereo.md). Its checkpoints are incompatible
  with the LAS2-S adapter.

Consult the [backend notes](ggml-backends.md) and
[model registry](../include/stereo_model_registry.h) for extension points.
