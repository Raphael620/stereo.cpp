# Conversion scripts

These scripts are optional tooling; they are not imported by the C++ engine.
Create a Python environment only when converting a PyTorch checkpoint:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r scripts\requirements.txt
# DA2-S and LAS2-S
$env:DA2_SRC = 'D:\models\Depth-Anything-V2'
python scripts\convert_da2_to_gguf.py --encoder vits --ckpt depth_anything_v2_vits.pth --output da2-s.gguf
python scripts\convert_las2_to_gguf.py D:\models\LiteAnyStereo-main las2-s.gguf

# Optional DA3 conversion
python scripts\download_model.py --repo depth-anything/DA3-BASE --out models\DA3-BASE
python scripts\convert_da3_to_gguf.py --model models\DA3-BASE --output models\depth-anything-base-f32.gguf
```

[DA2 and LAS2 instructions](../docs/da2-las2.md) cover the reference
scripts, 14 tests, CMake fixture locations and eval512. Conversion requires
the upstream Python model sources. LAS2-S reads checkpoints/LAS2_S.pth
under the supplied source directory.

The converters write the structural and preprocessing metadata consumed by the
loader. Quantization is performed by `stereo-cli quantize`, which keeps the
runtime independent of Python. The scripts are kept in a separate directory
so downstream packages can omit them from a minimal deployment.

## Fast-FoundationStereo offline reference and GGUF conversion

`convert_ffs_to_gguf.py` converts the upstream serialized `.pth` checkpoint to
the native `fast-foundation-stereo.*` GGUF schema consumed by the ggml adapter.
Run it in the FFS environment because the serialized module imports `timm`:

```powershell
python scripts\convert_ffs_to_gguf.py `
  --model ../Fast-FoundationStereo\weights\model_best_bp2_serialize_20_30_48.pth `
  --output models\fast-foundation-stereo\20_30_48\model.gguf `
  --config ../Fast-FoundationStereo\output_onnx\ffs_480x640.yaml
```

The converter prints every exported state_dict key and shape by default; use
`--quiet` for release builds. It never embeds ONNX and does not add ONNX
Runtime to the C++ engine.

The optional `ffs_onnx_smoke.py` helper inspects an FFS single-ONNX export and
can run a CPU-only check with ONNX Runtime. It does not add ONNX Runtime to the
C++ build:

```powershell
python scripts\ffs_onnx_smoke.py `
  --model ../Fast-FoundationStereo\output_onnx\ffs_480x640.onnx `
  --left sample\fast-foundation-stereo\left.png `
  --right sample\fast-foundation-stereo\right.png `
  --run
```

The helper verifies the `left_image`/`right_image` → `disparity` contract and
prints finite-value statistics for comparison with the native ggml graph. The
exact preprocessing and depth conversion contract is documented in
[`docs/models/fast-foundation-stereo.md`](../docs/models/fast-foundation-stereo.md).
