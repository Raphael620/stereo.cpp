# Development checklist

For DA2 and LAS2 use [the parity suite](da2-las2.md). The following checklist covers Windows development.

1. Configure with ggml from source (`cmake --preset source-ggml`).
2. Build the CLI and run `stereo-cli help`.
3. Configure once with `-DSTEREO_USE_PREBUILT_GGML=OFF` to catch accidental
   dependencies on a local DLL or import library.
4. Run `ctest --test-dir tmp/builds/build-source --output-on-failure`.
5. For graph changes, run an inference fixture and compare the PFM values (not
   just a colorized PNG). Record max absolute error, model quantization and
   ggml commit in the change description.

Keep model conversion scripts and UI changes in their own directories. A core
change should not require a Python environment, CUDA toolkit or a browser
runtime to compile.
