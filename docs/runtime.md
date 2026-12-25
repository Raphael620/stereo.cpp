# ggml runtime contract

The checked-in headers are ggml **0.22.0**, matching llama.cpp 0.3.0 / nightly
b10621. In pre-built mode the engine links these split libraries:

| Library | Role |
| --- | --- |
| `ggml-base.dll` | tensor types, graph builder, GGUF and backend registry |
| `ggml-cpu-*.dll` | CPU kernels and thread pool |
| `ggml.dll` | dynamic backend loader/registry entry points |

The CPU package contains several ISA-specific DLLs. CMake prefers
`ggml-cpu-x64.dll` when it is present. For a tuned deployment, set
`STEREO_GGML_BIN_DIR` to a directory containing the desired ISA DLL (or replace
the copied DLL after the build). Optional backend plugins (`ggml-cuda*.dll`,
`ggml-vulkan*.dll`, `ggml-metal*.dll`, and similar) are not deployed by default.
Enable discovery with `-DSTEREO_DEPLOY_GGML_BACKENDS=ON`, or provide an explicit
list with `-DSTEREO_GGML_BACKEND_DLLS="..."`. All DLLs must remain ABI-compatible
with the headers and import libraries. The engine defaults to CPU. Select a
backend globally with the CLI (`--device auto`, `--device CUDA0`, etc.); this
choice is shared by every model branch and is never inferred from model metadata.

Windows builds using MSVC or the optional pre-built DLLs may need the Microsoft Visual C++ runtime
(`MSVCP140.dll`/`VCRUNTIME140.dll`). Install the current x64 VC++ Redistributable
on deployment machines when it is not already present; it is not copied into
the project output because it is a system component.

## Import libraries

llama.cpp's Windows release archive often ships DLLs without `.lib` files.
When MinGW `gendef` and `dlltool` are available, `cmake` generates import
libraries in `tmp/builds/build/stereo-ggml-imports/`; they are disposable build
products.
For MSVC, generate `.lib` files with `lib /def:ggml-base.def` (and the other
DLLs) or pass `-DSTEREO_GGML_LIB_DIR` to a directory that already contains
vendor import libraries.

## Upgrading llama.cpp

Do not silently mix arbitrary nightly DLLs with an older engine. First verify
the ggml minor version and exported symbols, then configure a clean build. A
planned update should:

* update `STEREO_GGML_ROOT` and the documented version;
* run the GGUF `info` smoke test and a numerical fixture;
* record changed operators/backends and the llama.cpp commit here;
* publish the matching DLL set beside the executable.

If a DLL cannot be loaded, run `stereo-cli help` first (it does not initialize
ggml), then `stereo-cli info --model ...` and inspect the Windows loader error.
