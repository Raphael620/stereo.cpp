# Embedding API

The new DA2 feature, LAS2 stereo and geometry interfaces are C++17 APIs in
[stereo_engine.hpp](../include/stereo_engine.hpp),
[stereo_stereo.hpp](../include/stereo_stereo.hpp) and
[stereo_geometry.hpp](../include/stereo_geometry.hpp).
See the [examples and units](da2-las2.md). They have no matching flat C ABI yet.

For C, Go, Rust and other FFI consumers, include `stereo_capi.h`. Ownership is
explicit: arrays returned by the API are released with the matching
`stereo_capi_free_*` function, never with the caller's allocator.

```c
#include "stereo_capi.h"

stereo_ctx *ctx = stereo_capi_load("depth-anything-base-q4_k.gguf", 4);
int h = 0, w = 0;
float *depth = stereo_capi_depth_path(ctx, "photo.jpg", &h, &w);
if (depth) {
    /* depth is h*w row-major float32 values */
    stereo_capi_free_floats(depth);
}
stereo_capi_free(ctx);
```

The legacy load functions above select the CPU backend. Applications that own
runtime/device configuration can use the explicit variants instead:

```c
stereo_ctx *ctx = stereo_capi_load_device("model.gguf", 4, "CUDA0");
/* or "auto", "Vulkan0", "none" (CPU), ... */
```

`device` is global runtime configuration and is independent of the model. A
nested load uses `stereo_capi_load_nested_device()` and applies the same device
selection to both model branches.

`stereo_capi_depth_dense` additionally returns confidence/sky maps and camera
pose where the loaded model supports them. `stereo_capi_points_multi` and
`stereo_capi_points_stream_buffer` expose the multi-view reconstruction paths.
Call `stereo_capi_abi_version()` before loading a dynamically linked plugin if
the host needs to negotiate the header version.

For C++, prefer `stereo_engine.hpp`; it hides the legacy `da::` implementation
namespace and exposes move-only RAII ownership.
