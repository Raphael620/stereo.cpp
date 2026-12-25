# stereo.cpp Web UI (placeholder)

The web UI is intentionally outside the inference target. A future UI can use
the same `stereo_capi` ABI through a small HTTP service or a native host, and
can reuse the llama.cpp UI patterns from `llama.cpp-0.3.0/tools/ui` without
adding Node/Svelte dependencies to the engine build.

Keep request validation, image uploads, previews and job management here. The
core library should receive a model path plus decoded frames and return typed
depth/pose/point-cloud results.
