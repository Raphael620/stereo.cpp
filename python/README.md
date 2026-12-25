# Python bindings (planned)

Python bindings belong to this peripheral layer and should load the optional
shared `stereo_engine`/`stereo_capi` library with `ctypes` or cffi. Keep NumPy
conversion and notebook helpers here; do not make Python a dependency of the
CLI or the C++ build.
