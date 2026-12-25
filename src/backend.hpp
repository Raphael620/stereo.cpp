#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <functional>
#include <vector>
#include <memory>
#include <cstdint>
#include <cstddef>
#include <string>

namespace da {

// Owns host buffers for graph inputs so they outlive a compute() call.
struct GraphInputPool {
    std::vector<std::vector<float>> bufs;
    float* keep(const float* src, size_t n) {
        bufs.emplace_back(src, src + n);
        return bufs.back().data();
    }
    std::vector<std::vector<int32_t>> ibufs;
    int32_t* keep_i32(const int32_t* src, size_t n) {
        ibufs.emplace_back(src, src + n);
        return ibufs.back().data();
    }
};

class Backend {
public:
    // Selects one ggml device from the process-wide backend registry.  The
    // selection is deliberately model-agnostic: callers choose it once and
    // every model graph uses the resulting backend.  An empty value, "cpu" or
    // "none" selects the verified CPU path; "auto" discovers a GPU/accelerator;
    // otherwise the value is matched against a registered device name (for
    // example "CUDA0" or "Vulkan0").
    explicit Backend(const std::string& device = {});
    ~Backend();
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    // Name of the selected compute device ("cpu" or a registry device name).
    const std::string& device_name() const { return device_name_; }
    // False when an explicitly requested device could not be found or
    // initialized.  In that case the backend is still safe to destroy, but an
    // Engine must reject the load instead of silently changing devices.
    bool valid() const { return valid_; }
    // True when the active backend is NOT the CPU backend (a GPU/accelerator was
    // selected). Drives weight offload: when false, the loader keeps using the
    // gguf host tensors directly (zero-copy CPU path, byte-identical to before).
    bool is_offloading() const { return offloading_; }
    // The underlying ggml backend handle (GPU or CPU). Exposed so the loader can
    // allocate + upload the offloaded weights onto the SAME backend graphs run on.
    ggml_backend_t handle() const;

    // Register a 1-D F32 input tensor; data is copied into `pool` and uploaded
    // AFTER graph allocation. Returns the graph leaf tensor.
    ggml_tensor* add_graph_input(ggml_context* ctx, GraphInputPool& pool,
                                 const float* host, size_t n);
    // Register an N-D F32 input tensor (ne[0]=fastest). prod(ne)=n total floats.
    ggml_tensor* add_graph_input_nd(ggml_context* ctx, GraphInputPool& pool,
                                    const float* host, const int64_t* ne, int n_dims);
    // Like add_graph_input_nd but BORROWS `host` (no copy into the pool). `host`
    // MUST outlive the compute() call (e.g. a persistent cached buffer). Used for
    // the cached UV positional embedding to skip its per-forward memcpy.
    ggml_tensor* add_graph_input_nd_borrow(ggml_context* ctx,
                                    const float* host, const int64_t* ne, int n_dims);
    // Register an N-D I32 input tensor (e.g. RoPE positions). prod(ne)=n total ints.
    ggml_tensor* add_int32_input_nd(ggml_context* ctx, GraphInputPool& pool,
                                    const int32_t* host, const int64_t* ne, int n_dims);
    // Build -> alloc (persistent gallocr) -> upload inputs -> compute -> read output.
    // Default graph-node budget for the metadata context. Multi-view graphs scale this
    // with their view count (see dino_backbone) so large windows don't overflow the pool
    // and abort (ggml_new_object hard-asserts on overflow — it can't be caught).
    static constexpr size_t kDefaultGraphNodes = 49152;
    // graph_nodes overrides the node budget for this call (0 => kDefaultGraphNodes).
    bool compute(const std::function<ggml_tensor*(ggml_context*)>& build,
                 std::vector<float>& out, size_t graph_nodes = 0);
    // Like compute but also reads back tensors registered via capture() during build.
    bool forward_capture(const std::function<ggml_tensor*(ggml_context*)>& build,
                         std::vector<float>& out, size_t graph_nodes = 0);
    void capture(ggml_tensor* t, std::vector<float>* dst);  // read this node back too
    // Allocate a persistent backend buffer for all tensors in `ctx` (for ResidentKV).
    // The buffer is on THIS backend (must match the compute gallocr's backend).
    ggml_backend_buffer_t allocate_ctx_tensors(ggml_context* ctx);
    // Register an extra graph root that compute()/forward_capture() will
    // ggml_build_forward_expand (in registration order, BEFORE the output) WITHOUT
    // reading it back. For resident K/V write (ggml_cpy) nodes. Cleared each compute.
    void add_graph_root(ggml_tensor* t);
    void set_n_threads(int n);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string device_name_ = "cpu";
    bool        offloading_  = false;  // true iff `backend` is a non-CPU device
    bool        valid_       = true;
    int         n_threads_   = 1;
};

// Backend discovery is intentionally separate from model loading.  This is
// the equivalent of llama.cpp's --list-devices path and does not load a model.
struct DeviceInfo {
    std::string name;
    std::string description;
    bool is_cpu = false;
    size_t memory_free = 0;
    size_t memory_total = 0;
};
std::vector<DeviceInfo> list_devices();

}  // namespace da
