#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace stereo::ffs {

// Graph contract read from fast-foundation-stereo.* GGUF metadata. Values are
// intentionally plain C++ types so model discovery remains independent from a
// particular ggml backend.
struct Config {
    std::string architecture;
    std::string checkpoint_name;
    std::string source;
    std::string vit_size = "vitl";
    std::string input_layout = "nchw-f32-rgb";
    std::string output_layout = "nchw-f32-disparity";
    std::string ggml_version = "0.22.0";
    std::vector<int32_t> image_size;
    std::vector<int32_t> hidden_dims;
    int32_t max_disp = 0;
    int32_t valid_iters = 0;
    int32_t corr_levels = 0;
    int32_t corr_radius = 0;
    int32_t n_downsample = 0;
    int32_t n_gru_layers = 0;
    int32_t cv_group = 0;
    int32_t concat_channel = 0;
    int32_t volume_dim = 0;
    bool normalize = true;
};

// Owns the GGUF mapping and host tensor storage for one FFS model. This loader
// is deliberately separate from the Depth Anything loader: FFS has a different
// metadata schema and must not be routed through DA's ViT/DPT assumptions.
class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    bool load(const std::string& path);
    const Config& config() const { return config_; }
    ggml_tensor* tensor(const std::string& name) const;
    std::vector<std::string> tensor_names() const;
    std::size_t tensor_count() const { return tensors_.size(); }

private:
    void clear();
    Config config_;
    gguf_context* gguf_ = nullptr;
    ggml_context* ctx_ = nullptr;
    std::unordered_map<std::string, ggml_tensor*> tensors_;
};

} // namespace stereo::ffs

