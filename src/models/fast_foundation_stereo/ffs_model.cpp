#include "ffs_model.hpp"

#include "ffs_gguf_keys.h"

#include <algorithm>

#include <string>

namespace stereo::ffs {
namespace {

int64_t find(gguf_context* ctx, const char* key) {
    return ctx ? gguf_find_key(ctx, key) : -1;
}

std::string string_value(gguf_context* ctx, const char* key, const char* fallback = "") {
    const int64_t id = find(ctx, key);
    return id < 0 ? std::string(fallback) : std::string(gguf_get_val_str(ctx, id));
}

int32_t integer_value(gguf_context* ctx, const char* key, int32_t fallback = 0) {
    const int64_t id = find(ctx, key);
    return id < 0 ? fallback : gguf_get_val_i32(ctx, id);
}

bool boolean_value(gguf_context* ctx, const char* key, bool fallback) {
    const int64_t id = find(ctx, key);
    return id < 0 ? fallback : gguf_get_val_bool(ctx, id);
}

std::vector<int32_t> integer_array(gguf_context* ctx, const char* key) {
    std::vector<int32_t> result;
    const int64_t id = find(ctx, key);
    if (id < 0 || gguf_get_arr_type(ctx, id) != GGUF_TYPE_INT32) return result;
    const size_t n = gguf_get_arr_n(ctx, id);
    const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(ctx, id));
    result.assign(data, data + n);
    return result;
}

} // namespace

Model::~Model() { clear(); }

void Model::clear() {
    tensors_.clear();
    if (gguf_) {
        gguf_free(gguf_);
        gguf_ = nullptr;
    }
    if (ctx_) {
        ggml_free(ctx_);
        ctx_ = nullptr;
    }
    config_ = Config{};
}

bool Model::load(const std::string& path) {
    clear();
    gguf_init_params params{};
    params.no_alloc = false;
    params.ctx = &ctx_;
    gguf_ = gguf_init_from_file(path.c_str(), params);
    if (!gguf_ || !ctx_) return false;

    // Require the namespaced architecture key. A generic general.architecture
    // string alone is insufficient because it could describe an unrelated
    // model using the same display name.
    config_.architecture = string_value(gguf_, FFS_KV_ARCH);
    if (config_.architecture != FFS_ARCH) {
        clear();
        return false;
    }
    config_.checkpoint_name = string_value(gguf_, FFS_KV_CHECKPOINT_NAME);
    config_.source = string_value(gguf_, FFS_KV_SOURCE);
    config_.vit_size = string_value(gguf_, FFS_KV_VIT_SIZE, "vitl");
    config_.input_layout = string_value(gguf_, FFS_KV_INPUT_LAYOUT, "nchw-f32-rgb");
    config_.output_layout = string_value(gguf_, FFS_KV_OUTPUT_LAYOUT, "nchw-f32-disparity");
    config_.ggml_version = string_value(gguf_, FFS_KV_GGML_VERSION, "0.22.0");
    config_.image_size = integer_array(gguf_, FFS_KV_IMAGE_SIZE);
    config_.hidden_dims = integer_array(gguf_, FFS_KV_HIDDEN_DIMS);
    config_.max_disp = integer_value(gguf_, FFS_KV_MAX_DISP);
    config_.valid_iters = integer_value(gguf_, FFS_KV_VALID_ITERS);
    config_.corr_levels = integer_value(gguf_, FFS_KV_CORR_LEVELS);
    config_.corr_radius = integer_value(gguf_, FFS_KV_CORR_RADIUS);
    config_.n_downsample = integer_value(gguf_, FFS_KV_N_DOWNSAMPLE);
    config_.n_gru_layers = integer_value(gguf_, FFS_KV_N_GRU_LAYERS);
    config_.cv_group = integer_value(gguf_, FFS_KV_CV_GROUP);
    config_.concat_channel = integer_value(gguf_, FFS_KV_CONCAT_CHANNEL);
    config_.volume_dim = integer_value(gguf_, FFS_KV_VOLUME_DIM);
    config_.normalize = boolean_value(gguf_, FFS_KV_NORMALIZE, true);

    if (config_.max_disp <= 0 || config_.valid_iters <= 0 || config_.corr_levels <= 0 ||
        config_.corr_radius < 0 || config_.cv_group <= 0 || config_.concat_channel <= 0 ||
        config_.volume_dim <= 0 || config_.hidden_dims.empty()) {
        clear();
        return false;
    }

    const int64_t count = gguf_get_n_tensors(gguf_);
    for (int64_t i = 0; i < count; ++i) {
        const char* raw_name = gguf_get_tensor_name(gguf_, i);
        if (!raw_name) continue;
        ggml_tensor* tensor = ggml_get_tensor(ctx_, raw_name);
        if (tensor) tensors_.emplace(raw_name, tensor);
    }
    return !tensors_.empty();
}

ggml_tensor* Model::tensor(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it != tensors_.end()) return it->second;
    // Callers use the short path in graph code; keep the GGUF namespace in the
    // file while accepting that convenient spelling at this boundary.
    std::string short_name = name;
    // Keep this in lockstep with scripts/ffs_gguf_keys.py::tensor_name().
    for (const auto& replacement : {
        std::pair<const char *, const char *>{".self_attn.", ".sa."},
        {".token_projection.", ".tok_proj."}, {"update_block", "upd"},
        {"small_gru", "sg"}, {"large_gru", "lg"},
        {"context_zqr_convs", "ctxzqr"}, {"corr_feature_att", "corr_att"},
        {"feature_att", "fatt"}, {"cost_agg", "agg"}, {"upsample", "up"},
    }) {
        const std::string from = replacement.first;
        const std::string to = replacement.second;
        for (std::size_t pos = 0; (pos = short_name.find(from, pos)) != std::string::npos; pos += to.size())
            short_name.replace(pos, from.size(), to);
    }
    const std::string namespaced = short_name.rfind("ffs.", 0) == 0 ? short_name : "ffs." + short_name;
    const auto jt = tensors_.find(namespaced);
    return jt == tensors_.end() ? nullptr : jt->second;
}

std::vector<std::string> Model::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& entry : tensors_) names.push_back(entry.first);
    std::sort(names.begin(), names.end());
    return names;
}

} // namespace stereo::ffs
