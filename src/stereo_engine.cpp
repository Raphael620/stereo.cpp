#include "stereo_engine.hpp"

#include "engine.hpp"

#include <utility>
#include <limits>
#include <cmath>
#include <algorithm>

namespace stereo {

struct Engine::Impl {
    std::unique_ptr<da::Engine> engine;
    EngineConfig config;
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

std::unique_ptr<Engine> Engine::load(const std::string& gguf_path, int n_threads,
                                    const std::string& device) {
    auto implementation = da::Engine::load(gguf_path, n_threads, device);
    if (!implementation) return nullptr;
    auto impl = std::make_unique<Impl>();
    impl->config.checkpoint_name = implementation->config().checkpoint_name;
    impl->config.architecture = implementation->config().arch;
    impl->config.embed_dim = implementation->config().embed_dim;
    impl->config.depth = implementation->config().depth;
    impl->config.num_heads = implementation->config().num_heads;
    impl->config.patch_size = implementation->config().patch_size;
    impl->config.metric_depth = implementation->config().head_max_depth > 0.f;
    impl->engine = std::move(implementation);
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

const EngineConfig& Engine::config() const { return impl_->config; }
const std::string& Engine::device_name() const { return impl_->engine->device_name(); }

ImageOutputs Engine::image_outputs() const {
    if (!impl_ || !impl_->engine) return {};
    const auto& e = *impl_->engine;
    const bool mono = e.is_mono();
    const auto depth = impl_->config.metric_depth ? DepthKind::ZMeters
        : e.is_da2() ? DepthKind::RelativeInverse : DepthKind::Relative;
    return {depth, !mono && !e.is_da2(), mono, e.has_pose_head(), e.has_gaussian_head()};
}

static bool valid_da2_input(const da::Engine& e, const std::vector<float>& chw, int h, int w) {
    const auto& c = e.config();
    return e.is_da2() && !c.cat_token && c.patch_size == 14 && c.embed_dim &&
           h > 0 && w > 0 && h % c.patch_size == 0 && w % c.patch_size == 0 &&
           size_t(h)*w <= std::numeric_limits<int>::max()/3 && chw.size()==size_t(h)*w*3 &&
           std::all_of(chw.begin(), chw.end(), [](float x){ return std::isfinite(x); });
}

static bool describe_patches(const da::Engine& engine, int h, int w, PatchFeatures& next) {
    const auto& c = engine.config();
    next.grid_width = w/c.patch_size;
    next.grid_height = h/c.patch_size;
    next.channels = c.embed_dim;
    next.layers = c.out_layers;
    if (next.values.size()!=next.layers.size()) return false;
    for (const auto& layer : next.values)
        if (layer.size()!=size_t(next.grid_width)*next.grid_height*next.channels) return false;
    return true;
}

bool Engine::predict_da2_chw(const std::vector<float>& chw, int h, int w,
                             DepthMap& out, PatchFeatures& patches) {
    if (!impl_ || !valid_da2_input(*impl_->engine, chw, h, w)) return false;
    auto& e = *impl_->engine;
    PatchFeatures features;
    DepthMap depth{w,h,image_outputs().depth,{}};
    if (!e.depth_da2_chw(chw,h,w,depth.values,&features.values) ||
        !describe_patches(e,h,w,features)) return false;
    patches = std::move(features);
    out = std::move(depth);
    return true;
}

bool Engine::encode_patches(const std::vector<float>& chw, int h, int w, PatchFeatures& out) {
    if (!impl_ || !valid_da2_input(*impl_->engine, chw, h, w)) return false;
    auto& e = *impl_->engine;
    PatchFeatures next;
    if (!e.backbone_features(chw,h,w,next.values) || !describe_patches(e,h,w,next)) return false;
    out = std::move(next);
    return true;
}

bool Engine::predict_da2_chw(const std::vector<float>& chw, int h, int w, DepthMap& out) {
    if (!impl_ || !valid_da2_input(*impl_->engine, chw, h, w)) return false;
    DepthMap next{w,h,image_outputs().depth,{}};
    if (!impl_->engine->depth_da2_chw(chw,h,w,next.values)) return false;
    out = std::move(next);
    return true;
}

bool Engine::predict_depth(const std::string& image_path, DepthPrediction& prediction) {
    if (!impl_ || !impl_->engine) return false;
    DepthPrediction next;
    const auto outputs = image_outputs();
    auto& d = next.depth;
    d.kind = outputs.depth;
    auto& e = *impl_->engine;
    const bool ok = e.is_da2() ? e.depth_relative_path(image_path, d.values, d.height, d.width)
        : outputs.sky ? e.depth_mono_path(image_path, d.values, next.sky, d.height, d.width)
        : e.depth_native(image_path, d.values, next.confidence, d.height, d.width);
    if (!ok || d.width <= 0 || d.height <= 0 || d.values.size()!=size_t(d.width)*d.height ||
        (outputs.sky && next.sky.size()!=d.values.size()) ||
        (outputs.confidence && next.confidence.size()!=d.values.size())) return false;
    prediction = std::move(next);
    return true;
}

bool Engine::reconstruct_gaussians(const std::string& path, GaussianScene& scene) {
    if (!image_outputs().gaussians) return false;
    GaussianScene next;
    int height = 0, width = 0;
    if (!impl_->engine->reconstruct_path(path, next, height, width)) return false;
    scene = std::move(next);
    return true;
}

bool Engine::depth(const std::string& image_path, std::vector<float>& depth,
                  std::vector<float>& confidence, int& H, int& W) {
    if (!impl_ || !impl_->engine) return false;
    if (impl_->engine->is_da2() || impl_->engine->is_mono())
        return depth_native(image_path, depth, confidence, H, W);
    return impl_->engine->depth(image_path, depth, confidence, H, W);
}

bool Engine::depth_native(const std::string& image_path, std::vector<float>& depth,
                          std::vector<float>& confidence, int& H, int& W) {
    DepthPrediction prediction;
    if (!predict_depth(image_path, prediction)) return false;
    H = prediction.depth.height;
    W = prediction.depth.width;
    depth = std::move(prediction.depth.values);
    confidence = std::move(prediction.confidence);
    return true;
}

bool Engine::depth_pose(const std::string& image_path, std::vector<float>& depth,
                        std::vector<float>& confidence,
                        std::array<float, 12>& extrinsics,
                        std::array<float, 9>& intrinsics, int& H, int& W) {
    return image_outputs().pose &&
           impl_->engine->depth_pose_native_path(image_path, depth, confidence,
                                                 extrinsics, intrinsics, H, W);
}

} // namespace stereo
