#include "stereo_model_registry.h"

#include <algorithm>
#include <utility>

namespace stereo {

ModelRegistry& ModelRegistry::instance() {
    static ModelRegistry registry;
    return registry;
}

ModelRegistry::ModelRegistry() {
    register_model({
        "depth-anything-v3",
        "Depth Anything 3",
        ModelKind::DepthAnything3,
        "0.22.0",
        { true, true, true, true, false },
    });
    register_model({
        "depth-anything-v2",
        "Depth Anything 2",
        ModelKind::DepthAnything2,
        "0.22.0",
        { true, false, false, false, false, false, true },
    });
    register_model({
        "las2-s",
        "Lite Any Stereo 2 Small",
        ModelKind::StereoDepth,
        "0.22.0",
        { false, false, false, false, false, true },
    });
    register_model({
        "fast-foundation-stereo",
        "Fast-FoundationStereo",
        ModelKind::StereoDepth,
        "0.22.0",
        { true, false, false, false, false, true },
    });
}

bool ModelRegistry::register_model(ModelDescriptor descriptor) {
    if (descriptor.id.empty() || find(descriptor.id)) return false;
    models_.push_back(std::move(descriptor));
    return true;
}

const ModelDescriptor* ModelRegistry::find(const std::string& id) const {
    const auto it = std::find_if(models_.begin(), models_.end(),
        [&](const ModelDescriptor& model) { return model.id == id; });
    return it == models_.end() ? nullptr : &*it;
}

std::vector<ModelDescriptor> ModelRegistry::list() const {
    return models_;
}

const char* model_kind_name(ModelKind kind) {
    switch (kind) {
    case ModelKind::DepthAnything3:  return "depth-anything-3";
    case ModelKind::DepthAnything2:  return "depth-anything-2";
    case ModelKind::StereoDepth:     return "stereo-depth";
    case ModelKind::MultiViewStereo: return "multi-view-stereo";
    default:                         return "unknown";
    }
}

ModelKind model_kind_from_architecture(const std::string& architecture) {
    if (architecture == "depthanything2") return ModelKind::DepthAnything2;
    if (architecture == "depthanything3") return ModelKind::DepthAnything3;
    if (architecture == "fast-foundation-stereo" || architecture == "fast_foundation_stereo") return ModelKind::StereoDepth;
    if (architecture == "stereo-depth" || architecture == "las2-s") return ModelKind::StereoDepth;
    if (architecture == "multi-view-stereo") return ModelKind::MultiViewStereo;
    return ModelKind::Unknown;
}

} // namespace stereo
