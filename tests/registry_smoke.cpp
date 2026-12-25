#include "stereo_model_registry.h"

#include <cassert>

int main() {
    auto& registry = stereo::ModelRegistry::instance();
    assert(registry.find("depth-anything-v3") != nullptr);
    assert(registry.find("depth-anything-v2") != nullptr);
    assert(registry.find("fast-foundation-stereo") != nullptr);
    assert(registry.find("fast-foundation-stereo")->capabilities.disparity);
    assert(registry.find("depth-anything-v2")->capabilities.patch_features);
    const auto* las = registry.find("las2-s");
    assert(las && las->capabilities.disparity && !las->capabilities.metric_depth);
    assert(stereo::model_kind_from_architecture("las2-s")==las->kind);
    const auto before = registry.list().size();
    assert(!registry.register_model({"depth-anything-v3", "duplicate"}));
    assert(registry.list().size() == before);
    assert(stereo::model_kind_name(stereo::ModelKind::StereoDepth) != nullptr);
    return 0;
}
