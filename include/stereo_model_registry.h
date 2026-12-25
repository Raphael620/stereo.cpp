#pragma once

#include <string>
#include <vector>

namespace stereo {

// Capabilities are deliberately expressed without ggml types.  This keeps the
// registry usable by a web UI or a model downloader without loading the engine
// DLL, and gives future MVS/stereo models a stable discovery surface.
enum class ModelKind {
    Unknown,
    DepthAnything3,
    DepthAnything2,
    StereoDepth,
    MultiViewStereo,
};

struct ModelCapabilities {
    bool depth = false;
    bool confidence = false;
    bool camera_pose = false;
    bool multi_view = false;
    bool metric_depth = false;
    bool disparity = false;
    bool patch_features = false;
};

struct ModelDescriptor {
    std::string id;
    std::string display_name;
    ModelKind kind = ModelKind::Unknown;
    std::string ggml_version = "0.22.0";
    ModelCapabilities capabilities;
};

class ModelRegistry {
public:
    static ModelRegistry& instance();

    // Returns false when id is empty or already registered. Registration is
    // intentionally explicit so plugins can be loaded before model discovery.
    bool register_model(ModelDescriptor descriptor);
    const ModelDescriptor* find(const std::string& id) const;
    std::vector<ModelDescriptor> list() const;

private:
    ModelRegistry();
    std::vector<ModelDescriptor> models_;
};

const char* model_kind_name(ModelKind kind);
ModelKind model_kind_from_architecture(const std::string& architecture);

} // namespace stereo
