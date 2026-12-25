#pragma once

#include "stereo_geometry.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stereo {

// Stable, model-agnostic configuration snapshot.  More model-specific fields
// remain in GGUF metadata and are intentionally not part of this ABI.
struct EngineConfig {
    std::string checkpoint_name;
    std::string architecture;
    unsigned embed_dim = 0;
    unsigned depth = 0;
    unsigned num_heads = 0;
    unsigned patch_size = 14;
    bool metric_depth = false;
};

// Native outputs detected on the loaded checkpoint, before any geometric
// conversion. A present head can still have input size constraints.
struct ImageOutputs {
    DepthKind depth = DepthKind::Unknown;
    bool confidence = false;
    bool sky = false;
    bool pose = false;
    bool gaussians = false;
};

struct PatchFeatures {
    int grid_width = 0, grid_height = 0, channels = 0;
    std::vector<int32_t> layers; // zero-based transformer block indices
    std::vector<std::vector<float>> values; // [layer][(y*grid_width+x)*channels+c]
};

struct DepthPrediction {
    DepthMap depth;
    std::vector<float> confidence, sky; // empty when absent
};

class Engine {
public:
    ~Engine();
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    static std::unique_ptr<Engine> load(const std::string& gguf_path,
                                        int n_threads = 0,
                                        const std::string& device = {});

    const EngineConfig& config() const;
    ImageOutputs image_outputs() const;
    // DA2 normalized RGB [3,H,W], patch-aligned. No implicit resize.
    // encode_patches returns host data with CLS removed and final norm applied.
    bool encode_patches(const std::vector<float>& chw, int height, int width, PatchFeatures& out);
    bool predict_da2_chw(const std::vector<float>& chw, int height, int width, DepthMap& out);
    // A single encoder pass feeds both DPT and the requested host feature maps.
    bool predict_da2_chw(const std::vector<float>& chw, int height, int width,
                         DepthMap& out, PatchFeatures& patches);
    bool predict_depth(const std::string& image_path, DepthPrediction& prediction);
    bool reconstruct_gaussians(const std::string& image_path, GaussianScene& scene);
    // Name of the process-level ggml device selected at load time ("cpu" or
    // a registered backend device such as "CUDA0"). This is runtime state and
    // is independent of the model architecture.
    const std::string& device_name() const;

    // Depth Anything-compatible single-image path. depth/conf are row-major
    // arrays at the model's processed resolution (H x W).
    bool depth(const std::string& image_path, std::vector<float>& depth,
               std::vector<float>& confidence, int& H, int& W);
    bool depth_native(const std::string& image_path, std::vector<float>& depth,
                      std::vector<float>& confidence, int& H, int& W);
    bool depth_pose(const std::string& image_path, std::vector<float>& depth,
                    std::vector<float>& confidence,
                    std::array<float, 12>& extrinsics,
                    std::array<float, 9>& intrinsics, int& H, int& W);

private:
    struct Impl;
    explicit Engine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace stereo
