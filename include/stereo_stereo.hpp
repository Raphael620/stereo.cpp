#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stereo {

// Non-owning interleaved image view used by stereo backends. RGB and grayscale
// inputs are accepted; a backend may expand grayscale to three channels.
struct StereoImageView {
    const std::uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    int channels = 0;
    int stride_bytes = 0;
};

struct StereoFrame {
    StereoImageView left;
    StereoImageView right;
};

// Rectified pinhole calibration. baseline_m is the left/right camera distance
// in metres and must be positive for metric depth conversion.
struct StereoIntrinsics {
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float baseline_m = 0.0f;
};

struct DisparityResult {
    int width = 0;
    int height = 0;
    std::vector<float> disparity_px;
    std::vector<float> depth_m;
};

// Feed-forward LAS2-S v1. Rectified 8-bit RGB/RGBA/gray, dimensions divisible
// by 32, max disparity 192 px. No implicit resizing or camera calibration.
class StereoEngine {
public:
    static std::unique_ptr<StereoEngine> load(const std::string& path, int threads=0,
                                             const std::string& device={});
    ~StereoEngine();
    const std::string& device_name() const;
    bool predict(const StereoFrame& frame, DisparityResult& result,
                 const StereoIntrinsics* intrinsics=nullptr, std::string* error=nullptr);
private:
    struct Impl;
    explicit StereoEngine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

bool validate_stereo_frame(const StereoFrame& frame, std::string* error = nullptr);
bool validate_stereo_intrinsics(const StereoIntrinsics& intrinsics,
                                std::string* error = nullptr);

// Converts pixel disparity to metres. Invalid/non-positive disparities become
// zero in the output, making the result safe for point-cloud filtering.
bool disparity_to_depth(const std::vector<float>& disparity_px,
                        const StereoIntrinsics& intrinsics,
                        std::vector<float>& depth_m,
                        float epsilon = 1.0e-6f);

} // namespace stereo
