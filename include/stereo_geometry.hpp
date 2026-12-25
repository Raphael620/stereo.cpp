#pragma once

#include <array>
#include <string>
#include <vector>

namespace stereo {

// Z is optical-axis depth. Relative predictions (including inverse-depth
// scores) require calibration before they can enter a metric pipeline.
enum class DepthKind { Unknown, Relative, RelativeInverse, ZMeters };
enum class SceneScale { Unknown, ModelUnits, Meters };

struct DepthMap {
    int width = 0, height = 0;
    DepthKind kind = DepthKind::Unknown;
    std::vector<float> values; // row-major. Zero means missing for ZMeters.
};

// The intrinsics must refer to this exact pixel grid, after crop and resize.
// Integer pixel centers. Camera axes +x right, +y down, +z forward.
// Row-major rigid world-to-camera matrix. Translation is in metres.
// Identity selects the camera's local frame as the world frame.
struct PinholeCamera {
    int width = 0, height = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;
    std::array<float,12> w2c{1,0,0,0, 0,1,0,0, 0,0,1,0};
};

struct PointCloud {
    SceneScale scale = SceneScale::Unknown;
    std::vector<float> xyz; // tightly packed triples in world coordinates
};

// Unordered world-space Gaussians. Linear positive scales, unit wxyz
// quaternions, degree-2 SH in [N,3,9] order and opacity in [0,1].
// The optional source camera and photo colors describe DA3 outputs.
struct GaussianScene {
    int N = 0;
    std::vector<float> means, scales, rotations, harmonics, opacities;
    std::vector<float> colors; // optional [N,3] in [0,1]
    std::array<float,12> ext{}; // w2c, translation in scene units
    std::array<float,9> intr{};
    int H = 0, W = 0;
    SceneScale scale = SceneScale::Unknown;
};

// Failure leaves the destination unchanged. Invalid samples are skipped.
// Rectified views must share a principal point or use corrected disparities.
bool metric_depth(const std::vector<float>& disparity_px, const PinholeCamera& camera,
                  float baseline_m, DepthMap& depth, std::string* error = nullptr);
bool unproject(const DepthMap& depth, const PinholeCamera& camera,
               PointCloud& points, std::string* error = nullptr);
// Nearest pixel, nearest positive Z wins. No hole filling or splatting.
bool project_depth(const PointCloud& points, const PinholeCamera& camera,
                   DepthMap& depth, std::string* error = nullptr);
// Extracts only centers. This does not evaluate opacity or render an image.
bool gaussian_centers(const GaussianScene& scene, PointCloud& points,
                      std::string* error = nullptr);
// ASCII XYZ PLY with explicit metric units.
bool export_xyz_ply(const std::string& path, const PointCloud& points);
// Existing viewer-compatible PLY writer stores SH DC only.
bool export_gaussian_ply_dc(const std::string& path, const GaussianScene& scene);

} // namespace stereo
