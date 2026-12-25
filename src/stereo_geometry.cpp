#include "stereo_geometry.hpp"
#include "stereo_stereo.hpp"
#include "reconstruct.hpp"
#include "ply_export.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <locale>
#include <utility>

namespace stereo {
namespace {
bool fail(std::string* error, const char* message) {
    if (error) *error = message;
    return false;
}

bool valid_camera(const PinholeCamera& c, std::string* error) {
    if (c.width <= 0 || c.height <= 0 ||
        c.width > std::numeric_limits<int>::max() / c.height ||
        !std::isfinite(c.fx) || !std::isfinite(c.fy) || c.fx <= 0 || c.fy <= 0 ||
        !std::isfinite(c.cx) || !std::isfinite(c.cy))
        return fail(error, "invalid pinhole intrinsics or image dimensions");
    const auto& r = c.w2c;
    for (float v : r)
        if (!std::isfinite(v)) return fail(error, "non-finite camera pose");
    // Orthonormal rows and right-handedness. A Sim(3) scale must be
    // resolved before using the pose with a metric depth map.
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double dot = 0;
            for (int k = 0; k < 3; ++k)
                dot += double(r[4*i+k])*r[4*j+k];
            if (std::abs(dot - (i==j ? 1.0 : 0.0)) > 1e-4)
                return fail(error, "camera rotation must be orthonormal");
        }
    }
    const double det = r[0]*(r[5]*r[10]-r[6]*r[9]) - r[1]*(r[4]*r[10]-r[6]*r[8])
                     + r[2]*(r[4]*r[9]-r[5]*r[8]);
    return det > 0 || fail(error, "camera rotation contains a reflection");
}

bool all_finite(const std::vector<float>& v) {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}
}

bool metric_depth(const std::vector<float>& disparity, const PinholeCamera& c,
                  float baseline_m, DepthMap& depth, std::string* error) {
    if (!valid_camera(c, error)) return false;
    if (disparity.size() != size_t(c.width)*c.height)
        return fail(error, "disparity size does not match camera");
    DepthMap next{c.width, c.height, DepthKind::ZMeters, {}};
    if (!disparity_to_depth(disparity, {c.fx,c.fy,c.cx,c.cy,baseline_m}, next.values))
        return fail(error, "invalid baseline or depth overflow");
    depth = std::move(next);
    return true;
}

bool unproject(const DepthMap& depth, const PinholeCamera& c,
               PointCloud& points, std::string* error) {
    if (!valid_camera(c, error)) return false;
    if (depth.kind != DepthKind::ZMeters)
        return fail(error, "expected calibrated optical-axis Z in metres");
    if (depth.width != c.width || depth.height != c.height ||
        depth.values.size() != size_t(c.width)*c.height)
        return fail(error, "depth grid does not match camera");
    std::array<float,16> pose{};
    std::copy(c.w2c.begin(), c.w2c.end(), pose.begin());
    pose[15] = 1;
    const std::array<float,9> k{c.fx,0,c.cx, 0,c.fy,c.cy, 0,0,1};
    auto wp = da::back_project(depth.values, {}, {k}, {pose}, {},
                               c.height, c.width, 1, 0);
    if (!all_finite(wp.xyz)) return fail(error, "unprojection overflow");
    points = {SceneScale::Meters, std::move(wp.xyz)};
    return true;
}

bool project_depth(const PointCloud& points, const PinholeCamera& c,
                   DepthMap& depth, std::string* error) {
    if (!valid_camera(c, error)) return false;
    if (points.scale != SceneScale::Meters || points.xyz.size()%3)
        return fail(error, "expected XYZ triples in metres");
    DepthMap next{c.width, c.height, DepthKind::ZMeters,
                  std::vector<float>(size_t(c.width)*c.height, 0)};
    for (size_t i = 0; i < points.xyz.size(); i += 3) {
        const float* p = points.xyz.data()+i;
        auto axis = [&](int j) {
            const float* a = c.w2c.data()+4*j;
            return double(a[0])*p[0]+double(a[1])*p[1]+double(a[2])*p[2]+a[3];
        };
        const double z = axis(2);
        if (!(z > 0 && z <= std::numeric_limits<float>::max())) continue;
        const double u = std::floor(c.fx*axis(0)/z + c.cx + 0.5);
        const double v = std::floor(c.fy*axis(1)/z + c.cy + 0.5);
        if (!(u >= 0 && u < c.width && v >= 0 && v < c.height)) continue;
        float& pixel = next.values[size_t(v)*c.width+size_t(u)];
        if (pixel == 0 || z < pixel) pixel = float(z);
    }
    depth = std::move(next);
    return true;
}

bool gaussian_centers(const GaussianScene& scene, PointCloud& points, std::string* error) {
    if (scene.N < 0 || scene.means.size() != size_t(scene.N)*3 || !all_finite(scene.means))
        return fail(error, "expected one finite XYZ center per Gaussian");
    points = {scene.scale, scene.means};
    return true;
}

bool export_xyz_ply(const std::string& path, const PointCloud& points) {
    if (points.scale!=SceneScale::Meters || points.xyz.size()%3 || !all_finite(points.xyz)) return false;
    std::ofstream out(path,std::ios::binary);
    out.imbue(std::locale::classic());
    out.precision(std::numeric_limits<float>::max_digits10);
    out << "ply\nformat ascii 1.0\ncomment units meters\nelement vertex " << points.xyz.size()/3
        << "\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
    for (size_t i=0; i<points.xyz.size() && out; i+=3)
        out << points.xyz[i] << ' ' << points.xyz[i+1] << ' ' << points.xyz[i+2] << '\n';
    out.close();
    return bool(out);
}

bool export_gaussian_ply_dc(const std::string& path, const GaussianScene& scene) {
    if (scene.N <= 0 || scene.N > std::numeric_limits<int>::max()/27 ||
        !all_finite(scene.means) || !all_finite(scene.rotations) ||
        !all_finite(scene.harmonics) || !all_finite(scene.opacities) ||
        !all_finite(scene.scales)) return false;
    return da::write_gaussian_ply(path, scene);
}

} // namespace stereo
