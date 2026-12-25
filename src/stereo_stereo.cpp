#include "stereo_stereo.hpp"

#include <cmath>
#include <limits>

namespace stereo {

namespace {
bool fail(std::string* error, const char* message) {
    if (error) *error = message;
    return false;
}
}

bool validate_stereo_frame(const StereoFrame& frame, std::string* error) {
    const StereoImageView* images[] = { &frame.left, &frame.right };
    for (const StereoImageView* image : images) {
        if (!image->data) return fail(error, "stereo image data is null");
        if (image->width <= 0 || image->height <= 0)
            return fail(error, "stereo image dimensions must be positive");
        if (image->channels != 1 && image->channels != 3 && image->channels != 4)
            return fail(error, "stereo image channels must be 1, 3 or 4");
        if (image->width > std::numeric_limits<int>::max()/image->channels)
            return fail(error, "stereo image width overflow");
        const int packed_stride = image->width * image->channels;
        if (image->stride_bytes < packed_stride)
            return fail(error, "stereo image stride is shorter than one row");
    }
    if (frame.left.width != frame.right.width || frame.left.height != frame.right.height)
        return fail(error, "left and right images must have identical dimensions");
    return true;
}

bool validate_stereo_intrinsics(const StereoIntrinsics& intrinsics, std::string* error) {
    if (!std::isfinite(intrinsics.fx) || !std::isfinite(intrinsics.fy) ||
        !std::isfinite(intrinsics.cx) || !std::isfinite(intrinsics.cy) ||
        !std::isfinite(intrinsics.baseline_m))
        return fail(error, "stereo intrinsics must be finite");
    if (intrinsics.fx <= 0.0f || intrinsics.fy <= 0.0f)
        return fail(error, "stereo focal lengths must be positive");
    if (intrinsics.baseline_m <= 0.0f)
        return fail(error, "stereo baseline must be positive");
    return true;
}

bool disparity_to_depth(const std::vector<float>& disparity_px,
                        const StereoIntrinsics& intrinsics,
                        std::vector<float>& depth_m,
                        float epsilon) {
    if (!validate_stereo_intrinsics(intrinsics) || !std::isfinite(epsilon) || epsilon <= 0.0f)
        return false;
    const float numerator = intrinsics.fx * intrinsics.baseline_m;
    if (!std::isfinite(numerator) || numerator <= 0.f) return false;
    std::vector<float> next(disparity_px.size());
    for (size_t i = 0; i < disparity_px.size(); ++i) {
        const float disparity = disparity_px[i];
        next[i] = std::isfinite(disparity) && disparity > epsilon
                   ? numerator / disparity : 0.0f;
        if (!std::isfinite(next[i])) return false;
    }
    depth_m.swap(next);
    return true;
}

} // namespace stereo
