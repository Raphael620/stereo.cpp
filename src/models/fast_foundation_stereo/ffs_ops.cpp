#include "ffs_ops.hpp"

#include <algorithm>
#include <cmath>

namespace stereo::ffs {
namespace {

bool valid_map(const FeatureMap& f) {
    return f.data != nullptr && f.channels > 0 && f.height > 0 && f.width > 0;
}

inline std::size_t offset(const FeatureMap& f, int c, int y, int x) {
    return (static_cast<std::size_t>(c) * static_cast<std::size_t>(f.height) +
            static_cast<std::size_t>(y)) * static_cast<std::size_t>(f.width) +
           static_cast<std::size_t>(x);
}

} // namespace

bool build_gwc_volume(const FeatureMap& left, const FeatureMap& right,
                      int max_disparity, int groups, bool normalize,
                      std::vector<float>& volume, std::vector<int>* shape,
                      float epsilon) {
    if (!valid_map(left) || !valid_map(right) || left.channels != right.channels ||
        left.height != right.height || left.width != right.width || max_disparity <= 0 ||
        groups <= 0 || left.channels % groups != 0 || !std::isfinite(epsilon) || epsilon <= 0.0f) {
        return false;
    }
    const int channels_per_group = left.channels / groups;
    const std::size_t elements = static_cast<std::size_t>(groups) * max_disparity *
                                 left.height * left.width;
    volume.assign(elements, 0.0f);
    if (shape) *shape = {groups, max_disparity, left.height, left.width};

    for (int g = 0; g < groups; ++g) {
        const int c0 = g * channels_per_group;
        for (int d = 0; d < max_disparity; ++d) {
            for (int y = 0; y < left.height; ++y) {
                for (int x = d; x < left.width; ++x) {
                    const int xr = x - d;
                    float dot = 0.0f;
                    float left_norm2 = 0.0f;
                    float right_norm2 = 0.0f;
                    for (int k = 0; k < channels_per_group; ++k) {
                        const float lv = left.data[offset(left, c0 + k, y, x)];
                        const float rv = right.data[offset(right, c0 + k, y, xr)];
                        dot += lv * rv;
                        if (normalize) {
                            left_norm2 += lv * lv;
                            right_norm2 += rv * rv;
                        }
                    }
                    if (normalize) {
                        dot /= (std::sqrt(left_norm2) * std::sqrt(right_norm2) + epsilon);
                    }
                    const std::size_t out =
                        ((static_cast<std::size_t>(g) * max_disparity + d) * left.height + y) *
                        left.width + x;
                    volume[out] = dot;
                }
            }
        }
    }
    return true;
}

bool build_concat_volume(const FeatureMap& left, const FeatureMap& right,
                         int max_disparity, std::vector<float>& volume,
                         std::vector<int>* shape) {
    if (!valid_map(left) || !valid_map(right) || left.channels != right.channels ||
        left.height != right.height || left.width != right.width || max_disparity <= 0) {
        return false;
    }
    const int channels = left.channels;
    const std::size_t elements = static_cast<std::size_t>(2) * channels * max_disparity *
                                 left.height * left.width;
    volume.assign(elements, 0.0f);
    if (shape) *shape = {2 * channels, max_disparity, left.height, left.width};

    for (int d = 0; d < max_disparity; ++d) {
        for (int c = 0; c < channels; ++c) {
            for (int y = 0; y < left.height; ++y) {
                for (int x = 0; x < left.width; ++x) {
                    const std::size_t spatial =
                        (static_cast<std::size_t>(y) * left.width + x);
                    const std::size_t base =
                        (static_cast<std::size_t>(d) * left.height * left.width + spatial);
                    volume[static_cast<std::size_t>(c) * max_disparity * left.height * left.width + base] =
                        left.data[offset(left, c, y, x)];
                    const int xr = x - d;
                    if (xr >= 0) {
                        volume[static_cast<std::size_t>(channels + c) * max_disparity * left.height * left.width + base] =
                            right.data[offset(right, c, y, xr)];
                    }
                }
            }
        }
    }
    return true;
}

} // namespace stereo::ffs

