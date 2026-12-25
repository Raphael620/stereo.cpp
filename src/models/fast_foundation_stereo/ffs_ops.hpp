#pragma once

#include <cstddef>
#include <vector>

namespace stereo::ffs {

// Feature map in the native [C,H,W] layout used by the ggml adapter. The view
// is non-owning; callers keep the backing vector alive for the duration of the
// volume construction.
struct FeatureMap {
    const float* data = nullptr;
    int channels = 0;
    int height = 0;
    int width = 0;
};

// Build FFS's group-wise correlation volume. The returned flat tensor is
// [groups, disparity, height, width] with width contiguous, matching the
// PyTorch build_gwc_volume_* contract for batch size one. For disparity d, the
// target sample is x-d; positions outside the right image are zero. When
// normalize is true, each group vector is L2-normalized independently.
bool build_gwc_volume(const FeatureMap& left, const FeatureMap& right,
                      int max_disparity, int groups, bool normalize,
                      std::vector<float>& volume, std::vector<int>* shape = nullptr,
                      float epsilon = 1.0e-5f);

// Build FFS's concatenation volume [2*C, disparity, height, width]. The left
// feature is repeated for each disparity and the right feature is shifted by
// x-d with zero padding, exactly as build_concat_volume_optimized_pytorch1.
bool build_concat_volume(const FeatureMap& left, const FeatureMap& right,
                         int max_disparity, std::vector<float>& volume,
                         std::vector<int>* shape = nullptr);

} // namespace stereo::ffs

