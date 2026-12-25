#include "models/fast_foundation_stereo/ffs_ops.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    // C=4, H=1, W=4, two groups of two channels. This catches the shift
    // direction, zero padding and the output [G,D,H,W] ordering.
    const std::vector<float> left  = {1, 2, 3, 4, 10, 20, 30, 40,
                                      100, 200, 300, 400, 1000, 2000, 3000, 4000};
    const std::vector<float> right = {2, 4, 6, 8, 20, 40, 60, 80,
                                      200, 400, 600, 800, 2000, 4000, 6000, 8000};
    const stereo::ffs::FeatureMap l{left.data(), 4, 1, 4};
    const stereo::ffs::FeatureMap r{right.data(), 4, 1, 4};

    std::vector<float> gwc;
    std::vector<int> shape;
    assert(stereo::ffs::build_gwc_volume(l, r, 3, 2, false, gwc, &shape));
    assert((shape == std::vector<int>{2, 3, 1, 4}));
    // Group 0 sums channels 0 and 1 (1*2 + 10*20 at x=0). d=1: x=1 reads right[0].
    assert(gwc[0] == 202.0f && gwc[1] == 808.0f);
    const std::size_t d1 = 4;
    assert(gwc[d1 + 0] == 0.0f && gwc[d1 + 1] == 404.0f);

    std::vector<float> concat;
    assert(stereo::ffs::build_concat_volume(l, r, 2, concat, &shape));
    assert((shape == std::vector<int>{8, 2, 1, 4}));
    const std::size_t shifted_right = 4 * 2 * 4 + 4; // channel 4, disparity 1
    assert(concat[0] == 1.0f && concat[3] == 4.0f);
    assert(concat[shifted_right + 0] == 0.0f && concat[shifted_right + 1] == 2.0f);
    return 0;
}

