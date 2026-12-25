#include "stereo_stereo.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

int main() {
    const std::vector<std::uint8_t> pixels(3 * 2 * 3, 0);
    stereo::StereoFrame frame{
        { pixels.data(), 3, 2, 3, 3 * 3 },
        { pixels.data(), 3, 2, 3, 3 * 3 },
    };
    assert(stereo::validate_stereo_frame(frame));

    stereo::StereoIntrinsics intr{500.0f, 500.0f, 1.0f, 1.0f, 0.1f};
    std::vector<float> depth;
    assert(stereo::disparity_to_depth({10.0f, 0.0f, -1.0f, NAN}, intr, depth));
    assert(depth.size() == 4);
    assert(std::fabs(depth[0] - 5.0f) < 1.0e-6f);
    assert(depth[1] == 0.0f && depth[2] == 0.0f && depth[3] == 0.0f);
    return 0;
}
