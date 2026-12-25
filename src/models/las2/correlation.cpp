#include "correlation.hpp"
#include "backend.hpp"

#include <limits>

namespace stereo::las2 {

ggml_tensor* mean_correlation(ggml_context* ctx, da::Backend& backend,
                              da::GraphInputPool& pool, ggml_tensor* left,
                              ggml_tensor* right, int disparities) {
    if (!ctx || !left || !right || !ggml_are_same_shape(left, right) ||
        left->type != GGML_TYPE_F32 || right->type != GGML_TYPE_F32 ||
        left->ne[3] != 1 || disparities <= 0) return nullptr;
    const int64_t w = left->ne[0], h = left->ne[1], c = left->ne[2];
    const int64_t max_index = std::numeric_limits<int32_t>::max();
    if (w <= 0 || h <= 0 || c <= 0 || w > max_index / w ||
        w * w > max_index / h || w * disparities > max_index / h) return nullptr;

    // Row-wise dot products [right x, left x, y]. Pack y as the fastest
    // axis so one static gather table serves every scanline.
    auto pack = [&](ggml_tensor* f) {
        return ggml_cont(ctx, ggml_permute(ctx, f, 1, 2, 0, 3));
    };
    auto* dots = ggml_mul_mat(ctx, pack(right), pack(left));
    auto* rows = ggml_cont(ctx, ggml_permute(ctx, dots, 1, 2, 0, 3));
    rows = ggml_reshape_2d(ctx, rows, h, w * w);

    const int64_t n = w * disparities;
    std::vector<int32_t> index(n, 0);
    std::vector<float> scale(n, 0.0f);
    for (int d = 0; d < disparities; ++d) {
        for (int64_t x = d; x < w; ++x) {
            index[d * w + x] = static_cast<int32_t>(x * w + x - d);
            scale[d * w + x] = 1.0f / static_cast<float>(c);
        }
    }
    auto* ids = backend.add_int32_input_nd(ctx, pool, index.data(), &n, 1);
    auto* band = ggml_reshape_3d(ctx, ggml_get_rows(ctx, rows, ids), h, w, disparities);
    const int64_t shape[] = {w, 1, disparities};
    auto* mask = backend.add_graph_input_nd(ctx, pool, scale.data(), shape, 3);
    auto* out = ggml_mul(ctx, ggml_cont(ctx, ggml_transpose(ctx, band)), mask);
    return ggml_set_name(out, "las2.mean_correlation");
}

} // namespace stereo::las2
