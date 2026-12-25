#pragma once

struct ggml_context;
struct ggml_tensor;
namespace da { class Backend; struct GraphInputPool; }

namespace stereo::las2 {

// LAS2-S, one rectified pair. Both inputs are finite F32 tensors [W,H,C,1]
// in ggml dimension order. Returns [W,H,D,1] with disparity in feature pixels.
// The pool must outlive compute(). No feature readback inside this graph.
// Full correlation needs O(H*W*W) storage. Use only for moderate widths.
ggml_tensor* mean_correlation(ggml_context* ctx, da::Backend& backend,
                              da::GraphInputPool& pool, ggml_tensor* left,
                              ggml_tensor* right, int disparities);

} // namespace stereo::las2
