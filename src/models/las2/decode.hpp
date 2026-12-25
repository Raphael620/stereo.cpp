#pragma once
struct ggml_context;
struct ggml_tensor;

namespace stereo::las2 {
// GGML order, F32 batch one. Inputs are raw cost logits [W,H,D] and
// refinement logits [4W,4H,9]. Output is disparity in full-resolution pixels.
ggml_tensor* decode(ggml_context* ctx, ggml_tensor* cost, ggml_tensor* refinement);
}
