#pragma once

#include "backend.hpp"
#include "ffs_model.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace stereo::ffs {

// Native EdgeNeXt feature extractor. Tensor maps use ggml's [W,H,C,N]
// convention; the four outputs are [1/4, 1/8, 1/16, 1/32] resolution.
class FeatureBuilder {
public:
    FeatureBuilder(const Model& model, da::Backend& backend)
        : model_(model), backend_(backend) {}

    // Build the graph for a batch of N RGB images. input is [3,H,W,N] in CHW
    // order for each image. The returned tensors remain owned by ctx.
    bool build(ggml_context* ctx, const float* input, int H, int W, int batch,
               da::GraphInputPool& pool, std::array<ggml_tensor*, 4>& outputs,
               std::array<ggml_tensor*, 4>* backbone_outputs = nullptr,
               ggml_tensor** stem_output = nullptr,
               ggml_tensor** stem_conv_output = nullptr);

private:
    const Model& model_;
    da::Backend& backend_;
};

} // namespace stereo::ffs
