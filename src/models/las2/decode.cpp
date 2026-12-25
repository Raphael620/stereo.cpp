#include "decode.hpp"
#include "ggml.h"
#include <limits>

namespace stereo::las2 {
ggml_tensor* decode(ggml_context* ctx, ggml_tensor* cost, ggml_tensor* refinement) {
    if (!ctx || !cost || !refinement || cost->type!=GGML_TYPE_F32 ||
        refinement->type!=GGML_TYPE_F32 || cost->ne[3]!=1 || refinement->ne[3]!=1)
        return nullptr;
    const auto w=cost->ne[0], h=cost->ne[1], d=cost->ne[2];
    if (w<=0 || h<=0 || d<=0 || d>16777216 ||
        w>std::numeric_limits<int>::max()/4 || h>std::numeric_limits<int>::max()/4 ||
        refinement->ne[0]!=4*w || refinement->ne[1]!=4*h || refinement->ne[2]!=9)
        return nullptr;

    // Softmax and expectation over disparities. Scale before interpolation.
    auto softmax_channels = [&](ggml_tensor* t) {
        auto* rows=ggml_cont(ctx,ggml_permute(ctx,t,1,2,0,3));
        return ggml_soft_max(ctx,rows);
    };
    auto* bins=ggml_arange(ctx,0.f,float(d),1.f);
    auto* prob=softmax_channels(cost);
    auto* expected=ggml_sum_rows(ctx,ggml_mul(ctx,prob,bins));
    auto* low=ggml_scale(ctx,ggml_reshape_2d(ctx,expected,w,h),4.f);
    auto* padded=ggml_pad_ext(ctx,low,1,1,1,1,0,0,0,0);
    auto* weights=ggml_cont(ctx,ggml_permute(ctx,softmax_channels(refinement),2,0,1,3));

    // Unfold in PyTorch row-major kernel order. Process one neighbor per
    // branch so there is no full-resolution 9-plane disparity buffer.
    ggml_tensor* sum=nullptr;
    for (int k=0;k<9;++k) {
        auto* patch=ggml_view_2d(ctx,padded,w,h,padded->nb[1],
                                 (k/3)*padded->nb[1]+(k%3)*padded->nb[0]);
        auto* up=ggml_upscale(ctx,ggml_cont(ctx,patch),4,GGML_SCALE_MODE_NEAREST);
        auto* weight=ggml_view_2d(ctx,weights,4*w,4*h,weights->nb[1],k*weights->nb[2]);
        auto* term=ggml_mul(ctx,up,weight);
        sum=sum ? ggml_add(ctx,sum,term) : term;
    }
    return ggml_set_name(sum,"las2.disparity_px");
}
}
