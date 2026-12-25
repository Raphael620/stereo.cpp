#pragma once
#include "ggml.h"

namespace da {
// y = W x (+ bias). W is [in, out] as stored by ggml (row-major torch Linear weight).
inline ggml_tensor* linear(ggml_context* ctx, ggml_tensor* W, ggml_tensor* x, ggml_tensor* bias=nullptr){
    ggml_tensor* y = ggml_mul_mat(ctx, W, x);
    if (bias) y = ggml_add(ctx, y, bias);
    return y;
}
// Single-image pointwise convolution. Project tokens directly when the
// producer already has [C,N] layout, avoiding two transposes in DPT.
inline ggml_tensor* project_tokens(ggml_context* ctx, ggml_tensor* w, ggml_tensor* tokens,
                                   int64_t width, int64_t height, ggml_tensor* bias=nullptr) {
    auto* weights=ggml_reshape_2d(ctx,w,w->ne[2],w->ne[3]);
    auto* y=linear(ctx,weights,tokens,bias);
    return ggml_reshape_3d(ctx,ggml_cont(ctx,ggml_transpose(ctx,y)),width,height,w->ne[3]);
}
inline ggml_tensor* pointwise(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x) {
    auto* rows=ggml_reshape_2d(ctx,x,x->ne[0]*x->ne[1],x->ne[2]);
    auto* tokens=ggml_cont(ctx,ggml_transpose(ctx,rows));
    return project_tokens(ctx,w,tokens,x->ne[0],x->ne[1]);
}
// LayerNorm over dim-0 with affine (w,b); eps from config.
inline ggml_tensor* layernorm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps){
    ggml_tensor* n = ggml_norm(ctx, x, eps);
    n = ggml_mul(ctx, n, w);
    if (b) n = ggml_add(ctx, n, b);
    return n;
}
// LayerScale: elementwise multiply by gamma vector (broadcast over tokens).
inline ggml_tensor* layerscale(ggml_context* ctx, ggml_tensor* x, ggml_tensor* gamma){
    return ggml_mul(ctx, x, gamma);
}
// Exact (erf) GELU - matches torch nn.GELU() default.
inline ggml_tensor* gelu_erf(ggml_context* ctx, ggml_tensor* x){
    return ggml_gelu_erf(ctx, x);
}
// SiLU / swish - matches torch F.silu (SwiGLU FFN gate activation).
inline ggml_tensor* silu(ggml_context* ctx, ggml_tensor* x){
    return ggml_silu(ctx, x);
}
} // namespace da
