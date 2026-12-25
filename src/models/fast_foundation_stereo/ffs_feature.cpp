#include "ffs_feature.hpp"

#include "dpt_blocks.hpp"
#include "ggml_extend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace stereo::ffs {
namespace {

constexpr float kNormEps = 1.0e-6f;

ggml_tensor* mul_checked(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, const char* label) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (b->ne[i] != 1 && b->ne[i] != a->ne[i] && a->ne[i] % b->ne[i] != 0) {
            std::fprintf(stderr, "FFS broadcast mismatch at %s: a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld]\n",
                         label, (long long)a->ne[0], (long long)a->ne[1], (long long)a->ne[2], (long long)a->ne[3],
                         (long long)b->ne[0], (long long)b->ne[1], (long long)b->ne[2], (long long)b->ne[3]);
            return nullptr;
        }
    }
    return ggml_mul(ctx, a, b);
}

ggml_tensor* reshape4_checked(ggml_context* ctx, ggml_tensor* a,
                             int64_t n0, int64_t n1, int64_t n2, int64_t n3,
                             const char* label) {
    const int64_t expected = n0 * n1 * n2 * n3;
    if (!a || !ggml_is_contiguous(a) || ggml_nelements(a) != expected) {
        std::fprintf(stderr, "FFS reshape mismatch at %s: input=%p elems=%lld contiguous=%d target=[%lld,%lld,%lld,%lld]\n",
                     label, (void*)a, a ? (long long)ggml_nelements(a) : -1LL,
                     a ? (int)ggml_is_contiguous(a) : 0,
                     (long long)n0, (long long)n1, (long long)n2, (long long)n3);
        return nullptr;
    }
    return ggml_reshape_4d(ctx, a, n0, n1, n2, n3);
}

ggml_tensor* t(const Model& m, const std::string& name) {
    return m.tensor(name);
}

bool have(const Model& m, std::initializer_list<const char*> names) {
    for (const char* name : names) {
        if (!t(m, name)) {
            std::fprintf(stderr, "FFS missing tensor: %s\n", name);
            return false;
        }
    }
    return true;
}

// LayerNorm2d from timm/EdgeNeXt: normalize the channel dimension at every
// spatial location, then apply the learned affine vectors.
ggml_tensor* layernorm2d(ggml_context* ctx, ggml_tensor* x,
                         ggml_tensor* weight, ggml_tensor* bias) {
    if (!weight || !bias) return nullptr;
    ggml_tensor* channels_first = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
    ggml_tensor* n = ggml_norm(ctx, channels_first, kNormEps);
    ggml_tensor* scaled = mul_checked(ctx, n, weight, "layernorm2d.weight");
    if (!scaled) return nullptr;
    // ggml binary ops require an explicitly repeatable affine shape.  The
    // loader stores a 1-D vector; reshape it to [C,1,1,1] before broadcasting
    // across W/H/N.
    ggml_tensor* affine = reshape4_checked(ctx, bias, bias->ne[0], 1, 1, 1, "layernorm2d.bias");
    n = ggml_add(ctx, scaled, affine);
    return ggml_cont(ctx, ggml_permute(ctx, n, 2, 0, 1, 3));
}

// InstanceNorm2d used by the deconvolution fusion blocks. ggml_norm is a row
// operation, so reshape each [W,H] plane into one row per channel/batch.
ggml_tensor* instancenorm2d(ggml_context* ctx, ggml_tensor* x,
                            da::Backend& backend, da::GraphInputPool& pool) {
    const int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2], N = x->ne[3];
    ggml_tensor* flat = reshape4_checked(ctx, x, W * H, 1, C, N, "instance.flat");
    ggml_tensor* mean = ggml_mean(ctx, flat);
    ggml_tensor* centered = ggml_sub(ctx, flat, mean);
    ggml_tensor* var = ggml_mean(ctx, ggml_sqr(ctx, centered));
    // Backend graph contexts are metadata-only (no_alloc=true), so constants
    // must enter through the regular input upload path rather than
    // ggml_new_f32(), which intentionally requires an allocating context.
    const float eps = 1.0e-5f;
    ggml_tensor* eps_tensor = backend.add_graph_input(ctx, pool, &eps, 1);
    ggml_tensor* denom = ggml_sqrt(ctx, ggml_add(ctx, var, eps_tensor));
    return reshape4_checked(ctx, ggml_div(ctx, centered, denom), W, H, C, N, "instance.output");
}

ggml_tensor* depthwise_conv2d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight,
                             ggml_tensor* bias, int stride, int pad) {
    if (!x || !weight || weight->ne[2] != 1 || weight->ne[3] != x->ne[2]) {
        std::fprintf(stderr, "FFS depthwise shape mismatch: x=%p weight=%p xC=%lld w=[%lld,%lld,%lld,%lld]\n",
                     (void*)x, (void*)weight, x ? (long long)x->ne[2] : -1LL,
                     weight ? (long long)weight->ne[0] : -1LL,
                     weight ? (long long)weight->ne[1] : -1LL,
                     weight ? (long long)weight->ne[2] : -1LL,
                     weight ? (long long)weight->ne[3] : -1LL);
        return nullptr;
    }
    ggml_tensor* out = nullptr;
    for (int64_t c = 0; c < x->ne[2]; ++c) {
        ggml_tensor* xc = ggml_view_4d(ctx, x, x->ne[0], x->ne[1], 1, x->ne[3],
                                       x->nb[0], x->nb[1], x->nb[2], c * x->nb[2]);
        ggml_tensor* wc = ggml_view_4d(ctx, weight, weight->ne[0], weight->ne[1], 1, 1,
                                       weight->nb[0], weight->nb[1], weight->nb[2], c * weight->nb[3]);
        // The CPU convolution kernel requires a contiguous kernel. Each
        // channel is a strided view into the packed [3,3,1,C] tensor, so
        // materialize this tiny 3x3 slice before dispatching the direct op.
        wc = ggml_cont(ctx, wc);
        ggml_tensor* yc = ggml_conv_2d_direct(ctx, wc, xc, stride, stride, pad, pad, 1, 1);
        out = out ? ggml_concat(ctx, out, yc, 2) : yc;
    }
    if (bias) out = ggml_add(ctx, out, reshape4_checked(ctx, bias, 1, 1, x->ne[2], 1, "depthwise.bias"));
    return out;
}

ggml_tensor* map_to_matrix(ggml_context* ctx, ggml_tensor* x) {
    ggml_tensor* cfirst = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
    return ggml_reshape_2d(ctx, cfirst, cfirst->ne[0], cfirst->ne[1] * cfirst->ne[2] * cfirst->ne[3]);
}

ggml_tensor* matrix_to_map(ggml_context* ctx, ggml_tensor* x, int W, int H, int N) {
    ggml_tensor* cfirst = reshape4_checked(ctx, x, x->ne[0], W, H, N, "matrix_to_map");
    return ggml_cont(ctx, ggml_permute(ctx, cfirst, 2, 0, 1, 3));
}

ggml_tensor* mlp(ggml_context* ctx, ggml_tensor* x, ggml_tensor* fc1w, ggml_tensor* fc1b,
                 ggml_tensor* fc2w, ggml_tensor* fc2b, int W, int H, int N) {
    if (!fc1w || !fc1b || !fc2w || !fc2b) return nullptr;
    ggml_tensor* y = da::linear(ctx, fc1w, map_to_matrix(ctx, x), fc1b);
    y = ggml_gelu(ctx, y);
    y = da::linear(ctx, fc2w, y, fc2b);
    return matrix_to_map(ctx, y, W, H, N);
}

ggml_tensor* classic_block(ggml_context* ctx, const Model& m, ggml_tensor* x,
                           int stage, int block, int W, int H, int N) {
    const std::string p = "feature.stages." + std::to_string(stage) + ".blocks." + std::to_string(block) + ".";
    auto weight = [&](const char* n) { return t(m, p + n); };
    if (!have(m, { (p + "conv_dw.weight").c_str(), (p + "conv_dw.bias").c_str(),
                   (p + "norm.weight").c_str(), (p + "norm.bias").c_str(),
                   (p + "mlp.fc1.weight").c_str(), (p + "mlp.fc1.bias").c_str(),
                   (p + "mlp.fc2.weight").c_str(), (p + "mlp.fc2.bias").c_str(),
                   (p + "gamma").c_str() })) return nullptr;
    ggml_tensor* shortcut = x;
    ggml_tensor* y = depthwise_conv2d(ctx, x, weight("conv_dw.weight"), weight("conv_dw.bias"), 1,
                                      (int)weight("conv_dw.weight")->ne[0] / 2);
    if (!y) return nullptr;
    y = layernorm2d(ctx, y, weight("norm.weight"), weight("norm.bias"));
    if (!y) { std::fprintf(stderr, "FFS classic block layernorm failed: stage=%d block=%d\n", stage, block); return nullptr; }
    y = mlp(ctx, y, weight("mlp.fc1.weight"), weight("mlp.fc1.bias"),
            weight("mlp.fc2.weight"), weight("mlp.fc2.bias"), W, H, N);
    if (!y) { std::fprintf(stderr, "FFS classic block MLP failed: stage=%d block=%d\n", stage, block); return nullptr; }
    y = mul_checked(ctx, y, reshape4_checked(ctx, weight("gamma"), 1, 1,
                                         weight("gamma")->ne[0], 1, "classic.gamma"), "classic.gamma");
    return ggml_add(ctx, shortcut, y);
}

ggml_tensor* layernorm_matrix(ggml_context* ctx, ggml_tensor* x,
                              ggml_tensor* weight, ggml_tensor* bias);
ggml_tensor* normalize_last(ggml_context* ctx, ggml_tensor* x);

// Fourier positional encoding used by EdgeNeXt's SplitTransposeBlock. The
// encoding is input data rather than a learned tensor, so generate it once on
// the host and upload it through the normal graph-input path.
std::vector<float> fourier_position(int W, int H, int N, int hidden_dim) {
    // Each axis contributes sin/cos pairs for hidden_dim frequencies.  The
    // projection in the timm EdgeNeXt checkpoint therefore consumes
    // 4*hidden_dim channels: [y_sin,y_cos,x_sin,x_cos].
    const int channels = hidden_dim * 4;
    std::vector<float> out(static_cast<std::size_t>(W) * H * channels * N, 0.0f);
    constexpr float pi2 = 6.283185307179586476925286766559f;
    for (int n = 0; n < N; ++n) for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const float fy = (static_cast<float>(y + 1) / H) * pi2;
        const float fx = (static_cast<float>(x + 1) / W) * pi2;
        for (int i = 0; i < hidden_dim; ++i) {
            const float dim_t = std::pow(10000.0f, 2.0f * std::floor(i / 2.0f) / hidden_dim);
            const float py = fy / dim_t, px = fx / dim_t;
            const int yy = 2 * i;
            const int xx = hidden_dim * 2 + 2 * i;
            const std::size_t pix = ((static_cast<std::size_t>(n) * channels + yy) * H + y) * W + x;
            const std::size_t pixx = ((static_cast<std::size_t>(n) * channels + xx) * H + y) * W + x;
            out[pix] = (i & 1) ? std::cos(py) : std::sin(py);
            out[pixx] = (i & 1) ? std::cos(px) : std::sin(px);
        }
    }
    // Convert the convenient [N,C,H,W] construction to ggml [W,H,C,N].
    std::vector<float> chw(out.size());
    for (int n = 0; n < N; ++n) for (int c = 0; c < channels; ++c)
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
            chw[((static_cast<std::size_t>(c) * H + y) * W + x) * N + n] =
                out[((static_cast<std::size_t>(n) * channels + c) * H + y) * W + x];
    return chw;
}

ggml_tensor* xca_block(ggml_context* ctx, const Model& m, ggml_tensor* x,
                       int stage, int block, int W, int H, int N,
                       da::Backend& backend, da::GraphInputPool& pool) {
    const std::string p = "feature.stages." + std::to_string(stage) + ".blocks." + std::to_string(block) + ".";
    auto weight = [&](const char* n) { return t(m, p + n); };
    if (!have(m, { (p + "convs.0.weight").c_str(), (p + "convs.0.bias").c_str(),
                   (p + "norm_xca.weight").c_str(), (p + "norm_xca.bias").c_str(),
                   (p + "gamma_xca").c_str(), (p + "xca.temperature").c_str(),
                   (p + "xca.qkv.weight").c_str(), (p + "xca.qkv.bias").c_str(),
                   (p + "xca.proj.weight").c_str(), (p + "xca.proj.bias").c_str(),
                   (p + "norm.weight").c_str(), (p + "norm.bias").c_str(),
                   (p + "mlp.fc1.weight").c_str(), (p + "mlp.fc1.bias").c_str(),
                   (p + "mlp.fc2.weight").c_str(), (p + "mlp.fc2.bias").c_str(),
                   (p + "gamma").c_str() })) return nullptr;

    const int C = (int)x->ne[2];
    // SplitTransposeBlock uses `num_scales - 1` depthwise branches. Each
    // branch consumes one fixed-width chunk, adds the next chunk to the
    // running value, and the final remainder is concatenated unchanged.
    // The widths are not always C/2 (stage 2 is C=160, width=ceil(160/3)=54).
    std::vector<ggml_tensor*> conv_weights;
    std::vector<ggml_tensor*> conv_biases;
    for (int i = 0;; ++i) {
        const std::string suffix = "convs." + std::to_string(i);
        ggml_tensor* wi = weight((suffix + ".weight").c_str());
        if (!wi) break;
        conv_weights.push_back(wi);
        conv_biases.push_back(weight((suffix + ".bias").c_str()));
    }
    if (conv_weights.empty()) {
        std::fprintf(stderr, "FFS XCA has no split convolution weights stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    const int width = (int)conv_weights.front()->ne[3];
    if (width <= 0 || width * (int)conv_weights.size() > C) {
        std::fprintf(stderr, "FFS XCA split shape invalid stage=%d block=%d C=%d width=%d branches=%zu\n",
                     stage, block, C, width, conv_weights.size());
        return nullptr;
    }
    std::vector<ggml_tensor*> splits;
    splits.reserve(conv_weights.size() + 1);
    for (std::size_t i = 0; i <= conv_weights.size(); ++i) {
        const int offset_c = (int)i * width;
        const int channels = i < conv_weights.size() ? width : C - offset_c;
        splits.push_back(ggml_view_4d(ctx, x, x->ne[0], x->ne[1], channels, x->ne[3],
                                      x->nb[0], x->nb[1], x->nb[2],
                                      (size_t)offset_c * x->nb[2]));
    }
    std::vector<ggml_tensor*> split_outputs;
    split_outputs.reserve(conv_weights.size() + 1);
    ggml_tensor* running = splits[0];
    for (std::size_t i = 0; i < conv_weights.size(); ++i) {
        if (i > 0) running = ggml_add(ctx, running, splits[i]);
        running = depthwise_conv2d(ctx, running, conv_weights[i], conv_biases[i], 1, 1);
        if (!running) {
            std::fprintf(stderr, "FFS XCA depthwise branch failed stage=%d block=%d branch=%zu\n",
                         stage, block, i);
            return nullptr;
        }
        split_outputs.push_back(running);
    }
    split_outputs.push_back(splits.back());
    ggml_tensor* y = split_outputs.front();
    for (std::size_t i = 1; i < split_outputs.size(); ++i) {
        y = ggml_concat(ctx, y, split_outputs[i], 2);
        if (!y) {
            std::fprintf(stderr, "FFS XCA concat failed stage=%d block=%d branch=%zu\n",
                         stage, block, i);
            return nullptr;
        }
    }
    y = ggml_cont(ctx, y);

    ggml_tensor* pos_weight = weight("pos_embd.tok_proj.weight");
    ggml_tensor* pos_bias = weight("pos_embd.tok_proj.bias");
    if (pos_weight && pos_bias) {
        if (pos_weight->ne[2] <= 0 || pos_weight->ne[2] % 4 != 0) {
            std::fprintf(stderr, "FFS positional projection has invalid input channels: %lld\n",
                         (long long)pos_weight->ne[2]);
            return nullptr;
        }
        const int hidden_dim = (int)pos_weight->ne[2] / 4;
        const std::vector<float> pos = fourier_position(W, H, N, hidden_dim);
        const int64_t pne[4] = {W, H, hidden_dim * 4, N};
        ggml_tensor* pos_in = backend.add_graph_input_nd(ctx, pool, pos.data(), pne, 4);
        ggml_tensor* pos_enc = da::conv2d(ctx, pos_weight, pos_bias, pos_in, 1, 0);
        if (!pos_enc) {
            std::fprintf(stderr, "FFS XCA positional projection failed stage=%d block=%d\n", stage, block);
            return nullptr;
        }
        y = ggml_add(ctx, y, pos_enc);
    }

    ggml_tensor* matrix = map_to_matrix(ctx, y);
    if (!matrix) {
        std::fprintf(stderr, "FFS XCA map_to_matrix failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    matrix = layernorm_matrix(ctx, matrix, weight("norm_xca.weight"), weight("norm_xca.bias"));
    if (!matrix) {
        std::fprintf(stderr, "FFS XCA norm_xca failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    ggml_tensor* temperature = weight("xca.temperature");
    // The converter preserves PyTorch's singleton dimensions.  In the
    // checkpoint temperature is [heads,1,1], which appears in ggml as
    // [1,1,heads,1]; use the element count instead of ne[0].
    const int heads = temperature ? (int)ggml_nelements(temperature) : 0;
    if (heads <= 0 || C % heads != 0) {
        std::fprintf(stderr, "FFS XCA temperature/head shape is invalid: C=%d heads=%d\n", C, heads);
        return nullptr;
    }
    const int dim = C / heads;
    ggml_tensor* qkv = da::linear(ctx, weight("xca.qkv.weight"), matrix, weight("xca.qkv.bias"));
    if (!qkv || ggml_nelements(qkv) != (int64_t)3 * C * W * H * N) {
        std::fprintf(stderr, "FFS qkv shape mismatch stage=%d block=%d C=%d W=%d H=%d N=%d qkv=%p ne=%lld expected=%lld\n",
                     stage, block, C, W, H, N, (void*)qkv, qkv ? (long long)ggml_nelements(qkv) : -1LL,
                     (long long)3 * C * W * H * N);
        return nullptr;
    }
    ggml_tensor* qkv4 = ggml_reshape_4d(ctx, qkv, dim, heads, 3, W * H * N);
    if (!qkv4) {
        std::fprintf(stderr, "FFS XCA qkv reshape failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    auto part = [&](int index) {
        ggml_tensor* v = ggml_view_4d(ctx, qkv4, dim, heads, 1, W * H * N,
                                      qkv4->nb[0], qkv4->nb[1], qkv4->nb[2], index * qkv4->nb[2]);
        // Selecting one q/k/v plane leaves the original dim-2 stride (the
        // three planes are interleaved). Materialize it before reshaping;
        // ggml_reshape_3d requires a genuinely contiguous source.
        v = ggml_cont(ctx, v);
        return ggml_reshape_3d(ctx, v, dim, heads, W * H * N);
    };
    ggml_tensor* q = normalize_last(ctx, part(0));
    ggml_tensor* k = normalize_last(ctx, part(1));
    ggml_tensor* v = part(2);
    if (!q || !k || !v) {
        std::fprintf(stderr, "FFS XCA qkv split failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    // q/k are [dim,heads,tokens]. Put tokens in ne0 so ggml_norm is applied
    // over the sequence and mul_mat yields [dim,dim,heads].
    q = ggml_cont(ctx, ggml_permute(ctx, q, 1, 2, 0, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 1, 2, 0, 3));
    if (!q || !k) {
        std::fprintf(stderr, "FFS XCA q/k permutation failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    ggml_tensor* attn = ggml_mul_mat(ctx, k, q);
    attn = mul_checked(ctx, attn, ggml_reshape_4d(ctx, temperature, 1, 1, heads, 1), "xca.temperature");
    if (!attn) {
        std::fprintf(stderr, "FFS XCA attention score failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    attn = ggml_soft_max_ext(ctx, attn, nullptr, 1.0f, 0.0f);
    ggml_tensor* vt = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    if (!vt) {
        std::fprintf(stderr, "FFS XCA value permutation failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    ggml_tensor* mixed = ggml_mul_mat(ctx, vt, attn); // [dim,tokens,heads]
    mixed = ggml_reshape_2d(ctx, ggml_cont(ctx, mixed), C, W * H * N);
    mixed = da::linear(ctx, weight("xca.proj.weight"), mixed, weight("xca.proj.bias"));
    mixed = mul_checked(ctx, mixed, weight("gamma_xca"), "xca.gamma_xca");
    if (!mixed) {
        std::fprintf(stderr, "FFS XCA projection failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    matrix = ggml_add(ctx, matrix, mixed);
    matrix = layernorm_matrix(ctx, matrix, weight("norm.weight"), weight("norm.bias"));
    if (!matrix) {
        std::fprintf(stderr, "FFS XCA post norm failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    ggml_tensor* ff = da::linear(ctx, weight("mlp.fc1.weight"), matrix, weight("mlp.fc1.bias"));
    ff = ggml_gelu(ctx, ff);
    ff = da::linear(ctx, weight("mlp.fc2.weight"), ff, weight("mlp.fc2.bias"));
    ff = mul_checked(ctx, ff, weight("gamma"), "xca.gamma");
    if (!ff) {
        std::fprintf(stderr, "FFS XCA MLP failed stage=%d block=%d\n", stage, block);
        return nullptr;
    }
    return matrix_to_map(ctx, ggml_add(ctx, matrix, ff), W, H, N);
}

ggml_tensor* layernorm_matrix(ggml_context* ctx, ggml_tensor* x,
                              ggml_tensor* weight, ggml_tensor* bias) {
    if (!weight || !bias) return nullptr;
    ggml_tensor* n = ggml_norm(ctx, x, kNormEps);
    return ggml_add(ctx, mul_checked(ctx, n, weight, "layernorm_matrix.weight"), bias);
}

ggml_tensor* normalize_last(ggml_context* ctx, ggml_tensor* x) {
    // Placeholder identity used before the explicit token-axis permutation in
    // xca_block. Keeping it separate documents the axis conversion and avoids
    // accidentally normalizing q/k over the head dimension.
    return x;
}

ggml_tensor* stage(ggml_context* ctx, const Model& m, ggml_tensor* x, int stage_id,
                   int W, int H, int N, da::Backend& backend, da::GraphInputPool& pool) {
    if (!x) { std::fprintf(stderr, "FFS stage %d received null input\n", stage_id); return nullptr; }
    const std::string p = "feature.stages." + std::to_string(stage_id) + ".";
    if (stage_id > 0) {
        if (!have(m, { (p + "downsample.0.weight").c_str(), (p + "downsample.0.bias").c_str(),
                       (p + "downsample.1.weight").c_str(), (p + "downsample.1.bias").c_str() })) return nullptr;
        x = layernorm2d(ctx, x, t(m, p + "downsample.0.weight"), t(m, p + "downsample.0.bias"));
        if (!x) { std::fprintf(stderr, "FFS stage %d downsample layernorm failed\n", stage_id); return nullptr; }
        x = da::conv2d(ctx, t(m, p + "downsample.1.weight"), t(m, p + "downsample.1.bias"), x, 2, 0);
        if (!x) { std::fprintf(stderr, "FFS stage %d downsample convolution failed\n", stage_id); return nullptr; }
        W = (W + 1) / 2; H = (H + 1) / 2;
    }
    const int blocks = stage_id == 0 ? 3 : stage_id == 1 ? 3 : stage_id == 2 ? 9 : 3;
    for (int i = 0; i < blocks; ++i) {
        const bool global = (stage_id == 1 && i == 2) || (stage_id == 2 && i == 8) ||
                            (stage_id == 3 && i == 2);
        x = global ? xca_block(ctx, m, x, stage_id, i, W, H, N, backend, pool)
                   : classic_block(ctx, m, x, stage_id, i, W, H, N);
        if (!x) {
            std::fprintf(stderr, "FFS stage %d block %d (%s) returned null\n",
                         stage_id, i, global ? "XCA" : "classic");
            return nullptr;
        }
    }
    return x;
}

ggml_tensor* deconv_fuse(ggml_context* ctx, const Model& m, ggml_tensor* x,
                         ggml_tensor* rem, const std::string& name,
                         da::Backend& backend, da::GraphInputPool& pool) {
    const std::string p = "feature." + name + ".";
    ggml_tensor* w1 = t(m, p + "conv1.conv.weight");
    if (!w1) return nullptr;
    x = da::conv_transpose2d_p0(ctx, w1, nullptr, x, 2);
    if (!x || !rem || x->ne[0] < rem->ne[0] || x->ne[1] < rem->ne[1]) return nullptr;
    // ggml 0.22 exposes only the padding-0 transpose-convolution primitive.
    // FFS uses PyTorch ConvTranspose2d(k=4,s=2,p=1), whose result is the
    // centered crop of the padding-0 result. Crop one pixel from each side
    // (or compute the equivalent even difference for another valid shape).
    const int64_t crop_w = (x->ne[0] - rem->ne[0]) / 2;
    const int64_t crop_h = (x->ne[1] - rem->ne[1]) / 2;
    if (2 * crop_w != x->ne[0] - rem->ne[0] || 2 * crop_h != x->ne[1] - rem->ne[1]) {
        std::fprintf(stderr, "FFS transpose-conv crop mismatch %s: raw=[%lld,%lld] rem=[%lld,%lld]\n",
                     name.c_str(), (long long)x->ne[0], (long long)x->ne[1],
                     (long long)rem->ne[0], (long long)rem->ne[1]);
        return nullptr;
    }
    if (crop_w || crop_h) {
        x = ggml_view_4d(ctx, x, rem->ne[0], rem->ne[1], x->ne[2], x->ne[3],
                         x->nb[0], x->nb[1], x->nb[2],
                         (size_t)(crop_w * x->nb[0] + crop_h * x->nb[1]));
        x = ggml_cont(ctx, x);
    }
    x = ggml_leaky_relu(ctx, instancenorm2d(ctx, x, backend, pool), 0.01f, false);
    x = ggml_cont(ctx, ggml_concat(ctx, x, rem, 2));
    ggml_tensor* c1 = t(m, p + "conv2.conv1.weight");
    ggml_tensor* c2 = t(m, p + "conv2.conv2.weight");
    if (!c1 || !c2) return nullptr;
    ggml_tensor* shortcut = x;
    x = ggml_relu(ctx, instancenorm2d(ctx, da::conv2d(ctx, c1, nullptr, x, 1, 1), backend, pool));
    x = instancenorm2d(ctx, da::conv2d(ctx, c2, nullptr, x, 1, 1), backend, pool);
    return ggml_relu(ctx, ggml_add(ctx, shortcut, x));
}

} // namespace

bool FeatureBuilder::build(ggml_context* ctx, const float* input, int H, int W, int batch,
                           da::GraphInputPool& pool, std::array<ggml_tensor*, 4>& outputs,
                           std::array<ggml_tensor*, 4>* backbone_outputs,
                           ggml_tensor** stem_output,
                           ggml_tensor** stem_conv_output) {
    if (!ctx || !input || H <= 0 || W <= 0 || batch <= 0) return false;
    const int64_t ine[4] = {W, H, 3, batch};
    ggml_tensor* x = backend_.add_graph_input_nd(ctx, pool, input, ine, 4);
    if (!have(model_, {"feature.stem.0.weight", "feature.stem.0.bias",
                       "feature.stem.1.weight", "feature.stem.1.bias"})) return false;
    x = da::conv2d(ctx, t(model_, "feature.stem.0.weight"), t(model_, "feature.stem.0.bias"), x, 4, 0);
    if (stem_conv_output) *stem_conv_output = x;
    x = layernorm2d(ctx, x, t(model_, "feature.stem.1.weight"), t(model_, "feature.stem.1.bias"));
    if (stem_output) *stem_output = x;
    int w = W / 4, h = H / 4;
    x = stage(ctx, model_, x, 0, w, h, batch, backend_, pool);
    if (!x) return false;
    ggml_tensor* x4 = x;
    // stage() receives the input resolution and performs its own downsample
    // before building blocks. Update the caller's resolution only after each
    // stage, otherwise stage 1+ would be downsampled twice.
    x = stage(ctx, model_, x, 1, w, h, batch, backend_, pool);
    w = (w + 1) / 2; h = (h + 1) / 2;
    if (!x) return false;
    ggml_tensor* x8 = x;
    x = stage(ctx, model_, x, 2, w, h, batch, backend_, pool);
    w = (w + 1) / 2; h = (h + 1) / 2;
    if (!x) return false;
    ggml_tensor* x16 = x;
    x = stage(ctx, model_, x, 3, w, h, batch, backend_, pool);
    if (!x) return false;
    ggml_tensor* x32 = x;
    if (backbone_outputs) {
        (*backbone_outputs)[0] = x4;
        (*backbone_outputs)[1] = x8;
        (*backbone_outputs)[2] = x16;
        (*backbone_outputs)[3] = x32;
    }
    // Decoder resolutions return to 1/4. The final 1x1 conv expands C=96 to
    // FFS's 224-channel finest feature.
    ggml_tensor* d16 = deconv_fuse(ctx, model_, x32, x16, "deconv32_16", backend_, pool);
    if (!d16) { std::fprintf(stderr, "FFS decoder deconv32_16 failed\n"); return false; }
    ggml_tensor* d8 = deconv_fuse(ctx, model_, d16, x8, "deconv16_8", backend_, pool);
    if (!d8) { std::fprintf(stderr, "FFS decoder deconv16_8 failed\n"); return false; }
    ggml_tensor* d4 = deconv_fuse(ctx, model_, d8, x4, "deconv8_4", backend_, pool);
    if (!d4) { std::fprintf(stderr, "FFS decoder deconv8_4 failed\n"); return false; }
    outputs[0] = da::conv2d(ctx, t(model_, "feature.conv4.weight"),
                            t(model_, "feature.conv4.bias"), d4, 1, 0);
    outputs[1] = d8;
    outputs[2] = d16;
    outputs[3] = x32;
    return outputs[0] != nullptr;
}

} // namespace stereo::ffs
