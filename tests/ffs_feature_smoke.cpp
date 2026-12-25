#include "backend.hpp"
#include "models/fast_foundation_stereo/ffs_feature.hpp"
#include "models/fast_foundation_stereo/ffs_model.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

bool read_f32(const std::filesystem::path& path, std::vector<float>& values) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const std::streamsize bytes = file.tellg();
    if (bytes < 0 || bytes % (std::streamsize)sizeof(float) != 0) return false;
    values.resize((size_t)bytes / sizeof(float));
    file.seekg(0);
    return values.empty() || file.read(reinterpret_cast<char*>(values.data()), bytes).good();
}

bool write_f32(const std::filesystem::path& path, const std::vector<float>& values) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file.write(reinterpret_cast<const char*>(values.data()),
               (std::streamsize)(values.size() * sizeof(float)));
    return file.good();
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 4) {
        std::fprintf(stderr, "usage: stereo-ffs-feature-smoke <model.gguf> [--fixture <dir>]\n");
        return 2;
    }
    stereo::ffs::Model model;
    if (!model.load(argv[1])) return 1;
    da::Backend backend("cpu");
    backend.set_n_threads(2);
    constexpr int H = 64, W = 64, N = 2;
    std::vector<float> input(static_cast<std::size_t>(3) * H * W * N, 0.0f);
    std::filesystem::path fixture_dir;
    if (argc == 4) {
        if (std::strcmp(argv[2], "--fixture") != 0) {
            std::fprintf(stderr, "unknown option: %s\n", argv[2]);
            return 2;
        }
        fixture_dir = argv[3];
        if (!read_f32(fixture_dir / "input.f32", input) ||
            input.size() != static_cast<std::size_t>(W) * H * 3 * N) {
            std::fprintf(stderr, "invalid fixture input: %s\n", (fixture_dir / "input.f32").string().c_str());
            return 1;
        }
    } else {
        // Engine input is already ImageNet-normalized NCHW converted to [W,H,C,N].
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = (float)(i % 31) / 31.0f;
    }
    std::array<std::vector<float>, 4> captured;
    std::array<std::vector<float>, 4> captured_backbone;
    std::vector<float> captured_stem;
    std::vector<float> captured_stem_conv;
    std::array<ggml_tensor*, 4> outputs{};
    std::array<ggml_tensor*, 4> backbone{};
    ggml_tensor* stem = nullptr;
    ggml_tensor* stem_conv = nullptr;
    da::GraphInputPool pool;
    bool ok = backend.forward_capture([&](ggml_context* ctx) -> ggml_tensor* {
        stereo::ffs::FeatureBuilder builder(model, backend);
        if (!builder.build(ctx, input.data(), H, W, N, pool, outputs, &backbone, &stem, &stem_conv)) return nullptr;
        // Capture all four feature levels to validate graph shape and layout.
        for (int i = 0; i < 4; ++i) backend.capture(outputs[i], &captured[i]);
        for (int i = 0; i < 4; ++i) backend.capture(backbone[i], &captured_backbone[i]);
        backend.capture(stem, &captured_stem);
        backend.capture(stem_conv, &captured_stem_conv);
        return outputs[0];
    }, captured[0]);
    if (!ok) {
        std::fprintf(stderr, "FFS feature graph failed\n");
        return 1;
    }
    const int expected_c[4] = {224, 192, 320, 304};
    const int expected_h[4] = {16, 8, 4, 2};
    const int expected_w[4] = {16, 8, 4, 2};
    for (int i = 0; i < 4; ++i) {
        const std::size_t expected = static_cast<std::size_t>(expected_c[i]) * expected_h[i] * expected_w[i] * N;
        if (captured[i].size() != expected) {
            std::fprintf(stderr, "feature[%d] size=%zu expected=%zu\n", i, captured[i].size(), expected);
            return 1;
        }
    }
    if (argc == 4) {
        constexpr float atol = 3.0e-3f;
        constexpr float rtol = 3.0e-3f;
        float worst_abs = 0.0f;
        float worst_rel = 0.0f;
        int worst_level = -1;
        for (int i = 0; i < 4; ++i) {
            write_f32(fixture_dir / ("native" + std::to_string(i) + ".f32"), captured[i]);
            std::vector<float> reference;
            if (!read_f32(fixture_dir / ("feature" + std::to_string(i) + ".f32"), reference) ||
                reference.size() != captured[i].size()) {
                std::fprintf(stderr, "invalid fixture feature[%d]\n", i);
                return 1;
            }
            float level_abs = 0.0f;
            float level_rel = 0.0f;
            for (std::size_t j = 0; j < reference.size(); ++j) {
                const float a = captured[i][j], b = reference[j];
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    std::fprintf(stderr, "feature[%d] non-finite at %zu\n", i, j);
                    return 1;
                }
                const float abs_err = std::fabs(a - b);
                const float rel_err = abs_err / std::max(std::fabs(b), 1.0e-6f);
                level_abs = std::max(level_abs, abs_err);
                level_rel = std::max(level_rel, rel_err);
            }
            std::printf("feature[%d] max_abs=%.7g max_rel=%.7g\n", i, level_abs, level_rel);
            if (!captured[i].empty()) {
                std::printf("  native[0..2]=%.7g,%.7g,%.7g reference=%.7g,%.7g,%.7g\n",
                            captured[i][0], captured[i].size() > 1 ? captured[i][1] : 0.0f,
                            captured[i].size() > 2 ? captured[i][2] : 0.0f,
                            reference[0], reference.size() > 1 ? reference[1] : 0.0f,
                            reference.size() > 2 ? reference[2] : 0.0f);
            }
            if (level_abs > worst_abs) { worst_abs = level_abs; worst_level = i; }
            worst_rel = std::max(worst_rel, level_rel);
            if (level_abs > atol && level_rel > rtol)
                std::fprintf(stderr, "feature[%d] mismatch (atol=%.3g rtol=%.3g)\n", i, atol, rtol);
        }
        {
            std::vector<float> reference_conv;
            if (!read_f32(fixture_dir / "stem_conv.f32", reference_conv) || reference_conv.size() != captured_stem_conv.size()) {
                std::fprintf(stderr, "invalid fixture stem_conv\n");
                return 1;
            }
            float conv_abs = 0.0f, conv_rel = 0.0f;
            for (std::size_t j = 0; j < reference_conv.size(); ++j) {
                const float e = std::fabs(captured_stem_conv[j] - reference_conv[j]);
                conv_abs = std::max(conv_abs, e);
                conv_rel = std::max(conv_rel, e / std::max(std::fabs(reference_conv[j]), 1.0e-6f));
            }
            std::printf("stem_conv max_abs=%.7g max_rel=%.7g\n", conv_abs, conv_rel);
            write_f32(fixture_dir / "native_stem_conv.f32", captured_stem_conv);
        }
        {
            std::vector<float> reference;
            if (!read_f32(fixture_dir / "stem.f32", reference) || reference.size() != captured_stem.size()) {
                std::fprintf(stderr, "invalid fixture stem\n");
                return 1;
            }
            float level_abs = 0.0f, level_rel = 0.0f;
            for (std::size_t j = 0; j < reference.size(); ++j) {
                const float a = captured_stem[j], b = reference[j];
                if (!std::isfinite(a) || !std::isfinite(b)) return 1;
                const float e = std::fabs(a - b);
                level_abs = std::max(level_abs, e);
                level_rel = std::max(level_rel, e / std::max(std::fabs(b), 1.0e-6f));
            }
            std::printf("stem max_abs=%.7g max_rel=%.7g\n", level_abs, level_rel);
            if (!captured_stem.empty()) {
                std::printf("  native_stem[0..2]=%.7g,%.7g,%.7g reference=%.7g,%.7g,%.7g\n",
                            captured_stem[0], captured_stem.size() > 1 ? captured_stem[1] : 0.0f,
                            captured_stem.size() > 2 ? captured_stem[2] : 0.0f,
                            reference[0], reference.size() > 1 ? reference[1] : 0.0f,
                            reference.size() > 2 ? reference[2] : 0.0f);
            }
            write_f32(fixture_dir / "native_stem.f32", captured_stem);
            if (level_abs > atol && level_rel > rtol)
                std::fprintf(stderr, "stem mismatch (atol=%.3g rtol=%.3g)\n", atol, rtol);
            if (level_abs > worst_abs) { worst_abs = level_abs; worst_level = -2; }
        }
        for (int i = 0; i < 4; ++i) {
            const auto path = fixture_dir / ("backbone" + std::to_string(i) + ".f32");
            std::vector<float> reference;
            if (!read_f32(path, reference) || reference.size() != captured_backbone[i].size()) {
                std::fprintf(stderr, "invalid fixture backbone[%d]\n", i);
                return 1;
            }
            float level_abs = 0.0f, level_rel = 0.0f;
            for (std::size_t j = 0; j < reference.size(); ++j) {
                const float a = captured_backbone[i][j], b = reference[j];
                if (!std::isfinite(a) || !std::isfinite(b)) return 1;
                const float e = std::fabs(a - b);
                level_abs = std::max(level_abs, e);
                level_rel = std::max(level_rel, e / std::max(std::fabs(b), 1.0e-6f));
            }
            std::printf("backbone[%d] max_abs=%.7g max_rel=%.7g\n", i, level_abs, level_rel);
            write_f32(fixture_dir / ("native_backbone" + std::to_string(i) + ".f32"), captured_backbone[i]);
            if (level_abs > atol && level_rel > rtol)
                std::fprintf(stderr, "backbone[%d] mismatch (atol=%.3g rtol=%.3g)\n", i, atol, rtol);
            if (level_abs > worst_abs) { worst_abs = level_abs; worst_level = i; }
        }
        if (worst_abs > atol)
            return 1;
        std::printf("feature fixture ok: worst_level=%d max_abs=%.7g max_rel=%.7g\n",
                    worst_level, worst_abs, worst_rel);
    } else {
        std::printf("feature graph ok: [%zu,%zu,%zu,%zu] floats\n",
                    captured[0].size(), captured[1].size(), captured[2].size(), captured[3].size());
    }
    return 0;
}
