#include "models/fast_foundation_stereo/ffs_model.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: stereo-ffs-model-smoke <model.gguf>\n");
        return 2;
    }
    stereo::ffs::Model model;
    if (!model.load(argv[1])) {
        std::fprintf(stderr, "failed to load FFS GGUF: %s\n", argv[1]);
        return 1;
    }
    const auto& c = model.config();
    if (c.architecture != "fast-foundation-stereo" || c.max_disp <= 0 ||
        c.valid_iters <= 0 || model.tensor_count() < 500) {
        std::fprintf(stderr, "invalid FFS GGUF metadata or tensor count\n");
        return 1;
    }
    std::printf("architecture=%s tensors=%zu max_disp=%d valid_iters=%d\n",
                c.architecture.c_str(), model.tensor_count(), c.max_disp, c.valid_iters);
    return 0;
}

