#include "backend.hpp"
#include "compute_mode.hpp"
#include "models/las2/correlation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {
bool run(da::Backend& backend, int w, int h, int c, int d, const char* fixture) {
    const size_t plane = size_t(w)*h;
    std::vector<float> left(plane*c), right(plane*c), ref(plane*d), result;
    if (fixture) {
        std::ifstream in(fixture, std::ios::binary);
        for (auto* v : {&left, &right, &ref}) {
            if (!in.read(reinterpret_cast<char*>(v->data()), v->size()*sizeof(float)))
                return false;
        }
        if (in.peek() != std::char_traits<char>::eof()) return false;
    } else {
        for (size_t i = 0; i < left.size(); ++i) {
            left[i] = float(int(i%11)-5);
            right[i] = float(int(i%7)-1);
        }
        for (int k = 0; k < d; ++k) {
            for (size_t p = 0; p < plane; ++p) {
                if (int(p%w) < k) continue;
                float sum = 0;
                for (int j = 0; j < c; ++j)
                    sum += left[j*plane+p]*right[j*plane+p-k];
                ref[k*plane+p] = sum/c;
            }
        }
    }
    da::GraphInputPool pool;
    const int64_t dims[] = {w,h,c};
    da::GraphDeviceScope outer(!backend.is_offloading());
    if (!backend.compute([&](ggml_context* ctx) -> ggml_tensor* {
        if (da::gpu_mode()!=backend.is_offloading()) return nullptr;
        auto* l = backend.add_graph_input_nd(ctx, pool, left.data(), dims, 3);
        auto* r = backend.add_graph_input_nd(ctx, pool, right.data(), dims, 3);
        if (stereo::las2::mean_correlation(ctx, backend, pool, l, r, 0)) return nullptr;
        auto* out = stereo::las2::mean_correlation(ctx, backend, pool, l, r, d);
        return out && out->ne[0]==w && out->ne[1]==h && out->ne[2]==d ? out : nullptr;
    }, result) || result.size()!=ref.size()) return false;
    if (da::gpu_mode()==backend.is_offloading()) return false;
    float worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float error = std::abs(result[i]-ref[i]);
        if (!std::isfinite(error) || (i%w < i/plane && result[i]!=0)) return false;
        worst = std::max(worst, error);
    }
    std::printf("%s W=%d H=%d C=%d D=%d max_abs=%g\n",
                backend.device_name().c_str(), w,h,c,d,worst);
    return worst <= 1e-5f;
}
}

int main(int argc, char** argv) {
    if (argc > 3) return 2; // [device [corr.bin]]
    da::Backend backend(argc > 1 ? argv[1] : "cpu");
    if (!backend.valid()) return 1;
    backend.set_n_threads(4);
    if (!run(backend,5,3,4,7,nullptr) || !run(backend,1,1,1,1,nullptr)) return 1;
    return argc < 3 || run(backend,128,80,40,48,argv[2]) ? 0 : 1;
}
