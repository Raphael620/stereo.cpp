#include "models/las2/decode.hpp"
#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc>3) return 2;
    const bool real=argc==3;
    const int w=real?128:3, h=real?80:2, d=real?48:3;
    std::vector<float> logits(w*h*d), refine(16*w*h*9), ref(16*w*h), out;
    if (real) {
        std::ifstream in(argv[2],std::ios::binary);
        for (auto* values : {&logits,&refine,&ref})
            if (!in.read(reinterpret_cast<char*>(values->data()),values->size()*4)) return 1;
        if (in.peek()!=std::char_traits<char>::eof()) return 1;
    } else {
        // Uniform costs -> E[d]*4=4. Uniform weights include zero padding.
        for (int y=0;y<4*h;++y)
            for (int x=0;x<4*w;++x) ref[y*4*w+x]=4.f*(x/4==1?6:4)/9;
    }
    da::Backend backend(argc>1 ? argv[1] : "cpu");
    if (!backend.valid()) return 1;
    backend.set_n_threads(4);
    da::GraphInputPool pool;
    const int64_t cd[]={w,h,d}, rd[]={4*w,4*h,9};
    if (!backend.compute([&](ggml_context* ctx) -> ggml_tensor* {
        auto* cost=backend.add_graph_input_nd(ctx,pool,logits.data(),cd,3);
        auto* weights=backend.add_graph_input_nd(ctx,pool,refine.data(),rd,3);
        if (stereo::las2::decode(ctx,cost,cost)) return nullptr;
        return stereo::las2::decode(ctx,cost,weights);
    },out) || out.size()!=ref.size()) return 1;
    double mae=0;
    float worst=0;
    for (size_t i=0;i<ref.size();++i) {
        const float err=std::abs(out[i]-ref[i]);
        if (!std::isfinite(err)) return 1;
        mae+=err;
        worst=std::max(worst,err);
    }
    mae/=ref.size();
    std::printf("%s %dx%d disparity_px mae=%g max=%g\n",
                backend.device_name().c_str(),4*w,4*h,mae,worst);
    return mae<=1e-4 && worst<=1e-3 ? 0 : 1;
}
