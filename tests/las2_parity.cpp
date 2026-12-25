#include "stereo_stereo.hpp"
#include "image_io.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>

int main(int argc, char** argv) {
    if (argc!=6) return 2; // model left right decode.bin device
    auto engine=stereo::StereoEngine::load(argv[1],4,argv[5]);
    da::Image left,right;
    if (!engine || !da::load_image_rgb(argv[2],left) || !da::load_image_rgb(argv[3],right)
        || left.w!=512 || left.h!=320) return 1;
    auto view=[](const da::Image& im) {
        return stereo::StereoImageView{im.rgb.data(),im.w,im.h,3,im.w*3};
    };
    const stereo::StereoFrame pair{view(left),view(right)};
    stereo::DisparityResult result;
    std::string error;
    auto invalid=pair;
    invalid.left.width=invalid.right.width=511;
    if (engine->predict(invalid,result) || !result.disparity_px.empty()) return 1;
    std::vector<float> ref(512*320);
    std::ifstream in(argv[4], std::ios::binary);
    in.seekg((128*80*48+512*320*9)*sizeof(float));
    if (!in.read(reinterpret_cast<char*>(ref.data()),ref.size()*sizeof(float))
        || in.peek()!=std::char_traits<char>::eof()) return 1;
    const auto start=std::chrono::steady_clock::now();
    if (!engine->predict(pair,result,nullptr,&error) || result.disparity_px.size()!=ref.size()
        || !result.depth_m.empty() || result.width!=512 || result.height!=320) {
        std::fprintf(stderr,"%s\n",error.c_str());
        return 1;
    }
    double mae=0, worst=0;
    for (size_t i=0;i<ref.size();++i) {
        double diff=std::abs(double(result.disparity_px[i])-ref[i]);
        if (!std::isfinite(diff)) return 1;
        mae+=diff;
        worst=std::max(worst,diff);
    }
    mae/=ref.size();
    std::printf("%s LAS2-S 512x320 mae_px=%g max_px=%g predict_ms=%.3f\n",
        engine->device_name().c_str(),mae,worst,
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    return mae<=1e-3 && worst<=0.05 ? 0:1;
}
