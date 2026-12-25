#include "stereo_engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <chrono>

using namespace stereo;
static bool read_f32(std::ifstream& in, std::vector<float>& x) {
    return bool(in.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(float)));
}

static bool compare(std::ifstream& in, const std::vector<float>& values, int block, double limit) {
    std::vector<float> ref(values.size());
    if (values.empty() || !read_f32(in,ref)) return false;
    double sum=0, abs_ref=0, worst=0;
    for (size_t i=0; i<values.size(); ++i) {
        const double diff=std::abs(double(values[i])-ref[i]);
        if (!std::isfinite(diff)) return false;
        sum+=diff;
        abs_ref+=std::abs(ref[i]);
        worst=std::max(worst,diff);
    }
    std::printf("block=%d n=%zu mae=%g max=%g relative_L1=%g\n",block,
                values.size(),sum/values.size(),worst,sum/abs_ref);
    return abs_ref>0 && sum/abs_ref < limit;
}

int main(int argc, char** argv) {
    if (argc<3 || argc>5) return 2; // model.gguf reference.bin [device [image]]
    std::ifstream in(argv[2],std::ios::binary);
    char magic[4];
    int32_t h,w;
    if (!in.read(magic,4) || std::string(magic,4)!="DA2S" ||
        !in.read(reinterpret_cast<char*>(&h),4) || !in.read(reinterpret_cast<char*>(&w),4)
        || h<=0 || w<=0 || h>2048 || w>2048 || h%14 || w%14) return 1;
    auto model=Engine::load(argv[1],4,argc>=4 ? argv[3] : "cpu");
    if (!model || model->image_outputs().depth!=DepthKind::RelativeInverse ||
        model->image_outputs().pose || model->image_outputs().gaussians) return 1;
    std::vector<float> chw(size_t(h)*w*3);
    PatchFeatures f;
    DepthMap z;
    const double limit=model->device_name()=="cpu" ? 1e-4 : 0.01;
    if (argc==5) {
        DepthPrediction pred;
        if (!model->predict_depth(argv[4],pred) || pred.depth.kind!=DepthKind::RelativeInverse ||
            pred.depth.width!=w || pred.depth.height!=h || !pred.confidence.empty() ||
            !pred.sky.empty() || pred.depth.values.size()!=size_t(w)*h) return 1;
        const size_t count=chw.size()+size_t(h/14)*(w/14)*384*4;
        in.seekg(count*sizeof(float),std::ios::cur);
        return compare(in,pred.depth.values,-1,limit) && in.peek()==std::char_traits<char>::eof() ? 0:1;
    }
    if (!read_f32(in,chw) || model->encode_patches(chw,h-1,w,f) ||
        model->predict_da2_chw({},h,w,z) || !model->encode_patches(chw,h,w,f) ||
        f.layers!=std::vector<int32_t>{2,5,8,11} || f.channels!=384 ||
        f.grid_width!=w/14 || f.grid_height!=h/14 || f.values.size()!=4) return 1;
    bool ok=true;
    for (int i=0;i<4;i++) ok=compare(in,f.values[i],f.layers[i],limit) && ok;
    auto start=std::chrono::steady_clock::now();
    if (!model->predict_da2_chw(chw,h,w,z) || z.kind!=DepthKind::RelativeInverse ||
        z.height!=h || z.width!=w || z.values.size()!=size_t(w)*h) return 1;
    std::printf("%s %dx%d depth_ms=%.3f\n", model->device_name().c_str(), w,h,
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    if (!compare(in,z.values,-1,limit) || !ok || in.peek()!=std::char_traits<char>::eof()) return 1;
    PatchFeatures joint;
    DepthMap joint_z;
    start=std::chrono::steady_clock::now();
    if (!model->predict_da2_chw(chw,h,w,joint_z,joint) || joint.layers!=f.layers ||
        joint_z.kind!=z.kind || joint_z.values.size()!=z.values.size()) return 1;
    auto close=[](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size()!=b.size()) return false;
        for (size_t i=0;i<a.size();++i)
            if (!std::isfinite(a[i]) || std::abs(a[i]-b[i])>1e-4f*(1+std::abs(b[i]))) return false;
        return true;
    };
    for (size_t i=0;i<4;++i) if (!close(joint.values[i],f.values[i])) return 1;
    std::printf("depth_and_patches_ms=%.3f\n",
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    return close(joint_z.values,z.values) ? 0:1;
}
