#include "stereo_stereo.hpp"
#include "backend.hpp"
#include "ggml_extend.hpp"
#include "model_loader.hpp"
#include "correlation.hpp"
#include "decode.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace stereo {
namespace {
using T = ggml_tensor;
using Pyramid = std::array<T*,4>;
using std::string;
using std::to_string;

// LAS2-S v1 only. Convolution and inference BatchNorm are folded at conversion.
// Shape checks precede ggml operators, which assert on incompatible dimensions.
struct Graph {
    ggml_context* ctx;
    da::ModelLoader& model;
    T* param(const string& key, int64_t a, int64_t b=1, int64_t c=1, int64_t d=1) {
        auto* t=model.tensor(key);
        if (!t || t->ne[0]!=a || t->ne[1]!=b || t->ne[2]!=c || t->ne[3]!=d)
            throw std::runtime_error("missing or incompatible LAS2 tensor " + key);
        return t;
    }

    T* bias(T* x, const string& name) {
        auto* b=param(name+".bias",x->ne[2]);
        return ggml_add(ctx,x,ggml_reshape_3d(ctx,b,1,1,x->ne[2]));
    }

    T* conv(T* x, const string& name, int channels, int k=1, int stride=1, int pad=0) {
        auto* w=param(name+".weight",k,k,x->ne[2],channels);
        T* y;
        if (k==1) {
            y=da::pointwise(ctx,w,x);
        } else {
            y=ggml_conv_2d_direct(ctx,w,x,stride,stride,pad,pad,1,1);
        }
        return bias(y,name);
    }

    T* up(T* x, const string& name, int channels, int k=4) {
        auto* w=param(name+".weight",k,k,channels,x->ne[2]);
        auto* y=ggml_conv_transpose_2d_p0(ctx,w,x,2);
        // Crop one at top and left. k=3 uses output_padding=1; k=4 uses 0.
        y=ggml_cont(ctx,ggml_view_3d(ctx,y,x->ne[0]*2,x->ne[1]*2,channels,
                                    y->nb[1],y->nb[2],y->nb[0]+y->nb[1]));
        return bias(y,name);
    }

    T* fpn(T* low, T* high, const string& name) {
        const int c=int(high->ne[2]);
        auto* enlarged=ggml_leaky_relu(ctx,up(low,name+".up",c),0.2f,false);
        auto* joined=ggml_concat(ctx,high,enlarged,2);
        return ggml_leaky_relu(ctx,conv(joined,name+".fuse",c,3,1,1),0.2f,false);
    }

    T* instance_norm(T* x) {
        auto* rows=ggml_reshape_2d(ctx,x,x->ne[0]*x->ne[1],x->ne[2]);
        return ggml_reshape_3d(ctx,ggml_norm(ctx,rows,1e-5f),x->ne[0],x->ne[1],x->ne[2]);
    }

    T* block(T* x, const string& name, int ratio=4) {
        const int c=int(x->ne[2]), n=c/4;
        auto slice=[&](int first,int count) {
            return ggml_view_3d(ctx,x,x->ne[0],x->ne[1],count,x->nb[1],x->nb[2],first*x->nb[2]);
        };
        auto* mixed=conv(slice(0,n),name+".mix",n,3,1,1);
        auto* joined=ggml_concat(ctx,mixed,slice(n,c-n),2);
        auto* hidden=ggml_gelu_erf(ctx,conv(joined,name+".expand",c*ratio));
        return ggml_add(ctx,x,conv(hidden,name+".reduce",c));
    }

    T* replicate(T* x) {
        for (int axis=0;axis<2;++axis) {
            auto edge=[&](int64_t i) {
                return ggml_view_3d(ctx,x,axis==0 ? 1:x->ne[0],axis==1 ? 1:x->ne[1],
                                    x->ne[2],x->nb[1],x->nb[2],i*x->nb[axis]);
            };
            x=ggml_concat(ctx,ggml_concat(ctx,edge(0),x,axis),edge(x->ne[axis]-1),axis);
        }
        return x;
    }

    Pyramid features(T* rgb) {
        Pyramid levels{};
        auto* x=conv(rgb,"stem",40,4,4);
        constexpr int counts[]={1,2,8,2};
        for (int i=0;i<4;++i) {
            if (i) x=conv(x,"down"+to_string(i),40<<i,2,2);
            for (int j=0;j<counts[i];++j)
                x=block(x,"s"+to_string(i)+"."+to_string(j),2);
            levels[i]=x;
        }
        for (int i=2;i>=0;--i)
            levels[i]=fpn(levels[i+1],levels[i],"fpn"+to_string(i+2));
        levels[0]=instance_norm(conv(replicate(levels[0]),"feature",40,3));
        return levels;
    }

    T* attention(T* cost, T* feature, const string& prefix) {
        const int c=int(cost->ne[2]);
        auto* base=conv(feature,prefix+".conv0",c);
        auto* sum=base;
        constexpr int widths[]={7,11,21};
        for (int i=0;i<3;++i) {
            auto* a=base;
            for (int axis=0;axis<2;++axis) {
                int kw=axis==0 ? widths[i]:1, kh=axis==1 ? widths[i]:1;
                const auto key=prefix+".conv"+to_string(i)+"_"+to_string(axis+1);
                auto* w=param(key+".weight",kw,kh,1,c);
                a=bias(ggml_conv_2d_dw_direct(ctx,w,a,1,1,kw/2,kh/2,1,1),key);
            }
            sum=ggml_add(ctx,sum,a);
        }
        return ggml_mul(ctx,cost,conv(sum,prefix+".conv3",c));
    }

    T* aggregate(T* cost, const Pyramid& f) {
        auto* x=attention(block(cost,"agg0.0"),f[0],"att0");
        auto* y=block(conv(x,"proj1",96,3,2,1),"agg1");
        y=attention(block(y,"agg2.0"),f[1],"att2");
        auto* z=block(conv(y,"proj3",192,3,2,1),"agg3");
        for (int j=0;j<3;++j) z=block(z,"agg4."+to_string(j));
        z=attention(z,f[2],"att4");
        y=ggml_relu(ctx,ggml_add(ctx,up(z,"up2",96,3),block(y,"redir2")));
        return ggml_relu(ctx,ggml_add(ctx,up(y,"up1",48,3),block(x,"redir1")));
    }

    T* refinement(T* rgb, T* feat) {
        auto* x=ggml_leaky_relu(ctx,instance_norm(conv(feat,"ref0",40,3,1,1)),0.01f,false);
        x=ggml_relu(ctx,instance_norm(conv(x,"ref1",40,3,1,1)));
        auto* y=ggml_leaky_relu(ctx,conv(rgb,"rgb0",16,3,2,1),0.01f,false);
        y=ggml_relu(ctx,conv(y,"rgb1",16,3,1,1));
        return up(fpn(x,y,"refine"),"mask",9);
    }
};

std::vector<float> normalize(const StereoImageView& img) {
    constexpr float mean[]={0.485f,0.456f,0.406f}, sd[]={0.229f,0.224f,0.225f};
    std::vector<float> out(size_t(img.width)*img.height*3);
    for (int c=0;c<3;++c) for (int y=0;y<img.height;++y) {
        auto* row=img.data+size_t(y)*img.stride_bytes;
        for (int x=0;x<img.width;++x) {
            float v=row[x*img.channels+(img.channels==1 ? 0:c)];
            out[(size_t(c)*img.height+y)*img.width+x]=(v/255.f-mean[c])/sd[c];
        }
    }
    return out;
}
} // namespace

struct StereoEngine::Impl {
    explicit Impl(const string& device) : backend(device) {}
    da::Backend backend;
    da::ModelLoader model;
};

StereoEngine::StereoEngine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
StereoEngine::~StereoEngine() = default;
const string& StereoEngine::device_name() const { return impl_->backend.device_name(); }

std::unique_ptr<StereoEngine> StereoEngine::load(const string& path, int threads, const string& device) {
    auto impl=std::make_unique<Impl>(device);
    if (!impl->backend.valid() || !impl->model.load_las2(path) ||
        !impl->model.offload_weights(impl->backend)) return nullptr;
    impl->backend.set_n_threads(threads>0 ? threads:1);
    return std::unique_ptr<StereoEngine>(new StereoEngine(std::move(impl)));
}

bool StereoEngine::predict(const StereoFrame& frame, DisparityResult& result,
                           const StereoIntrinsics* calibration, string* error) {
    if (!validate_stereo_frame(frame,error) ||
        (calibration && !validate_stereo_intrinsics(*calibration,error))) return false;
    const int w=frame.left.width, h=frame.left.height;
    auto fail=[&](const string& msg) { if (error) *error=msg; return false; };
    if (w%32 || h%32 || w>2048 || h>2048)
        return fail("LAS2-S expects dimensions divisible by 32, up to 2048 per axis");
    const auto l=normalize(frame.left), r=normalize(frame.right);
    da::GraphInputPool pool;
    auto& be=impl_->backend;
    DisparityResult next;
    next.width=w;
    next.height=h;
    string reason="LAS2-S graph failed";
    const bool ok=be.compute([&](ggml_context* ctx) -> T* {
        const int64_t dims[]={w,h,3};
        auto* left=be.add_graph_input_nd_borrow(ctx,l.data(),dims,3);
        auto* right=be.add_graph_input_nd_borrow(ctx,r.data(),dims,3);
        Graph g{ctx,impl_->model};
        try {
            auto f=g.features(left);
            auto* b=g.features(right)[0];
            auto* volume=las2::mean_correlation(ctx,be,pool,f[0],b,48);
            if (!volume) return nullptr;
            auto* cost=g.aggregate(volume,f);
            return las2::decode(ctx,cost,g.refinement(left,f[0]));
        } catch (const std::runtime_error& ex) {
            reason=ex.what();
            return nullptr;
        }
    },next.disparity_px);
    if (!ok || next.disparity_px.size()!=size_t(w)*h) return fail(reason);
    for (float v : next.disparity_px)
        if (!std::isfinite(v) || v<0) return fail("invalid LAS2-S disparity");
    if (calibration && !disparity_to_depth(next.disparity_px,*calibration,next.depth_m))
        return fail("depth conversion failed");
    result=std::move(next);
    return true;
}
} // namespace stereo
