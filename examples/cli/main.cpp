#include "cli.hpp"
#include "stereo_geometry.hpp"
#include "stereo_stereo.hpp"
#include "engine.hpp"
#include "depth_export.hpp"
#include "pose_export.hpp"
#include "ply_export.hpp"
#include "quantize.hpp"
#include "preprocess.hpp"
#include "glb_export.hpp"
#include "colmap_export.hpp"
#include "stereo_model_registry.h"
#include "models/fast_foundation_stereo/ffs_model.hpp"
#include <cstdio>
#include <algorithm>
#include <array>
#include <vector>
#include <string>
#include <utility>
#include <chrono>
#include <cstdlib>
static int cmd_stereo(const da::cli::Parsed& p) {
    auto engine=stereo::StereoEngine::load(p.model,p.n_threads,p.device);
    if (!engine) { std::fprintf(stderr,"failed loading LAS2-S model or device\n"); return 1; }
    da::Image left,right;
    if (!da::load_image_rgb(p.inputs[0],left) || !da::load_image_rgb(p.inputs[1],right)) {
        std::fprintf(stderr,"failed loading stereo pair\n"); return 1;
    }
    auto view=[](const da::Image& img) {
        return stereo::StereoImageView{img.rgb.data(),img.w,img.h,3,img.w*3};
    };
    stereo::DisparityResult result;
    std::string error;
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    const int runs=std::max(1,p.repeat);
    for (int i=0;i<runs;++i) {
        if (!engine->predict({view(left),view(right)},result,nullptr,&error)) {
            std::fprintf(stderr,"%s\n",error.c_str()); return 1;
        }
    }
    if (p.repeat) std::printf("predict_ms_mean=%.3f runs=%d\n",
        std::chrono::duration<double,std::milli>(Clock::now()-start).count()/runs,runs);
    if (!p.output_depth_pfm.empty() || !p.output_ply.empty()) {
        const auto& k=p.calibration;
        stereo::PinholeCamera camera{result.width,result.height,k[0],k[1],k[2],k[3]};
        stereo::DepthMap z;
        if (!stereo::metric_depth(result.disparity_px,camera,k[4],z,&error)) {
            std::fprintf(stderr,"%s\n",error.c_str()); return 1;
        }
        if (!p.output_depth_pfm.empty() && !da::write_pfm(p.output_depth_pfm,z.values,z.height,z.width)) {
            std::fprintf(stderr,"failed writing metric depth PFM\n"); return 1;
        }
        if (!p.output_ply.empty()) {
            stereo::PointCloud points;
            if (!stereo::unproject(z,camera,points,&error) || !stereo::export_xyz_ply(p.output_ply,points)) {
                std::fprintf(stderr,"XYZ export failed: %s\n",error.c_str()); return 1;
            }
        }
    }
    if (!da::write_pfm(p.output_pfm,result.disparity_px,result.height,result.width)) {
        std::fprintf(stderr,"failed writing disparity PFM\n"); return 1;
    }
    std::printf("LAS2-S %s %dx%d disparity (px)\n",engine->device_name().c_str(),result.width,result.height);
    return 0;
}
static int cmd_info(const da::cli::Parsed& p){
    gguf_init_params probe_params{true,nullptr};
    auto* metadata=gguf_init_from_file(p.model.c_str(),probe_params);
    if (!metadata) return 1;
    const auto id=gguf_find_key(metadata,"general.architecture");
    const bool las=id>=0 && gguf_get_kv_type(metadata,id)==GGUF_TYPE_STRING &&
                   std::string(gguf_get_val_str(metadata,id))=="las2-s";
    gguf_free(metadata);
    if (las) {
        auto model=stereo::StereoEngine::load(p.model,1,p.device);
        if (!model) return 1;
        std::printf("architecture: las2-s\nmodel_kind: stereo-depth\nmax_disp: 192\n"
                    "device: %s\noutput: disparity_px\n",model->device_name().c_str());
        return 0;
    }
    // FFS has its own GGUF schema and must not be routed through the Depth
    // Anything loader (which assumes ViT/DPT metadata). Probe its namespaced
    // manifest first, then fall back to the legacy DA model loader.
    stereo::ffs::Model ffs_model;
    if (ffs_model.load(p.model)) {
        const auto& c = ffs_model.config();
        std::printf("checkpoint: %s\narchitecture: %s\nmodel_kind: %s\n"
                    "vit_size: %s\nmax_disp: %d\nvalid_iters: %d\n"
                    "corr_levels: %d\ncorr_radius: %d\nnormalize: %s\n"
                    "tensors: %zu\nstatus: loaded ok\n",
                    c.checkpoint_name.c_str(), c.architecture.c_str(),
                    stereo::model_kind_name(stereo::ModelKind::StereoDepth),
                    c.vit_size.c_str(), c.max_disp, c.valid_iters, c.corr_levels,
                    c.corr_radius, c.normalize ? "true" : "false",
                    ffs_model.tensor_count());
        std::printf("stage: feature extraction only (no end-to-end disparity)\n");
        std::printf("device: %s\n", p.device.empty() ? "cpu (requested default)" : p.device.c_str());
        return 0;
    }
    auto eng = da::Engine::load(p.model, 1, p.device);
    if (!eng){ std::fprintf(stderr, "error: load failed\n"); return 1; }
    const auto& c = eng->config();
    const auto kind = stereo::model_kind_from_architecture(c.arch);
    std::printf("checkpoint: %s\narchitecture: %s\nmodel_kind: %s\n"
                "embed_dim: %u\ndepth: %u\nnum_heads: %u\nstatus: loaded ok\n",
                c.checkpoint_name.c_str(), c.arch.c_str(), stereo::model_kind_name(kind),
                c.embed_dim, c.depth, c.num_heads);
    std::printf("device: %s\n", eng->device_name().c_str());
    std::printf("image outputs: depth%s%s%s%s\n",
                c.head_max_depth > 0 ? " (metric)" : eng->is_da2() ? " (relative inverse)" : " (scale unverified)",
                eng->is_da2() ? "" : (eng->is_mono() ? ", sky" : ", confidence"),
                eng->has_pose_head() ? ", camera" : "",
                eng->has_gaussian_head() ? ", Gaussians (16x16 patches)" : "");
    return 0;
}
static int cmd_list_devices(){
    const auto devices = da::list_devices();
    std::printf("Available devices:\n");
    if (devices.empty()) { std::printf("  (none)\n"); return 0; }
    for (const auto& d : devices) {
        std::printf("  %s: %s", d.name.c_str(),
                    d.description.empty() ? "" : d.description.c_str());
        if (d.memory_total != 0 || d.memory_free != 0) {
            constexpr size_t MiB = 1024 * 1024;
            std::printf(" (%zu MiB, %zu MiB free)", d.memory_total / MiB,
                        d.memory_free / MiB);
        }
        std::printf("\n");
    }
    return 0;
}
static int cmd_depth_multi(const da::cli::Parsed& p, da::Engine& eng){
    // Load all input images.
    std::vector<da::Image> imgs(p.inputs.size());
    for (size_t i = 0; i < p.inputs.size(); ++i){
        if (!da::load_image_rgb(p.inputs[i], imgs[i])){
            std::fprintf(stderr, "error: load image failed: %s\n", p.inputs[i].c_str()); return 1;
        }
    }
    std::vector<da::ViewResult> views; int H, W;
    if (!eng.depth_pose_multi(imgs, views, H, W)){ std::fprintf(stderr, "error: depth_pose_multi failed\n"); return 1; }
    // Output prefix: --out-prefix, else --pfm, else --png, else "out".
    std::string prefix = !p.out_prefix.empty() ? p.out_prefix
                       : !p.output_pfm.empty() ? p.output_pfm
                       : !p.output_png.empty() ? p.output_png : std::string("out");
    for (size_t i = 0; i < views.size(); ++i){
        const auto& r = views[i];
        float dmin = r.depth[0], dmax = r.depth[0];
        for (float v : r.depth){ dmin = std::min(dmin, v); dmax = std::max(dmax, v); }
        std::printf("view %zu: depth %dx%d min=%.4f max=%.4f fx=%.4f fy=%.4f\n",
                    i, W, H, dmin, dmax, r.intr[0], r.intr[4]);
        std::string base = prefix + "_view" + std::to_string(i);
        da::write_pfm(base + ".pfm", r.depth, H, W);
        da::write_depth_png(base + ".png", r.depth, H, W, p.invert);
        da::write_pose_json(base + ".json", r.ext, r.intr);
    }
    return 0;
}
static int cmd_depth_metric(const da::cli::Parsed& p){
    auto eng = da::Engine::load_nested(p.model, p.metric_model, p.n_threads, p.device);
    if (!eng){ std::fprintf(stderr, "error: load_nested failed\n"); return 1; }
    da::NestedOut out; int H, W;
    if (!eng->depth_metric_path(p.input, out, H, W)){ std::fprintf(stderr, "error: depth_metric failed\n"); return 1; }
    float dmin=out.depth[0], dmax=out.depth[0]; for(float v:out.depth){ dmin=std::min(dmin,v); dmax=std::max(dmax,v);}
    std::printf("metric depth %dx%d min=%.4f max=%.4f scale_factor=%.6f\n", W, H, dmin, dmax, out.scale_factor);
    if(!p.output_pfm.empty()) da::write_pfm(p.output_pfm, out.depth, H, W);
    if(!p.output_png.empty()) da::write_depth_png(p.output_png, out.depth, H, W, p.invert);
    if(!p.output_pose.empty()){
        da::write_pose_json(p.output_pose, out.extrinsics, out.intrinsics);
    }
    return 0;
}
// Bench hook: load once, run depth p.repeat times, print load + per-iter timing,
// and exit. Single-image depth only (no pose/metric/multiview). Gives clean
// inference-only timing without the per-subprocess model reload overhead.
static int cmd_depth_bench(const da::cli::Parsed& p, da::Engine* eng, double load_ms){
    using clk = std::chrono::steady_clock;
    const bool native = !p.legacy_resize;
    const bool with_pose = !p.output_pose.empty();
    std::vector<double> ms; ms.reserve(p.repeat);
    std::vector<float> depth, conf; int H = 0, W = 0;
    std::array<float,12> ext; std::array<float,9> intr;
    for (int it = 0; it < p.repeat; ++it){
        auto a = clk::now();
        bool ok;
        if (eng->is_da2()) {
            ok=eng->depth_relative_path(p.input,depth,H,W);
        } else if (with_pose){
            ok = native ? eng->depth_pose_native_path(p.input, depth, conf, ext, intr, H, W)
                        : eng->depth_pose_path(p.input, depth, conf, ext, intr, H, W);
        } else {
            ok = native ? eng->depth_native(p.input, depth, conf, H, W)
                        : eng->depth(p.input, depth, conf, H, W);
        }
        auto b = clk::now();
        if (!ok){ std::fprintf(stderr, "error: %s failed\n", with_pose ? "depth_pose" : "depth"); return 1; }
        ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::vector<double> sorted = ms; std::sort(sorted.begin(), sorted.end());
    double median = sorted[sorted.size()/2];
    double p90 = sorted[(size_t)(sorted.size()*0.9) < sorted.size() ? (size_t)(sorted.size()*0.9) : sorted.size()-1];
    double minv = sorted.front(), maxv = sorted.back();
    std::printf("bench: out=%dx%d threads=%d load=%.1fms infer=%.1fms/iter "
                "(median over %d, min=%.1f max=%.1f p90=%.1f)\n",
                W, H, p.n_threads > 0 ? p.n_threads : 1, load_ms, median, p.repeat,
                minv, maxv, p90);
    return 0;
}
static std::string basename_of(const std::string& path){
    size_t s = path.find_last_of("/\\");
    return s == std::string::npos ? path : path.substr(s + 1);
}
// Single-image .glb / COLMAP export. Runs the native depth+pose pipeline (the
// deterministic, downsample-free export path), captures the processed-resolution
// RGB uint8 colors, builds the 4x4 extrinsic, and writes the requested artifacts.
static int cmd_depth_export(const da::cli::Parsed& p, da::Engine& eng){
    da::Image img;
    if (!da::load_image_rgb(p.input, img)){
        std::fprintf(stderr, "error: load image failed: %s\n", p.input.c_str()); return 1; }
    std::vector<float> depth, conf; std::array<float,12> ext; std::array<float,9> intr; int H=0, W=0;
    if (!eng.depth_pose_native(img, depth, conf, ext, intr, H, W)){
        std::fprintf(stderr, "error: depth+pose failed (does this model produce camera pose?)\n"); return 1; }
    // Processed-resolution RGB uint8 — identical resize to the model input.
    da::Preprocessed pp; std::vector<uint8_t> rgb_u8;
    if (!da::preprocess_real(img, eng.config(), pp, &rgb_u8) || pp.H != H || pp.W != W){
        std::fprintf(stderr, "error: failed to capture processed image colors\n"); return 1; }
    // 3x4 extrinsic -> 4x4 (append [0,0,0,1]).
    std::array<float,16> ext4{};
    for (int i = 0; i < 12; ++i) ext4[i] = ext[i];
    ext4[12] = 0.f; ext4[13] = 0.f; ext4[14] = 0.f; ext4[15] = 1.f;
    std::vector<std::array<float,9>>  K { intr };
    std::vector<std::array<float,16>> E { ext4 };
    std::vector<const uint8_t*> imgs_u8 { rgb_u8.data() };
    float dmin=depth[0], dmax=depth[0]; for(float v:depth){ dmin=std::min(dmin,v); dmax=std::max(dmax,v);}
    std::printf("depth %dx%d min=%.4f max=%.4f fx=%.4f fy=%.4f\n", W, H, dmin, dmax, intr[0], intr[4]);
    if (!p.output_glb.empty()){
        if (!da::write_glb(p.output_glb, depth, conf, K, E, imgs_u8, H, W, 1, da::GlbOptions{})){
            std::fprintf(stderr, "error: write_glb failed\n"); return 1; }
        std::printf("wrote %s\n", p.output_glb.c_str());
    }
    if (!p.output_colmap.empty()){
        std::vector<std::string> names { basename_of(p.input) };
        std::vector<std::pair<int,int>> orig_wh { { img.w, img.h } };
        if (!da::write_colmap(p.output_colmap, depth, conf, K, E, imgs_u8, names, orig_wh, H, W, 1, p.colmap_binary)){
            std::fprintf(stderr, "error: write_colmap failed\n"); return 1; }
        std::printf("wrote COLMAP model (%s) to %s\n", p.colmap_binary ? "bin" : "txt", p.output_colmap.c_str());
    }
    if (!p.output_pfm.empty()) da::write_pfm(p.output_pfm, depth, H, W);
    if (!p.output_png.empty()) da::write_depth_png(p.output_png, depth, H, W, p.invert);
    return 0;
}
static int cmd_depth(const da::cli::Parsed& p){
    if (!p.metric_model.empty()) return cmd_depth_metric(p);
    auto start=std::chrono::steady_clock::now();
    auto eng = da::Engine::load(p.model, p.n_threads, p.device);
    if (!eng){ std::fprintf(stderr, "error: load failed\n"); return 1; }
    if (eng->is_da2() && (p.inputs.size()>1 || !p.output_pose.empty() || !p.output_sky.empty()
        || !p.output_glb.empty() || !p.output_colmap.empty() || p.ray_pose || p.legacy_resize
        || !p.out_prefix.empty())) {
        std::fprintf(stderr,"DA2 supports single-image depth only\n"); return 1;
    }
    if (p.repeat > 0 && p.inputs.size() <= 1)
        return cmd_depth_bench(p,eng.get(),std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count());
    if (!p.output_glb.empty() || !p.output_colmap.empty()){
        if (p.inputs.size() > 1){ std::fprintf(stderr, "error: --glb/--colmap support a single --input only\n"); return 1; }
        return cmd_depth_export(p, *eng);
    }
    if (p.inputs.size() > 1) return cmd_depth_multi(p, *eng);
    // Depth Anything V2 (arch=="depthanything2"): relative/metric depth only.
    if (eng->is_da2()){
        std::vector<float> depth; int H, W;
        if (!eng->depth_relative_path(p.input, depth, H, W)){ std::fprintf(stderr, "error: depth_relative failed\n"); return 1; }
        float dmin=depth.empty()?0:depth[0], dmax=dmin;
        for (float v : depth){ dmin=std::min(dmin,v); dmax=std::max(dmax,v); }
        std::printf("depth %dx%d min=%.4f max=%.4f (da2)\n", W, H, dmin, dmax);
        if ((!p.output_pfm.empty() && !da::write_pfm(p.output_pfm,depth,H,W)) ||
            (!p.output_png.empty() && !da::write_depth_png(p.output_png,depth,H,W,p.invert))) {
            std::fprintf(stderr,"failed writing DA2 output\n"); return 1;
        }
        return 0;
    }
    // Standalone monocular checkpoint (output_dim==1 + sky head): depth + sky,
    // no conf / pose. Auto-detected from the gguf head metadata.
    if (eng->is_mono()){
        std::vector<float> depth, sky; int H, W;
        if (!eng->depth_mono_path(p.input, depth, sky, H, W)){ std::fprintf(stderr, "error: depth_mono failed\n"); return 1; }
        float dmin=depth[0], dmax=depth[0]; for(float v:depth){ dmin=std::min(dmin,v); dmax=std::max(dmax,v);}
        std::printf("depth %dx%d min=%.4f max=%.4f (mono+sky)\n", W, H, dmin, dmax);
        if(!p.output_pfm.empty()) da::write_pfm(p.output_pfm, depth, H, W);
        if(!p.output_png.empty()) da::write_depth_png(p.output_png, depth, H, W, p.invert);
        if(!p.output_sky.empty()) da::write_pfm(p.output_sky, sky, H, W);
        return 0;
    }
    std::vector<float> depth, conf; int H,W;
    // Default: native-resolution real DA3 resize. --legacy-resize forces the old floor path.
    const bool native = !p.legacy_resize;
    if (p.ray_pose && p.output_pose.empty()){
        std::fprintf(stderr, "error: --ray-pose requires --pose <out.json>\n"); return 1;
    }
    if (!p.output_pose.empty()){
        std::array<float,12> ext; std::array<float,9> intr;
        bool ok;
        if (p.ray_pose){
            if (!eng->has_aux()){
                std::fprintf(stderr, "error: --ray-pose needs an aux-bearing GGUF (convert with --with-aux)\n");
                return 1;
            }
            ok = eng->depth_pose_rays_native_path(p.input, depth, conf, ext, intr, H, W);
        } else {
            ok = native ? eng->depth_pose_native_path(p.input, depth, conf, ext, intr, H, W)
                        : eng->depth_pose_path(p.input, depth, conf, ext, intr, H, W);
        }
        if (!ok){ std::fprintf(stderr, "error: depth_pose failed\n"); return 1; }
        std::printf("pose%s: fx=%.4f fy=%.4f cx=%.4f cy=%.4f\n", p.ray_pose ? " (ray)" : "",
                    intr[0], intr[4], intr[2], intr[5]);
        if (!da::write_pose_json(p.output_pose, ext, intr)){ std::fprintf(stderr, "error: write pose json failed\n"); return 1; }
    } else {
        bool ok = native ? eng->depth_native(p.input, depth, conf, H, W)
                         : eng->depth(p.input, depth, conf, H, W);
        if (!ok){ std::fprintf(stderr, "error: depth failed\n"); return 1; }
    }
    float dmin=depth[0], dmax=depth[0]; for(float v:depth){ dmin=std::min(dmin,v); dmax=std::max(dmax,v);}
    std::printf("depth %dx%d min=%.4f max=%.4f\n", W, H, dmin, dmax);
    if(!p.output_pfm.empty()) da::write_pfm(p.output_pfm, depth, H, W);
    if(!p.output_png.empty()) da::write_depth_png(p.output_png, depth, H, W, p.invert);
    return 0;
}
static int cmd_reconstruct(const da::cli::Parsed& p){
    auto eng = da::Engine::load(p.model, 0, p.device);
    if (!eng){ std::fprintf(stderr, "error: load failed\n"); return 1; }
    da::Gaussians g; int H, W;
    if (!eng->reconstruct_path(p.input, g, H, W)){ std::fprintf(stderr, "error: reconstruct failed\n"); return 1; }
    std::printf("reconstructed %d gaussians (%dx%d)\n", g.N, W, H);
    if (!da::write_gaussian_ply(p.output_ply, g)){ std::fprintf(stderr, "error: write ply failed\n"); return 1; }
    std::printf("wrote %s\n", p.output_ply.c_str());
    return 0;
}
static int cmd_quantize(const da::cli::Parsed& p){
    if(!da::quantize_gguf(p.q_in, p.q_out, p.q_type)){ std::fprintf(stderr,"error: quantize failed\n"); return 1; }
    std::printf("wrote %s (%s)\n", p.q_out.c_str(), p.q_type.c_str());
    return 0;
}
int main(int argc, char** argv){
    auto p = da::cli::parse(argc, argv);
    if (!p.error.empty()){ std::fprintf(stderr, "error: %s\n", p.error.c_str()); da::cli::print_help(); return 1; }
    using S = da::cli::Sub;
    switch (p.sub){
        case S::Stereo: return cmd_stereo(p);
        case S::Info: return cmd_info(p);
        case S::Depth: return cmd_depth(p);
        case S::Reconstruct: return cmd_reconstruct(p);
        case S::Quantize: return cmd_quantize(p);
        case S::ListDevices: return cmd_list_devices();
        case S::Version: da::cli::print_version(); return 0;
        case S::Help: da::cli::print_help(); return 0;
        default: da::cli::print_help(); return 1;
    }
}
