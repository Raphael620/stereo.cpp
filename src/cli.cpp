#include "cli.hpp"
#include "stereo_version.h"

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace da { namespace cli {

namespace {

bool starts_with(const std::string& value, const char* prefix) {
    const std::string p(prefix);
    return value.size() >= p.size() && value.compare(0, p.size(), p) == 0;
}

bool is_subcommand(const std::string& value, Sub& sub) {
    if (value == "info")         { sub = Sub::Info; return true; }
    if (value == "stereo")       { sub = Sub::Stereo; return true; }
    if (value == "depth")        { sub = Sub::Depth; return true; }
    if (value == "reconstruct")  { sub = Sub::Reconstruct; return true; }
    if (value == "quantize")     { sub = Sub::Quantize; return true; }
    if (value == "list-devices") { sub = Sub::ListDevices; return true; }
    if (value == "version")      { sub = Sub::Version; return true; }
    if (value == "help")         { sub = Sub::Help; return true; }
    return false;
}

bool take_value(const std::vector<std::string>& args, size_t& i,
                std::string& out, std::string& error, const char* option) {
    if (i + 1 >= args.size()) {
        error = std::string(option) + ": value is required";
        return false;
    }
    out = args[++i];
    if (out.empty() || (!out.empty() && out[0] == '-')) {
        error = std::string(option) + ": value is required";
        return false;
    }
    return true;
}

bool parse_int_value(const std::string& value, int& out, std::string& error,
                     const char* option) {
    char* end = nullptr;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (value.empty() || end == value.c_str() || *end != '\0' ||
        parsed < -2147483648L || parsed > 2147483647L) {
        error = std::string(option) + ": invalid integer: " + value;
        return false;
    }
    out = (int)parsed;
    return true;
}

} // namespace

void print_help(){
    std::printf(
        "usage:\n"
        "  stereo-cli [global options] <command> [command options]\n"
        "\n"
        "global options:\n"
        "  -dev, --device <device>   ggml device (cpu|none|auto|CUDA0|Vulkan0|...)\n"
        "      --list-devices        list registered ggml devices and exit\n"
        "\n"
        "commands:\n"
        "  stereo --model <las2.gguf> --left <L> --right <R> --pfm <disparity.pfm> [--threads N]\n"
        "         [--repeat N] [--calib fx,fy,cx,cy,baseline_m [--depth-pfm z.pfm] [--ply xyz.ply]]\n"
        "  info  --model <gguf>\n"
        "  depth --model <gguf> --input <img> [--pfm <out.pfm>] [--png <out.png>]\n"
        "        [--pose <out.json>] [--ray-pose] [--sky <out.pfm>] [--no-invert]\n"
        "        [--legacy-resize] [--threads N] [--repeat N]\n"
        "        (--ray-pose requires an aux-bearing GGUF converted with --with-aux)\n"
        "  depth --model <gguf> --input <img> [--glb <out.glb>] [--colmap <out_dir>]\n"
        "        [--colmap-txt <out_dir>]\n"
        "  depth --model <anyview.gguf> --metric-model <metric.gguf> --input <img>\n"
        "        [--pfm <out.pfm>]   (nested metric-scale depth)\n"
        "  depth --model <gguf> --input a.png --input b.png [--out-prefix out]\n"
        "        [--no-invert]       (multi-view)\n"
        "  reconstruct --model <giant.gguf> --input <img> --ply <out.ply> [--pose <out.json>]\n"
        "  quantize <in.gguf> <out.gguf> <type>\n"
        "      type: f16|q8_0|q6_k|q5_k|q4_k\n"
        "\n"
        "The device option is global runtime configuration. It is not tied to\n"
        "Depth Anything, Fast-FoundationStereo, or any other model. Default: cpu.\n");
}

void print_version(){
    std::printf("stereo.cpp %s (ggml ABI %s)\n", STEREO_VERSION_STRING,
                STEREO_GGML_ABI_VERSION);
}

Parsed parse(int argc, char** argv){
    Parsed r;
    if (argc < 2){ r.sub = Sub::Help; return r; }

    // Parse global options in a first pass.  They may occur before or after the
    // command; command handlers never see or interpret --device themselves.
    std::vector<std::string> command_args;
    Sub selected = Sub::None;
    std::vector<std::string> args;
    args.reserve(argc > 1 ? (size_t)argc - 1 : 0);
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--device" || a == "-dev") {
            if (!take_value(args, i, r.device, r.error, "--device")) return r;
            continue;
        }
        if (starts_with(a, "--device=")) {
            r.device = a.substr(std::string("--device=").size());
            if (r.device.empty()) { r.error = "--device: value is required"; return r; }
            continue;
        }
        if (a == "--list-devices") {
            if (selected != Sub::None && selected != Sub::ListDevices) {
                r.error = "--list-devices cannot be combined with a model command";
                return r;
            }
            selected = Sub::ListDevices;
            continue;
        }
        if (a == "--version" || a == "-v") {
            if (selected != Sub::None && selected != Sub::Version) {
                r.error = "--version cannot be combined with a model command";
                return r;
            }
            selected = Sub::Version;
            continue;
        }
        if (a == "--help" || a == "-h") {
            if (selected == Sub::None) selected = Sub::Help;
            continue;
        }
        Sub candidate = Sub::None;
        if (is_subcommand(a, candidate)) {
            if (selected != Sub::None && selected != candidate) {
                r.error = "more than one command specified";
                return r;
            }
            selected = candidate;
            continue;
        }
        if (selected == Sub::None) {
            r.error = "unknown subcommand or global option: " + a;
            return r;
        }
        command_args.push_back(a);
    }

    if (selected == Sub::None) selected = Sub::Help;
    r.sub = selected;
    if (selected == Sub::Help || selected == Sub::Version || selected == Sub::ListDevices)
        return r;

    if (selected == Sub::Info) {
        for (size_t i = 0; i < command_args.size(); ++i) {
            const std::string& a = command_args[i];
            if (a == "--model") { if (!take_value(command_args, i, r.model, r.error, "--model")) return r; }
            else { r.error = "info: unknown flag: " + a; return r; }
        }
        if (r.model.empty()) r.error = "info: --model required";
        return r;
    }

    if (selected == Sub::Stereo) {
        r.inputs.resize(2);
        std::string calib;
        for (size_t i=0;i<command_args.size();++i) {
            const auto& a=command_args[i];
            std::string number;
            auto* dst=a=="--model" ? &r.model : a=="--left" ? &r.inputs[0] :
                      a=="--right" ? &r.inputs[1] : a=="--pfm" ? &r.output_pfm :
                      a=="--depth-pfm" ? &r.output_depth_pfm : a=="--ply" ? &r.output_ply :
                      a=="--calib" ? &calib :
                      (a=="--threads" || a=="--repeat") ? &number : nullptr;
            if (!dst) { r.error="stereo: unknown option "+a; return r; }
            if (!take_value(command_args,i,*dst,r.error,a.c_str())) return r;
            if (dst==&number) {
                int& n=a=="--threads" ? r.n_threads : r.repeat;
                if (!parse_int_value(number,n,r.error,a.c_str())) return r;
                if (n<=0) { r.error=a+" must be positive"; return r; }
            }
        }
        if ((!r.output_depth_pfm.empty() || !r.output_ply.empty()) != !calib.empty()) {
            r.error="--calib requires --depth-pfm or --ply, and vice versa";
            return r;
        }
        if (!calib.empty()) {
            const char* start=calib.c_str();
            for (int k=0;k<5;++k) {
                char* end=nullptr;
                float v=std::strtof(start,&end);
                if (end==start || !std::isfinite(v) || ((k<2 || k==4) && v<=0) ||
                    *end!=(k==4 ? 0 : ',')) {
                    r.error="expected --calib fx,fy,cx,cy,baseline_m";
                    return r;
                }
                r.calibration[k]=v;
                if (k<4) start=end+1;
            }
            if (r.output_pfm==r.output_depth_pfm || r.output_pfm==r.output_ply ||
                r.output_depth_pfm==r.output_ply) {
                r.error="use distinct output paths";
                return r;
            }
        }
        if (r.model.empty() || r.inputs[0].empty() || r.inputs[1].empty() || r.output_pfm.empty())
            r.error="stereo requires --model, --left, --right and --pfm";
        return r;
    }

    if (selected == Sub::Depth) {
        for (size_t i = 0; i < command_args.size(); ++i) {
            const std::string& a = command_args[i];
            if (a == "--model") { if (!take_value(command_args, i, r.model, r.error, "--model")) return r; }
            else if (a == "--metric-model") { if (!take_value(command_args, i, r.metric_model, r.error, "--metric-model")) return r; }
            else if (a == "--input") {
                std::string in; if (!take_value(command_args, i, in, r.error, "--input")) return r;
                r.inputs.push_back(in); if (r.input.empty()) r.input = in;
            }
            else if (a == "--pfm") { if (!take_value(command_args, i, r.output_pfm, r.error, "--pfm")) return r; }
            else if (a == "--png") { if (!take_value(command_args, i, r.output_png, r.error, "--png")) return r; }
            else if (a == "--sky") { if (!take_value(command_args, i, r.output_sky, r.error, "--sky")) return r; }
            else if (a == "--pose") { if (!take_value(command_args, i, r.output_pose, r.error, "--pose")) return r; }
            else if (a == "--out-prefix") { if (!take_value(command_args, i, r.out_prefix, r.error, "--out-prefix")) return r; }
            else if (a == "--glb") { if (!take_value(command_args, i, r.output_glb, r.error, "--glb")) return r; }
            else if (a == "--colmap") { if (!take_value(command_args, i, r.output_colmap, r.error, "--colmap")) return r; r.colmap_binary = true; }
            else if (a == "--colmap-txt") { if (!take_value(command_args, i, r.output_colmap, r.error, "--colmap-txt")) return r; r.colmap_binary = false; }
            else if (a == "--no-invert") r.invert = false;
            else if (a == "--legacy-resize") r.legacy_resize = true;
            else if (a == "--ray-pose") r.ray_pose = true;
            else if (a == "--threads") {
                std::string value; if (!take_value(command_args, i, value, r.error, "--threads")) return r;
                if (!parse_int_value(value, r.n_threads, r.error, "--threads")) return r;
            }
            else if (a == "--repeat") {
                std::string value; if (!take_value(command_args, i, value, r.error, "--repeat")) return r;
                if (!parse_int_value(value, r.repeat, r.error, "--repeat")) return r;
            }
            else { r.error = "depth: unknown flag: " + a; return r; }
        }
        if (r.model.empty()) r.error = "depth: --model required";
        else if (r.inputs.empty()) r.error = "depth: --input required";
        return r;
    }

    if (selected == Sub::Reconstruct) {
        for (size_t i = 0; i < command_args.size(); ++i) {
            const std::string& a = command_args[i];
            if (a == "--model") { if (!take_value(command_args, i, r.model, r.error, "--model")) return r; }
            else if (a == "--input") { if (!take_value(command_args, i, r.input, r.error, "--input")) return r; }
            else if (a == "--ply") { if (!take_value(command_args, i, r.output_ply, r.error, "--ply")) return r; }
            else if (a == "--pose") { if (!take_value(command_args, i, r.output_pose, r.error, "--pose")) return r; }
            else { r.error = "reconstruct: unknown flag: " + a; return r; }
        }
        if (r.model.empty()) r.error = "reconstruct: --model required";
        else if (r.input.empty()) r.error = "reconstruct: --input required";
        else if (r.output_ply.empty()) r.error = "reconstruct: --ply required";
        return r;
    }

    if (selected == Sub::Quantize) {
        if (command_args.size() != 3) {
            r.error = "quantize: usage: stereo-cli quantize <in.gguf> <out.gguf> <type>";
            return r;
        }
        r.q_in = command_args[0]; r.q_out = command_args[1]; r.q_type = command_args[2];
        return r;
    }

    r.error = "unsupported command";
    return r;
}

}} // namespace da::cli
