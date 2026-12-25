#include "cli.hpp"

#include <cassert>
#include <initializer_list>
#include <string>
#include <vector>

static da::cli::Parsed parse(std::initializer_list<const char*> values) {
    std::vector<std::string> storage;
    storage.reserve(values.size());
    for (const char* value : values) storage.emplace_back(value);
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (std::string& value : storage) argv.push_back(value.data());
    return da::cli::parse((int)argv.size(), argv.data());
}

int main() {
    {
        const auto p = parse({"stereo-cli", "--device", "CUDA0", "depth",
                              "--model", "model.gguf", "--input", "left.png"});
        assert(p.error.empty());
        assert(p.sub == da::cli::Sub::Depth);
        assert(p.device == "CUDA0");
        assert(p.model == "model.gguf");
    }
    {
        const auto p = parse({"stereo-cli", "info", "--model", "model.gguf",
                              "--device=cpu"});
        assert(p.error.empty());
        assert(p.sub == da::cli::Sub::Info);
        assert(p.device == "cpu");
    }
    {
        const auto p = parse({"stereo-cli", "--list-devices"});
        assert(p.error.empty());
        assert(p.sub == da::cli::Sub::ListDevices);
    }
    {
        const auto p = parse({"stereo-cli", "depth", "--model", "model.gguf",
                              "--input", "left.png", "--threads", "oops"});
        assert(!p.error.empty());
    }
    auto pair=[](const char* calib) {
        return parse({"stereo-cli","stereo","--model","las.gguf","--left","l","--right","r",
                      "--pfm","d","--depth-pfm","z","--ply","p","--repeat","2","--calib",calib});
    };
    auto p=pair("300,300,255.5,159.5,0.06");
    assert(p.error.empty() && p.calibration[4]==0.06f && p.repeat==2 && p.output_ply=="p");
    for (auto c : {"1,2,3,4","1,2,3,4,0","nan,2,3,4,1","1,2,3,4,5,"})
        assert(!pair(c).error.empty());
    assert(!parse({"stereo-cli","stereo","--model","las","--left","l","--right","r",
                   "--pfm","disparity","--ply","cloud"}).error.empty());
    return 0;
}
