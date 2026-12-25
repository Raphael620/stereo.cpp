#pragma once

namespace da {

// Some legacy graph builders have only a ggml_context. Scope their kernel
// selection to this thread's active graph, including nested builds.
class GraphDeviceScope {
public:
    explicit GraphDeviceScope(bool offload) : previous_(active_) { active_ = offload; }
    ~GraphDeviceScope() { active_ = previous_; }
    GraphDeviceScope(const GraphDeviceScope&) = delete;
    GraphDeviceScope& operator=(const GraphDeviceScope&) = delete;
    static bool offloading() { return active_; }
private:
    inline static thread_local bool active_ = false;
    bool previous_;
};

inline bool gpu_mode() { return GraphDeviceScope::offloading(); }

} // namespace da
