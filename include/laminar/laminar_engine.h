// SPDX-License-Identifier: MPL-2.0
#pragma once

#include "laminar_types.h"

#include <memory>
#include <string>

namespace laminar {

// Pure D3D11 Compute Shader (SM 5.0) Optical Flow Engine.
//
// Operates strictly on the caller's ID3D11Device / ID3D11DeviceContext with zero
// D3D12 interop roundtrips and zero vendor-specific extensions.
class Engine {
public:
    Engine();
    ~Engine();

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    // Allocates pyramid textures, solver ping-pong buffers, and compiles/loads
    // all SM 5.0 compute shaders. Returns false on error and sets lastError.
    bool Initialize(ID3D11Device* device, ID3D11DeviceContext* context, const Config& config);

    // Releases all GPU resources.
    void Shutdown();

    // Resets temporal history (previous pyramid, flow warm-start, UI persistence).
    void ResetHistory();

    // Executes one frame of optical flow on the configured D3D11 immediate context.
    // On the very first frame (or after ResetHistory / forceReset), initializes
    // the current feature pyramid and outputs clean zero flow with sceneCutFlag=1.
    bool Execute(const FrameInput& input);

    // Returns read-only GPU resource views for the most recently executed frame.
    MotionPacketView GetOutputView() const;

    // Reads back FrameMetaBuffer to CPU (causes GPU sync; intended for diagnostics/CLI).
    bool ReadBackFrameMeta(FrameMeta& outMeta) const;

    // Resolves the oldest completed GPU timestamp query frame if available (profiling mode).
    // If waitForCompletion is true, blocks until the oldest queued frame resolves.
    bool PopGpuTiming(FrameTiming& outTiming, bool waitForCompletion = false);

    // Returns all remaining queued GPU timings, blocking until GPU completes them.
    std::vector<FrameTiming> FlushGpuTimings();

    const Config&      GetConfig() const;
    const std::string& GetLastError() const;
    bool               IsInitialized() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace laminar
