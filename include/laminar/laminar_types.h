// SPDX-License-Identifier: MPL-2.0
#pragma once

#include <cstdint>
#include <d3d11.h>
#include <string>
#include <vector>

namespace laminar {

// Solver backend variant.
enum class Backend : uint32_t {
    DisPP = 0, // Variant A: Coarse Census + Hierarchical Inverse-Compositional Gauss-Newton (DIS++)
    Cpm   = 1, // Variant B: Split-Window Ternary Census PatchMatch/JFA + 2D Parabolic Sub-pixel
    CpmLk = 2, // Variant A+B Fusion: CPM backbone + Inverse-Compositional LK + Noise-Floor Lock
};

// Quality / latency preset controlling active finest iteration level and iteration counts.
enum class Preset : uint32_t {
    Fast     = 0,
    Balanced = 1,
    Quality  = 2,
};

// Input color transfer function for perceptual compression in Feature Prep.
enum class ColorTransfer : uint32_t {
    SdrGamma  = 0, // Standard SDR sRGB / Rec.709 gamma-encoded input
    LinearHdr = 1, // Linear scRGB FP16 HDR (1.0 == 80 nits)
    PqHdr10   = 2, // ST.2084 PQ HDR10 input
};

// Engine initialization configuration.
struct Config {
    uint32_t width  = 0;
    uint32_t height = 0;
    Backend  backend = Backend::CpmLk;
    Preset   preset  = Preset::Balanced;

    // Optional: create FlowBackward and AuxMaskPacket with D3D11_RESOURCE_MISC_SHARED_NTHANDLE
    // so downstream D3D12 or cross-device consumers (e.g. Magpie) can open them zero-copy.
    bool sharedOutputTextures = false;

    // Optional: compute full-resolution FlowForward (PreviousToCurrent) in addition to native L2.
    bool outputFullResForward = false;

    // Optional: enable per-pass D3D11 GPU timestamp profiling queries.
    bool enableProfiling = false;
};

// Per-frame input descriptor.
struct FrameInput {
    ID3D11ShaderResourceView* colorSrv = nullptr;
    ColorTransfer transfer             = ColorTransfer::SdrGamma;
    float sdrWhiteNits                 = 203.0f;
    bool forceReset                    = false;
};

// GPU FrameMetaBuffer layout (matches HLSL struct FrameMeta).
struct FrameMeta {
    uint32_t sceneCutFlag = 0;
    float    scdScore     = 0.0f;
    float    globalMvX    = 0.0f;
    float    globalMvY    = 0.0f;
    float    flickerFloor = 0.0f;
};

// Read-only view of engine GPU output packet for the current frame.
//
// Authoritative Coordinate & Sign Contract:
// - flowBackward (DXGI_FORMAT_R16G16_FLOAT, full resolution):
//   CurrentToPrevious in SourcePixels (+X right, +Y down), MVScale = (1, 1).
//   Curr(x, y) ~= Prev(x + mv.x, y + mv.y).
//   Example: an object shifting RIGHT by +5 px from Prev to Curr yields mv.x = -5.0.
// - flowForward (DXGI_FORMAT_R16G16_FLOAT, full res if outputFullResForward else L2):
//   PreviousToCurrent in SourcePixels: Prev(x, y) ~= Curr(x + fwd.x, y + fwd.y).
// - auxMaskPacket (DXGI_FORMAT_R8G8B8A8_UNORM, full resolution):
//   R = Confidence (0..1), G = DisocclusionMask (0..1),
//   B = StaticUIMask (0..1), A = ReactiveResidual (0..1).
struct MotionPacketView {
    ID3D11Texture2D*          flowBackwardTexture  = nullptr;
    ID3D11ShaderResourceView* flowBackwardSrv      = nullptr;

    ID3D11Texture2D*          flowForwardTexture   = nullptr;
    ID3D11ShaderResourceView* flowForwardSrv       = nullptr;
    uint32_t                  flowForwardWidth     = 0;
    uint32_t                  flowForwardHeight    = 0;

    ID3D11Texture2D*          auxMaskTexture       = nullptr;
    ID3D11ShaderResourceView* auxMaskSrv           = nullptr;

    ID3D11Buffer*             frameMetaBuffer      = nullptr;
    ID3D11ShaderResourceView* frameMetaSrv         = nullptr;

    uint64_t                  vramTexturesBytes    = 0;
};

struct PassTiming {
    std::string name;
    double      ms = 0.0;
};

struct FrameTiming {
    double                  totalMs = 0.0;
    std::vector<PassTiming> passes;
};

// String conversion helpers.
inline const char* BackendToString(Backend b) {
    switch (b) {
        case Backend::DisPP: return "dis_pp";
        case Backend::Cpm:   return "cpm";
        case Backend::CpmLk: return "cpm_lk";
    }
    return "unknown";
}

inline const char* PresetToString(Preset p) {
    switch (p) {
        case Preset::Fast:     return "fast";
        case Preset::Balanced: return "balanced";
        case Preset::Quality:  return "quality";
    }
    return "unknown";
}

} // namespace laminar
