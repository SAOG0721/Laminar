// SPDX-License-Identifier: MPL-2.0
// Real GPU self-verification tests for Project Laminar (v0.3.1):
// 1. Authoritative sign convention (+5 px right shift -> mv.x ~= -5.0, mv.y ~= 0.0)
//    and lean v0.3.1 MotionPacketView contract (no external auxMask) across ALL 3 backends.
// 2. Static identical frame + slight noise -> near-exact (0, 0) zero-motion lock.
// 3. Scene cut 1-frame instantaneous reset (sceneCutFlag=1 on cut, 0 on next frame).
// 4. .flo & RGBA8 PNG WIC channel-order roundtrip check.
// 5. Sub-pixel, odd-dim Quality, flat cel propagation, shimmer stability, HUD lock, VRAM & determinism.

#include "laminar/laminar_engine.h"
#include "cli/io_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <wrl/client.h>

// Compile-time v0.3.1 API contract checks: auxMaskTexture / auxMaskSrv must NOT exist on MotionPacketView.
template <typename T>
concept HasAuxMaskTexture = requires(const T& v) { v.auxMaskTexture; };
template <typename T>
concept HasAuxMaskSrv = requires(const T& v) { v.auxMaskSrv; };
static_assert(!HasAuxMaskTexture<laminar::MotionPacketView>, "v0.3.1 must remove MotionPacketView::auxMaskTexture");
static_assert(!HasAuxMaskSrv<laminar::MotionPacketView>, "v0.3.1 must remove MotionPacketView::auxMaskSrv");
static_assert(laminar::kVersionMajor == 0u && laminar::kVersionMinor == 5u && laminar::kVersionPatch == 0u,
              "Expected Laminar v0.5.0 version constants");

using Microsoft::WRL::ComPtr;

namespace {

// Deterministic rich multi-frequency textured pattern with flat + textured regions
// so Confidence naturally varies (non-constant!) across the frame.
uint8_t ClampU8(float v) {
    return static_cast<uint8_t>(std::clamp(v * 255.0f, 0.0f, 255.0f));
}

// Deterministic non-periodic multi-octave value noise + flat sky strip
// so Confidence naturally varies (non-constant!) across textured vs flat regions.
float Hash2D(int ix, int iy, uint32_t salt) {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u + static_cast<uint32_t>(iy) * 668265263u + salt * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return float(h & 0x00FFFFFFu) / float(0x01000000u);
}

float ValueNoise2D(float x, float y, uint32_t salt) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    float fx = x - float(ix);
    float fy = y - float(iy);
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    float a = Hash2D(ix,     iy,     salt);
    float b = Hash2D(ix + 1, iy,     salt);
    float c = Hash2D(ix,     iy + 1, salt);
    float d = Hash2D(ix + 1, iy + 1, salt);
    return (a * (1.0f - fx) + b * fx) * (1.0f - fy) + (c * (1.0f - fx) + d * fx) * fy;
}

void GenerateTexturedFrame(uint32_t w, uint32_t h, float shiftX, float shiftY,
                           float noiseAmp, uint32_t seed, std::vector<uint8_t>& outRgba) {
    outRgba.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    auto hash = [](uint32_t x) -> float {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return float(x & 0x00FFFFFFu) / float(0x01000000u) - 0.5f;
    };

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            // Object shifted by (+shiftX, +shiftY) from Prev to Curr means:
            // Curr(x, y) = Pattern(x - shiftX, y - shiftY).
            float sx = float(x) - shiftX;
            float sy = float(y) - shiftY;

            // Leave a flat sky strip at top (y < 40) to verify aperture confidence variance!
            float r = 0.25f, g = 0.45f, b = 0.72f;
            if (y >= 40u) {
                float r1 = ValueNoise2D(sx * 0.04f, sy * 0.04f, 11u);
                float r2 = ValueNoise2D(sx * 0.14f, sy * 0.14f, 23u);
                float r3 = ValueNoise2D(sx * 0.32f, sy * 0.32f, 37u);
                float g1 = ValueNoise2D(sx * 0.05f, sy * 0.05f, 53u);
                float g2 = ValueNoise2D(sx * 0.16f, sy * 0.16f, 71u);
                float b1 = ValueNoise2D(sx * 0.045f, sy * 0.045f, 89u);
                float b2 = ValueNoise2D(sx * 0.22f, sy * 0.22f, 101u);

                r = 0.10f + 0.45f * r1 + 0.30f * r2 + 0.15f * r3;
                g = 0.10f + 0.48f * g1 + 0.32f * g2 + 0.10f * r3;
                b = 0.10f + 0.45f * b1 + 0.30f * b2 + 0.15f * r2;
            }

            if (noiseAmp > 0.0f) {
                uint32_t hIdx = y * w + x + seed * 9781u;
                float n = hash(hIdx) * noiseAmp;
                r += n;
                g += n;
                b += n;
            }

            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            outRgba[idx + 0] = ClampU8(r);
            outRgba[idx + 1] = ClampU8(g);
            outRgba[idx + 2] = ClampU8(b);
            outRgba[idx + 3] = 255u;
        }
    }
}

bool TestBackendSignAndLeanPacket(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 512;
    const uint32_t H = 288;

    laminar::Config cfg{};
    cfg.width                = W;
    cfg.height               = H;
    cfg.backend              = backend;
    cfg.preset               = laminar::Preset::Balanced;
    cfg.outputFullResForward = true;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) {
        std::cerr << "[FAIL] Engine::Initialize(" << laminar::BackendToString(backend)
                  << "): " << engine.GetLastError() << "\n";
        return false;
    }

    // Frame 0: base pattern; Frame 1: pattern shifted RIGHT by +5.0 px!
    // Expected FlowBackward (CurrentToPrevious): mv.x ~= -5.0, mv.y ~= 0.0!
    // Expected FlowForward  (PreviousToCurrent): fwd.x ~= +5.0, fwd.y ~= 0.0!
    std::vector<uint8_t> f0, f1;
    GenerateTexturedFrame(W, H, 0.0f, 0.0f, 0.0f, 1, f0);
    GenerateTexturedFrame(W, H, 5.0f, 0.0f, 0.0f, 2, f1);

    std::string err;
    ComPtr<ID3D11Texture2D> t0, t1;
    ComPtr<ID3D11ShaderResourceView> s0, s1;
    if (!laminar::io::CreateTextureFromRgba8(dev, W, H, f0.data(), t0.GetAddressOf(), s0.GetAddressOf(), err) ||
        !laminar::io::CreateTextureFromRgba8(dev, W, H, f1.data(), t1.GetAddressOf(), s1.GetAddressOf(), err)) {
        std::cerr << "[FAIL] Texture upload: " << err << "\n";
        return false;
    }

    laminar::FrameInput inp{};
    inp.colorSrv = s0.Get();
    if (!engine.Execute(inp)) return false;

    inp.colorSrv = s1.Get();
    if (!engine.Execute(inp)) return false;

    auto view = engine.GetOutputView();
    if (!view.flowBackwardTexture || !view.flowBackwardSrv ||
        !view.flowForwardTexture  || !view.flowForwardSrv ||
        !view.frameMetaBuffer     || !view.frameMetaSrv ||
        view.flowForwardWidth != W || view.flowForwardHeight != H) {
        std::cerr << "[FAIL] Invalid lean MotionPacketView handles for " << laminar::BackendToString(backend) << "\n";
        return false;
    }

    laminar::io::FlowImage bwd, fwd;
    laminar::FrameMeta meta{};
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
        !laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowForwardTexture, fwd, err) ||
        !engine.ReadBackFrameMeta(meta)) {
        std::cerr << "[FAIL] Readback: " << err << "\n";
        return false;
    }

    // Check zero NaN/Inf across the entire frame for both FlowBackward and FlowForward.
    size_t nanCount = 0;
    const size_t totalPix = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < totalPix * 2u; ++i) {
        if (!std::isfinite(bwd.data[i]) || !std::isfinite(fwd.data[i])) {
            nanCount++;
        }
    }

    // Measure interior textured ROI (avoiding 32px border disocclusion band and y<48 flat sky).
    double sumVx = 0.0, sumVy = 0.0, sumEpe = 0.0, sumFwdX = 0.0;
    size_t count = 0;

    for (uint32_t y = 64; y < H - 32; ++y) {
        for (uint32_t x = 48; x < W - 48; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x) * 2u;
            const float vx = bwd.data[i + 0];
            const float vy = bwd.data[i + 1];
            const float fx = fwd.data[i + 0];
            if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(fx)) {
                continue;
            }
            sumVx += vx;
            sumVy += vy;
            sumFwdX += fx;
            sumEpe += std::hypot(vx - (-5.0f), vy - 0.0f);
            count++;
        }
    }

    const double meanVx   = sumVx / double(count);
    const double meanVy   = sumVy / double(count);
    const double meanEpe  = sumEpe / double(count);
    const double meanFwdX = sumFwdX / double(count);

    std::cout << "[TEST Shift +5px & Lean Packet] backend=" << laminar::BackendToString(backend)
              << " mean_bwd=(" << meanVx << ", " << meanVy << ")"
              << " EPE=" << meanEpe
              << " mean_fwd_x=" << meanFwdX
              << " globalMv=(" << meta.globalMvX << "," << meta.globalMvY << ")"
              << " nans=" << nanCount << "\n";

    bool ok = (nanCount == 0)
           && (std::abs(meanVx - (-5.0)) < 0.25)
           && (std::abs(meanVy) < 0.20)
           && (meanEpe < 0.30)
           && (std::abs(meanFwdX - 5.0) < 0.45)
           && (meta.sceneCutFlag == 0u)
           && std::isfinite(meta.globalMvX) && std::isfinite(meta.globalMvY)
           && (std::abs(meta.globalMvX - (-5.0f)) < 0.65f);

    if (!ok) {
        std::cerr << "[FAIL] Shift/LeanPacket check failed for " << laminar::BackendToString(backend) << "\n";
    }
    return ok;
}

bool TestStaticZeroLock(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 512;
    const uint32_t H = 288;

    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    // 3 static frames with subtle ~1.5/255 sensor noise (0.008 amplitude -> +/-0.004).
    std::string err;
    for (uint32_t f = 0; f < 3; ++f) {
        std::vector<uint8_t> rgba;
        GenerateTexturedFrame(W, H, 0.0f, 0.0f, 0.008f, 100u + f, rgba);
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11ShaderResourceView> srv;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), tex.GetAddressOf(), srv.GetAddressOf(), err)) {
            return false;
        }
        laminar::FrameInput inp{};
        inp.colorSrv = srv.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err)) return false;

    double sumMag = 0.0;
    size_t exactZero = 0;
    const size_t N = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < N; ++i) {
        float mag = std::hypot(bwd.data[i * 2 + 0], bwd.data[i * 2 + 1]);
        sumMag += mag;
        if (mag < 0.01f) exactZero++;
    }
    const double meanDrift = sumMag / double(N);
    const double zeroPct   = 100.0 * double(exactZero) / double(N);

    std::cout << "[TEST Static+Noise] backend=" << laminar::BackendToString(backend)
              << " mean_drift=" << meanDrift << " px"
              << " zero_lock=" << zeroPct << "%\n";

    bool ok = (meanDrift < 0.05) && (zeroPct > 95.0);
    if (!ok) {
        std::cerr << "[FAIL] Static zero-lock check failed for " << laminar::BackendToString(backend) << "\n";
    }
    return ok;
}

bool TestSceneCutInstantReset(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    const uint32_t W = 384;
    const uint32_t H = 216;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = laminar::Backend::CpmLk;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    std::vector<uint8_t> sceneA0, sceneA1, sceneB0, sceneB1;
    GenerateTexturedFrame(W, H, 0.0f, 0.0f, 0.0f, 1, sceneA0);
    GenerateTexturedFrame(W, H, 4.0f, 0.0f, 0.0f, 2, sceneA1);

    // Completely inverted/different palette + frequency scene B to trigger real scene cut.
    sceneB0.resize(static_cast<size_t>(W) * H * 4u);
    sceneB1.resize(static_cast<size_t>(W) * H * 4u);
    auto makeSceneB = [&](float sxOff, std::vector<uint8_t>& out) {
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                float sx = float(x) - sxOff;
                float sy = float(y);
                bool stripe = (int(std::floor((sx + sy) / 20.0f)) & 1) != 0;
                const size_t i = (static_cast<size_t>(y) * W + x) * 4u;
                out[i + 0] = stripe ? 245 : 30;
                out[i + 1] = stripe ? 210 : 15;
                out[i + 2] = stripe ? 20  : 200;
                out[i + 3] = 255;
            }
        }
    };
    makeSceneB(0.0f, sceneB0);
    makeSceneB(3.0f, sceneB1);

    auto runFrame = [&](const std::vector<uint8_t>& rgba, laminar::FrameMeta& meta) -> bool {
        std::string err;
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
        return engine.ReadBackFrameMeta(meta);
    };

    laminar::FrameMeta m0{}, m1{}, m2{}, m3{};
    if (!runFrame(sceneA0, m0) || !runFrame(sceneA1, m1) || !runFrame(sceneB0, m2) || !runFrame(sceneB1, m3)) {
        return false;
    }

    std::cout << "[TEST 1-Frame SCD] f0_cut=" << m0.sceneCutFlag
              << " f1_cut=" << m1.sceneCutFlag << "(score=" << m1.scdScore << ")"
              << " f2_cut=" << m2.sceneCutFlag << "(score=" << m2.scdScore << ")"
              << " f3_cut=" << m3.sceneCutFlag << "(score=" << m3.scdScore << ")\n";

    // Frame 0: cut=1 (init), Frame 1: cut=0 (smooth shift), Frame 2: cut=1 (scene cut), Frame 3: cut=0 (instant 1-frame recovery!).
    bool ok = (m0.sceneCutFlag == 1u) && (m1.sceneCutFlag == 0u) && (m2.sceneCutFlag == 1u) && (m3.sceneCutFlag == 0u);
    if (!ok) {
        std::cerr << "[FAIL] 1-Frame SCD test failed!\n";
    }
    return ok;
}

bool TestIoRoundtrip() {
    namespace fs = std::filesystem;
    fs::path tmpDir = fs::temp_directory_path() / "laminar_io_test";
    std::string err;

    // 1. Test RGBA8 PNG channel-order roundtrip (R=200, G=120, B=40, A=250).
    uint8_t srcPix[16] = {
        200, 120, 40, 250,   10, 220, 90, 255,
        255, 0,   0,  128,   0,  0,   255, 64
    };
    fs::path pngPath = tmpDir / "ch_test.png";
    if (!laminar::io::SavePngRgba8(pngPath, 2, 2, srcPix, err)) {
        std::cerr << "[FAIL] SavePngRgba8: " << err << "\n";
        return false;
    }
    laminar::io::ImageRgba8 loaded;
    if (!laminar::io::LoadPngRgba8(pngPath, loaded, err)) {
        std::cerr << "[FAIL] LoadPngRgba8: " << err << "\n";
        return false;
    }
    bool pngOk = (loaded.width == 2 && loaded.height == 2 && loaded.pixels.size() == 16);
    for (size_t i = 0; pngOk && i < 16; ++i) {
        if (loaded.pixels[i] != srcPix[i]) pngOk = false;
    }

    // 2. Test .flo binary roundtrip.
    float srcFlo[8] = {-5.0f, 0.25f, 12.5f, -3.75f, 0.0f, 0.0f, -0.5f, 1.0f};
    fs::path floPath = tmpDir / "flow_test.flo";
    if (!laminar::io::WriteFlo(floPath, 2, 2, srcFlo, err)) {
        std::cerr << "[FAIL] WriteFlo: " << err << "\n";
        return false;
    }
    laminar::io::FlowImage floLoaded;
    if (!laminar::io::ReadFlo(floPath, floLoaded, err)) {
        std::cerr << "[FAIL] ReadFlo: " << err << "\n";
        return false;
    }
    bool floOk = (floLoaded.width == 2 && floLoaded.height == 2 && floLoaded.data.size() == 8);
    for (size_t i = 0; floOk && i < 8; ++i) {
        if (std::abs(floLoaded.data[i] - srcFlo[i]) > 1e-6f) floOk = false;
    }

    std::error_code ec;
    fs::remove_all(tmpDir, ec);

    std::cout << "[TEST IO Roundtrip] PNG_RGBA=" << (pngOk ? "PASS" : "FAIL")
              << " FLO=" << (floOk ? "PASS" : "FAIL") << "\n";
    return pngOk && floOk;
}

// Regression test: Quality preset + odd dimensions (643x359) across all 3 backends.
bool TestQualityAndOddDims(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 643;
    const uint32_t H = 359;

    laminar::Config cfg{};
    cfg.width                = W;
    cfg.height               = H;
    cfg.backend              = backend;
    cfg.preset               = laminar::Preset::Quality;
    cfg.outputFullResForward = true;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) {
        std::cerr << "[FAIL] Quality odd-dim init failed: " << engine.GetLastError() << "\n";
        return false;
    }

    std::vector<uint8_t> f0, f1;
    GenerateTexturedFrame(W, H, 0.0f, 0.0f, 0.0f, 11, f0);
    GenerateTexturedFrame(W, H, 5.0f, -2.0f, 0.0f, 12, f1);

    std::string err;
    ComPtr<ID3D11Texture2D> t0, t1;
    ComPtr<ID3D11ShaderResourceView> s0, s1;
    if (!laminar::io::CreateTextureFromRgba8(dev, W, H, f0.data(), t0.GetAddressOf(), s0.GetAddressOf(), err) ||
        !laminar::io::CreateTextureFromRgba8(dev, W, H, f1.data(), t1.GetAddressOf(), s1.GetAddressOf(), err)) {
        return false;
    }

    laminar::FrameInput inp{};
    inp.colorSrv = s0.Get();
    if (!engine.Execute(inp)) return false;
    inp.colorSrv = s1.Get();
    if (!engine.Execute(inp)) return false;

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err)) return false;

    double sumEpe = 0.0;
    size_t count  = 0;
    size_t nans   = 0;
    for (uint32_t y = 64; y < H - 40; ++y) {
        for (uint32_t x = 48; x < W - 48; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x) * 2u;
            const float vx = bwd.data[i + 0];
            const float vy = bwd.data[i + 1];
            if (!std::isfinite(vx) || !std::isfinite(vy)) { nans++; continue; }
            sumEpe += std::hypot(vx - (-5.0f), vy - 2.0f);
            count++;
        }
    }
    const double epe = sumEpe / double(std::max<size_t>(count, 1));
    std::cout << "[TEST Quality OddDim 643x359] backend=" << laminar::BackendToString(backend)
              << " EPE=" << epe << " nans=" << nans << "\n";
    return (nans == 0) && (epe < 0.35);
}

// Regression test: Moving flat cel-shaded object with dark outline (S4-style flat interior
// must inherit motion instead of being over-locked to (0,0) or poisoned as StaticUI!).
bool TestFlatInteriorPropagation(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 384;
    const uint32_t H = 216;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    auto makeCelFrame = [&](int shiftX, std::vector<uint8_t>& rgba) {
        rgba.resize(static_cast<size_t>(W) * H * 4u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                // Textured background + flat cel-shaded box (52x52 with 3px dark outline) moving +8 px/frame right.
                float sx = float(x);
                float sy = float(y);
                uint8_t r = ClampU8(0.20f + 0.55f * ValueNoise2D(sx * 0.08f, sy * 0.08f, 3u));
                uint8_t g = ClampU8(0.25f + 0.50f * ValueNoise2D(sx * 0.11f, sy * 0.11f, 9u));
                uint8_t b = ClampU8(0.30f + 0.45f * ValueNoise2D(sx * 0.09f, sy * 0.09f, 17u));

                int bx0 = 120 + shiftX;
                int bx1 = bx0 + 52;
                int by0 = 80;
                int by1 = by0 + 52;
                int ix  = static_cast<int>(x);
                int iy  = static_cast<int>(y);
                if (ix >= bx0 && ix < bx1 && iy >= by0 && iy < by1) {
                    bool outline = (ix < bx0 + 3 || ix >= bx1 - 3 || iy < by0 + 3 || iy >= by1 - 3);
                    r = outline ? 18 : 225;
                    g = outline ? 18 : 85;
                    b = outline ? 24 : 70;
                }
                const size_t i = (static_cast<size_t>(y) * W + x) * 4u;
                rgba[i + 0] = r;
                rgba[i + 1] = g;
                rgba[i + 2] = b;
                rgba[i + 3] = 255;
            }
        }
    };

    std::string err;
    for (int f = 0; f < 4; ++f) {
        std::vector<uint8_t> rgba;
        makeCelFrame(f * 8, rgba);
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err)) return false;

    // Inspect flat interior of the moving cel box at frame 3 (x in [120+24+8, 120+24+44], y in [88, 124]).
    double sumVx = 0.0, sumEpe = 0.0;
    size_t count = 0;
    for (uint32_t y = 88; y < 124; ++y) {
        for (uint32_t x = 152; x < 188; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x);
            float vx = bwd.data[i * 2 + 0];
            float vy = bwd.data[i * 2 + 1];
            sumVx  += vx;
            sumEpe += std::hypot(vx - (-8.0f), vy);
            count++;
        }
    }
    const double meanVx  = sumVx / double(count);
    const double meanEpe = sumEpe / double(count);

    // Follow immediately with an exact duplicate frame -> must lock 100.0% to exact (0,0)!
    std::vector<uint8_t> dupRgba;
    makeCelFrame(3 * 8, dupRgba);
    ComPtr<ID3D11Texture2D> tDup;
    ComPtr<ID3D11ShaderResourceView> sDup;
    if (!laminar::io::CreateTextureFromRgba8(dev, W, H, dupRgba.data(), tDup.GetAddressOf(), sDup.GetAddressOf(), err)) return false;
    laminar::FrameInput dupInp{};
    dupInp.colorSrv = sDup.Get();
    if (!engine.Execute(dupInp)) return false;
    laminar::io::FlowImage dupBwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, engine.GetOutputView().flowBackwardTexture, dupBwd, err)) return false;
    size_t dupZero = 0;
    const size_t N = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < N; ++i) {
        if (std::hypot(dupBwd.data[i * 2 + 0], dupBwd.data[i * 2 + 1]) < 0.05f) dupZero++;
    }
    const double dupZeroPct = 100.0 * double(dupZero) / double(N);

    std::cout << "[TEST Flat Cel Interior (+8px) & Dup] backend=" << laminar::BackendToString(backend)
              << " interior_vx=" << meanVx << " EPE=" << meanEpe
              << " dup_zero_lock=" << dupZeroPct << "%\n";
    return (meanEpe < 1.50) && (dupZeroPct >= 99.99);
}

// v0.2 unit test: Sub-pixel +0.50 px shift precision across all 3 backends.
bool TestSubpixelHalfPxShift(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 512;
    const uint32_t H = 288;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    std::string err;
    for (int f = 0; f < 4; ++f) {
        std::vector<uint8_t> rgba;
        GenerateTexturedFrame(W, H, 0.5f * float(f), -0.25f * float(f), 0.0f, 300u + uint32_t(f), rgba);
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, engine.GetOutputView().flowBackwardTexture, bwd, err)) return false;

    double sumVx = 0.0, sumVy = 0.0, sumEpe = 0.0;
    size_t count = 0, nans = 0;
    for (uint32_t y = 64; y < H - 32; ++y) {
        for (uint32_t x = 48; x < W - 48; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x) * 2u;
            float vx = bwd.data[i + 0];
            float vy = bwd.data[i + 1];
            if (!std::isfinite(vx) || !std::isfinite(vy)) { nans++; continue; }
            sumVx  += vx;
            sumVy  += vy;
            sumEpe += std::hypot(vx - (-0.5f), vy - 0.25f);
            count++;
        }
    }
    const double meanVx  = sumVx / double(count);
    const double meanVy  = sumVy / double(count);
    const double meanEpe = sumEpe / double(count);
    std::cout << "[TEST Subpixel (+0.50,-0.25)px] backend=" << laminar::BackendToString(backend)
              << " mean=(" << meanVx << ", " << meanVy << ") EPE=" << meanEpe << " nans=" << nans << "\n";
    return (nans == 0) && (meanEpe < 0.22) && (std::abs(meanVx - (-0.5)) < 0.15);
}

// v0.3.1 unit test: 1440p Balanced VRAM strictly reduced below v0.3.0 floor (74.82 MB) across all 3 backends!
bool TestVram1440pBalanced(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    laminar::Config cfg{};
    cfg.width   = 2560;
    cfg.height  = 1440;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) {
        std::cerr << "[FAIL] 1440p init failed for " << laminar::BackendToString(backend)
                  << ": " << engine.GetLastError() << "\n";
        return false;
    }
    const double vramMb = double(engine.GetOutputView().vramTexturesBytes) / (1024.0 * 1024.0);
    std::cout << "[TEST 1440p Balanced VRAM] backend=" << laminar::BackendToString(backend)
              << " VRAM=" << vramMb << " MB (v0.3.1 limit < 74.5 MB, below v0.3.0)\n";
    return (vramMb > 10.0) && (vramMb < 74.5);
}

// v0.2/v0.3.1 unit test: Quality internal auxL1 sync keeps Quality shimmer <= Balanced + 2.5% with zero NaN/Inf.
bool TestQualityAuxL1Sync(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 384;
    const uint32_t H = 216;

    auto measureShimmer = [&](laminar::Preset preset, float& outFlickerFloor, size_t& outNans) -> double {
        laminar::Config cfg{};
        cfg.width   = W;
        cfg.height  = H;
        cfg.backend = backend;
        cfg.preset  = preset;
        laminar::Engine engine;
        if (!engine.Initialize(dev, ctx, cfg)) return 100.0;

        std::string err;
        for (int f = 0; f < 5; ++f) {
            float jx = (f & 1) ? 0.35f : -0.35f;
            float jy = (f & 1) ? -0.25f : 0.25f;
            std::vector<uint8_t> rgba;
            GenerateTexturedFrame(W, H, jx, jy, 0.0f, 90u + uint32_t(f), rgba);
            ComPtr<ID3D11Texture2D> t;
            ComPtr<ID3D11ShaderResourceView> s;
            if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return 100.0;
            laminar::FrameInput inp{};
            inp.colorSrv = s.Get();
            if (!engine.Execute(inp)) return 100.0;
        }
        auto view = engine.GetOutputView();
        laminar::io::FlowImage bwd;
        laminar::FrameMeta meta{};
        if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
            !engine.ReadBackFrameMeta(meta)) return 100.0;
        outFlickerFloor = meta.flickerFloor;

        size_t above025 = 0;
        outNans = 0;
        const size_t N = static_cast<size_t>(W) * H;
        for (size_t i = 0; i < N; ++i) {
            float vx = bwd.data[i * 2 + 0];
            float vy = bwd.data[i * 2 + 1];
            if (!std::isfinite(vx) || !std::isfinite(vy)) { outNans++; continue; }
            if (std::hypot(vx, vy) > 0.25f) above025++;
        }
        return 100.0 * double(above025) / double(N);
    };

    float balFlick = 0.0f, qualFlick = 0.0f;
    size_t balNans = 0, qualNans = 0;
    double balFpr  = measureShimmer(laminar::Preset::Balanced, balFlick, balNans);
    double qualFpr = measureShimmer(laminar::Preset::Quality,  qualFlick, qualNans);
    std::cout << "[TEST Quality auxL1 Sync] backend=" << laminar::BackendToString(backend)
              << " bal_fpr=" << balFpr << "% qual_fpr=" << qualFpr
              << "% qual_flicker=" << qualFlick << " nans=" << (balNans + qualNans) << "\n";
    return (balNans == 0) && (qualNans == 0) && (qualFlick > 0.003f)
        && (qualFpr <= balFpr + 2.5) && (qualFpr < 10.0);
}

// Regression test: +/-0.35 px periodic TAA shimmer stability on Quality preset (no Quality regression!).
bool TestShimmerStabilityQuality(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 384;
    const uint32_t H = 216;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Quality;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    std::string err;
    for (int f = 0; f < 5; ++f) {
        float jx = (f & 1) ? 0.35f : -0.35f;
        float jy = (f & 1) ? -0.25f : 0.25f;
        std::vector<uint8_t> rgba;
        GenerateTexturedFrame(W, H, jx, jy, 0.0f, 50u + uint32_t(f), rgba);
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    laminar::FrameMeta meta{};
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
        !engine.ReadBackFrameMeta(meta)) return false;

    size_t above025 = 0;
    double sumMag   = 0.0;
    const size_t N  = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < N; ++i) {
        float m = std::hypot(bwd.data[i * 2 + 0], bwd.data[i * 2 + 1]);
        sumMag += m;
        if (m > 0.25f) above025++;
    }
    const double fpr025 = 100.0 * double(above025) / double(N);
    std::cout << "[TEST Shimmer Quality (+/-0.35px)] backend=" << laminar::BackendToString(backend)
              << " zm_fpr_025=" << fpr025 << "% mean_drift=" << (sumMag / double(N))
              << " flickerFloor=" << meta.flickerFloor << "\n";
    return (fpr025 < 10.0) && (meta.flickerFloor > 0.003f);
}

// v0.3/v0.3.1 unit test (a): Stationary shimmer lock + concurrent moving foreground tracking!
// Stationary shimmering background must lock cleanly to (0,0) (>85% locked) while the
// +16 px/frame moving foreground block is tracked accurately with zero NaN/Inf.
bool TestStationaryShimmerAndMovingForeground(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 384;
    const uint32_t H = 216;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    std::string err;
    for (int f = 0; f < 5; ++f) {
        float jx = (f & 1) ? 0.35f : -0.35f;
        float jy = (f & 1) ? -0.25f : 0.25f;
        std::vector<uint8_t> rgba;
        GenerateTexturedFrame(W, H, jx, jy, 0.0f, 500u + uint32_t(f), rgba);

        // Paste a crisp textured foreground block moving RIGHT +16 px/frame in lower-right.
        int bx0 = 180 + f * 16;
        int bx1 = bx0 + 56;
        int by0 = 120;
        int by1 = 184;
        for (int y = by0; y < by1; ++y) {
            for (int x = std::max(0, bx0); x < std::min(int(W), bx1); ++x) {
                float lx = float(x - bx0);
                float ly = float(y - by0);
                float n1 = ValueNoise2D(lx * 0.22f, ly * 0.22f, 701u);
                float n2 = ValueNoise2D(lx * 0.45f, ly * 0.45f, 709u);
                size_t idx = (static_cast<size_t>(y) * W + size_t(x)) * 4u;
                rgba[idx + 0] = ClampU8(0.65f + 0.30f * n1);
                rgba[idx + 1] = ClampU8(0.15f + 0.25f * n2);
                rgba[idx + 2] = ClampU8(0.10f + 0.25f * n1);
                rgba[idx + 3] = 255u;
            }
        }

        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err)) return false;

    size_t nans = 0;
    const size_t N = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < N * 2u; ++i) {
        if (!std::isfinite(bwd.data[i])) nans++;
    }

    // Inspect stationary shimmering textured ROI (left half, away from moving block: x in [24, 150], y in [56, 196]).
    size_t statLocked = 0;
    size_t statTotal  = 0;
    for (uint32_t y = 56; y < 196; ++y) {
        for (uint32_t x = 24; x < 150; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            float mag = std::hypot(bwd.data[i * 2 + 0], bwd.data[i * 2 + 1]);
            statTotal++;
            if (mag < 0.05f) {
                statLocked++;
            }
        }
    }

    // Inspect interior of moving foreground block at f=4 (x in [254, 292], y in [130, 174], GT vx = -16.0).
    double fgVxSum = 0.0;
    size_t fgCnt   = 0;
    for (uint32_t y = 130; y < 174; ++y) {
        for (uint32_t x = 254; x < 292; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            fgVxSum += bwd.data[i * 2 + 0];
            fgCnt++;
        }
    }

    const double statLockedPct = 100.0 * double(statLocked) / double(std::max<size_t>(statTotal, 1));
    const double fgMeanVx      = fgVxSum / double(std::max<size_t>(fgCnt, 1));

    std::cout << "[TEST v0.3.1 Shimmer Lock + Moving FG] backend=" << laminar::BackendToString(backend)
              << " locked=" << statLockedPct << "% fg_vx=" << fgMeanVx
              << " nans=" << nans << "\n";

    return (nans == 0) && (statLockedPct > 85.0) && (fgMeanVx < -12.0);
}

// v0.3 unit test (b): Global-pan aware zero-lock relaxation (prevents false (0,0) stalls
// on moving low-contrast / textured pan backgrounds while preserving pan EPE!).
bool TestGlobalPanZeroLockRelaxation(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 512;
    const uint32_t H = 288;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    std::string err;
    for (int f = 0; f < 5; ++f) {
        std::vector<uint8_t> rgba;
        // Continuous camera pan (+4.0 px/frame right -> GT mv.x = -4.0) with low-contrast modulation + mild noise
        GenerateTexturedFrame(W, H, 4.0f * float(f), -0.5f * float(f), 0.012f, 800u + uint32_t(f), rgba);
        // Reduce contrast on right half (x >= W/2) to stress low-contrast moving pan regions!
        for (uint32_t y = 40; y < H; ++y) {
            for (uint32_t x = W / 2; x < W; ++x) {
                size_t idx = (static_cast<size_t>(y) * W + x) * 4u;
                for (int c = 0; c < 3; ++c) {
                    float v = float(rgba[idx + c]) / 255.0f;
                    rgba[idx + c] = ClampU8(0.45f + 0.22f * (v - 0.5f));
                }
            }
        }
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    laminar::FrameMeta meta{};
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
        !engine.ReadBackFrameMeta(meta)) return false;

    double sumEpe = 0.0;
    size_t falseZero = 0, count = 0;
    for (uint32_t y = 56; y < H - 32; ++y) {
        for (uint32_t x = 48; x < W - 48; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            float vx = bwd.data[i * 2 + 0];
            float vy = bwd.data[i * 2 + 1];
            float mag = std::hypot(vx, vy);
            if (mag < 0.25f) falseZero++;
            sumEpe += std::hypot(vx - (-4.0f), vy - 0.5f);
            count++;
        }
    }
    const double meanEpe   = sumEpe / double(count);
    const double falseZPct = 100.0 * double(falseZero) / double(count);

    std::cout << "[TEST v0.3 Global-Pan Zero-Lock Relax (+4px)] backend=" << laminar::BackendToString(backend)
              << " globalMv=(" << meta.globalMvX << "," << meta.globalMvY << ")"
              << " EPE=" << meanEpe << " false_zero=" << falseZPct << "%\n";

    return (falseZPct < 2.0) && (meanEpe < 0.45) && (std::hypot(meta.globalMvX, meta.globalMvY) > 2.5f);
}

// v0.3 unit test (c): Multi-scale L3->L2 large-step (|v|=14px) flat-cel propagation!
bool TestLargeStepFlatCelPropagation(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 512;
    const uint32_t H = 288;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    auto makeLargeStepCel = [&](int stepIdx, std::vector<uint8_t>& rgba) {
        rgba.resize(static_cast<size_t>(W) * H * 4u);
        float bgShiftX = 12.0f * float(stepIdx);
        float bgShiftY = -2.0f * float(stepIdx);
        // Large flat cel box (84x84 with crisp 3px dark outline) moving RIGHT +14 px/frame!
        int bx0 = 100 + stepIdx * 14;
        int bx1 = bx0 + 84;
        int by0 = 96;
        int by1 = by0 + 84;

        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                float sx = float(x) - bgShiftX;
                float sy = float(y) - bgShiftY;
                uint8_t r = ClampU8(0.18f + 0.55f * ValueNoise2D(sx * 0.06f, sy * 0.06f, 31u));
                uint8_t g = ClampU8(0.24f + 0.48f * ValueNoise2D(sx * 0.09f, sy * 0.09f, 43u));
                uint8_t b = ClampU8(0.32f + 0.44f * ValueNoise2D(sx * 0.07f, sy * 0.07f, 59u));

                int ix = static_cast<int>(x);
                int iy = static_cast<int>(y);
                if (ix >= bx0 && ix < bx1 && iy >= by0 && iy < by1) {
                    bool outline = (ix < bx0 + 3 || ix >= bx1 - 3 || iy < by0 + 3 || iy >= by1 - 3);
                    r = outline ? 16 : 236;
                    g = outline ? 18 : 196;
                    b = outline ? 24 : 72;
                }
                size_t idx = (static_cast<size_t>(y) * W + x) * 4u;
                rgba[idx + 0] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = 255u;
            }
        }
    };

    std::string err;
    for (int f = 0; f < 4; ++f) {
        std::vector<uint8_t> rgba;
        makeLargeStepCel(f, rgba);
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err)) return false;

    // Inspect deep flat interior of the 84x84 moving cel box at f=3 (bx0 = 142, bx1 = 226, by0 = 96, by1 = 180).
    double sumVx = 0.0, sumEpe = 0.0;
    size_t count = 0;
    for (uint32_t y = 108; y < 168; ++y) {
        for (uint32_t x = 154; x < 214; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            float vx = bwd.data[i * 2 + 0];
            float vy = bwd.data[i * 2 + 1];
            sumVx  += vx;
            sumEpe += std::hypot(vx - (-14.0f), vy);
            count++;
        }
    }
    const double meanVx  = sumVx / double(count);
    const double meanEpe = sumEpe / double(count);

    std::cout << "[TEST v0.3 Large-Step Flat Cel (+14px)] backend=" << laminar::BackendToString(backend)
              << " interior_vx=" << meanVx << " EPE=" << meanEpe << "\n";

    return (meanEpe < 2.20) && (std::abs(meanVx - (-14.0)) < 2.20);
}

// v0.3 regression test (d): Static flat HUD boxes (160x44 & 420x42) over fast panning textured BG
// (-12, -2) must stay strictly locked to (0,0) (|mv| < 0.1 px) while BG pan tracks cleanly across Balanced & Quality!
bool TestStaticFlatHudBoxesOverPan(ID3D11Device* dev, ID3D11DeviceContext* ctx,
                                   laminar::Backend backend, laminar::Preset preset) {
    const uint32_t W = 640;
    const uint32_t H = 360;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = preset;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    auto makeFrame = [&](int fIdx, std::vector<uint8_t>& rgba) {
        // Panning textured background (+12, +2 shift -> GT BG mv = (-12, -2))
        GenerateTexturedFrame(W, H, 12.0f * float(fIdx), 2.0f * float(fIdx), 0.0f, 900u + uint32_t(fIdx), rgba);
        // Box 1: Top-left uniform flat HUD badge 160x44 at x=[20..180), y=[20..64) with 2px bright border
        // Box 2: Bottom-center uniform flat subtitle bar 420x42 at x=[110..530), y=[298..340) with 2px bright border
        auto drawHudBox = [&](int x0, int y0, int bw, int bh, uint8_t cr, uint8_t cg, uint8_t cb) {
            for (int y = y0; y < y0 + bh; ++y) {
                for (int x = x0; x < x0 + bw; ++x) {
                    bool border = (x < x0 + 2 || x >= x0 + bw - 2 || y < y0 + 2 || y >= y0 + bh - 2);
                    size_t idx = (static_cast<size_t>(y) * W + size_t(x)) * 4u;
                    rgba[idx + 0] = border ? 230 : cr;
                    rgba[idx + 1] = border ? 235 : cg;
                    rgba[idx + 2] = border ? 245 : cb;
                    rgba[idx + 3] = 255;
                }
            }
        };
        drawHudBox(20,  20, 160, 44, 24, 30, 38);
        drawHudBox(110, 298, 420, 42, 18, 22, 28);
    };

    std::string err;
    for (int f = 0; f < 5; ++f) {
        std::vector<uint8_t> rgba;
        makeFrame(f, rgba);
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err)) return false;

    double maxMag = 0.0, sumMag = 0.0;
    size_t leakCnt = 0, totalCnt = 0;
    auto inspectInterior = [&](int x0, int y0, int bw, int bh) {
        for (int y = y0 + 4; y < y0 + bh - 4; ++y) {
            for (int x = x0 + 4; x < x0 + bw - 4; ++x) {
                size_t i = static_cast<size_t>(y) * W + size_t(x);
                double mag = std::hypot(double(bwd.data[i * 2 + 0]), double(bwd.data[i * 2 + 1]));
                maxMag = std::max(maxMag, mag);
                sumMag += mag;
                if (mag >= 0.10) leakCnt++;
                totalCnt++;
            }
        }
    };
    inspectInterior(20,  20, 160, 44);
    inspectInterior(110, 298, 420, 42);

    // Verify panning textured BG center still tracks (-12, -2) cleanly!
    double bgEpeSum = 0.0;
    size_t bgCnt    = 0;
    for (uint32_t y = 120; y < 240; ++y) {
        for (uint32_t x = 160; x < 480; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            bgEpeSum += std::hypot(double(bwd.data[i * 2 + 0]) - (-12.0), double(bwd.data[i * 2 + 1]) - (-2.0));
            bgCnt++;
        }
    }

    const double meanMag = sumMag / double(std::max<size_t>(totalCnt, 1));
    const double leakPct = 100.0 * double(leakCnt) / double(std::max<size_t>(totalCnt, 1));
    const double bgEpe   = bgEpeSum / double(std::max<size_t>(bgCnt, 1));
    const char* pStr = (preset == laminar::Preset::Quality) ? "quality" : "balanced";

    std::cout << "[TEST v0.3 Flat HUD Boxes Over Pan] backend=" << laminar::BackendToString(backend)
              << "/" << pStr << " mean_mag=" << meanMag << " max_mag=" << maxMag
              << " leak>=0.1=" << leakPct << "% bg_epe=" << bgEpe << "\n";

    return (meanMag < 0.10) && (leakPct < 1.0) && (bgEpe < 0.60);
}

// v0.4.0 regression test (1): 3D orbital/radial noisy dark-textured moving scene (where opposing top/bottom
// motion cancels globalMv near 0) must keep dense zero-hole rate (|mv| < 0.25 px) strictly < 1.0%!
bool Test3DRadialNoisyZeroHoleRate(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 640;
    const uint32_t H = 360;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = laminar::Preset::Balanced;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    auto makeOrbitFrame = [&](int fIdx, std::vector<uint8_t>& rgba) {
        rgba.resize(static_cast<size_t>(W) * H * 4u);
        for (uint32_t y = 0; y < H; ++y) {
            // Opposing top (+8..+11 px right) vs bottom (-8..-11 px left) perspective orbit -> globalMv ~= 0
            bool  topHalf = (y < H / 2u);
            float distMid = std::abs(float(y) - 0.5f * float(H)) / (0.5f * float(H));
            float speedX  = (topHalf ? 1.0f : -1.0f) * (7.5f + 3.5f * distMid);
            float shiftX  = speedX * float(fIdx);
            float shiftY  = (topHalf ? -0.6f : 0.6f) * float(fIdx);
            for (uint32_t x = 0; x < W; ++x) {
                float sx = float(x) - shiftX;
                float sy = float(y) - shiftY;
                // Dark low-contrast pavement/concrete texture + per-frame 1.5% temporal noise
                float n1 = ValueNoise2D(sx * 0.055f, sy * 0.055f, 131u);
                float n2 = ValueNoise2D(sx * 0.16f,  sy * 0.16f,  257u);
                float n3 = ValueNoise2D(sx * 0.38f,  sy * 0.38f,  389u);
                float base = 0.11f + 0.18f * n1 + 0.11f * n2 + 0.06f * n3;
                float jitter = (Hash2D(x + uint32_t(fIdx) * 37u, y + uint32_t(fIdx) * 73u, 911u) - 0.5f) * 0.030f;
                size_t idx = (static_cast<size_t>(y) * W + x) * 4u;
                rgba[idx + 0] = ClampU8(base * 0.92f + jitter);
                rgba[idx + 1] = ClampU8(base * 0.98f + jitter);
                rgba[idx + 2] = ClampU8(base * 1.12f + jitter);
                rgba[idx + 3] = 255u;
            }
        }
    };

    std::string err;
    for (int f = 0; f < 5; ++f) {
        std::vector<uint8_t> rgba;
        makeOrbitFrame(f, rgba);
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err)) return false;

    size_t zeroHoles = 0, total = 0, nans = 0;
    for (uint32_t y = 24; y < H - 24; ++y) {
        if (y >= H / 2u - 16u && y < H / 2u + 16u) continue; // exclude central shear seam
        for (uint32_t x = 32; x < W - 32; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            float vx = bwd.data[i * 2 + 0];
            float vy = bwd.data[i * 2 + 1];
            if (!std::isfinite(vx) || !std::isfinite(vy)) { nans++; continue; }
            if (std::hypot(vx, vy) < 0.25f) zeroHoles++;
            total++;
        }
    }
    const double holePct = 100.0 * double(zeroHoles) / double(std::max<size_t>(total, 1));
    std::cout << "[TEST v0.4.0 3D Radial/Noisy Zero-Hole] backend=" << laminar::BackendToString(backend)
              << " zero_hole=" << holePct << "% nans=" << nans << "\n";
    return (nans == 0) && (holePct < 1.0);
}

// v0.4.0 regression test (2): Dark-blue static top header bar during 2D UI horizontal scroll
// must have 0% pan-bleed (mean_mag < 0.05, leak >= 0.1 < 0.5%) while scrolling UI cards track cleanly!
bool TestDarkStaticTopBarDuringUiScroll(ID3D11Device* dev, ID3D11DeviceContext* ctx,
                                        laminar::Backend backend, laminar::Preset preset) {
    const uint32_t W = 640;
    const uint32_t H = 360;
    laminar::Config cfg{};
    cfg.width   = W;
    cfg.height  = H;
    cfg.backend = backend;
    cfg.preset  = preset;

    laminar::Engine engine;
    if (!engine.Initialize(dev, ctx, cfg)) return false;

    auto makeUiFrame = [&](int fIdx, std::vector<uint8_t>& rgba) {
        // Scrolling textured UI grid below y = 76 (+8 px right -> GT mv.x = -8.0)
        GenerateTexturedFrame(W, H, 8.0f * float(fIdx), 0.0f, 0.0f, 1200u + uint32_t(fIdx), rgba);
        // Dark-blue static top header bar y in [0, 76) with static currency/tab icons (dark static top bar during 2D UI scroll)
        for (uint32_t y = 0; y < 76u; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                uint8_t r = 16, g = 24, b = 46;
                // Static crisp header icons & separator bar
                if (y >= 73u) { r = 42; g = 58; b = 96; }
                else if (y >= 16u && y < 38u && ((x >= 24u && x < 76u) || (x >= 260u && x < 340u) || (x >= 520u && x < 612u))) {
                    r = 225; g = 230; b = 240;
                }
                size_t idx = (static_cast<size_t>(y) * W + x) * 4u;
                rgba[idx + 0] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = 255u;
            }
        }
    };

    std::string err;
    for (int f = 0; f < 5; ++f) {
        std::vector<uint8_t> rgba;
        makeUiFrame(f, rgba);
        ComPtr<ID3D11Texture2D> t;
        ComPtr<ID3D11ShaderResourceView> s;
        if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
        laminar::FrameInput inp{};
        inp.colorSrv = s.Get();
        if (!engine.Execute(inp)) return false;
    }

    auto view = engine.GetOutputView();
    laminar::io::FlowImage bwd;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err)) return false;

    double sumMag = 0.0;
    size_t leakCnt = 0, barTotal = 0;
    for (uint32_t y = 6; y < 68u; ++y) {
        for (uint32_t x = 8; x < W - 8; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            double mag = std::hypot(double(bwd.data[i * 2 + 0]), double(bwd.data[i * 2 + 1]));
            sumMag += mag;
            if (mag >= 0.10) leakCnt++;
            barTotal++;
        }
    }
    double scrollEpeSum = 0.0;
    size_t scrollCnt = 0;
    for (uint32_t y = 120; y < H - 24; ++y) {
        for (uint32_t x = 40; x < W - 40; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            scrollEpeSum += std::hypot(double(bwd.data[i * 2 + 0]) - (-8.0), double(bwd.data[i * 2 + 1]));
            scrollCnt++;
        }
    }

    const double meanMag   = sumMag / double(std::max<size_t>(barTotal, 1));
    const double leakPct   = 100.0 * double(leakCnt) / double(std::max<size_t>(barTotal, 1));
    const double scrollEpe = scrollEpeSum / double(std::max<size_t>(scrollCnt, 1));
    const char* pStr = (preset == laminar::Preset::Quality) ? "quality" : "balanced";
    std::cout << "[TEST v0.4.0 Dark Static Top-Bar UI Scroll] backend=" << laminar::BackendToString(backend)
              << "/" << pStr << " mean_mag=" << meanMag << " leak>=0.1=" << leakPct
              << "% scroll_epe=" << scrollEpe << "\n";
    return (meanMag < 0.05) && (leakPct < 0.5) && (scrollEpe < 0.60);
}

// v0.4.1 regression test (1): 1D opaque static HUD 2px borders under parallel pan (+14 px/f horizontal)
// must lock cleanly (< 2% border leak > 0.25 px) across Balanced & Quality while moving BG tracks accurately.
bool TestStatic1dHudBorderUnderParallelPan(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    const uint32_t W = 640;
    const uint32_t H = 360;
    const laminar::Backend checkBackends[2] = { laminar::Backend::DisPP, laminar::Backend::CpmLk };
    const laminar::Preset  checkPresets[2]  = { laminar::Preset::Balanced, laminar::Preset::Quality };

    double worstLeakPct = 0.0;
    double worstBgEpe   = 0.0;
    size_t totalNans    = 0;

    for (auto backend : checkBackends) {
        for (auto preset : checkPresets) {
            laminar::Config cfg{};
            cfg.width   = W;
            cfg.height  = H;
            cfg.backend = backend;
            cfg.preset  = preset;

            laminar::Engine engine;
            if (!engine.Initialize(dev, ctx, cfg)) return false;

            // Static opaque HUD panel x=[160..440), y=[120..176) (280x56) with crisp 2px bright solid borders
            // and static internal status bars over purely horizontal parallel pan (+14 px/f -> GT BG mv = (-14, 0)).
            const int bx0 = 160, bx1 = 440, by0 = 120, by1 = 176;
            std::string err;
            for (int f = 0; f < 5; ++f) {
                std::vector<uint8_t> rgba;
                GenerateTexturedFrame(W, H, 14.0f * float(f), 0.0f, 0.0f, 1400u + uint32_t(f), rgba);
                for (int y = by0; y < by1; ++y) {
                    for (int x = bx0; x < bx1; ++x) {
                        bool border = (y < by0 + 2 || y >= by1 - 2 || x < bx0 + 2 || x >= bx1 - 2);
                        bool hpBar  = (y >= by0 + 12 && y < by0 + 24 && x >= bx0 + 14 && x < bx1 - 36);
                        bool mpBar  = (y >= by0 + 32 && y < by0 + 44 && x >= bx0 + 14 && x < bx1 - 72);
                        size_t idx = (static_cast<size_t>(y) * W + size_t(x)) * 4u;
                        if (border) {
                            rgba[idx + 0] = 225u; rgba[idx + 1] = 235u; rgba[idx + 2] = 248u;
                        } else if (hpBar) {
                            rgba[idx + 0] = 212u; rgba[idx + 1] = 48u;  rgba[idx + 2] = 56u;
                        } else if (mpBar) {
                            rgba[idx + 0] = 48u;  rgba[idx + 1] = 148u; rgba[idx + 2] = 232u;
                        } else {
                            rgba[idx + 0] = 22u;  rgba[idx + 1] = 28u;  rgba[idx + 2] = 38u;
                        }
                        rgba[idx + 3] = 255u;
                    }
                }
                ComPtr<ID3D11Texture2D> t;
                ComPtr<ID3D11ShaderResourceView> s;
                if (!laminar::io::CreateTextureFromRgba8(dev, W, H, rgba.data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
                laminar::FrameInput inp{};
                inp.colorSrv = s.Get();
                if (!engine.Execute(inp)) return false;
            }

            laminar::io::FlowImage bwd;
            if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, engine.GetOutputView().flowBackwardTexture, bwd, err)) return false;

            size_t borderLeak = 0, borderTotal = 0;
            for (int y : { by0, by0 + 1, by1 - 2, by1 - 1 }) {
                for (int x = bx0 + 4; x < bx1 - 4; ++x) {
                    size_t i = static_cast<size_t>(y) * W + size_t(x);
                    float vx = bwd.data[i * 2 + 0];
                    float vy = bwd.data[i * 2 + 1];
                    if (!std::isfinite(vx) || !std::isfinite(vy)) { totalNans++; continue; }
                    if (std::hypot(vx, vy) > 0.25f) borderLeak++;
                    borderTotal++;
                }
            }
            for (int y = by0 + 4; y < by1 - 4; ++y) {
                for (int x : { bx0, bx0 + 1, bx1 - 2, bx1 - 1 }) {
                    size_t i = static_cast<size_t>(y) * W + size_t(x);
                    float vx = bwd.data[i * 2 + 0];
                    float vy = bwd.data[i * 2 + 1];
                    if (!std::isfinite(vx) || !std::isfinite(vy)) { totalNans++; continue; }
                    if (std::hypot(vx, vy) > 0.25f) borderLeak++;
                    borderTotal++;
                }
            }

            double bgEpeSum = 0.0;
            size_t bgCnt    = 0;
            for (uint32_t y = 230; y < H - 24; ++y) {
                for (uint32_t x = 48; x < W - 48; ++x) {
                    size_t i = static_cast<size_t>(y) * W + x;
                    bgEpeSum += std::hypot(double(bwd.data[i * 2 + 0]) - (-14.0), double(bwd.data[i * 2 + 1]));
                    bgCnt++;
                }
            }

            double leakPct = 100.0 * double(borderLeak) / double(std::max<size_t>(borderTotal, 1));
            double bgEpe   = bgEpeSum / double(std::max<size_t>(bgCnt, 1));
            worstLeakPct = std::max(worstLeakPct, leakPct);
            worstBgEpe   = std::max(worstBgEpe, bgEpe);
        }
    }

    std::cout << "[TEST v0.4.1 1D Static HUD Border Under Parallel Pan] worst_border_leak=" << worstLeakPct
              << "% worst_bg_epe=" << worstBgEpe << " nans=" << totalNans << "\n";
    return (totalNans == 0) && (worstLeakPct < 2.0) && (worstBgEpe < 0.65);
}

// v0.4.1 regression test (2): L2-aliased 6px checkerboard patch (1/8 of frame, surrounded by stationary
// textured detail) under Halton(2,3) sub-pixel TAA shimmer on Balanced presets (dis_pp_balanced &
// cpm_lk_balanced) must keep steady-state false-motion (>0.25 px) < 1.5% full-frame & < 3.0% inside patch!
bool TestCheckerboardHaltonShimmerBalanced(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    const uint32_t W = 480;
    const uint32_t H = 270;
    const uint32_t OW = W * 2u;
    const uint32_t OH = H * 2u;

    auto halton = [](int index, int base) -> float {
        float f = 1.0f, r = 0.0f;
        int i = index;
        while (i > 0) {
            f /= float(base);
            r += f * float(i % base);
            i /= base;
        }
        return r;
    };

    // Build 2x oversampled master canvas: bottom-left 1/8 patch (x < OW/4, y >= OH/2) is a crisp
    // 6px-period checkerboard (aliases at L2 1/4x to a 12px beat wave); remainder is high-frequency
    // stationary wire-fence / brick-mortar / stripe detail so macro TAA shimmer exceeds flickerFloor > 0.020
    // while global scene motion remains macro-stationary.
    std::vector<float> canvas(static_cast<size_t>(OW) * OH);
    for (uint32_t y = 0; y < OH; ++y) {
        for (uint32_t x = 0; x < OW; ++x) {
            if (y >= OH / 2u && x < OW / 4u) {
                bool white = (((x / 6u) + (y / 6u)) & 1u) != 0u;
                canvas[static_cast<size_t>(y) * OW + x] = white ? (235.0f / 255.0f) : (25.0f / 255.0f);
            } else if (y >= OH / 2u && x < OW / 2u) {
                // High-frequency horizontal Moire stripes
                bool hi = ((y / 4u) & 1u) != 0u;
                canvas[static_cast<size_t>(y) * OW + x] = hi ? (235.0f / 255.0f) : (20.0f / 255.0f);
            } else if (y < OH / 2u) {
                // Crisp diagonal wire fence grid
                uint32_t d1 = (x + y) % 14u;
                uint32_t d2 = (x + OH - y) % 14u;
                bool wire = (d1 < 2u || d2 < 2u);
                canvas[static_cast<size_t>(y) * OW + x] = wire ? (228.0f / 255.0f) : (48.0f / 255.0f);
            } else {
                // Fine textured brick/mortar pattern
                float n1 = ValueNoise2D(float(x) * 0.12f, float(y) * 0.12f, 311u);
                float n2 = ValueNoise2D(float(x) * 0.35f, float(y) * 0.35f, 613u);
                bool mortar = ((y % 12u) < 2u) || (((x + ((y / 12u) & 1u) * 12u) % 24u) < 2u);
                float base = 0.35f + 0.35f * n1 + 0.25f * n2;
                canvas[static_cast<size_t>(y) * OW + x] = mortar ? (base * 0.25f) : base;
            }
        }
    }

    auto sampleBilinear = [&](float fx, float fy) -> float {
        float cx = std::clamp(fx, 0.0f, float(OW - 1u));
        float cy = std::clamp(fy, 0.0f, float(OH - 1u));
        int x0 = int(std::floor(cx));
        int y0 = int(std::floor(cy));
        int x1 = std::min(x0 + 1, int(OW - 1u));
        int y1 = std::min(y0 + 1, int(OH - 1u));
        float tx = cx - float(x0);
        float ty = cy - float(y0);
        float c00 = canvas[static_cast<size_t>(y0) * OW + size_t(x0)];
        float c10 = canvas[static_cast<size_t>(y0) * OW + size_t(x1)];
        float c01 = canvas[static_cast<size_t>(y1) * OW + size_t(x0)];
        float c11 = canvas[static_cast<size_t>(y1) * OW + size_t(x1)];
        return (c00 * (1.0f - tx) + c10 * tx) * (1.0f - ty) + (c01 * (1.0f - tx) + c11 * tx) * ty;
    };

    // Pre-generate 8 Halton(2,3) jittered frames (t=0..7; t=4 & t=7 hit peak delta-jx = -0.525 px).
    std::vector<std::vector<uint8_t>> frames(8);
    std::vector<float> tmpLuma(static_cast<size_t>(W) * H);
    for (int t = 0; t < 8; ++t) {
        float jx = (halton(t + 1, 2) - 0.5f) * 0.70f;
        float jy = (halton(t + 1, 3) - 0.5f) * 0.70f;
        float exposure = 1.0f + 0.03f * std::sin(2.1f * float(t) + 0.4f);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                tmpLuma[static_cast<size_t>(y) * W + x] =
                    sampleBilinear((float(x) + jx) * 2.0f, (float(y) + jy) * 2.0f);
            }
        }
        frames[t].resize(static_cast<size_t>(W) * H * 4u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                float v = tmpLuma[static_cast<size_t>(y) * W + x];
                // Alternating subtle TAA sharpening pulse on odd frames
                if ((t & 1) != 0) {
                    uint32_t xm = (x > 0u) ? (x - 1u) : 0u;
                    uint32_t xp = (x + 1u < W) ? (x + 1u) : (W - 1u);
                    uint32_t ym = (y > 0u) ? (y - 1u) : 0u;
                    uint32_t yp = (y + 1u < H) ? (y + 1u) : (H - 1u);
                    float blur = 0.25f * (tmpLuma[static_cast<size_t>(y) * W + xm] +
                                          tmpLuma[static_cast<size_t>(y) * W + xp] +
                                          tmpLuma[static_cast<size_t>(ym) * W + x] +
                                          tmpLuma[static_cast<size_t>(yp) * W + x]);
                    v = v + 0.45f * (v - blur);
                }
                uint8_t u8 = ClampU8(v * exposure);
                size_t idx = (static_cast<size_t>(y) * W + x) * 4u;
                frames[t][idx + 0] = u8;
                frames[t][idx + 1] = u8;
                frames[t][idx + 2] = u8;
                frames[t][idx + 3] = 255u;
            }
        }
    }

    const laminar::Backend checkBackends[2] = { laminar::Backend::DisPP, laminar::Backend::CpmLk };
    double maxFullFpr[2]  = { 0.0, 0.0 };
    double maxPatchFpr[2] = { 0.0, 0.0 };
    size_t totalNans      = 0;

    for (int bi = 0; bi < 2; ++bi) {
        laminar::Config cfg{};
        cfg.width   = W;
        cfg.height  = H;
        cfg.backend = checkBackends[bi];
        cfg.preset  = laminar::Preset::Balanced;

        laminar::Engine engine;
        if (!engine.Initialize(dev, ctx, cfg)) return false;

        std::string err;
        for (int t = 0; t < 8; ++t) {
            ComPtr<ID3D11Texture2D> tex;
            ComPtr<ID3D11ShaderResourceView> srv;
            if (!laminar::io::CreateTextureFromRgba8(dev, W, H, frames[t].data(), tex.GetAddressOf(), srv.GetAddressOf(), err)) return false;
            laminar::FrameInput inp{};
            inp.colorSrv = srv.Get();
            if (!engine.Execute(inp)) return false;

            if (t >= 2) {
                laminar::io::FlowImage bwd;
                if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, engine.GetOutputView().flowBackwardTexture, bwd, err)) return false;
                size_t fullAbove = 0, patchAbove = 0, patchTotal = 0;
                const size_t N = static_cast<size_t>(W) * H;
                for (uint32_t y = 0; y < H; ++y) {
                    for (uint32_t x = 0; x < W; ++x) {
                        size_t i = static_cast<size_t>(y) * W + x;
                        float vx = bwd.data[i * 2 + 0];
                        float vy = bwd.data[i * 2 + 1];
                        if (!std::isfinite(vx) || !std::isfinite(vy)) { totalNans++; continue; }
                        bool hot = (std::hypot(vx, vy) > 0.25f);
                        if (hot) fullAbove++;
                        if (y >= H / 2u + 12u && y < H - 12u && x >= 12u && x < W / 4u - 12u) {
                            patchTotal++;
                            if (hot) patchAbove++;
                        }
                    }
                }
                maxFullFpr[bi]  = std::max(maxFullFpr[bi],  100.0 * double(fullAbove)  / double(N));
                maxPatchFpr[bi] = std::max(maxPatchFpr[bi], 100.0 * double(patchAbove) / double(std::max<size_t>(patchTotal, 1)));
            }
        }
    }

    std::cout << "[TEST v0.4.1 L2-Aliased 6px Checkerboard Halton Shimmer] dis_pp_bal_max=" << maxFullFpr[0]
              << "% (cb_roi=" << maxPatchFpr[0] << "%) cpm_lk_bal_max=" << maxFullFpr[1]
              << "% (cb_roi=" << maxPatchFpr[1] << "%) nans=" << totalNans << "\n";
    return (totalNans == 0) && (maxFullFpr[0] < 1.5) && (maxFullFpr[1] < 1.5)
        && (maxPatchFpr[0] < 3.0) && (maxPatchFpr[1] < 3.0);
}

// v0.5.0 regression test (1): Synthetic high-contrast 1D periodic horizontal stripes framed by 2D textured
// borders under both half-period (V = P/2) and near-full-period (V ~= P) vertical motion across DIS++ Quality
// and CPM-LK Quality. Catches periodic cycle-skip / zero-lock collapse (fails severely on v0.4.1, passes cleanly on v0.5.0).
bool TestPeriodic1dHorizontalStripesMotion(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    const uint32_t W = 960;
    const uint32_t H = 540;
    const float kPeriod = 32.0f;
    const uint32_t kFrames = 5;
    const uint32_t kPanelW = 240;
    const uint32_t kPanelH = 220;

    auto renderFrame = [&](float shiftY, float panelX0, float panelY0, std::vector<uint8_t>& rgba) {
        rgba.resize(size_t(W) * H * 4u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                float sx = float(x);
                float sy = float(y) - shiftY; // Content moves DOWN by +shiftY -> CurrentToPrevious mv.y = -shiftY
                bool inPanel = (sx >= panelX0 && sx < panelX0 + float(kPanelW) &&
                                sy >= panelY0 && sy < panelY0 + float(kPanelH));
                float r, g, b;
                if (inPanel) {
                    float wave = std::sin(2.0f * 3.14159265f * sy / kPeriod);
                    float sharp = std::clamp(0.5f + 0.38f * std::tanh(3.5f * wave), 0.10f, 0.90f);
                    r = sharp * 0.94f;
                    g = sharp * 0.94f;
                    b = sharp * 0.94f;
                } else {
                    float n0 = ValueNoise2D(sx * 0.040f, sy * 0.040f, 491u);
                    float n1 = ValueNoise2D(sx * 0.110f, sy * 0.110f, 501u);
                    float n2 = ValueNoise2D(sx * 0.270f, sy * 0.270f, 509u);
                    r = 0.08f + 0.44f * n0 + 0.26f * n1 + 0.16f * n2;
                    g = 0.08f + 0.42f * n1 + 0.28f * n0 + 0.16f * n2;
                    b = 0.08f + 0.44f * n2 + 0.26f * n0 + 0.16f * n1;
                }
                size_t idx = (size_t(y) * W + x) * 4u;
                rgba[idx + 0] = ClampU8(r);
                rgba[idx + 1] = ClampU8(g);
                rgba[idx + 2] = ClampU8(b);
                rgba[idx + 3] = 255u;
            }
        }
    };

    const laminar::Backend backends[2] = { laminar::Backend::DisPP, laminar::Backend::CpmLk };
    const float stepYs[2] = { 0.50f * kPeriod, 0.96f * kPeriod }; // half-period (16 px/f) and V ~= P (30.72 px/f)
    double worstEpe = 0.0;
    double worstZeroLockPct = 0.0;
    size_t totalNans = 0;

    for (float dy : stepYs) {
        const float panelX0 = float((W - kPanelW) / 2u);
        const float panelY0 = std::max(40.0f, float(H - kPanelH) * 0.5f - dy * 2.0f);
        std::vector<std::vector<uint8_t>> frames(kFrames);
        for (uint32_t f = 0; f < kFrames; ++f) {
            renderFrame(dy * float(f), panelX0, panelY0, frames[f]);
        }
        const float finalShiftY = dy * float(kFrames - 1u);
        const uint32_t roiX0 = uint32_t(panelX0) + 24u;
        const uint32_t roiX1 = uint32_t(panelX0) + kPanelW - 24u;
        const uint32_t roiY0 = std::max<uint32_t>(16u, uint32_t(panelY0 + finalShiftY) + 24u);
        const uint32_t roiY1 = std::min<uint32_t>(H - 16u, uint32_t(panelY0 + float(kPanelH) + finalShiftY) - 24u);

        for (auto backend : backends) {
            laminar::Config cfg{};
            cfg.width   = W;
            cfg.height  = H;
            cfg.backend = backend;
            cfg.preset  = laminar::Preset::Quality;

            laminar::Engine engine;
            if (!engine.Initialize(dev, ctx, cfg)) return false;

            std::string err;
            for (uint32_t f = 0; f < kFrames; ++f) {
                ComPtr<ID3D11Texture2D> t;
                ComPtr<ID3D11ShaderResourceView> s;
                if (!laminar::io::CreateTextureFromRgba8(dev, W, H, frames[f].data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
                laminar::FrameInput inp{};
                inp.colorSrv = s.Get();
                if (!engine.Execute(inp)) return false;
            }

            laminar::io::FlowImage flow;
            if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, engine.GetOutputView().flowBackwardTexture, flow, err)) return false;

            double sumEpe = 0.0;
            size_t cnt = 0;
            size_t zeroLocked = 0;
            for (uint32_t y = roiY0; y < roiY1; ++y) {
                for (uint32_t x = roiX0; x < roiX1; ++x) {
                    const float vx = flow.data[(size_t(y) * W + x) * 2u + 0u];
                    const float vy = flow.data[(size_t(y) * W + x) * 2u + 1u];
                    if (!std::isfinite(vx) || !std::isfinite(vy)) { totalNans++; continue; }
                    double epe = std::hypot(double(vx) - 0.0, double(vy) - double(-dy));
                    sumEpe += epe;
                    if (std::hypot(vx, vy) < 0.5f) zeroLocked++;
                    cnt++;
                }
            }
            double meanEpe = sumEpe / double(std::max<size_t>(cnt, 1));
            double zeroPct = 100.0 * double(zeroLocked) / double(std::max<size_t>(cnt, 1));
            worstEpe = std::max(worstEpe, meanEpe);
            worstZeroLockPct = std::max(worstZeroLockPct, zeroPct);
        }
    }

    std::cout << "[TEST v0.5.0 Periodic 1D Horizontal Stripes (Half-P & V~=P)] worst_epe=" << worstEpe
              << " worst_zero_lock=" << worstZeroLockPct << "% nans=" << totalNans << "\n";
    return (totalNans == 0) && (worstEpe < 2.8) && (worstZeroLockPct < 3.0);
}

// v0.5.0 regression test (2): Synthetic high-contrast 1D periodic slanted stripes (25 deg normal)
// under both half-period (V = P/2) and near-full-period (V ~= P) motion across DIS++ Quality & CPM-LK Quality.
// Catches oblique aperture drift & cycle-skip (v0.4.1 EPE 31..46 px -> v0.5.0 EPE < 2 px).
bool TestPeriodic1dSlantedStripesMotion(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    const uint32_t W = 960;
    const uint32_t H = 540;
    const float kPeriod = 36.0f;
    const float kCosA = 0.9063078f; // cos(25 deg)
    const float kSinA = 0.4226183f; // sin(25 deg)
    const uint32_t kFrames = 5;
    const uint32_t kPanelW = 260;
    const uint32_t kPanelH = 220;

    auto renderFrame = [&](float shiftX, float shiftY, float panelX0, float panelY0, std::vector<uint8_t>& rgba) {
        rgba.resize(size_t(W) * H * 4u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                float sx = float(x) - shiftX;
                float sy = float(y) - shiftY;
                bool inPanel = (sx >= panelX0 && sx < panelX0 + float(kPanelW) &&
                                sy >= panelY0 && sy < panelY0 + float(kPanelH));
                float r, g, b;
                if (inPanel) {
                    float coord = sx * kCosA + sy * kSinA;
                    float wave = std::sin(2.0f * 3.14159265f * coord / kPeriod);
                    float sharp = std::clamp(0.5f + 0.38f * std::tanh(3.5f * wave), 0.10f, 0.90f);
                    // Gentle directional illumination ramp across the slanted periodic surface
                    float u = std::clamp((sx - panelX0) / float(kPanelW), 0.0f, 1.0f);
                    float v = std::clamp((sy - panelY0) / float(kPanelH), 0.0f, 1.0f);
                    sharp = std::clamp(sharp * (0.92f + 0.16f * (0.6f * u + 0.4f * v)), 0.05f, 0.96f);
                    r = sharp * 0.94f;
                    g = sharp * 0.94f;
                    b = sharp * 0.94f;
                } else {
                    float n1 = ValueNoise2D(sx * 0.07f, sy * 0.07f, 601u);
                    float n2 = ValueNoise2D(sx * 0.19f, sy * 0.19f, 613u);
                    float n3 = ValueNoise2D(sx * 0.39f, sy * 0.39f, 619u);
                    r = 0.15f + 0.40f * n1 + 0.25f * n2 + 0.12f * n3;
                    g = 0.14f + 0.40f * n2 + 0.24f * n3 + 0.12f * n1;
                    b = 0.16f + 0.42f * n3 + 0.22f * n1 + 0.12f * n2;
                }
                size_t idx = (size_t(y) * W + x) * 4u;
                rgba[idx + 0] = ClampU8(r);
                rgba[idx + 1] = ClampU8(g);
                rgba[idx + 2] = ClampU8(b);
                rgba[idx + 3] = 255u;
            }
        }
    };

    const laminar::Backend backends[2] = { laminar::Backend::DisPP, laminar::Backend::CpmLk };
    const float mags[2] = { 0.50f * kPeriod, 0.96f * kPeriod }; // half-period (18 px/f) and V ~= P (34.56 px/f)
    double worstEpe = 0.0;
    double worstZeroLockPct = 0.0;
    size_t totalNans = 0;

    for (float mag : mags) {
        const float dx = mag * kCosA;
        const float dy = mag * kSinA;
        const float panelX0 = std::max(60.0f, float(W - kPanelW) * 0.5f - dx * 2.0f);
        const float panelY0 = std::max(40.0f, float(H - kPanelH) * 0.5f - dy * 2.0f);
        std::vector<std::vector<uint8_t>> frames(kFrames);
        for (uint32_t f = 0; f < kFrames; ++f) {
            renderFrame(dx * float(f), dy * float(f), panelX0, panelY0, frames[f]);
        }
        const float finalShiftX = dx * float(kFrames - 1u);
        const float finalShiftY = dy * float(kFrames - 1u);
        const uint32_t roiX0 = std::max<uint32_t>(16u, uint32_t(panelX0 + finalShiftX) + 24u);
        const uint32_t roiX1 = std::min<uint32_t>(W - 16u, uint32_t(panelX0 + float(kPanelW) + finalShiftX) - 24u);
        const uint32_t roiY0 = std::max<uint32_t>(16u, uint32_t(panelY0 + finalShiftY) + 24u);
        const uint32_t roiY1 = std::min<uint32_t>(H - 16u, uint32_t(panelY0 + float(kPanelH) + finalShiftY) - 24u);

        for (auto backend : backends) {
            laminar::Config cfg{};
            cfg.width   = W;
            cfg.height  = H;
            cfg.backend = backend;
            cfg.preset  = laminar::Preset::Quality;

            laminar::Engine engine;
            if (!engine.Initialize(dev, ctx, cfg)) return false;

            std::string err;
            for (uint32_t f = 0; f < kFrames; ++f) {
                ComPtr<ID3D11Texture2D> t;
                ComPtr<ID3D11ShaderResourceView> s;
                if (!laminar::io::CreateTextureFromRgba8(dev, W, H, frames[f].data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
                laminar::FrameInput inp{};
                inp.colorSrv = s.Get();
                if (!engine.Execute(inp)) return false;
            }

            laminar::io::FlowImage flow;
            if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, engine.GetOutputView().flowBackwardTexture, flow, err)) return false;

            double sumEpe = 0.0;
            size_t cnt = 0;
            size_t zeroLocked = 0;
            for (uint32_t y = roiY0; y < roiY1; ++y) {
                for (uint32_t x = roiX0; x < roiX1; ++x) {
                    const float vx = flow.data[(size_t(y) * W + x) * 2u + 0u];
                    const float vy = flow.data[(size_t(y) * W + x) * 2u + 1u];
                    if (!std::isfinite(vx) || !std::isfinite(vy)) { totalNans++; continue; }
                    double epe = std::hypot(double(vx) - double(-dx), double(vy) - double(-dy));
                    sumEpe += epe;
                    if (std::hypot(vx, vy) < 0.5f) zeroLocked++;
                    cnt++;
                }
            }
            double meanEpe = sumEpe / double(std::max<size_t>(cnt, 1));
            double zeroPct = 100.0 * double(zeroLocked) / double(std::max<size_t>(cnt, 1));
            worstEpe = std::max(worstEpe, meanEpe);
            worstZeroLockPct = std::max(worstZeroLockPct, zeroPct);
        }
    }

    std::cout << "[TEST v0.5.0 Periodic 1D Slanted Stripes (Half-P & V~=P)] worst_epe=" << worstEpe
              << " worst_zero_lock=" << worstZeroLockPct << "% nans=" << totalNans << "\n";
    return (totalNans == 0) && (worstEpe < 2.8) && (worstZeroLockPct < 3.0);
}

// v0.5.0 determinism & version test: repeated runs on identical inputs must produce bit-identical FlowBackward.
bool TestDeterminismAndVersion(ID3D11Device* dev, ID3D11DeviceContext* ctx) {
    if (std::strcmp(laminar::kVersionString, "0.5.0") != 0) {
        std::cerr << "[FAIL] Unexpected version string: " << laminar::kVersionString << "\n";
        return false;
    }
    const uint32_t W = 384;
    const uint32_t H = 216;
    std::vector<std::vector<uint8_t>> frames(3);
    for (uint32_t f = 0; f < 3; ++f) {
        GenerateTexturedFrame(W, H, 4.0f * float(f), -1.0f * float(f), 0.005f, 400u + f, frames[f]);
    }

    auto runOnce = [&](laminar::io::FlowImage& outFlow) -> bool {
        laminar::Config cfg{};
        cfg.width   = W;
        cfg.height  = H;
        cfg.backend = laminar::Backend::CpmLk;
        cfg.preset  = laminar::Preset::Balanced;
        laminar::Engine engine;
        if (!engine.Initialize(dev, ctx, cfg)) return false;
        std::string err;
        for (uint32_t f = 0; f < 3; ++f) {
            ComPtr<ID3D11Texture2D> t;
            ComPtr<ID3D11ShaderResourceView> s;
            if (!laminar::io::CreateTextureFromRgba8(dev, W, H, frames[f].data(), t.GetAddressOf(), s.GetAddressOf(), err)) return false;
            laminar::FrameInput inp{};
            inp.colorSrv = s.Get();
            if (!engine.Execute(inp)) return false;
        }
        return laminar::io::ReadbackFlowR16G16F(dev, ctx, engine.GetOutputView().flowBackwardTexture, outFlow, err);
    };

    laminar::io::FlowImage runA, runB;
    if (!runOnce(runA) || !runOnce(runB)) return false;
    bool identical = (runA.data.size() == runB.data.size()) && (runA.data == runB.data);
    std::cout << "[TEST v0.5.0 Determinism & Version] version=" << laminar::kVersionString
              << " bit_identical=" << (identical ? "PASS" : "FAIL") << "\n";
    return identical;
}

} // namespace

int main() {
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    std::string gpuName, err;
    if (!laminar::io::CreateD3D11Device(dev.GetAddressOf(), ctx.GetAddressOf(), gpuName, err)) {
        std::cerr << "D3D11 device creation failed: " << err << "\n";
        return 1;
    }
    std::cout << "Running Project Laminar v" << laminar::kVersionString
              << " GPU verification on: " << gpuName << "\n";

    bool allOk = true;
    allOk &= TestIoRoundtrip();
    allOk &= TestDeterminismAndVersion(dev.Get(), ctx.Get());

    const laminar::Backend backends[3] = {
        laminar::Backend::DisPP,
        laminar::Backend::Cpm,
        laminar::Backend::CpmLk
    };
    for (auto b : backends) {
        allOk &= TestBackendSignAndLeanPacket(dev.Get(), ctx.Get(), b);
        allOk &= TestSubpixelHalfPxShift(dev.Get(), ctx.Get(), b);
        allOk &= TestStaticZeroLock(dev.Get(), ctx.Get(), b);
        allOk &= TestQualityAndOddDims(dev.Get(), ctx.Get(), b);
        allOk &= TestFlatInteriorPropagation(dev.Get(), ctx.Get(), b);
        allOk &= TestShimmerStabilityQuality(dev.Get(), ctx.Get(), b);
        allOk &= TestQualityAuxL1Sync(dev.Get(), ctx.Get(), b);
        allOk &= TestVram1440pBalanced(dev.Get(), ctx.Get(), b);
        allOk &= TestStationaryShimmerAndMovingForeground(dev.Get(), ctx.Get(), b);
        allOk &= TestGlobalPanZeroLockRelaxation(dev.Get(), ctx.Get(), b);
        allOk &= TestLargeStepFlatCelPropagation(dev.Get(), ctx.Get(), b);
        allOk &= Test3DRadialNoisyZeroHoleRate(dev.Get(), ctx.Get(), b);
    }

    allOk &= TestStaticFlatHudBoxesOverPan(dev.Get(), ctx.Get(), laminar::Backend::DisPP, laminar::Preset::Balanced);
    allOk &= TestStaticFlatHudBoxesOverPan(dev.Get(), ctx.Get(), laminar::Backend::DisPP, laminar::Preset::Quality);
    allOk &= TestStaticFlatHudBoxesOverPan(dev.Get(), ctx.Get(), laminar::Backend::CpmLk, laminar::Preset::Balanced);
    allOk &= TestStaticFlatHudBoxesOverPan(dev.Get(), ctx.Get(), laminar::Backend::CpmLk, laminar::Preset::Quality);
    allOk &= TestDarkStaticTopBarDuringUiScroll(dev.Get(), ctx.Get(), laminar::Backend::DisPP, laminar::Preset::Balanced);
    allOk &= TestDarkStaticTopBarDuringUiScroll(dev.Get(), ctx.Get(), laminar::Backend::DisPP, laminar::Preset::Quality);
    allOk &= TestDarkStaticTopBarDuringUiScroll(dev.Get(), ctx.Get(), laminar::Backend::CpmLk, laminar::Preset::Balanced);
    allOk &= TestDarkStaticTopBarDuringUiScroll(dev.Get(), ctx.Get(), laminar::Backend::CpmLk, laminar::Preset::Quality);
    allOk &= TestStatic1dHudBorderUnderParallelPan(dev.Get(), ctx.Get());
    allOk &= TestCheckerboardHaltonShimmerBalanced(dev.Get(), ctx.Get());
    allOk &= TestPeriodic1dHorizontalStripesMotion(dev.Get(), ctx.Get());
    allOk &= TestPeriodic1dSlantedStripesMotion(dev.Get(), ctx.Get());
    allOk &= TestSceneCutInstantReset(dev.Get(), ctx.Get());

    if (!allOk) {
        std::cerr << "\n=== SOME GPU VERIFICATION TESTS FAILED ===\n";
        return 1;
    }
    std::cout << "\n=== ALL PROJECT LAMINAR GPU VERIFICATION TESTS PASSED ===\n";
    return 0;
}
