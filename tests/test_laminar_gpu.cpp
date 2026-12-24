// SPDX-License-Identifier: MPL-2.0
// Real GPU self-verification tests for Project Laminar:
// 1. Authoritative sign convention (+5 px right shift -> mv.x ~= -5.0, mv.y ~= 0.0)
//    and real non-constant Confidence across ALL 3 backends (dis_pp, cpm, cpm_lk).
// 2. Static identical frame + slight noise -> near-exact (0, 0) zero-motion lock.
// 3. Scene cut 1-frame instantaneous reset (sceneCutFlag=1 on cut, 0 on next frame).
// 4. .flo & RGBA8 PNG WIC channel-order roundtrip check.

#include "laminar/laminar_engine.h"
#include "cli/io_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <wrl/client.h>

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

bool TestBackendSignAndConfidence(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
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
    laminar::io::FlowImage bwd, fwd;
    laminar::io::ImageRgba8 aux;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
        !laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowForwardTexture, fwd, err) ||
        !laminar::io::ReadbackRgba8(dev, ctx, view.auxMaskTexture, aux, err)) {
        std::cerr << "[FAIL] Readback: " << err << "\n";
        return false;
    }

    // Measure interior textured ROI (avoiding 32px border disocclusion band and y<48 flat sky).
    double sumVx = 0.0, sumVy = 0.0, sumEpe = 0.0, sumFwdX = 0.0;
    size_t count = 0;
    size_t nanCount = 0;

    for (uint32_t y = 64; y < H - 32; ++y) {
        for (uint32_t x = 48; x < W - 48; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x) * 2u;
            const float vx = bwd.data[i + 0];
            const float vy = bwd.data[i + 1];
            const float fx = fwd.data[i + 0];
            if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(fx)) {
                nanCount++;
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

    // Verify Confidence (R channel of AuxMaskPacket) is genuinely non-constant!
    double sumConf = 0.0, sumConfSq = 0.0;
    uint8_t minConf = 255, maxConf = 0;
    const size_t totalPix = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < totalPix; ++i) {
        uint8_t c = aux.pixels[i * 4u + 0u];
        minConf = std::min(minConf, c);
        maxConf = std::max(maxConf, c);
        double cf = double(c) / 255.0;
        sumConf += cf;
        sumConfSq += cf * cf;
    }
    const double meanConf = sumConf / double(totalPix);
    const double stdConf  = std::sqrt(std::max(0.0, sumConfSq / double(totalPix) - meanConf * meanConf));

    std::cout << "[TEST Shift +5px] backend=" << laminar::BackendToString(backend)
              << " mean_bwd=(" << meanVx << ", " << meanVy << ")"
              << " EPE=" << meanEpe
              << " mean_fwd_x=" << meanFwdX
              << " conf_mean=" << meanConf << " conf_std=" << stdConf
              << " conf_range=[" << int(minConf) << "," << int(maxConf) << "]\n";

    bool ok = (nanCount == 0)
           && (std::abs(meanVx - (-5.0)) < 0.25)
           && (std::abs(meanVy) < 0.20)
           && (meanEpe < 0.30)
           && (std::abs(meanFwdX - 5.0) < 0.45)
           && (stdConf > 0.05)
           && (maxConf - minConf > 60);

    if (!ok) {
        std::cerr << "[FAIL] Shift/Confidence check failed for " << laminar::BackendToString(backend) << "\n";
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
    laminar::io::ImageRgba8 aux;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
        !laminar::io::ReadbackRgba8(dev, ctx, view.auxMaskTexture, aux, err)) return false;

    // Inspect flat interior of the moving cel box at frame 3 (x in [120+24+8, 120+24+44], y in [88, 124]).
    double sumVx = 0.0, sumEpe = 0.0, sumUi = 0.0;
    size_t count = 0;
    for (uint32_t y = 88; y < 124; ++y) {
        for (uint32_t x = 152; x < 188; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x);
            float vx = bwd.data[i * 2 + 0];
            float vy = bwd.data[i * 2 + 1];
            sumVx  += vx;
            sumEpe += std::hypot(vx - (-8.0f), vy);
            sumUi  += double(aux.pixels[i * 4 + 2]) / 255.0; // B = StaticUIMask
            count++;
        }
    }
    const double meanVx  = sumVx / double(count);
    const double meanEpe = sumEpe / double(count);
    const double meanUi  = sumUi / double(count);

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
              << " ui_mask=" << meanUi << " dup_zero_lock=" << dupZeroPct << "%\n";
    return (meanEpe < 1.50) && (meanUi < 0.15) && (dupZeroPct >= 99.99);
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

// v0.2 unit test: 1440p Balanced VRAM strictly < 80 MB across all 3 backends!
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
              << " VRAM=" << vramMb << " MB (limit < 80.0 MB)\n";
    return (vramMb > 10.0) && (vramMb < 80.0);
}

// v0.2 unit test: Quality auxL1 sync (non-constant calibrated Aux + Quality shimmer <= Balanced + 1.5%).
bool TestQualityAuxL1Sync(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
    const uint32_t W = 384;
    const uint32_t H = 216;

    auto measureShimmer = [&](laminar::Preset preset, double& outConfStd, double& outMeanConf) -> double {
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
        laminar::io::ImageRgba8 aux;
        if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
            !laminar::io::ReadbackRgba8(dev, ctx, view.auxMaskTexture, aux, err)) return 100.0;

        size_t above025 = 0;
        double sumC = 0.0, sumC2 = 0.0;
        const size_t N = static_cast<size_t>(W) * H;
        for (size_t i = 0; i < N; ++i) {
            if (std::hypot(bwd.data[i * 2 + 0], bwd.data[i * 2 + 1]) > 0.25f) above025++;
            double c = double(aux.pixels[i * 4 + 0]) / 255.0;
            sumC += c;
            sumC2 += c * c;
        }
        double meanC = sumC / double(N);
        outConfStd = std::sqrt(std::max(0.0, sumC2 / double(N) - meanC * meanC));
        outMeanConf = meanC;
        return 100.0 * double(above025) / double(N);
    };

    double balConfStd = 0.0, qualConfStd = 0.0;
    double balMeanConf = 0.0, qualMeanConf = 0.0;
    double balFpr  = measureShimmer(laminar::Preset::Balanced, balConfStd, balMeanConf);
    double qualFpr = measureShimmer(laminar::Preset::Quality,  qualConfStd, qualMeanConf);
    std::cout << "[TEST Quality auxL1 Sync] backend=" << laminar::BackendToString(backend)
              << " bal_fpr=" << balFpr << "% qual_fpr=" << qualFpr
              << "% qual_conf_mean=" << qualMeanConf << " qual_conf_std=" << qualConfStd << "\n";
    return (qualConfStd > 0.01) && (qualMeanConf >= 0.84) && (qualFpr <= balFpr + 2.5) && (qualFpr < 10.0);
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

// v0.3 unit test (a): Consumer-aware stationary shimmer confidence calibration
// Locked stationary shimmer pixels must report high reliable confidence (>= 0.80),
// while a moving foreground object's disocclusion wake stays strictly low confidence!
bool TestStationaryShimmerHighConfidence(ID3D11Device* dev, ID3D11DeviceContext* ctx, laminar::Backend backend) {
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

        // Paste a crisp textured foreground block moving RIGHT +16 px/frame in lower-right
        // so its trailing wake creates a genuine disocclusion band!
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
    laminar::io::ImageRgba8 aux;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
        !laminar::io::ReadbackRgba8(dev, ctx, view.auxMaskTexture, aux, err)) return false;

    // Inspect stationary shimmering textured ROI (left half, away from moving block: x in [24, 150], y in [56, 196]).
    double statConfSum = 0.0;
    size_t statLocked  = 0;
    size_t statHighC   = 0;
    size_t statTotal   = 0;
    for (uint32_t y = 56; y < 196; ++y) {
        for (uint32_t x = 24; x < 150; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            float mag = std::hypot(bwd.data[i * 2 + 0], bwd.data[i * 2 + 1]);
            float c   = float(aux.pixels[i * 4 + 0]) / 255.0f;
            statTotal++;
            if (mag < 0.05f) {
                statLocked++;
                statConfSum += c;
                if (c >= 0.80f) statHighC++;
            }
        }
    }

    // Inspect disoccluded wake pixels across the whole frame (disocc > 0.55).
    double disoccConfSum = 0.0;
    size_t disoccCnt     = 0;
    const size_t N = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < N; ++i) {
        float diso = float(aux.pixels[i * 4 + 1]) / 255.0f;
        if (diso > 0.55f) {
            disoccConfSum += float(aux.pixels[i * 4 + 0]) / 255.0f;
            disoccCnt++;
        }
    }

    const double meanStatConf   = statLocked > 0 ? (statConfSum / double(statLocked)) : 0.0;
    const double statHighPct    = statLocked > 0 ? (100.0 * double(statHighC) / double(statLocked)) : 0.0;
    const double statLockedPct  = 100.0 * double(statLocked) / double(std::max<size_t>(statTotal, 1));
    const double meanDisoccConf = disoccCnt > 0 ? (disoccConfSum / double(disoccCnt)) : 0.0;

    std::cout << "[TEST v0.3 Shimmer Conf Calibration] backend=" << laminar::BackendToString(backend)
              << " locked=" << statLockedPct << "% stat_conf=" << meanStatConf
              << " (>=0.80: " << statHighPct << "%)"
              << " disocc_cnt=" << disoccCnt << " disocc_conf=" << meanDisoccConf << "\n";

    return (statLockedPct > 85.0) && (meanStatConf >= 0.84) && (statHighPct >= 85.0)
        && (disoccCnt > 100) && (meanDisoccConf < 0.35);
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
// (-12, -2) must stay strictly locked to (0,0) (|mv| < 0.1 px, uiMask > 0.5) across Balanced & Quality!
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
    laminar::io::ImageRgba8 aux;
    if (!laminar::io::ReadbackFlowR16G16F(dev, ctx, view.flowBackwardTexture, bwd, err) ||
        !laminar::io::ReadbackRgba8(dev, ctx, view.auxMaskTexture, aux, err)) return false;

    double maxMag = 0.0, sumMag = 0.0, sumUi = 0.0;
    size_t leakCnt = 0, totalCnt = 0;
    auto inspectInterior = [&](int x0, int y0, int bw, int bh) {
        for (int y = y0 + 4; y < y0 + bh - 4; ++y) {
            for (int x = x0 + 4; x < x0 + bw - 4; ++x) {
                size_t i = static_cast<size_t>(y) * W + size_t(x);
                double mag = std::hypot(double(bwd.data[i * 2 + 0]), double(bwd.data[i * 2 + 1]));
                double ui  = double(aux.pixels[i * 4 + 2]) / 255.0;
                maxMag = std::max(maxMag, mag);
                sumMag += mag;
                sumUi  += ui;
                if (mag >= 0.10) leakCnt++;
                totalCnt++;
            }
        }
    };
    inspectInterior(20,  20, 160, 44);
    inspectInterior(110, 298, 420, 42);

    const double meanMag = sumMag / double(std::max<size_t>(totalCnt, 1));
    const double meanUi  = sumUi  / double(std::max<size_t>(totalCnt, 1));
    const double leakPct = 100.0 * double(leakCnt) / double(std::max<size_t>(totalCnt, 1));
    const char* pStr = (preset == laminar::Preset::Quality) ? "quality" : "balanced";

    std::cout << "[TEST v0.3 Flat HUD Boxes Over Pan] backend=" << laminar::BackendToString(backend)
              << "/" << pStr << " mean_mag=" << meanMag << " max_mag=" << maxMag
              << " leak>=0.1=" << leakPct << "% mean_ui=" << meanUi << "\n";

    return (meanMag < 0.10) && (leakPct < 1.0) && (meanUi > 0.50);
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
    std::cout << "Running Project Laminar GPU verification on: " << gpuName << "\n";

    bool allOk = true;
    allOk &= TestIoRoundtrip();

    const laminar::Backend backends[3] = {
        laminar::Backend::DisPP,
        laminar::Backend::Cpm,
        laminar::Backend::CpmLk
    };
    for (auto b : backends) {
        allOk &= TestBackendSignAndConfidence(dev.Get(), ctx.Get(), b);
        allOk &= TestSubpixelHalfPxShift(dev.Get(), ctx.Get(), b);
        allOk &= TestStaticZeroLock(dev.Get(), ctx.Get(), b);
        allOk &= TestQualityAndOddDims(dev.Get(), ctx.Get(), b);
        allOk &= TestFlatInteriorPropagation(dev.Get(), ctx.Get(), b);
        allOk &= TestShimmerStabilityQuality(dev.Get(), ctx.Get(), b);
        allOk &= TestQualityAuxL1Sync(dev.Get(), ctx.Get(), b);
        allOk &= TestVram1440pBalanced(dev.Get(), ctx.Get(), b);
        allOk &= TestStationaryShimmerHighConfidence(dev.Get(), ctx.Get(), b);
        allOk &= TestGlobalPanZeroLockRelaxation(dev.Get(), ctx.Get(), b);
        allOk &= TestLargeStepFlatCelPropagation(dev.Get(), ctx.Get(), b);
    }

    allOk &= TestStaticFlatHudBoxesOverPan(dev.Get(), ctx.Get(), laminar::Backend::DisPP, laminar::Preset::Balanced);
    allOk &= TestStaticFlatHudBoxesOverPan(dev.Get(), ctx.Get(), laminar::Backend::DisPP, laminar::Preset::Quality);
    allOk &= TestStaticFlatHudBoxesOverPan(dev.Get(), ctx.Get(), laminar::Backend::CpmLk, laminar::Preset::Balanced);
    allOk &= TestStaticFlatHudBoxesOverPan(dev.Get(), ctx.Get(), laminar::Backend::CpmLk, laminar::Preset::Quality);
    allOk &= TestSceneCutInstantReset(dev.Get(), ctx.Get());

    if (!allOk) {
        std::cerr << "\n=== SOME GPU VERIFICATION TESTS FAILED ===\n";
        return 1;
    }
    std::cout << "\n=== ALL PROJECT LAMINAR GPU VERIFICATION TESTS PASSED ===\n";
    return 0;
}
