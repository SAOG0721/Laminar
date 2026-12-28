// SPDX-License-Identifier: MPL-2.0
// Minimal standalone D3D11 consumer example using the prebuilt Laminar C-ABI SDK.
// Generates two synthetic textured frames shifted right by +5 px (expect mv.x ~= -5.0, mv.y ~= 0.0),
// runs Laminar via laminar.dll, verifies valid flow and frame metadata, and asserts zero D3D11 debug errors.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <laminar/laminar_c.h>
#include <d3d11.h>
#include <dxgi.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

float Hash2D(int ix, int iy, uint32_t salt) {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u
               + static_cast<uint32_t>(iy) * 668265263u
               + salt * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float ValueNoise2D(float x, float y, uint32_t salt) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    float fx = x - static_cast<float>(ix);
    float fy = y - static_cast<float>(iy);
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    float a = Hash2D(ix,     iy,     salt);
    float b = Hash2D(ix + 1, iy,     salt);
    float c = Hash2D(ix,     iy + 1, salt);
    float d = Hash2D(ix + 1, iy + 1, salt);
    return (a * (1.0f - fx) + b * fx) * (1.0f - fy) + (c * (1.0f - fx) + d * fx) * fy;
}

uint8_t ClampU8(float v) {
    return static_cast<uint8_t>(std::clamp(v * 255.0f, 0.0f, 255.0f));
}

std::vector<uint8_t> GenerateTexturedFrame(uint32_t w, uint32_t h, float shiftX, float shiftY) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            // Shifting scene right by +shiftX from Prev to Curr means Curr(x, y) = Pattern(x - shiftX, y - shiftY).
            float sx = static_cast<float>(x) - shiftX;
            float sy = static_cast<float>(y) - shiftY;
            float r = 0.10f + 0.45f * ValueNoise2D(sx * 0.04f, sy * 0.04f, 11u)
                    + 0.30f * ValueNoise2D(sx * 0.14f, sy * 0.14f, 23u)
                    + 0.15f * ValueNoise2D(sx * 0.32f, sy * 0.32f, 37u);
            float g = 0.10f + 0.48f * ValueNoise2D(sx * 0.05f, sy * 0.05f, 53u)
                    + 0.32f * ValueNoise2D(sx * 0.16f, sy * 0.16f, 71u)
                    + 0.10f * ValueNoise2D(sx * 0.32f, sy * 0.32f, 37u);
            float b = 0.10f + 0.45f * ValueNoise2D(sx * 0.045f, sy * 0.045f, 89u)
                    + 0.30f * ValueNoise2D(sx * 0.22f, sy * 0.22f, 101u)
                    + 0.15f * ValueNoise2D(sx * 0.14f, sy * 0.14f, 23u);
            size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            rgba[idx + 0] = ClampU8(r);
            rgba[idx + 1] = ClampU8(g);
            rgba[idx + 2] = ClampU8(b);
            rgba[idx + 3] = 255u;
        }
    }
    return rgba;
}

float HalfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

bool CreateRgbaTextureSrv(ID3D11Device* device, uint32_t w, uint32_t h,
                          const std::vector<uint8_t>& rgba,
                          ComPtr<ID3D11Texture2D>& outTex,
                          ComPtr<ID3D11ShaderResourceView>& outSrv) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width            = w;
    td.Height           = h;
    td.MipLevels        = 1;
    td.ArraySize        = 1;
    td.Format           = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage            = D3D11_USAGE_DEFAULT;
    td.BindFlags        = D3D11_BIND_SHADER_RESOURCE;

    D3D11_SUBRESOURCE_DATA init{};
    init.pSysMem     = rgba.data();
    init.SysMemPitch = w * 4u;

    if (FAILED(device->CreateTexture2D(&td, &init, outTex.ReleaseAndGetAddressOf()))) {
        return false;
    }
    return SUCCEEDED(device->CreateShaderResourceView(outTex.Get(), nullptr, outSrv.ReleaseAndGetAddressOf()));
}

int CheckDebugQueue(ID3D11InfoQueue* infoQueue) {
    if (!infoQueue) {
        std::printf("D3D11 Debug Layer: unavailable (install Graphics Tools to enable)\n");
        return 0;
    }
    int errorCount = 0;
    const UINT64 count = infoQueue->GetNumStoredMessages();
    for (UINT64 i = 0; i < count; ++i) {
        SIZE_T len = 0;
        infoQueue->GetMessage(i, nullptr, &len);
        std::vector<uint8_t> buf(len);
        auto* msg = reinterpret_cast<D3D11_MESSAGE*>(buf.data());
        if (SUCCEEDED(infoQueue->GetMessage(i, msg, &len))) {
            if (msg->Severity == D3D11_MESSAGE_SEVERITY_CORRUPTION ||
                msg->Severity == D3D11_MESSAGE_SEVERITY_ERROR) {
                ++errorCount;
                std::fprintf(stderr, "[D3D11 ERROR] %s\n", msg->pDescription);
            } else if (msg->Severity == D3D11_MESSAGE_SEVERITY_WARNING) {
                std::printf("[D3D11 WARN] %s\n", msg->pDescription);
            }
        }
    }
    std::printf("D3D11 Debug Layer: checked %llu messages, %d errors/corruptions\n",
                static_cast<unsigned long long>(count), errorCount);
    return errorCount;
}

} // namespace

int main() {
    uint32_t maj = 0, min = 0, pat = 0;
    laminar_get_version(&maj, &min, &pat);
    std::printf("Laminar SDK version: %s (%u.%u.%u), ABI: %u\n",
                laminar_get_version_string(), maj, min, pat, laminar_get_abi_version());
    if (laminar_get_abi_version() != LAMINAR_ABI_VERSION ||
        std::strcmp(laminar_get_version_string(), LAMINAR_VERSION_STRING) != 0) {
        std::fprintf(stderr, "SDK header/DLL version mismatch!\n");
        return 1;
    }

    // Create D3D11 hardware device with Debug Layer when installed.
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    D3D_FEATURE_LEVEL chosenLevel = D3D_FEATURE_LEVEL_11_0;
    UINT flags = D3D11_CREATE_DEVICE_DEBUG;
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags,
                                   levels, 2, D3D11_SDK_VERSION,
                                   device.GetAddressOf(), &chosenLevel, context.GetAddressOf());
    bool debugLayerActive = SUCCEEDED(hr);
    if (!debugLayerActive) {
        flags = 0u;
        hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags,
                               levels, 2, D3D11_SDK_VERSION,
                               device.GetAddressOf(), &chosenLevel, context.GetAddressOf());
    }
    if (FAILED(hr)) {
        std::fprintf(stderr, "D3D11CreateDevice failed: 0x%08X\n", static_cast<unsigned>(hr));
        return 1;
    }

    ComPtr<IDXGIDevice> dxgiDev;
    if (SUCCEEDED(device.As(&dxgiDev))) {
        ComPtr<IDXGIAdapter> adapter;
        if (SUCCEEDED(dxgiDev->GetAdapter(adapter.GetAddressOf()))) {
            DXGI_ADAPTER_DESC desc{};
            if (SUCCEEDED(adapter->GetDesc(&desc))) {
                std::wprintf(L"GPU Adapter: %ls\n", desc.Description);
            }
        }
    }

    ComPtr<ID3D11InfoQueue> infoQueue;
    if (debugLayerActive) {
        device.As(&infoQueue);
    }

    constexpr uint32_t kWidth  = 512;
    constexpr uint32_t kHeight = 512;

    ComPtr<ID3D11Texture2D> tex0, tex1;
    ComPtr<ID3D11ShaderResourceView> srv0, srv1;
    if (!CreateRgbaTextureSrv(device.Get(), kWidth, kHeight, GenerateTexturedFrame(kWidth, kHeight, 0.0f, 0.0f), tex0, srv0) ||
        !CreateRgbaTextureSrv(device.Get(), kWidth, kHeight, GenerateTexturedFrame(kWidth, kHeight, 5.0f, 0.0f), tex1, srv1)) {
        std::fprintf(stderr, "Failed to create input textures.\n");
        return 1;
    }

    laminar_engine* engine = nullptr;
    laminar_result res = laminar_create(&engine);
    if (res != LAMINAR_OK || !engine) {
        std::fprintf(stderr, "laminar_create failed: %s\n", laminar_result_to_string(res));
        return 1;
    }

    laminar_config cfg{};
    laminar_default_config(&cfg);
    cfg.width            = kWidth;
    cfg.height           = kHeight;
    cfg.backend          = LAMINAR_BACKEND_CPM_LK;
    cfg.preset           = LAMINAR_PRESET_BALANCED;
    cfg.enable_profiling = 1u;

    res = laminar_initialize(engine, device.Get(), context.Get(), &cfg);
    if (res != LAMINAR_OK) {
        std::fprintf(stderr, "laminar_initialize failed: %s (%s)\n",
                     laminar_result_to_string(res), laminar_get_last_error(engine));
        laminar_destroy(engine);
        return 1;
    }

    // Frame 0: initializes temporal history and emits scene_cut_flag = 1 with zero flow.
    laminar_frame_input in{};
    in.struct_size    = sizeof(in);
    in.transfer       = LAMINAR_TRANSFER_SDR_GAMMA;
    in.sdr_white_nits = 203.0f;
    in.color_srv      = srv0.Get();
    res = laminar_execute(engine, &in);
    if (res != LAMINAR_OK) {
        std::fprintf(stderr, "Frame 0 execute failed: %s\n", laminar_get_last_error(engine));
        laminar_destroy(engine);
        return 1;
    }
    laminar_frame_meta meta0{};
    if (laminar_readback_frame_meta(engine, &meta0) != LAMINAR_OK || meta0.scene_cut_flag != 1u) {
        std::fprintf(stderr, "Expected frame 0 scene_cut_flag == 1, got %u\n", meta0.scene_cut_flag);
        laminar_destroy(engine);
        return 1;
    }

    // Frame 1: +5 px right shift -> CurrentToPrevious flow must be mv.x ~= -5.0, mv.y ~= 0.0.
    in.color_srv = srv1.Get();
    res = laminar_execute(engine, &in);
    if (res != LAMINAR_OK) {
        std::fprintf(stderr, "Frame 1 execute failed: %s\n", laminar_get_last_error(engine));
        laminar_destroy(engine);
        return 1;
    }

    laminar_motion_packet pkt{};
    res = laminar_get_output_view(engine, &pkt);
    if (res != LAMINAR_OK || !pkt.flow_backward_texture || !pkt.flow_backward_srv) {
        std::fprintf(stderr, "laminar_get_output_view failed.\n");
        laminar_destroy(engine);
        return 1;
    }

    laminar_frame_meta meta1{};
    if (laminar_readback_frame_meta(engine, &meta1) != LAMINAR_OK || meta1.scene_cut_flag != 0u) {
        std::fprintf(stderr, "Expected frame 1 scene_cut_flag == 0, got %u\n", meta1.scene_cut_flag);
        laminar_destroy(engine);
        return 1;
    }

    // Read back FlowBackward (R16G16_FLOAT) to verify numerical validity.
    D3D11_TEXTURE2D_DESC flowDesc{};
    pkt.flow_backward_texture->GetDesc(&flowDesc);
    if (flowDesc.Format != DXGI_FORMAT_R16G16_FLOAT || flowDesc.Width != kWidth || flowDesc.Height != kHeight) {
        std::fprintf(stderr, "Unexpected FlowBackward descriptor.\n");
        laminar_destroy(engine);
        return 1;
    }
    D3D11_TEXTURE2D_DESC stagingDesc = flowDesc;
    stagingDesc.Usage          = D3D11_USAGE_STAGING;
    stagingDesc.BindFlags      = 0;
    stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    stagingDesc.MiscFlags      = 0;

    ComPtr<ID3D11Texture2D> staging;
    if (FAILED(device->CreateTexture2D(&stagingDesc, nullptr, staging.GetAddressOf()))) {
        std::fprintf(stderr, "Failed to create staging readback texture.\n");
        laminar_destroy(engine);
        return 1;
    }
    context->CopyResource(staging.Get(), pkt.flow_backward_texture);

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        std::fprintf(stderr, "Failed to map FlowBackward staging texture.\n");
        laminar_destroy(engine);
        return 1;
    }

    size_t nonFiniteCount = 0;
    std::vector<float> mvX, mvY;
    mvX.reserve((kWidth - 128u) * (kHeight - 128u));
    mvY.reserve((kWidth - 128u) * (kHeight - 128u));
    for (uint32_t y = 0; y < kHeight; ++y) {
        const auto* row = reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(y) * mapped.RowPitch);
        for (uint32_t x = 0; x < kWidth; ++x) {
            float vx = HalfToFloat(row[x * 2u + 0u]);
            float vy = HalfToFloat(row[x * 2u + 1u]);
            if (!std::isfinite(vx) || !std::isfinite(vy)) {
                ++nonFiniteCount;
            } else if (x >= 64u && x < kWidth - 64u && y >= 64u && y < kHeight - 64u) {
                mvX.push_back(vx);
                mvY.push_back(vy);
            }
        }
    }
    context->Unmap(staging.Get(), 0);

    std::nth_element(mvX.begin(), mvX.begin() + mvX.size() / 2, mvX.end());
    std::nth_element(mvY.begin(), mvY.begin() + mvY.size() / 2, mvY.end());
    const float medX = mvX[mvX.size() / 2];
    const float medY = mvY[mvY.size() / 2];

    // Drain GPU profiling timings to verify profiling C API.
    uint32_t poppedFrames = 0;
    double lastTotalMs = 0.0;
    uint32_t lastPassCount = 0;
    for (;;) {
        double totalMs = 0.0;
        uint32_t passCount = 0, avail = 0;
        if (laminar_pop_gpu_timing(engine, 1u, &totalMs, &passCount, &avail) != LAMINAR_OK || !avail) {
            break;
        }
        ++poppedFrames;
        lastTotalMs = totalMs;
        lastPassCount = passCount;
    }

    std::printf("Backend/Preset: %s / %s | VRAM: %.2f MB | Forward: %ux%u\n",
                laminar_backend_to_string(static_cast<laminar_backend>(cfg.backend)),
                laminar_preset_to_string(static_cast<laminar_preset>(cfg.preset)),
                static_cast<double>(pkt.vram_textures_bytes) / (1024.0 * 1024.0),
                pkt.flow_forward_width, pkt.flow_forward_height);
    std::printf("Frame 0 meta: scd=%u | Frame 1 meta: scd=%u, globalMv=(%.2f, %.2f)\n",
                meta0.scene_cut_flag, meta1.scene_cut_flag, meta1.global_mv_x, meta1.global_mv_y);
    std::printf("Interior FlowBackward median: (%.3f, %.3f) px | expected: (-5.000, 0.000) | non-finite: %zu\n",
                medX, medY, nonFiniteCount);
    std::printf("GPU timing frames popped: %u (last: %.3f ms across %u passes)\n",
                poppedFrames, lastTotalMs, lastPassCount);

    laminar_destroy(engine);

    const bool flowOk = (nonFiniteCount == 0u) && (std::fabs(medX + 5.0f) < 0.75f) && (std::fabs(medY) < 0.75f);
    const bool timingOk = (poppedFrames >= 2u && lastPassCount > 0u);
    const int d3dErrors = CheckDebugQueue(infoQueue.Get());

    if (!flowOk || !timingOk || d3dErrors > 0) {
        std::fprintf(stderr, "FAIL: flowOk=%d timingOk=%d d3dErrors=%d\n",
                     flowOk ? 1 : 0, timingOk ? 1 : 0, d3dErrors);
        return 1;
    }
    std::printf("PASS: Laminar standalone SDK verification succeeded.\n");
    return 0;
}
