// SPDX-License-Identifier: MPL-2.0
#pragma once

#include <cstdint>
#include <d3d11.h>
#include <filesystem>
#include <string>
#include <vector>

namespace laminar::io {

struct ImageRgba8 {
    uint32_t             width  = 0;
    uint32_t             height = 0;
    std::vector<uint8_t> pixels; // RGBA8 row-major, 4 bytes/pixel
};

struct FlowImage {
    uint32_t           width  = 0;
    uint32_t           height = 0;
    std::vector<float> data; // interleaved (vx, vy), size = width * height * 2
};

// Loads a PNG/image file into RGBA8 using Windows Imaging Component (WIC).
bool LoadPngRgba8(const std::filesystem::path& path, ImageRgba8& outImage, std::string& outError);

// Saves an RGBA8 buffer to a lossless PNG file using Windows Imaging Component (WIC).
bool SavePngRgba8(const std::filesystem::path& path, uint32_t width, uint32_t height,
                  const uint8_t* rgbaData, std::string& outError);

// Writes a Middlebury .flo file (magic 202021.25f "PIEH", int32 w, int32 h, float32[H*W*2]).
bool WriteFlo(const std::filesystem::path& path, uint32_t width, uint32_t height,
              const float* vxvyData, std::string& outError);

// Reads a Middlebury .flo file.
bool ReadFlo(const std::filesystem::path& path, FlowImage& outFlow, std::string& outError);

// Converts IEEE 754 binary16 (FP16) to FP32.
float HalfToFloat(uint16_t h);

// Uploads an RGBA8 image into a D3D11_USAGE_DEFAULT R8G8B8A8_UNORM texture + SRV.
bool CreateTextureFromRgba8(ID3D11Device* device, uint32_t width, uint32_t height,
                            const uint8_t* rgbaData, ID3D11Texture2D** outTex,
                            ID3D11ShaderResourceView** outSrv, std::string& outError);

// Reads back a GPU R16G16_FLOAT texture into CPU interleaved float32 (vx, vy).
bool ReadbackFlowR16G16F(ID3D11Device* device, ID3D11DeviceContext* context,
                         ID3D11Texture2D* gpuTex, FlowImage& outFlow, std::string& outError);

// Reads back a GPU R8G8B8A8_UNORM texture into CPU RGBA8 bytes.
bool ReadbackRgba8(ID3D11Device* device, ID3D11DeviceContext* context,
                   ID3D11Texture2D* gpuTex, ImageRgba8& outImage, std::string& outError);

// Creates a hardware D3D11 device + immediate context and returns the adapter description.
bool CreateD3D11Device(ID3D11Device** outDevice, ID3D11DeviceContext** outContext,
                       std::string& outGpuName, std::string& outError);

// Escapes a string for safe JSON emission.
std::string JsonEscape(const std::string& s);

} // namespace laminar::io
