// SPDX-License-Identifier: MPL-2.0
#include "io_utils.h"

#include <cmath>
#include <cstring>
#include <dxgi.h>
#include <fstream>
#include <objbase.h>
#include <wincodec.h>
#include <wrl/client.h>

namespace laminar::io {

namespace {

using Microsoft::WRL::ComPtr;

constexpr float kFloMagic = 202021.25f;

struct ComScope {
    HRESULT hr = E_FAIL;
    ComScope() { hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED); }
    ~ComScope() {
        if (SUCCEEDED(hr)) {
            CoUninitialize();
        }
    }
};

bool CreateWicFactory(ComPtr<IWICImagingFactory>& factory, std::string& outError) {
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory2, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(factory.ReleaseAndGetAddressOf()));
    if (FAILED(hr)) {
        hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                              IID_PPV_ARGS(factory.ReleaseAndGetAddressOf()));
    }
    if (FAILED(hr)) {
        outError = "CoCreateInstance(CLSID_WICImagingFactory) failed";
        return false;
    }
    return true;
}

} // namespace

float HalfToFloat(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp        = (h & 0x7C00u) >> 10;
    uint32_t mant       = (h & 0x03FFu);
    uint32_t bits       = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal binary16 -> normalize
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        // Inf/NaN -> clamp cleanly to 0.0f so output never propagates NaN
        return 0.0f;
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return std::isfinite(f) ? f : 0.0f;
}

bool LoadPngRgba8(const std::filesystem::path& path, ImageRgba8& outImage, std::string& outError) {
    ComScope com;
    ComPtr<IWICImagingFactory> factory;
    if (!CreateWicFactory(factory, outError)) {
        return false;
    }

    ComPtr<IWICBitmapDecoder> decoder;
    HRESULT hr = factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                    WICDecodeMetadataCacheOnDemand,
                                                    decoder.GetAddressOf());
    if (FAILED(hr)) {
        outError = "WIC CreateDecoderFromFilename failed for: " + path.string();
        return false;
    }

    ComPtr<IWICBitmapFrameDecode> frame;
    hr = decoder->GetFrame(0, frame.GetAddressOf());
    if (FAILED(hr)) {
        outError = "WIC GetFrame(0) failed";
        return false;
    }

    UINT w = 0, h = 0;
    hr = frame->GetSize(&w, &h);
    if (FAILED(hr) || w == 0 || h == 0) {
        outError = "WIC GetSize failed";
        return false;
    }

    ComPtr<IWICFormatConverter> converter;
    hr = factory->CreateFormatConverter(converter.GetAddressOf());
    if (FAILED(hr)) {
        outError = "WIC CreateFormatConverter failed";
        return false;
    }

    hr = converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA,
                               WICBitmapDitherTypeNone, nullptr, 0.0,
                               WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) {
        outError = "WIC FormatConverter->Initialize(32bppRGBA) failed";
        return false;
    }

    outImage.width  = w;
    outImage.height = h;
    outImage.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);

    const UINT stride = w * 4u;
    hr = converter->CopyPixels(nullptr, stride, static_cast<UINT>(outImage.pixels.size()), outImage.pixels.data());
    if (FAILED(hr)) {
        outError = "WIC CopyPixels failed";
        return false;
    }
    return true;
}

bool SavePngRgba8(const std::filesystem::path& path, uint32_t width, uint32_t height,
                  const uint8_t* rgbaData, std::string& outError) {
    if (!rgbaData || width == 0 || height == 0) {
        outError = "Invalid image data for SavePngRgba8";
        return false;
    }

    ComScope com;
    ComPtr<IWICImagingFactory> factory;
    if (!CreateWicFactory(factory, outError)) {
        return false;
    }

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    ComPtr<IWICStream> stream;
    HRESULT hr = factory->CreateStream(stream.GetAddressOf());
    if (FAILED(hr)) {
        outError = "WIC CreateStream failed";
        return false;
    }

    hr = stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE);
    if (FAILED(hr)) {
        outError = "WIC InitializeFromFilename failed for: " + path.string();
        return false;
    }

    ComPtr<IWICBitmapEncoder> encoder;
    hr = factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, encoder.GetAddressOf());
    if (FAILED(hr)) {
        outError = "WIC CreateEncoder(PNG) failed";
        return false;
    }

    hr = encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache);
    if (FAILED(hr)) {
        outError = "WIC encoder Initialize failed";
        return false;
    }

    ComPtr<IWICBitmapFrameEncode> frameEncode;
    hr = encoder->CreateNewFrame(frameEncode.GetAddressOf(), nullptr);
    if (FAILED(hr)) {
        outError = "WIC CreateNewFrame failed";
        return false;
    }

    hr = frameEncode->Initialize(nullptr);
    if (FAILED(hr)) {
        outError = "WIC frameEncode Initialize failed";
        return false;
    }

    hr = frameEncode->SetSize(width, height);
    if (FAILED(hr)) {
        outError = "WIC SetSize failed";
        return false;
    }

    // Windows WIC PNG encoder natively expects 32bppBGRA and writes standard PNG RGBA chunks.
    WICPixelFormatGUID pixelFormat = GUID_WICPixelFormat32bppBGRA;
    hr = frameEncode->SetPixelFormat(&pixelFormat);
    if (FAILED(hr) || !IsEqualGUID(pixelFormat, GUID_WICPixelFormat32bppBGRA)) {
        outError = "WIC PNG encoder rejected 32bppBGRA";
        return false;
    }

    const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint8_t> bgra(pixelCount * 4u);
    for (size_t i = 0; i < pixelCount; ++i) {
        bgra[i * 4u + 0u] = rgbaData[i * 4u + 2u]; // B
        bgra[i * 4u + 1u] = rgbaData[i * 4u + 1u]; // G
        bgra[i * 4u + 2u] = rgbaData[i * 4u + 0u]; // R
        bgra[i * 4u + 3u] = rgbaData[i * 4u + 3u]; // A
    }

    const UINT stride = width * 4u;
    hr = frameEncode->WritePixels(height, stride, static_cast<UINT>(bgra.size()), bgra.data());
    if (FAILED(hr)) {
        outError = "WIC WritePixels failed";
        return false;
    }

    hr = frameEncode->Commit();
    if (FAILED(hr)) {
        outError = "WIC frameEncode Commit failed";
        return false;
    }

    hr = encoder->Commit();
    if (FAILED(hr)) {
        outError = "WIC encoder Commit failed";
        return false;
    }
    return true;
}

bool WriteFlo(const std::filesystem::path& path, uint32_t width, uint32_t height,
              const float* vxvyData, std::string& outError) {
    if (!vxvyData || width == 0 || height == 0) {
        outError = "Invalid flow buffer for WriteFlo";
        return false;
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        outError = "Failed to open .flo file for writing: " + path.string();
        return false;
    }
    const int32_t w = static_cast<int32_t>(width);
    const int32_t h = static_cast<int32_t>(height);
    ofs.write(reinterpret_cast<const char*>(&kFloMagic), sizeof(float));
    ofs.write(reinterpret_cast<const char*>(&w), sizeof(int32_t));
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(int32_t));
    const size_t numFloats = static_cast<size_t>(width) * static_cast<size_t>(height) * 2u;
    ofs.write(reinterpret_cast<const char*>(vxvyData), static_cast<std::streamsize>(numFloats * sizeof(float)));
    if (!ofs.good()) {
        outError = "Failed writing .flo payload: " + path.string();
        return false;
    }
    return true;
}

bool ReadFlo(const std::filesystem::path& path, FlowImage& outFlow, std::string& outError) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        outError = "Failed to open .flo file: " + path.string();
        return false;
    }
    float magic = 0.0f;
    int32_t w = 0, h = 0;
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(float));
    ifs.read(reinterpret_cast<char*>(&w), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&h), sizeof(int32_t));
    if (!ifs.good() || magic != kFloMagic || w <= 0 || h <= 0) {
        outError = "Invalid .flo header in: " + path.string();
        return false;
    }
    outFlow.width  = static_cast<uint32_t>(w);
    outFlow.height = static_cast<uint32_t>(h);
    const size_t numFloats = static_cast<size_t>(w) * static_cast<size_t>(h) * 2u;
    outFlow.data.resize(numFloats);
    ifs.read(reinterpret_cast<char*>(outFlow.data.data()), static_cast<std::streamsize>(numFloats * sizeof(float)));
    if (!ifs.good()) {
        outError = "Truncated .flo payload in: " + path.string();
        return false;
    }
    return true;
}

bool CreateTextureFromRgba8(ID3D11Device* device, uint32_t width, uint32_t height,
                            const uint8_t* rgbaData, ID3D11Texture2D** outTex,
                            ID3D11ShaderResourceView** outSrv, std::string& outError) {
    D3D11_TEXTURE2D_DESC td{};
    td.Width            = width;
    td.Height           = height;
    td.MipLevels        = 1;
    td.ArraySize        = 1;
    td.Format           = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage            = D3D11_USAGE_DEFAULT;
    td.BindFlags        = D3D11_BIND_SHADER_RESOURCE;

    D3D11_SUBRESOURCE_DATA init{};
    init.pSysMem     = rgbaData;
    init.SysMemPitch = width * 4u;

    ComPtr<ID3D11Texture2D> tex;
    HRESULT hr = device->CreateTexture2D(&td, &init, tex.GetAddressOf());
    if (FAILED(hr)) {
        outError = "CreateTexture2D(RGBA8) failed";
        return false;
    }

    ComPtr<ID3D11ShaderResourceView> srv;
    hr = device->CreateShaderResourceView(tex.Get(), nullptr, srv.GetAddressOf());
    if (FAILED(hr)) {
        outError = "CreateShaderResourceView(RGBA8) failed";
        return false;
    }

    *outTex = tex.Detach();
    *outSrv = srv.Detach();
    return true;
}

bool ReadbackFlowR16G16F(ID3D11Device* device, ID3D11DeviceContext* context,
                         ID3D11Texture2D* gpuTex, FlowImage& outFlow, std::string& outError) {
    if (!gpuTex) {
        outError = "Null gpuTex in ReadbackFlowR16G16F";
        return false;
    }
    D3D11_TEXTURE2D_DESC srcDesc{};
    gpuTex->GetDesc(&srcDesc);

    D3D11_TEXTURE2D_DESC stgDesc = srcDesc;
    stgDesc.Usage          = D3D11_USAGE_STAGING;
    stgDesc.BindFlags      = 0;
    stgDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    stgDesc.MiscFlags      = 0;

    ComPtr<ID3D11Texture2D> staging;
    if (FAILED(device->CreateTexture2D(&stgDesc, nullptr, staging.GetAddressOf()))) {
        outError = "CreateTexture2D staging(R16G16F) failed";
        return false;
    }

    context->CopyResource(staging.Get(), gpuTex);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        outError = "Map staging(R16G16F) failed";
        return false;
    }

    outFlow.width  = srcDesc.Width;
    outFlow.height = srcDesc.Height;
    outFlow.data.resize(static_cast<size_t>(srcDesc.Width) * static_cast<size_t>(srcDesc.Height) * 2u);

    const uint8_t* srcBytes = static_cast<const uint8_t*>(mapped.pData);
    for (uint32_t y = 0; y < srcDesc.Height; ++y) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(srcBytes + static_cast<size_t>(y) * mapped.RowPitch);
        float* dstRow = outFlow.data.data() + static_cast<size_t>(y) * srcDesc.Width * 2u;
        for (uint32_t x = 0; x < srcDesc.Width; ++x) {
            dstRow[x * 2u + 0u] = HalfToFloat(row[x * 2u + 0u]);
            dstRow[x * 2u + 1u] = HalfToFloat(row[x * 2u + 1u]);
        }
    }

    context->Unmap(staging.Get(), 0);
    return true;
}

bool ReadbackRgba8(ID3D11Device* device, ID3D11DeviceContext* context,
                   ID3D11Texture2D* gpuTex, ImageRgba8& outImage, std::string& outError) {
    if (!gpuTex) {
        outError = "Null gpuTex in ReadbackRgba8";
        return false;
    }
    D3D11_TEXTURE2D_DESC srcDesc{};
    gpuTex->GetDesc(&srcDesc);

    D3D11_TEXTURE2D_DESC stgDesc = srcDesc;
    stgDesc.Usage          = D3D11_USAGE_STAGING;
    stgDesc.BindFlags      = 0;
    stgDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    stgDesc.MiscFlags      = 0;

    ComPtr<ID3D11Texture2D> staging;
    if (FAILED(device->CreateTexture2D(&stgDesc, nullptr, staging.GetAddressOf()))) {
        outError = "CreateTexture2D staging(RGBA8) failed";
        return false;
    }

    context->CopyResource(staging.Get(), gpuTex);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        outError = "Map staging(RGBA8) failed";
        return false;
    }

    outImage.width  = srcDesc.Width;
    outImage.height = srcDesc.Height;
    outImage.pixels.resize(static_cast<size_t>(srcDesc.Width) * static_cast<size_t>(srcDesc.Height) * 4u);

    const uint8_t* srcBytes = static_cast<const uint8_t*>(mapped.pData);
    for (uint32_t y = 0; y < srcDesc.Height; ++y) {
        std::memcpy(outImage.pixels.data() + static_cast<size_t>(y) * srcDesc.Width * 4u,
                    srcBytes + static_cast<size_t>(y) * mapped.RowPitch,
                    static_cast<size_t>(srcDesc.Width) * 4u);
    }

    context->Unmap(staging.Get(), 0);
    return true;
}

bool CreateD3D11Device(ID3D11Device** outDevice, ID3D11DeviceContext** outContext,
                       std::string& outGpuName, std::string& outError) {
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())))) {
        outError = "CreateDXGIFactory1 failed";
        return false;
    }

    ComPtr<IDXGIAdapter1> bestAdapter;
    DXGI_ADAPTER_DESC1 bestDesc{};
    SIZE_T bestVram = 0;

    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        if (factory->EnumAdapters1(i, adapter.GetAddressOf()) == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) {
            continue;
        }
        if (!bestAdapter || desc.DedicatedVideoMemory > bestVram) {
            bestAdapter = adapter;
            bestDesc    = desc;
            bestVram    = desc.DedicatedVideoMemory;
        }
    }

    if (!bestAdapter) {
        outError = "No hardware DXGI adapter found";
        return false;
    }

    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    D3D_FEATURE_LEVEL achieved{};
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;

    HRESULT hr = D3D11CreateDevice(bestAdapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                                   0, levels, static_cast<UINT>(std::size(levels)),
                                   D3D11_SDK_VERSION, dev.GetAddressOf(), &achieved, ctx.GetAddressOf());
    if (FAILED(hr)) {
        outError = "D3D11CreateDevice failed";
        return false;
    }

    int len = WideCharToMultiByte(CP_UTF8, 0, bestDesc.Description, -1, nullptr, 0, nullptr, nullptr);
    outGpuName.clear();
    if (len > 1) {
        outGpuName.resize(static_cast<size_t>(len - 1));
        WideCharToMultiByte(CP_UTF8, 0, bestDesc.Description, -1, outGpuName.data(), len, nullptr, nullptr);
    }

    *outDevice  = dev.Detach();
    *outContext = ctx.Detach();
    return true;
}

std::string JsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

} // namespace laminar::io
