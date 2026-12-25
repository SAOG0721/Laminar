// SPDX-License-Identifier: MPL-2.0
#ifndef LAMINAR_COMMON_HLSLI
#define LAMINAR_COMMON_HLSLI

// Shared GPU metadata struct (must match C++ laminar::FrameMeta byte-for-byte).
// FrameMetaBuffer has 3 GPU elements:
//   [0] = current frame FrameMeta (public readback)
//   [1] = previous frame FrameMeta (GPU-side cut+1 prev2 invalidation & flicker EMA)
//   [2] = internal flags: sceneCutFlag = isDuplicateFrame (1 on whole-frame duplicate),
//                         scdScore     = avgDiffL0
struct FrameMeta {
    uint  sceneCutFlag;
    float scdScore;
    float globalMvX;
    float globalMvY;
    float flickerFloor;
};

// Flicker floor dead-zone helper: normal scenes (flickerFloor ~0.0015-0.004) produce 0.0,
// while periodic TAA shimmer scenes (flickerFloor ~0.025-0.12) retain full stabilization.
float EffectiveFlickerFloor(float rawFlicker) {
    return max(0.0f, rawFlicker - 0.006f);
}

// Perceptual compression for SDR / Linear scRGB HDR / PQ HDR10 into [0, 1].
float3 PerceptualCompressRGB(float3 rgb, uint transfer, float sdrWhiteNits) {
    if (transfer == 1u) {
        // Linear scRGB HDR (1.0 == 80 nits): normalize to SDR white then log-compress.
        float scale = 80.0f / max(sdrWhiteNits, 1.0f);
        float3 c = max(rgb * scale, 0.0f);
        // Maps [0, 16x SDR white] smoothly into [0, 1] while keeping dark/midtone detail.
        return saturate(log2(1.0f + c * 1.5f) * (1.0f / log2(25.0f)));
    }
    // SDR gamma (0) or PQ HDR10 (2): already perceptually shaped in [0, 1].
    return saturate(rgb);
}

// Fast lossless-range YCoCg encoding in [0, 1]^3.
float3 RgbToYCoCg(float3 rgb) {
    float y  = 0.25f * rgb.r + 0.50f * rgb.g + 0.25f * rgb.b;
    float co = 0.50f * (rgb.r - rgb.b) + 0.5f;
    float cg = 0.50f * rgb.g - 0.25f * rgb.r - 0.25f * rgb.b + 0.5f;
    return float3(saturate(y), saturate(co), saturate(cg));
}

// Weighted YCoCg color L1 difference (strong chroma weight handles iso-luminant edges & UI).
float ColorDiffYCoCg(float3 a, float3 b) {
    float3 d = abs(a - b);
    return d.x + 0.85f * (d.y + d.z);
}

// 16-tap symmetric sparse offsets within a 7x7 window for 32-bit Ternary Census.
static const int2 kCensusOffsets[16] = {
    int2(-1, -1), int2( 0, -1), int2( 1, -1), int2(-1,  0),
    int2( 1,  0), int2(-1,  1), int2( 0,  1), int2( 1,  1),
    int2( 0, -3), int2( 2, -2), int2( 3,  0), int2( 2,  2),
    int2( 0,  3), int2(-2,  2), int2(-3,  0), int2(-2, -2)
};

// Thermometer-encode ternary comparison into 2 bits:
//   -1 (neighbor < center - tau) -> 00 (0u)
//    0 (|diff| <= tau)           -> 01 (1u)
//   +1 (neighbor > center + tau) -> 11 (3u)
// Under this encoding, countbits(a ^ b) equals the exact ternary L1 distance in [0, 32]!
uint EncodeTernaryBit2(float neighborY, float centerY, float tau) {
    float diff = neighborY - centerY;
    uint gt = (diff >  tau) ? 3u : 1u;
    return    (diff < -tau) ? 0u : gt;
}

float CensusDistanceNorm(uint a, uint b) {
    return float(countbits(a ^ b)) * (1.0f / 32.0f);
}

// Convert integer or fractional pixel coordinates (top-left pixel center = 0.0) to UV.
float2 PixelToUv(float2 p, float2 invDims) {
    return (p + 0.5f) * invDims;
}

bool IsInsideBounds(float2 p, float2 dims) {
    return (p.x >= -0.5f) && (p.y >= -0.5f) && (p.x <= dims.x - 0.5f) && (p.y <= dims.y - 0.5f);
}

float2 SanitizeFlow(float2 v) {
    uint ux = asuint(v.x) & 0x7F800000u;
    uint uy = asuint(v.y) & 0x7F800000u;
    bool valid = (ux != 0x7F800000u) && (uy != 0x7F800000u);
    return valid ? clamp(v, float2(-512.0f, -512.0f), float2(512.0f, 512.0f)) : float2(0.0f, 0.0f);
}

// Closed-form 2x2 structure tensor eigenvalues (lambda1 >= lambda2 >= 0) and aperture reliability.
void StructureTensorAperture(float jxx, float jyy, float jxy, out float lambda1, out float lambda2, out float apertureScore) {
    float trace = jxx + jyy;
    float diff  = jxx - jyy;
    float disc  = sqrt(max(0.0f, diff * diff + 4.0f * jxy * jxy));
    lambda1 = 0.5f * (trace + disc);
    lambda2 = max(0.0f, 0.5f * (trace - disc));

    float edgeRel   = saturate(lambda1 / (lambda1 + 0.0010f));
    // Include anisotropy ratio term (0.08*lambda1) so high-contrast 1D periodic stripes (lambda1>>lambda2)
    // are not misclassified as 2D corners by tiny tangential noise/tilt, while true 2D corners stay >=0.75!
    float cornerRel = saturate(lambda2 / (lambda2 + 0.00025f + 0.08f * lambda1));
    apertureScore   = 0.30f * edgeRel + 0.70f * cornerRel;
}

// Helper for 2D parabolic sub-pixel offset given 3-tap costs (cNeg, cZero, cPos).
float ParabolicOffset1D(float cNeg, float cZero, float cPos) {
    float denom = cNeg - 2.0f * cZero + cPos;
    if (denom <= 1e-6f) {
        return 0.0f;
    }
    return clamp(0.5f * (cNeg - cPos) / denom, -0.5f, 0.5f);
}

#endif // LAMINAR_COMMON_HLSLI
