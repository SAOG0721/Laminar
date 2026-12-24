// SPDX-License-Identifier: MPL-2.0
// Procedural GPU textured moving frame generator for pure GPU --bench mode.

cbuffer BenchGenConstants : register(b0) {
    uint2 g_dims;
    uint  g_frameIndex;
    uint  g_pad0;
};

RWTexture2D<float4> g_outFrame : register(u0);

float Hash21(float2 p) {
    p = frac(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return frac(p.x * p.y);
}

float ValueNoise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = Hash21(i);
    float b = Hash21(i + float2(1.0f, 0.0f));
    float c = Hash21(i + float2(0.0f, 1.0f));
    float d = Hash21(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

[numthreads(16, 16, 1)]
void CS_BenchGenerateFrame(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dims.x || dtid.y >= g_dims.y) {
        return;
    }

    float2 p = float2(dtid.xy);
    float  t = float(g_frameIndex);

    // Background panning right by +6.25 px/frame, down by +1.5 px/frame.
    float2 bgPos = p - float2(6.25f * t, 1.5f * t);
    float  n1 = ValueNoise(bgPos * 0.04f);
    float  n2 = ValueNoise(bgPos * 0.12f);
    float  n3 = ValueNoise(bgPos * 0.30f);
    float  grid = step(0.92f, frac(bgPos.x * 0.015625f)) + step(0.92f, frac(bgPos.y * 0.015625f));
    float3 col = float3(
        0.22f + 0.48f * n1 + 0.22f * n2 + 0.08f * n3,
        0.26f + 0.35f * n2 + 0.28f * sin(bgPos.x * 0.02f) * 0.5f + 0.14f,
        0.30f + 0.42f * n1 - 0.18f * n3 + 0.18f * cos(bgPos.y * 0.025f) * 0.5f
    );
    col = saturate(col + 0.18f * saturate(grid));

    // Moving foreground thin textured bar moving opposite (-14 px/frame).
    float barCenterX = fmod(float(g_dims.x) * 0.75f - 14.0f * t + 4096.0f * float(g_dims.x), float(g_dims.x));
    if (abs(p.x - barCenterX) < 12.0f && p.y > float(g_dims.y) * 0.2f && p.y < float(g_dims.y) * 0.8f) {
        float2 fgP = p - float2(barCenterX, 0.0f);
        float fn = ValueNoise(fgP * 0.35f);
        col = float3(0.85f * fn + 0.15f, 0.25f + 0.45f * fn, 0.18f + 0.25f * fn);
    }

    // Crisp static HUD panel in top-left corner + center crosshair.
    if (dtid.x >= 24u && dtid.x < 180u && dtid.y >= 24u && dtid.y < 84u) {
        bool border = (dtid.x < 28u || dtid.x >= 176u || dtid.y < 28u || dtid.y >= 80u);
        col = border ? float3(0.95f, 0.95f, 0.95f) : float3(0.12f, 0.16f, 0.22f);
    }
    uint2 center = g_dims / 2u;
    if ((abs(int(dtid.x) - int(center.x)) <= 1 && abs(int(dtid.y) - int(center.y)) <= 10) ||
        (abs(int(dtid.y) - int(center.y)) <= 1 && abs(int(dtid.x) - int(center.x)) <= 10)) {
        col = float3(0.1f, 0.98f, 0.2f);
    }

    g_outFrame[dtid.xy] = float4(saturate(col), 1.0f);
}
