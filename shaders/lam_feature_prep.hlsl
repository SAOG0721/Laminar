// SPDX-License-Identifier: MPL-2.0
#include "lam_common.hlsli"

// ============================================================================
// Shared Stage 1: L0 History Snapshot, Feature Pyramid Generation &
// 1-Frame Instantaneous SCD + Whole-Frame Duplicate Detection
// ============================================================================

cbuffer PrepConstants : register(b0) {
    uint2  g_dstDims;
    uint2  g_srcDims;       // active source dims in Downsample; full L0 dims in ScdAccumulate
    float2 g_invSrcTexDims; // 1.0 / actual texture dims (supports aliased L1 inside outAuxPacket!)
    uint   g_transfer;
    float  g_sdrWhiteNits;
    uint   g_frameIndex;
    uint   g_forceReset;
    uint   g_hasPrev2;
    uint   g_writeCensus;   // 1 to emit 32-bit Ternary Census (0 skips unused L1 census)
};

SamplerState g_linearClamp : register(s0);

// ----------------------------------------------------------------------------
// Pass 1.0: CS_SnapshotHistL0
// Archives previous frame's StaticUIMask (from outAuxPacket.b) and frame t-2's
// luma (from featColorL0[curC].r before CS_PrepL0 overwrites it) into a single
// compact R8G8_UNORM history texture (-14.06 MB VRAM @ 1440p!).
// ----------------------------------------------------------------------------
Texture2D<float4>   g_prevAuxPacket : register(t0);
Texture2D<float4>   g_prev2ColorL0  : register(t1);
RWTexture2D<float2> g_outHistL0     : register(u0);

[numthreads(16, 16, 1)]
void CS_SnapshotHistL0(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dstDims.x || dtid.y >= g_dstDims.y) {
        return;
    }
    int3 p3 = int3(dtid.xy, 0);
    float prevUi = g_prevAuxPacket.Load(p3).b;
    float prev2Y = (g_hasPrev2 != 0u) ? g_prev2ColorL0.Load(p3).r : 0.0f;
    g_outHistL0[dtid.xy] = float2(prevUi, prev2Y);
}

// ----------------------------------------------------------------------------
// Pass 1A: CS_PrepL0
// Converts input color texture into YCoCg+EdgeMag (R8G8B8A8_UNORM).
// ----------------------------------------------------------------------------
Texture2D<float4>   g_inputColor    : register(t0);
RWTexture2D<float4> g_outFeatureCol : register(u0);

groupshared float3 s_prepYcc[18][18];

[numthreads(16, 16, 1)]
void CS_PrepL0(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    int2 tileOrigin = int2(gid.xy) * 16 - int2(1, 1);
    int2 maxCoord   = int2(g_dstDims) - int2(1, 1);

    [unroll]
    for (uint i = 0u; i < 2u; ++i) {
        uint idx = gidx + i * 256u;
        if (idx < 324u) {
            uint ty = idx / 18u;
            uint tx = idx - ty * 18u;
            int2 sp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), maxCoord);
            float3 rgb = PerceptualCompressRGB(g_inputColor.Load(int3(sp, 0)).rgb, g_transfer, g_sdrWhiteNits);
            s_prepYcc[ty][tx] = RgbToYCoCg(rgb);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 p = gid.xy * 16u + gtid.xy;
    if (p.x >= g_dstDims.x || p.y >= g_dstDims.y) {
        return;
    }

    int lx = int(gtid.x) + 1;
    int ly = int(gtid.y) + 1;
    float3 center = s_prepYcc[ly][lx];

    float gxY = (s_prepYcc[ly - 1][lx + 1].x + 2.0f * s_prepYcc[ly][lx + 1].x + s_prepYcc[ly + 1][lx + 1].x)
              - (s_prepYcc[ly - 1][lx - 1].x + 2.0f * s_prepYcc[ly][lx - 1].x + s_prepYcc[ly + 1][lx - 1].x);
    float gyY = (s_prepYcc[ly + 1][lx - 1].x + 2.0f * s_prepYcc[ly + 1][lx].x + s_prepYcc[ly + 1][lx + 1].x)
              - (s_prepYcc[ly - 1][lx - 1].x + 2.0f * s_prepYcc[ly - 1][lx].x + s_prepYcc[ly - 1][lx + 1].x);

    float2 dCo = float2(s_prepYcc[ly][lx + 1].y - s_prepYcc[ly][lx - 1].y,
                        s_prepYcc[ly + 1][lx].y - s_prepYcc[ly - 1][lx].y);
    float2 dCg = float2(s_prepYcc[ly][lx + 1].z - s_prepYcc[ly][lx - 1].z,
                        s_prepYcc[ly + 1][lx].z - s_prepYcc[ly - 1][lx].z);

    float edgeMag = saturate(0.35f * length(float2(gxY, gyY)) + 0.55f * (length(dCo) + length(dCg)));

    g_outFeatureCol[p] = float4(center, edgeMag);
}

// ----------------------------------------------------------------------------
// Pass 1B: CS_DownsampleAntialiased
// Anti-aliased 4-tap bilinear (13-tap Tent/Binomial footprint) pyramid downsample
// + optional fresh 16-tap Ternary Census computation at the target pyramid level.
// Supports active subrect clamping (g_srcDims inside larger g_invSrcTexDims).
// ----------------------------------------------------------------------------
Texture2D<float4> g_srcFeatureCol : register(t0);
RWTexture2D<uint> g_outCensus     : register(u1);

groupshared float3 s_downYcc[22][22];

float3 SampleAntialiasedParent(int2 dstCoord) {
    float2 srcCenter = (float2(dstCoord) + 0.5f) * (float2(g_srcDims) / float2(g_dstDims));
    float2 minP = float2(0.5f, 0.5f);
    float2 maxP = float2(g_srcDims) - float2(0.5f, 0.5f);

    float3 c0 = g_srcFeatureCol.SampleLevel(g_linearClamp, clamp(srcCenter + float2(-0.5f, -0.5f), minP, maxP) * g_invSrcTexDims, 0.0f).rgb;
    float3 c1 = g_srcFeatureCol.SampleLevel(g_linearClamp, clamp(srcCenter + float2( 0.5f, -0.5f), minP, maxP) * g_invSrcTexDims, 0.0f).rgb;
    float3 c2 = g_srcFeatureCol.SampleLevel(g_linearClamp, clamp(srcCenter + float2(-0.5f,  0.5f), minP, maxP) * g_invSrcTexDims, 0.0f).rgb;
    float3 c3 = g_srcFeatureCol.SampleLevel(g_linearClamp, clamp(srcCenter + float2( 0.5f,  0.5f), minP, maxP) * g_invSrcTexDims, 0.0f).rgb;
    return 0.25f * (c0 + c1 + c2 + c3);
}

[numthreads(16, 16, 1)]
void CS_DownsampleAntialiased(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    int2 tileOrigin = int2(gid.xy) * 16 - int2(3, 3);
    int2 maxCoord   = int2(g_dstDims) - int2(1, 1);

    [unroll]
    for (uint i = 0u; i < 2u; ++i) {
        uint idx = gidx + i * 256u;
        if (idx < 484u) {
            uint ty = idx / 22u;
            uint tx = idx - ty * 22u;
            int2 dp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), maxCoord);
            s_downYcc[ty][tx] = SampleAntialiasedParent(dp);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 p = gid.xy * 16u + gtid.xy;
    if (p.x >= g_dstDims.x || p.y >= g_dstDims.y) {
        return;
    }

    int lx = int(gtid.x) + 3;
    int ly = int(gtid.y) + 3;
    float3 center = s_downYcc[ly][lx];

    float gxY = (s_downYcc[ly - 1][lx + 1].x + 2.0f * s_downYcc[ly][lx + 1].x + s_downYcc[ly + 1][lx + 1].x)
              - (s_downYcc[ly - 1][lx - 1].x + 2.0f * s_downYcc[ly][lx - 1].x + s_downYcc[ly + 1][lx - 1].x);
    float gyY = (s_downYcc[ly + 1][lx - 1].x + 2.0f * s_downYcc[ly + 1][lx].x + s_downYcc[ly + 1][lx + 1].x)
              - (s_downYcc[ly - 1][lx - 1].x + 2.0f * s_downYcc[ly - 1][lx].x + s_downYcc[ly - 1][lx + 1].x);
    float2 dCo = float2(s_downYcc[ly][lx + 1].y - s_downYcc[ly][lx - 1].y,
                        s_downYcc[ly + 1][lx].y - s_downYcc[ly - 1][lx].y);
    float2 dCg = float2(s_downYcc[ly][lx + 1].z - s_downYcc[ly][lx - 1].z,
                        s_downYcc[ly + 1][lx].z - s_downYcc[ly - 1][lx].z);
    float edgeMag = saturate(0.35f * length(float2(gxY, gyY)) + 0.55f * (length(dCo) + length(dCg)));

    g_outFeatureCol[p] = float4(center, edgeMag);

    if (g_writeCensus != 0u) {
        float tau = max(0.010f, 0.015f * center.x);
        uint census = 0u;
        [unroll]
        for (uint k = 0u; k < 16u; ++k) {
            int2 off = kCensusOffsets[k];
            float ny = s_downYcc[ly + off.y][lx + off.x].x;
            census |= (EncodeTernaryBit2(ny, center.x, tau) << (k * 2u));
        }
        g_outCensus[p] = census;
    }
}

// ----------------------------------------------------------------------------
// Pass 1C: CS_ScdAccumulate
// Accumulates 4x4-tile luma/chroma histograms + coarse Census structural change
// + unblurred full-res L0 3-frame flicker oscillation + whole-frame duplicate stats.
// ----------------------------------------------------------------------------
Texture2D<float4>           g_currCoarseCol    : register(t0);
Texture2D<uint>             g_currCoarseCensus : register(t1);
Texture2D<float4>           g_prevCoarseCol    : register(t2);
Texture2D<uint>             g_prevCoarseCensus : register(t3);
Texture2D<float4>           g_currL0Col        : register(t4);
Texture2D<float4>           g_prevL0Col        : register(t5);
Texture2D<float2>           g_histL0           : register(t6); // .r = prevUi, .g = prev2Y
StructuredBuffer<FrameMeta> g_prevFrameMeta    : register(t7);

RWStructuredBuffer<uint>    g_scdAccum         : register(u0);

groupshared uint s_grpCensusSum;
groupshared uint s_grpTexCensusSum;
groupshared uint s_grpTexCount;
groupshared uint s_grpPixelCount;
groupshared uint s_grpDiffSum;
groupshared uint s_grpFlickerSum;
groupshared uint s_grpMaxDiff;
groupshared uint s_grpL0DiffSum;

[numthreads(16, 16, 1)]
void CS_ScdAccumulate(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    if (gidx == 0u) {
        s_grpCensusSum    = 0u;
        s_grpTexCensusSum = 0u;
        s_grpTexCount     = 0u;
        s_grpPixelCount   = 0u;
        s_grpDiffSum      = 0u;
        s_grpFlickerSum   = 0u;
        s_grpMaxDiff      = 0u;
        s_grpL0DiffSum    = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x < g_dstDims.x && dtid.y < g_dstDims.y) {
        int3 p3 = int3(dtid.xy, 0);
        float4 cCurr = g_currCoarseCol.Load(p3);
        float4 cPrev = g_prevCoarseCol.Load(p3);
        uint   cenC  = g_currCoarseCensus.Load(p3);
        uint   cenP  = g_prevCoarseCensus.Load(p3);

        uint tileX = min(3u, (dtid.x * 4u) / max(g_dstDims.x, 1u));
        uint tileY = min(3u, (dtid.y * 4u) / max(g_dstDims.y, 1u));
        uint tile  = tileY * 4u + tileX;

        uint yBinC = min(15u, uint(cCurr.x * 16.0f));
        uint yBinP = min(15u, uint(cPrev.x * 16.0f));
        InterlockedAdd(g_scdAccum[0u   + tile * 16u + yBinC], 1u);
        InterlockedAdd(g_scdAccum[256u + tile * 16u + yBinP], 1u);

        uint coBinC = min(3u, uint(cCurr.y * 4.0f));
        uint cgBinC = min(3u, uint(cCurr.z * 4.0f));
        uint coBinP = min(3u, uint(cPrev.y * 4.0f));
        uint cgBinP = min(3u, uint(cPrev.z * 4.0f));
        InterlockedAdd(g_scdAccum[512u + tile * 8u + coBinC],      1u);
        InterlockedAdd(g_scdAccum[512u + tile * 8u + 4u + cgBinC], 1u);
        InterlockedAdd(g_scdAccum[640u + tile * 8u + coBinP],      1u);
        InterlockedAdd(g_scdAccum[640u + tile * 8u + 4u + cgBinP], 1u);

        uint ham = countbits(cenC ^ cenP);
        InterlockedAdd(s_grpCensusSum, ham);
        InterlockedAdd(s_grpPixelCount, 1u);

        if (max(cCurr.w, cPrev.w) > 0.035f) {
            InterlockedAdd(s_grpTexCensusSum, ham);
            InterlockedAdd(s_grpTexCount, 1u);
        }

        float d1Coarse = ColorDiffYCoCg(cCurr.rgb, cPrev.rgb);
        uint  d1Q      = uint(saturate(d1Coarse) * 1024.0f);
        InterlockedAdd(s_grpDiffSum, d1Q);
        InterlockedMax(s_grpMaxDiff, d1Q);

        // Full-res L0 3-frame luma oscillation probe + L0 max/mean diff for exact duplicate detection.
        bool  prev2Valid = (g_hasPrev2 != 0u) && (g_prevFrameMeta[0].sceneCutFlag == 0u);
        float flick   = 0.0f;
        float l0Diff  = 0.0f;
        float l0MaxD  = 0.0f;
        if (g_srcDims.x > 0u && g_srcDims.y > 0u) {
            int2 maxL0 = int2(g_srcDims) - int2(1, 1);
            int2 base0 = int2((dtid.x * g_srcDims.x + g_dstDims.x / 2u) / max(g_dstDims.x, 1u),
                              (dtid.y * g_srcDims.y + g_dstDims.y / 2u) / max(g_dstDims.y, 1u));
            float sumOsc = 0.0f;
            float sumL0  = 0.0f;
            [unroll]
            for (int oy = 0; oy <= 1; ++oy) {
                [unroll]
                for (int ox = 0; ox <= 1; ++ox) {
                    int2 q0 = clamp(base0 + int2(ox, oy), int2(0, 0), maxL0);
                    float3 fC  = g_currL0Col.Load(int3(q0, 0)).rgb;
                    float3 fP1 = g_prevL0Col.Load(int3(q0, 0)).rgb;
                    float  dCol = ColorDiffYCoCg(fC, fP1);
                    sumL0 += dCol;
                    l0MaxD = max(l0MaxD, dCol);
                    if (prev2Valid) {
                        float fP2Y = g_histL0.Load(int3(q0, 0)).g;
                        float d1Y  = abs(fC.x - fP1.x);
                        float d2Y  = abs(fC.x - fP2Y);
                        if (d1Y > 0.004f && d2Y < d1Y * 0.55f) {
                            sumOsc += 1.25f * saturate(d1Y - d2Y);
                        }
                    }
                }
            }
            flick  = 0.25f * sumOsc;
            l0Diff = 0.25f * sumL0;
        }
        InterlockedAdd(s_grpFlickerSum, uint(saturate(flick) * 1024.0f));
        InterlockedAdd(s_grpL0DiffSum,  uint(saturate(l0Diff) * 1024.0f));
        InterlockedMax(s_grpMaxDiff,    uint(saturate(l0MaxD) * 1024.0f));
    }

    GroupMemoryBarrierWithGroupSync();

    if (gidx == 0u) {
        InterlockedAdd(g_scdAccum[768u], s_grpCensusSum);
        InterlockedAdd(g_scdAccum[769u], s_grpPixelCount);
        InterlockedAdd(g_scdAccum[770u], s_grpDiffSum);
        InterlockedAdd(g_scdAccum[771u], s_grpFlickerSum);
        InterlockedAdd(g_scdAccum[772u], s_grpTexCount);
        InterlockedAdd(g_scdAccum[773u], s_grpTexCensusSum);
        InterlockedMax(g_scdAccum[774u], s_grpMaxDiff);
        InterlockedAdd(g_scdAccum[775u], s_grpL0DiffSum);
    }
}

// ----------------------------------------------------------------------------
// Pass 1D: CS_ScdResolve
// Dual-factor 1-frame instantaneous scene cut detector + whole-frame duplicate
// detector + temporal EMA stabilization of flickerFloor across Halton periods.
// Stores: [0] = current FrameMeta, [1] = previous FrameMeta, [2] = dupInfo.
// ----------------------------------------------------------------------------
StructuredBuffer<uint>        g_scdAccumIn : register(t0);
RWStructuredBuffer<FrameMeta> g_frameMeta  : register(u0);

[numthreads(1, 1, 1)]
void CS_ScdResolve() {
    uint totalPixels = max(g_scdAccumIn[769u], 1u);

    FrameMeta prevMeta = g_frameMeta[0];
    if (g_frameIndex == 0u || g_forceReset != 0u) {
        prevMeta.sceneCutFlag = 1u;
        prevMeta.scdScore     = 1.0f;
        prevMeta.globalMvX    = 0.0f;
        prevMeta.globalMvY    = 0.0f;
        prevMeta.flickerFloor = 0.0015f;
    }
    g_frameMeta[1] = prevMeta;

    float lumaDivSum   = 0.0f;
    float chromaDivSum = 0.0f;
    uint  validTiles   = 0u;

    [loop]
    for (uint tile = 0u; tile < 16u; ++tile) {
        float tileTotalC = 0.0f;
        float tileTotalP = 0.0f;
        [unroll]
        for (uint b = 0u; b < 16u; ++b) {
            tileTotalC += float(g_scdAccumIn[0u   + tile * 16u + b]);
            tileTotalP += float(g_scdAccumIn[256u + tile * 16u + b]);
        }
        if (tileTotalC < 1.0f || tileTotalP < 1.0f) {
            continue;
        }
        validTiles++;

        float invC = 1.0f / tileTotalC;
        float invP = 1.0f / tileTotalP;

        float bestShiftL1 = 2.0f;
        [unroll]
        for (int shift = -1; shift <= 1; ++shift) {
            float l1 = 0.0f;
            [unroll]
            for (int b = 0; b < 16; ++b) {
                int pb = clamp(b + shift, 0, 15);
                float hc = float(g_scdAccumIn[0u   + tile * 16u + uint(b)])  * invC;
                float hp = float(g_scdAccumIn[256u + tile * 16u + uint(pb)]) * invP;
                l1 += abs(hc - hp);
            }
            bestShiftL1 = min(bestShiftL1, 0.5f * l1);
        }
        lumaDivSum += bestShiftL1;

        float cL1 = 0.0f;
        [unroll]
        for (uint cb = 0u; cb < 8u; ++cb) {
            float hc = float(g_scdAccumIn[512u + tile * 8u + cb]) * invC;
            float hp = float(g_scdAccumIn[640u + tile * 8u + cb]) * invP;
            cL1 += abs(hc - hp);
        }
        chromaDivSum += 0.25f * cL1;
    }

    float invTiles  = 1.0f / max(float(validTiles), 1.0f);
    float lumaDiv   = lumaDivSum * invTiles;
    float chromaDiv = chromaDivSum * invTiles;
    float histScore = saturate(0.65f * lumaDiv + 0.35f * chromaDiv);

    float avgCensusAll = float(g_scdAccumIn[768u]) / (float(totalPixels) * 32.0f);
    uint  texCount     = g_scdAccumIn[772u];
    float avgCensusTex = (texCount > 16u)
        ? (float(g_scdAccumIn[773u]) / (float(texCount) * 32.0f))
        : avgCensusAll;
    float structScore = max(avgCensusAll, avgCensusTex);

    float avgDiff    = float(g_scdAccumIn[770u]) / (float(totalPixels) * 1024.0f);
    float avgFlicker = float(g_scdAccumIn[771u]) / (float(totalPixels) * 1024.0f);
    float maxDiff    = float(g_scdAccumIn[774u]) / 1024.0f;
    float avgL0Diff  = float(g_scdAccumIn[775u]) / (float(totalPixels) * 1024.0f);

    float scdScore = saturate(0.55f * histScore + 0.45f * saturate(structScore * 2.0f));

    bool isCut = (g_forceReset != 0u) || (g_frameIndex == 0u);
    if (!isCut) {
        bool dualFactorCut   = (histScore > 0.35f) && (structScore > 0.22f) && (avgDiff > 0.06f);
        bool majorPaletteCut = (histScore > 0.56f) && (avgDiff > 0.14f);
        isCut = dualFactorCut || majorPaletteCut || (scdScore > 0.55f && avgDiff > 0.08f);
    }

    // Exact whole-frame duplicate detection (bit-identical or <= 1/255 quantization noise across ENTIRE frame).
    // Checking maxDiff < 0.008 ensures even a tiny moving sprite never triggers false duplicate lock!
    bool isDup = (!isCut) && (avgDiff < 0.0005f) && (avgL0Diff < 0.0006f) && (maxDiff < 0.008f) && (avgCensusAll < 0.0008f);

    // Gate flickerFloor by macroscopic coarse stationarity (stops fast periodic scrolling textures
    // such as S4 night building windows from triggering wagon-wheel false flicker!).
    float macroStatic = 1.0f - smoothstep(0.18f, 0.28f, scdScore);
    float curFlick    = avgFlicker * macroStatic;

    // Smooth flickerFloor across Halton period-2/period-3 transitions on active stationary frames.
    float effFlick = curFlick;
    if (!isCut && !isDup && prevMeta.sceneCutFlag == 0u && avgL0Diff > 0.010f) {
        effFlick = max(curFlick, 0.72f * prevMeta.flickerFloor * macroStatic);
    }

    FrameMeta meta;
    meta.sceneCutFlag = isCut ? 1u : 0u;
    meta.scdScore     = (g_frameIndex == 0u || g_forceReset != 0u) ? 1.0f : scdScore;
    meta.globalMvX    = 0.0f;
    meta.globalMvY    = 0.0f;
    meta.flickerFloor = (isCut || isDup) ? 0.0015f : clamp(effFlick, 0.0015f, 0.12f);
    g_frameMeta[0]    = meta;

    FrameMeta dupInfo;
    dupInfo.sceneCutFlag = isDup ? 1u : 0u;
    dupInfo.scdScore     = avgL0Diff;
    dupInfo.globalMvX    = maxDiff;
    dupInfo.globalMvY    = avgDiff;
    dupInfo.flickerFloor = avgFlicker;
    g_frameMeta[2]       = dupInfo;
}
