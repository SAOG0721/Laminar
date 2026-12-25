// SPDX-License-Identifier: MPL-2.0
#include "lam_common.hlsli"

// ============================================================================
// Variant A: Laminar-DIS++ (Coarse Census + Hierarchical Inverse-Compositional
// Gauss-Newton + Forward-Backward Consistency + Background-Biased Hole Fill)
// ============================================================================

cbuffer DisConstants : register(b0) {
    uint2  g_dims;
    float2 g_invDims;
    uint2  g_parentDims;
    float2 g_parentScale; // float2(g_dims) / float2(g_parentDims)
    uint   g_numIters;
    uint   g_sameLevelInit;
    uint   g_useTemporal;
    uint   g_enableThinSeed;
    uint   g_hasForward;
    uint   g_levelIndex;
    float  g_zeroBias;
    uint   g_hasPrev2;
};

SamplerState g_linearClamp : register(s0);

Texture2D<float4>           g_tmplCol      : register(t0);
Texture2D<uint>             g_tmplCensus   : register(t1);
Texture2D<float4>           g_targCol      : register(t2);
Texture2D<uint>             g_targCensus   : register(t3);
Texture2D<float2>           g_parentFlow   : register(t4);
Texture2D<float2>           g_temporalFlow : register(t5);
StructuredBuffer<FrameMeta> g_frameMeta    : register(t6);
Texture2D<float4>           g_prev2Col     : register(t7);

RWTexture2D<float2>         g_outFlow      : register(u0);
RWTexture2D<float4>         g_outAux       : register(u1);

// Continuous sub-pixel 3x3 Ternary Census + hardware-TMU symmetric half-fractional bilinear YCoCg + Edge cost.
// Evaluates T(q-h) and S(q+v-h) with h = 0.5*(v-round(v)) via hardware bilinear filtering so both sides
// share the exact same bilinear MTF with zero software-bilinear ALU or LDS overhead!
float EvalDisSeedCost(int2 p, float2 v) {
    float2 fp         = float2(p) + v;
    float  oobPenalty = IsInsideBounds(fp, float2(g_dims)) ? 0.0f : 0.25f;

    float2 h  = 0.5f * (v - round(v));
    float2 vT = -h;
    float2 vS = v - h;

    float4 centerT   = g_tmplCol.SampleLevel(g_linearClamp, PixelToUv(float2(p) + vT, g_invDims), 0.0f);
    float4 scCenter  = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p) + vS, g_invDims), 0.0f);
    float  tauT      = max(0.010f, 0.015f * centerT.x);
    float  tauS      = max(0.010f, 0.015f * scCenter.x);

    float  colEdgSum = 2.0f * (ColorDiffYCoCg(centerT.rgb, scCenter.rgb) + 0.14f * abs(centerT.w - scCenter.w));
    float  wSum      = 2.0f;
    float  cenSum    = 0.0f;
    float  cenWSum   = 0.0f;
    [loop]
    for (int dy = -1; dy <= 1; ++dy) {
        [loop]
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float2 qf = float2(p + int2(dx, dy));
            float4 tc = g_tmplCol.SampleLevel(g_linearClamp, PixelToUv(qf + vT, g_invDims), 0.0f);
            float4 sc = g_targCol.SampleLevel(g_linearClamp, PixelToUv(qf + vS, g_invDims), 0.0f);

            float w    = exp(-ColorDiffYCoCg(centerT.rgb, tc.rgb) * 11.0f);
            float colD = ColorDiffYCoCg(tc.rgb, sc.rgb);
            float edgD = abs(tc.w - sc.w);
            colEdgSum += w * (colD + 0.14f * edgD);
            wSum      += w;

            // Floor structural Census weight at 0.25 so dark cel outlines stay clearly visible while
            // suppressing moving-background bleed across compact static HUD boxes at L4!
            float cw = max(0.25f, w);
            float st = (tc.x > centerT.x + tauT) ? 1.0f : ((tc.x < centerT.x - tauT) ? -1.0f : 0.0f);
            float ss = (sc.x > scCenter.x + tauS) ? 1.0f : ((sc.x < scCenter.x - tauS) ? -1.0f : 0.0f);
            cenSum  += cw * (abs(st - ss) * 0.5f);
            cenWSum += cw;
        }
    }
    float colEdgAvg = colEdgSum / max(wSum, 1e-5f);
    float cenAvg    = cenSum / max(cenWSum, 1e-5f);
    return 0.45f * cenAvg + 0.55f * colEdgAvg + oobPenalty;
}

// ----------------------------------------------------------------------------
// Pass A1: CS_DisCoarseSeed
// LDS-backed Coarse CDDC star search (Sub-Pixel Census + YCoCg) + (0,0) +
// temporal + competing prevGlobalMv + 2-stage fractional polish (+/-0.5, +/-0.25).
// ----------------------------------------------------------------------------
static const int2 kDisCddcOffsets[32] = {
    int2(-1, -1), int2( 0, -1), int2( 1, -1), int2(-1,  0),
    int2( 1,  0), int2(-1,  1), int2( 0,  1), int2( 1,  1),
    int2( 0, -2), int2( 2, -2), int2( 2,  0), int2( 2,  2),
    int2( 0,  2), int2(-2,  2), int2(-2,  0), int2(-2, -2),
    int2( 0, -4), int2( 4, -4), int2( 4,  0), int2( 4,  4),
    int2( 0,  4), int2(-4,  4), int2(-4,  0), int2(-4, -4),
    int2( 0, -6), int2( 6,  0), int2( 0,  6), int2(-6,  0),
    int2(-6, -6), int2( 6, -6), int2(-6,  6), int2( 6,  6)
};

[numthreads(8, 8, 1)]
void CS_DisCoarseSeed(uint3 dtid : SV_DispatchThreadID) {
    uint2 uPos = dtid.xy;
    if (uPos.x >= g_dims.x || uPos.y >= g_dims.y) {
        return;
    }
    int2 p = int2(uPos);

    FrameMeta meta = g_frameMeta[0];
    if (meta.sceneCutFlag != 0u || g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlow[uPos] = float2(0.0f, 0.0f);
        return;
    }

    // Texture-gated (0,0) baseline (relaxed under active camera pan so low-contrast pan backgrounds flow cleanly!).
    float4 centerCol      = g_tmplCol.Load(int3(p, 0));
    float  cEdge          = centerCol.w;
    float  texMask        = smoothstep(0.015f, 0.050f, cEdge);
    bool   prevMetaValid  = (g_frameMeta[1].sceneCutFlag == 0u);
    float2 prevGlobFull   = prevMetaValid
        ? SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY))
        : float2(0.0f, 0.0f);
    float  prevGlobalSpd  = length(prevGlobFull);
    float  panActive      = smoothstep(0.75f, 1.75f, prevGlobalSpd);
    float  effFlickSeed   = EffectiveFlickerFloor(meta.flickerFloor);
    float2 bestV          = float2(0.0f, 0.0f);
    float  zeroRawCost    = EvalDisSeedCost(p, bestV);
    float  bestC          = zeroRawCost - (0.0010f + 0.35f * effFlickSeed) * texMask * (1.0f - panActive);

    // Static/texture-adaptive distance prior:
    // Use half-step phase-flip + full-step match check to distinguish genuine static/semi-transparent HUD
    // (fails eGlob<0.025 or eHalf>0.045 -> keep strong 0.008 prior!) from moving V~=P periodic stripes!
    float2 prevGlobC = (prevMetaValid && prevGlobalSpd > 0.75f) ? (prevGlobFull * g_parentScale) : float2(0.0f, 0.0f);
    float  zeroColDiff = ColorDiffYCoCg(centerCol.rgb, g_targCol.Load(int3(p, 0)).rgb);
    bool   periodicSeedVeqP = false;
    if ((zeroRawCost < 0.040f || zeroColDiff < 0.032f) && cEdge > 0.035f && panActive > 0.5f && dot(prevGlobC, prevGlobC) > 0.04f) {
        float2 halfP = float2(p) + 0.5f * prevGlobC;
        float2 fullP = float2(p) + prevGlobC;
        if (IsInsideBounds(halfP, float2(g_dims)) && IsInsideBounds(fullP, float2(g_dims))) {
            float3 sHalf = g_targCol.SampleLevel(g_linearClamp, PixelToUv(halfP, g_invDims), 0.0f).rgb;
            float3 sFull = g_targCol.SampleLevel(g_linearClamp, PixelToUv(fullP, g_invDims), 0.0f).rgb;
            periodicSeedVeqP = (ColorDiffYCoCg(centerCol.rgb, sHalf) > 0.045f)
                            && (ColorDiffYCoCg(centerCol.rgb, sFull) < 0.025f);
        }
    }
    bool  keepStaticPrior = (zeroRawCost < 0.040f || zeroColDiff < 0.035f) && ((panActive < 0.5f) || (!periodicSeedVeqP));
    float priorGain = (keepStaticPrior || effFlickSeed > 0.006f)
        ? (0.008f + 0.35f * effFlickSeed)
        : (0.0020f * (0.50f + 0.50f * texMask));

    // Temporal warm-start candidate (with distance prior so 1D frame-1 drift cannot snowball unchecked!).
    if (g_useTemporal != 0u && prevMetaValid) {
        float2 tv = SanitizeFlow(g_temporalFlow.Load(int3(p, 0)));
        if (dot(tv, tv) > 1e-4f) {
            float tc = EvalDisSeedCost(p, tv) + priorGain * log2(1.0f + length(tv));
            if (tc < bestC) {
                bestC = tc;
                bestV = tv;
            }
        }
    }

    // Competing exact sub-pixel prevGlobalMv/stride candidate (evaluated strictly by cost, never an override,
    // with static-prior protection so static HUD boxes never lose a (0,0) tie!).
    if (dot(prevGlobC, prevGlobC) > 1e-4f) {
        float globPen = keepStaticPrior
            ? (priorGain * log2(1.0f + length(prevGlobC)))
            : (0.0008f + 0.25f * priorGain * log2(1.0f + length(prevGlobC)));
        float gc = EvalDisSeedCost(p, prevGlobC) + globPen;
        if (gc < bestC) {
            bestC = gc;
            bestV = prevGlobC;
        }
    }

    // Test half-pixel ring around (0,0) first so small/medium shifts avoid integer coarse aliasing.
    static const float2 kHalfRing[8] = {
        float2(-0.5f,  0.0f), float2( 0.5f,  0.0f), float2( 0.0f, -0.5f), float2( 0.0f,  0.5f),
        float2(-0.5f, -0.5f), float2( 0.5f, -0.5f), float2(-0.5f,  0.5f), float2( 0.5f,  0.5f)
    };
    float halfRingPen = 0.004f * (1.0f - 0.75f * panActive * texMask);
    [loop]
    for (int h = 0; h < 8; ++h) {
        float2 cand = kHalfRing[h];
        float c = EvalDisSeedCost(p, cand) + halfRingPen;
        if (c < bestC) {
            bestC = c;
            bestV = cand;
        }
    }

    // Multi-ring CDDC star around (0,0).
    [loop]
    for (uint k = 0u; k < 32u; ++k) {
        float2 cand = float2(kDisCddcOffsets[k]);
        float outerAliasPen = (k >= 24u && panActive < 0.5f) ? (0.008f * texMask) : 0.0f;
        float distPrior = priorGain * log2(1.0f + length(cand)) + outerAliasPen;
        float c = EvalDisSeedCost(p, cand) + distPrior;
        if (c < bestC) {
            bestC = c;
            bestV = cand;
        }
    }

    // 2-stage fractional polish around coarse winner (+/-1 & +/-0.5, then +/-0.5 & +/-0.25)
    // eliminates integer L4 quantization slides along tilted 1D periodic stripes!
    float2 baseV = bestV;
    static const float2 kDisPol1[8] = {
        float2(-1.0f,  0.0f), float2( 1.0f,  0.0f), float2( 0.0f, -1.0f), float2( 0.0f,  1.0f),
        float2(-0.5f, -0.5f), float2( 0.5f, -0.5f), float2(-0.5f,  0.5f), float2( 0.5f,  0.5f)
    };
    [loop]
    for (int r1 = 0; r1 < 8; ++r1) {
        float2 cand = baseV + kDisPol1[r1];
        float distPrior = priorGain * log2(1.0f + length(cand));
        float c = EvalDisSeedCost(p, cand) + distPrior;
        if (c < bestC) {
            bestC = c;
            bestV = cand;
        }
    }

    baseV = bestV;
    static const float2 kDisPol2[8] = {
        float2(-0.5f,  0.0f), float2( 0.5f,  0.0f), float2( 0.0f, -0.5f), float2( 0.0f,  0.5f),
        float2(-0.25f, 0.0f), float2( 0.25f, 0.0f), float2( 0.0f, -0.25f), float2( 0.0f,  0.25f)
    };
    [loop]
    for (int r2 = 0; r2 < 8; ++r2) {
        float2 cand = baseV + kDisPol2[r2];
        float distPrior = 0.85f * priorGain * log2(1.0f + length(cand));
        float c = EvalDisSeedCost(p, cand) + distPrior;
        if (c < bestC) {
            bestC = c;
            bestV = cand;
        }
    }

    g_outFlow[uPos] = SanitizeFlow(bestV);
}

// ----------------------------------------------------------------------------
// Pass A2: CS_DisRefine
// Hierarchical Inverse-Compositional Gauss-Newton (DIS) with color-weighted
// zero-mean YCoCg patch + explicit (0,0) / parent / temporal competition.
// ----------------------------------------------------------------------------
static const int2 kThinSeedOffsets[16] = {
    int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2),
    int2(-4,  0), int2( 4,  0), int2( 0, -4), int2( 0,  4),
    int2(-4, -4), int2( 4, -4), int2(-4,  4), int2( 4,  4),
    int2(-7,  0), int2( 7,  0), int2( 0, -7), int2( 0,  7)
};

groupshared float4 s_disFeat[14][14];

// Color-affinity weighted 3x3 symmetric half-fractional Ternary Census + YCoCg + Edge cost.
// Uses direct LDS at L1 (fast sharp color-only init before Gauss-Newton) and hardware TMU bilinear
// T(q-h) vs S(q+v-h) at L>=2 for zero-MTF-bias continuous Census!
float EvalDisPatchCostLds(int2 p, int lx, int ly, float2 v) {
    float2 fp         = float2(p) + v;
    float  oobPenalty = IsInsideBounds(fp, float2(g_dims)) ? 0.0f : 0.25f;

    float result = 0.0f;
    if (g_levelIndex == 1u) {
        float4 centerT   = s_disFeat[ly][lx];
        float4 scCenter  = g_targCol.SampleLevel(g_linearClamp, PixelToUv(fp, g_invDims), 0.0f);
        float  colEdgSum = 2.0f * (ColorDiffYCoCg(centerT.rgb, scCenter.rgb) + 0.14f * abs(centerT.w - scCenter.w));
        float  wSum      = 2.0f;
        [loop]
        for (int dy = -1; dy <= 1; ++dy) {
            [loop]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float4 tc = s_disFeat[ly + dy][lx + dx];
                float4 sc = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + int2(dx, dy)) + v, g_invDims), 0.0f);
                float  w  = exp(-ColorDiffYCoCg(centerT.rgb, tc.rgb) * 11.0f);
                colEdgSum += w * (ColorDiffYCoCg(tc.rgb, sc.rgb) + 0.14f * abs(tc.w - sc.w));
                wSum      += w;
            }
        }
        result = 0.85f * (colEdgSum / max(wSum, 1e-5f)) + oobPenalty;
    } else {
        float2 h  = 0.5f * (v - round(v));
        float2 vT = -h;
        float2 vS = v - h;

        float4 centerT  = g_tmplCol.SampleLevel(g_linearClamp, PixelToUv(float2(p) + vT, g_invDims), 0.0f);
        float4 scCenter = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p) + vS, g_invDims), 0.0f);
        float  tauT     = max(0.010f, 0.015f * centerT.x);
        float  tauS     = max(0.010f, 0.015f * scCenter.x);

        float colEdgSum = 2.0f * (ColorDiffYCoCg(centerT.rgb, scCenter.rgb) + 0.14f * abs(centerT.w - scCenter.w));
        float wSum      = 2.0f;
        float cenSum    = 0.0f;
        float cenWSum   = 0.0f;
        [loop]
        for (int dy = -1; dy <= 1; ++dy) {
            [loop]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float2 qf = float2(p + int2(dx, dy));
                float4 tc = g_tmplCol.SampleLevel(g_linearClamp, PixelToUv(qf + vT, g_invDims), 0.0f);
                float4 sc = g_targCol.SampleLevel(g_linearClamp, PixelToUv(qf + vS, g_invDims), 0.0f);

                float w    = exp(-ColorDiffYCoCg(centerT.rgb, tc.rgb) * 11.0f);
                float colD = ColorDiffYCoCg(tc.rgb, sc.rgb);
                float edgD = abs(tc.w - sc.w);
                colEdgSum += w * (colD + 0.14f * edgD);
                wSum      += w;

                float cw = max(0.25f, w);
                float st = (tc.x > centerT.x + tauT) ? 1.0f : ((tc.x < centerT.x - tauT) ? -1.0f : 0.0f);
                float ss = (sc.x > scCenter.x + tauS) ? 1.0f : ((sc.x < scCenter.x - tauS) ? -1.0f : 0.0f);
                cenSum  += cw * (abs(st - ss) * 0.5f);
                cenWSum += cw;
            }
        }
        float colEdgAvg = colEdgSum / max(wSum, 1e-5f);
        float cenAvg    = cenSum / max(cenWSum, 1e-5f);
        result = 0.45f * cenAvg + 0.55f * colEdgAvg + oobPenalty;
    }
    return result;
}

[numthreads(8, 8, 1)]
void CS_DisRefine(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    int2 tileOrigin = int2(gid.xy) * 8 - int2(3, 3);
    int2 maxC       = int2(g_dims) - int2(1, 1);

    // Load 14x14 template color+edge tile into LDS (196 texels across 64 threads).
    [unroll]
    for (uint iLoad = 0u; iLoad < 4u; ++iLoad) {
        uint idx = gidx + iLoad * 64u;
        if (idx < 196u) {
            uint ty = idx / 14u;
            uint tx = idx - ty * 14u;
            int2 sp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), maxC);
            s_disFeat[ty][tx] = g_tmplCol.Load(int3(sp, 0));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 uPos = gid.xy * 8u + gtid.xy;
    if (uPos.x >= g_dims.x || uPos.y >= g_dims.y) {
        return;
    }
    int2 p  = int2(uPos);
    int  lx = int(gtid.x) + 3;
    int  ly = int(gtid.y) + 3;

    FrameMeta meta = g_frameMeta[0];
    if (meta.sceneCutFlag != 0u || g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlow[uPos] = float2(0.0f, 0.0f);
        return;
    }

    // Step 1: Candidate initialization competition (texture-gated (0,0) vs parent vs temporal)
    // with deduplication of identical coarse parent / zero / temporal candidates.
    float4 centerFeat    = s_disFeat[ly][lx];
    float  texMask       = smoothstep(0.018f, 0.055f, centerFeat.w);
    float  effFlick      = EffectiveFlickerFloor(meta.flickerFloor);
    float  prevGlobalSpd = (g_frameMeta[1].sceneCutFlag == 0u)
        ? length(SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY)))
        : 0.0f;
    float  panActive     = smoothstep(0.75f, 1.75f, prevGlobalSpd);
    float  effZeroBias   = (g_zeroBias + 0.45f * effFlick) * texMask * (1.0f - panActive);

    float  zeroPatchCost = EvalDisPatchCostLds(p, lx, ly, float2(0.0f, 0.0f));
    float2 initV = float2(0.0f, 0.0f);
    float  initC = zeroPatchCost - effZeroBias;

    if (g_sameLevelInit != 0u) {
        float2 sv = SanitizeFlow(g_parentFlow.Load(int3(p, 0)));
        if (dot(sv, sv) > 1e-6f) {
            float sc = EvalDisPatchCostLds(p, lx, ly, sv);
            if (sc < initC || (texMask < 0.15f && sc <= zeroPatchCost + 0.002f)) {
                initC = sc;
                initV = sv;
            }
        }
    } else {
        float2 pc   = (float2(p) + 0.5f) * g_invDims * float2(g_parentDims) - 0.5f;
        int2   c0   = int2(floor(pc));
        int2   maxP = int2(g_parentDims) - int2(1, 1);
        int2   cNr  = clamp(int2(round(pc)), int2(0, 0), maxP);

        float2 nrV = SanitizeFlow(g_parentFlow.Load(int3(cNr, 0))) * g_parentScale;
        float  nrC = (dot(nrV, nrV) < 1e-6f) ? zeroPatchCost : EvalDisPatchCostLds(p, lx, ly, nrV);
        if (g_levelIndex == 1u) {
            initV = nrV;
            initC = nrC;
            if (zeroPatchCost < 0.030f && zeroPatchCost + 0.012f < initC) {
                initV = float2(0.0f, 0.0f);
                initC = zeroPatchCost - effZeroBias;
            }
        } else if (nrC < initC || (texMask < 0.15f && nrC <= zeroPatchCost + 0.0005f)
                   || (texMask < 0.25f && zeroPatchCost >= 0.015f && nrC <= zeroPatchCost + 0.003f)) {
            initC = nrC;
            initV = nrV;
        }

        float parentMargin = (g_levelIndex == 1u) ? 0.006f : 0.0002f;
        [loop]
        for (int oy = 0; oy <= 1; ++oy) {
            [loop]
            for (int ox = 0; ox <= 1; ++ox) {
                int2 cp = clamp(c0 + int2(ox, oy), int2(0, 0), maxP);
                if (cp.x == cNr.x && cp.y == cNr.y) continue;
                float2 pv = SanitizeFlow(g_parentFlow.Load(int3(cp, 0))) * g_parentScale;
                if (dot(pv, pv) < 1e-6f || dot(pv - nrV, pv - nrV) < 1e-4f || dot(pv - initV, pv - initV) < 1e-4f) {
                    continue;
                }
                float pcCost = EvalDisPatchCostLds(p, lx, ly, pv);
                if (pcCost + parentMargin < initC) {
                    initC = pcCost;
                    initV = pv;
                }
            }
        }
    }

    if (g_useTemporal != 0u && g_frameMeta[1].sceneCutFlag == 0u) {
        float2 tv = SanitizeFlow(g_temporalFlow.Load(int3(p, 0)));
        if (dot(tv, tv) > 1e-6f && dot(tv - initV, tv - initV) > 1e-4f) {
            float tempSmooth = (g_levelIndex >= 3u) ? (0.0025f * min(length(tv - initV), 4.0f)) : 0.0f;
            float tc = EvalDisPatchCostLds(p, lx, ly, tv) + tempSmooth;
            if (tc < initC) {
                initC = tc;
                initV = tv;
            }
        }
    }

    // Photometric mismatch + branch-and-bound pruning for thin fast-moving occluder seed:
    // Thin bars missed at L4 have clear color residual at initV (> 0.032) on both Fwd & Bwd,
    // preserving S3 thin-occluder recall while skipping 16 evals on tracked textured backgrounds!
    float flickPen = 1.05f * effFlick;
    if (g_enableThinSeed != 0u && texMask > 0.25f && initC > 0.060f + flickPen) {
        float3 initWarpCol = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p) + initV, g_invDims), 0.0f).rgb;
        if (ColorDiffYCoCg(centerFeat.rgb, initWarpCol) > 0.032f) {
            [loop]
            for (uint k = 0u; k < 16u; ++k) {
                float2 cand = float2(kThinSeedOffsets[k]);
                float jumpPen = 0.042f + 0.009f * length(cand) + flickPen;
                if (jumpPen >= initC) continue;
                float cc = EvalDisPatchCostLds(p, lx, ly, cand) + jumpPen;
                if (cc < initC) {
                    initC = cc;
                    initV = cand;
                }
            }
        }
    }

    // Step 2: Zero-array LDS-backed 13-tap Symmetric 5x5 Star Inverse-Compositional Gauss-Newton (DIS).
    // Preserves +/-2 spatial support while cutting 25 -> 13 taps (-48%) & single combined exp() (-50% SFU)!
    static const int2 kDisStar13[13] = {
        int2( 0,  0),
        int2(-1,  0), int2( 1,  0), int2( 0, -1), int2( 0,  1),
        int2(-1, -1), int2( 1, -1), int2(-1,  1), int2( 1,  1),
        int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2)
    };

    float3 centerYcc = centerFeat.rgb;
    float  wSum = 0.0f;
    float  hxx = 0.0f, hyy = 0.0f, hxy = 0.0f;
    float2 sumWGradY  = float2(0.0f, 0.0f);
    float2 sumWGradCo = float2(0.0f, 0.0f);
    float2 sumWGradCg = float2(0.0f, 0.0f);

    float gnColScale = (g_levelIndex >= 3u) ? 12.0f : 7.0f;
    [loop]
    for (int k = 0; k < 13; ++k) {
        int2 off = kDisStar13[k];
        int  tx  = lx + off.x;
        int  ty  = ly + off.y;
        float3 c = s_disFeat[ty][tx].rgb;
        float  w = exp(-(ColorDiffYCoCg(c, centerYcc) * gnColScale + 0.18f * float(off.x * off.x + off.y * off.y)));
        wSum += w;

        float3 gx = 0.5f * (s_disFeat[ty][tx + 1].rgb - s_disFeat[ty][tx - 1].rgb);
        float3 gy = 0.5f * (s_disFeat[ty + 1][tx].rgb - s_disFeat[ty - 1][tx].rgb);

        hxx += w * (gx.x * gx.x + 0.65f * (gx.y * gx.y + gx.z * gx.z));
        hyy += w * (gy.x * gy.x + 0.65f * (gy.y * gy.y + gy.z * gy.z));
        hxy += w * (gx.x * gy.x + 0.65f * (gx.y * gy.y + gx.z * gy.z));

        sumWGradY  += w * float2(gx.x, gy.x);
        sumWGradCo += w * float2(gx.y, gy.y);
        sumWGradCg += w * float2(gx.z, gy.z);
    }

    float invWSum = 1.0f / max(wSum, 1e-5f);
    // Normalized LM damping matches [0,1] squared gradient scale so smooth sub-pixel motion converges cleanly!
    float damp    = 0.00010f * wSum + 0.010f * (hxx + hyy);
    float dxx     = hxx + damp;
    float dyy     = hyy + damp;
    float det     = dxx * dyy - hxy * hxy;

    float2 v = initV;
    if (det > 1e-8f) {
        float invDet = 1.0f / det;
        float iHxx =  dyy * invDet;
        float iHyy =  dxx * invDet;
        float iHxy = -hxy * invDet;

        [loop]
        for (uint iter = 0u; iter < g_numIters; ++iter) {
            float3 sumWR = float3(0.0f, 0.0f, 0.0f);
            float2 rawB  = float2(0.0f, 0.0f);

            [loop]
            for (int k = 0; k < 13; ++k) {
                int2 off = kDisStar13[k];
                int  tx  = lx + off.x;
                int  ty  = ly + off.y;
                float3 c = s_disFeat[ty][tx].rgb;
                float  w = exp(-(ColorDiffYCoCg(c, centerYcc) * gnColScale + 0.18f * float(off.x * off.x + off.y * off.y)));
                if (w < 0.02f) continue;
                float3 gx = 0.5f * (s_disFeat[ty][tx + 1].rgb - s_disFeat[ty][tx - 1].rgb);
                float3 gy = 0.5f * (s_disFeat[ty + 1][tx].rgb - s_disFeat[ty - 1][tx].rgb);

                float2 uv = PixelToUv(float2(p + off) + v, g_invDims);
                float3 s  = g_targCol.SampleLevel(g_linearClamp, uv, 0.0f).rgb;
                float3 r  = c - s;

                sumWR  += w * r;
                rawB.x += w * (gx.x * r.x + 0.65f * (gx.y * r.y + gx.z * r.z));
                rawB.y += w * (gy.x * r.x + 0.65f * (gy.y * r.y + gy.z * r.z));
            }

            float3 meanR = sumWR * invWSum;
            float2 b = rawB - (sumWGradY * meanR.x + 0.65f * (sumWGradCo * meanR.y + sumWGradCg * meanR.z));
            float2 dv = float2(iHxx * b.x + iHxy * b.y, iHxy * b.x + iHyy * b.y);
            dv = clamp(dv, float2(-1.5f, -1.5f), float2(1.5f, 1.5f));
            v += dv;

            if (dot(dv, dv) < 1e-5f) {
                break;
            }
        }
    }

    // Step 3: Compact 3x3 validation against initV and explicit (0,0) using Load for sZ,
    // deduplicating identical vectors and reusing sZ for 3-frame TAA shimmer suppression!
    bool prev2Valid = (g_hasPrev2 != 0u) && (g_frameMeta[1].sceneCutFlag == 0u);
    bool initIsZero = (dot(initV, initV) < 1e-6f);
    bool refEqInit  = (dot(v - initV, v - initV) < 1e-6f);
    float wSum3   = 0.0f;
    float errZero = 0.0f;
    float errInit = 0.0f;
    float errRef  = 0.0f;
    float oscD1   = 0.0f;
    float oscD2   = 0.0f;
    [loop]
    for (int k3 = 0; k3 < 9; ++k3) {
        int2   off = kDisStar13[k3];
        int2   q   = clamp(p + off, int2(0, 0), maxC);
        float3 c   = s_disFeat[ly + off.y][lx + off.x].rgb;
        float  w   = exp(-(ColorDiffYCoCg(c, centerYcc) * 7.0f + 0.18f * float(off.x * off.x + off.y * off.y)));
        wSum3 += w;

        float3 sZ = g_targCol.Load(int3(q, 0)).rgb;
        float  dZ = ColorDiffYCoCg(c, sZ);
        errZero += w * dZ;
        oscD1   += dZ;

        float dI = dZ;
        if (!initIsZero) {
            float3 sI = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + off) + initV, g_invDims), 0.0f).rgb;
            dI = ColorDiffYCoCg(c, sI);
        }
        errInit += w * dI;

        float dR = dI;
        if (!refEqInit) {
            float3 sR = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + off) + v, g_invDims), 0.0f).rgb;
            dR = ColorDiffYCoCg(c, sR);
        }
        errRef += w * dR;

        if (prev2Valid) {
            oscD2 += ColorDiffYCoCg(c, g_prev2Col.Load(int3(q, 0)).rgb);
        }
    }
    float invWSum3 = 1.0f / max(wSum3, 1e-5f);
    float oobInit  = IsInsideBounds(float2(p) + initV, float2(g_dims)) ? 0.0f : 0.25f;
    float oobRef   = IsInsideBounds(float2(p) + v,     float2(g_dims)) ? 0.0f : 0.25f;
    errZero = errZero * invWSum3;
    errInit = errInit * invWSum3 + oobInit;
    errRef  = errRef  * invWSum3 + oobRef;

    float2 finalV = v;
    float  finalE = errRef;
    bool   flatStaticCoarse = (g_levelIndex >= 3u) && initIsZero && (texMask < 0.30f) && (errInit < 0.035f);
    bool   flatStaticFine   = (g_levelIndex <= 2u) && initIsZero && (texMask < 0.15f) && (errInit < 0.012f);
    if (errInit <= finalE + 0.00015f
        || (flatStaticCoarse && (finalE + 0.012f >= errInit || finalE >= 0.50f * errInit))
        || (flatStaticFine   && (finalE + 0.005f >= errInit))) {
        finalE = errInit;
        finalV = initV;
    }

    // 3-frame oscillation check: large d1 with tiny d2 indicates periodic TAA jitter (lock to 0).
    float flickerLocal = 0.0f;
    bool  isMonotonic  = false;
    if (prev2Valid) {
        float d1Avg = oscD1 * (1.0f / 9.0f);
        float d2Avg = oscD2 * (1.0f / 9.0f);
        if (d1Avg > 0.004f && d2Avg < d1Avg * 0.48f) {
            flickerLocal = saturate((d1Avg - d2Avg) / max(d1Avg, 0.004f));
        }
        isMonotonic = (d1Avg > 0.0010f) && (d2Avg > d1Avg * 1.15f);
    }

    float maxJitterLen = (g_levelIndex == 1u) ? 1.35f : 0.90f;
    float finalVLen    = length(finalV);
    if (flickerLocal > 0.52f && finalVLen < maxJitterLen && panActive < 0.5f) {
        finalV = float2(0.0f, 0.0f);
    } else if (!isMonotonic && texMask > 0.20f) {
        if (panActive > 0.5f && effFlick <= 0.008f) {
            if (errZero < 0.045f && errZero + 0.0035f < finalE && finalE > errZero * 1.18f) {
                finalV = float2(0.0f, 0.0f);
            }
        } else if (finalVLen > 0.75f && effFlick <= 0.008f) {
            if (errZero < 0.045f && errZero < finalE) {
                finalV = float2(0.0f, 0.0f);
            }
        } else {
            float zeroMargin = (g_zeroBias + 0.65f * effFlick) * texMask * (1.0f - panActive);
            float relGate    = (effFlick > 0.008f) ? 0.32f : 0.84f;
            bool  staticOrFlick = (errZero < 0.045f) || (effFlick > 0.008f) || (finalVLen <= 0.75f);
            if (staticOrFlick && errZero <= finalE + zeroMargin && finalE > relGate * errZero) {
                finalV = float2(0.0f, 0.0f);
            } else if (g_levelIndex == 1u && length(initV) < 0.12f && finalVLen < 0.45f && finalE > 0.58f * errZero) {
                finalV = float2(0.0f, 0.0f);
            }
        }
    }

    g_outFlow[uPos] = SanitizeFlow(finalV);
}

// ----------------------------------------------------------------------------
// Pass A3: CS_DisConsistencyFill
// L2 Forward-Backward consistency, 4-factor composite Confidence, and
// 8-direction background-biased hole filling for disoccluded pixels.
// ----------------------------------------------------------------------------
Texture2D<float2> g_flowBwdIn : register(t0);
Texture2D<float2> g_flowFwdIn : register(t1);
Texture2D<float4> g_currCol   : register(t2);
Texture2D<uint>   g_currCen   : register(t3);
Texture2D<float4> g_prevCol   : register(t4);
Texture2D<uint>   g_prevCen   : register(t5);
// t6 = g_frameMeta

static const int2 kFillDirs8[8] = {
    int2( 1,  0), int2(-1,  0), int2( 0,  1), int2( 0, -1),
    int2( 1,  1), int2(-1,  1), int2( 1, -1), int2(-1, -1)
};

[numthreads(16, 16, 1)]
void CS_DisConsistencyFill(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dims.x || dtid.y >= g_dims.y) {
        return;
    }
    int2 p = int2(dtid.xy);
    int2 maxC = int2(g_dims) - int2(1, 1);
    FrameMeta meta = g_frameMeta[0];
    if (meta.sceneCutFlag != 0u) {
        g_outFlow[dtid.xy] = float2(0.0f, 0.0f);
        g_outAux[dtid.xy]  = float4(0.0f, 1.0f, 1.0f, 0.0f);
        return;
    }
    if (g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlow[dtid.xy] = float2(0.0f, 0.0f);
        g_outAux[dtid.xy]  = float4(1.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    float2 vBwd = SanitizeFlow(g_flowBwdIn.Load(int3(p, 0)));
    float2 prevPos = float2(p) + vBwd;
    bool oob = !IsInsideBounds(prevPos, float2(g_dims));

    // 1. Forward-backward consistency (Sundaram relative + absolute criterion).
    float disocc = oob ? 1.0f : 0.0f;
    float fbConf = oob ? 0.0f : 1.0f;
    if (!oob && g_hasForward != 0u) {
        float2 vFwd = SanitizeFlow(g_flowFwdIn.SampleLevel(g_linearClamp, PixelToUv(prevPos, g_invDims), 0.0f));
        float2 sumV = vBwd + vFwd;
        float fbErrSq = dot(sumV, sumV);
        float thresh  = 0.018f * (dot(vBwd, vBwd) + dot(vFwd, vFwd)) + 0.50f;
        float fbRatio = fbErrSq / max(thresh, 0.25f);
        disocc = saturate((fbRatio - 0.65f) / 1.35f);
        fbConf = exp(-0.85f * fbRatio);
    }

    // 2. Photometric + Census residual.
    float4 cCurr = g_currCol.Load(int3(p, 0));
    uint   cenC  = g_currCen.Load(int3(p, 0));
    float4 cPrev = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(prevPos, g_invDims), 0.0f);
    uint   cenP  = g_prevCen.Load(int3(clamp(int2(round(prevPos)), int2(0, 0), maxC), 0));

    float photoErr = ColorDiffYCoCg(cCurr.rgb, cPrev.rgb);
    float cenErr   = CensusDistanceNorm(cenC, cenP);
    float matchErr = 0.55f * photoErr + 0.45f * cenErr;
    float photoConf = exp(-5.0f * matchErr);

    // If forward pass disabled (Fast preset), infer disocclusion softly from photometric residual.
    if (!oob && g_hasForward == 0u) {
        disocc = saturate((matchErr - 0.14f) / 0.22f);
        fbConf = 1.0f - 0.75f * disocc;
    }

    // 3. Cost surface uniqueness (compare match at vBwd vs 4 offset probes +/-1.5 px).
    float minProbeErr = 1.0f;
    [unroll]
    for (int d = 0; d < 4; ++d) {
        float2 off = float2(kFillDirs8[d]) * 1.5f;
        float2 qPos = prevPos + off;
        float3 qCol = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(qPos, g_invDims), 0.0f).rgb;
        uint   qCen = g_prevCen.Load(int3(clamp(int2(round(qPos)), int2(0, 0), maxC), 0));
        float  qErr = 0.55f * ColorDiffYCoCg(cCurr.rgb, qCol) + 0.45f * CensusDistanceNorm(cenC, qCen);
        minProbeErr = min(minProbeErr, qErr);
    }
    float uniqueness = saturate((minProbeErr - matchErr) / (matchErr + 0.045f));

    // 4. Structure tensor aperture reliability (3x3 gradient covariance).
    float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
    [unroll]
    for (int sy = -1; sy <= 1; ++sy) {
        [unroll]
        for (int sx = -1; sx <= 1; ++sx) {
            int2 q = clamp(p + int2(sx, sy), int2(0, 0), maxC);
            float3 cxp = g_currCol.Load(int3(clamp(q + int2( 1, 0), int2(0, 0), maxC), 0)).rgb;
            float3 cxm = g_currCol.Load(int3(clamp(q + int2(-1, 0), int2(0, 0), maxC), 0)).rgb;
            float3 cyp = g_currCol.Load(int3(clamp(q + int2( 0, 1), int2(0, 0), maxC), 0)).rgb;
            float3 cym = g_currCol.Load(int3(clamp(q + int2( 0,-1), int2(0, 0), maxC), 0)).rgb;
            float3 gx = 0.5f * (cxp - cxm);
            float3 gy = 0.5f * (cyp - cym);
            jxx += gx.x * gx.x + 0.5f * (gx.y * gx.y + gx.z * gx.z);
            jyy += gy.x * gy.x + 0.5f * (gy.y * gy.y + gy.z * gy.z);
            jxy += gx.x * gy.x + 0.5f * (gx.y * gy.y + gx.z * gy.z);
        }
    }
    jxx *= (1.0f / 9.0f);
    jyy *= (1.0f / 9.0f);
    jxy *= (1.0f / 9.0f);

    float l1, l2, aperture;
    StructureTensorAperture(jxx, jyy, jxy, l1, l2, aperture);

    float conf = saturate(fbConf * photoConf * (0.40f + 0.60f * uniqueness) * (0.28f + 0.72f * aperture));

    // 5. Aperture-weighted & photometrically-guarded 8-direction hole filling for disoccluded/OOB pixels.
    // On in-bounds 1D-aperture stripes with valid original match (matchErr < 0.08), never let symmetric
    // (0,0) or wrong-cycle aliases overwrite valid flow (prevents FB amplification on periodic stairs!).
    float2 outV = vBwd;
    if (disocc > 0.55f) {
        bool   guard1D   = (!oob) && (aperture < 0.40f) && (matchErr < 0.08f);
        float  bestScore = -1.0f;
        float2 bestFill  = vBwd;
        float  bestFillE = 1.0f;
        [loop]
        for (int dir = 0; dir < 8; ++dir) {
            int2 stepDir = kFillDirs8[dir];
            [loop]
            for (int r = 1; r <= 16; ++r) {
                int2 q = p + stepDir * r;
                if (q.x < 0 || q.y < 0 || q.x > maxC.x || q.y > maxC.y) {
                    break;
                }
                float2 qv = SanitizeFlow(g_flowBwdIn.Load(int3(q, 0)));
                float2 qpPrev = float2(q) + qv;
                if (!IsInsideBounds(qpPrev, float2(g_dims))) {
                    continue;
                }
                bool qValid = true;
                if (g_hasForward != 0u) {
                    float2 qf = SanitizeFlow(g_flowFwdIn.SampleLevel(g_linearClamp, PixelToUv(qpPrev, g_invDims), 0.0f));
                    float qErrSq = dot(qv + qf, qv + qf);
                    float qThr   = 0.020f * (dot(qv, qv) + dot(qf, qf)) + 0.60f;
                    qValid = (qErrSq <= qThr);
                }
                if (qValid) {
                    float3 qCol   = g_currCol.Load(int3(q, 0)).rgb;
                    float  colSim = exp(-ColorDiffYCoCg(cCurr.rgb, qCol) * 10.0f);
                    float  distW  = 1.0f / (1.0f + 0.08f * float(r));

                    // Local 2D cornerness weight at donor q so 2D corners beat 1D-drifted/aliased donors.
                    float3 qGx = 0.5f * (g_currCol.Load(int3(clamp(q + int2( 1, 0), int2(0, 0), maxC), 0)).rgb
                                       - g_currCol.Load(int3(clamp(q + int2(-1, 0), int2(0, 0), maxC), 0)).rgb);
                    float3 qGy = 0.5f * (g_currCol.Load(int3(clamp(q + int2( 0, 1), int2(0, 0), maxC), 0)).rgb
                                       - g_currCol.Load(int3(clamp(q + int2( 0,-1), int2(0, 0), maxC), 0)).rgb);
                    float qJxx = qGx.x * qGx.x + 0.5f * (qGx.y * qGx.y + qGx.z * qGx.z);
                    float qJyy = qGy.x * qGy.x + 0.5f * (qGy.y * qGy.y + qGy.z * qGy.z);
                    float qJxy = qGx.x * qGy.x + 0.5f * (qGx.y * qGy.y + qGx.z * qGy.z);
                    float qL1, qL2, qAp;
                    StructureTensorAperture(qJxx, qJyy, qJxy, qL1, qL2, qAp);

                    float score = colSim * distW * (0.35f + 0.65f * qAp);
                    float qFE   = 0.0f;
                    if (guard1D) {
                        float2 candPrev = float2(p) + qv;
                        if (!IsInsideBounds(candPrev, float2(g_dims))) {
                            score = 0.0f;
                        } else {
                            float3 cP = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(candPrev, g_invDims), 0.0f).rgb;
                            uint   cN = g_prevCen.Load(int3(clamp(int2(round(candPrev)), int2(0, 0), maxC), 0));
                            qFE       = 0.55f * ColorDiffYCoCg(cCurr.rgb, cP) + 0.45f * CensusDistanceNorm(cenC, cN);
                            score    *= exp(-8.0f * qFE);
                            if (dot(qv, qv) < 0.25f && dot(vBwd, vBwd) > 2.25f) {
                                score *= 0.25f;
                            }
                        }
                    }
                    if (score > bestScore) {
                        bestScore = score;
                        bestFill  = qv;
                        bestFillE = qFE;
                    }
                    break;
                }
            }
        }
        if (bestScore > 0.0f) {
            if (guard1D) {
                bool zeroOverMoving = (dot(bestFill, bestFill) < 0.25f) && (dot(vBwd, vBwd) > 2.25f);
                bool acceptFill = zeroOverMoving ? (bestFillE + 0.015f < matchErr) : (bestFillE <= matchErr + 0.010f);
                if (acceptFill) {
                    outV = bestFill;
                }
            } else {
                outV = bestFill;
            }
        }
    }

    g_outFlow[dtid.xy] = SanitizeFlow(outV);
    g_outAux[dtid.xy]  = float4(conf, disocc, saturate(matchErr), aperture);
}

// ----------------------------------------------------------------------------
// Pass A4: CS_DisEdgeMedian
// 3x3 color-edge-aware weighted vector median polish.
// ----------------------------------------------------------------------------
Texture2D<float2> g_inFlowMed : register(t0);
Texture2D<float4> g_inColMed  : register(t1);

[numthreads(16, 16, 1)]
void CS_DisEdgeMedian(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dims.x || dtid.y >= g_dims.y) {
        return;
    }
    int2 p = int2(dtid.xy);
    int2 maxC = int2(g_dims) - int2(1, 1);

    float3 c0 = g_inColMed.Load(int3(p, 0)).rgb;
    float2 vArr[9];
    float  wArr[9];

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int idx = (dy + 1) * 3 + (dx + 1);
            int2 q = clamp(p + int2(dx, dy), int2(0, 0), maxC);
            vArr[idx] = SanitizeFlow(g_inFlowMed.Load(int3(q, 0)));
            float3 cq = g_inColMed.Load(int3(q, 0)).rgb;
            float w = exp(-ColorDiffYCoCg(c0, cq) * 10.0f);
            wArr[idx] = (dx == 0 && dy == 0) ? (w * 0.85f) : w;
        }
    }

    float  bestDist = 1e30f;
    float2 bestV    = vArr[4];
    [unroll]
    for (int i = 0; i < 9; ++i) {
        if (wArr[i] < 0.05f) continue;
        float distSum = 0.0f;
        [unroll]
        for (int j = 0; j < 9; ++j) {
            distSum += wArr[j] * length(vArr[i] - vArr[j]);
        }
        if (distSum < bestDist) {
            bestDist = distSum;
            bestV    = vArr[i];
        }
    }

    g_outFlow[dtid.xy] = SanitizeFlow(bestV);
}
