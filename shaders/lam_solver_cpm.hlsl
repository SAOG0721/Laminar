// SPDX-License-Identifier: MPL-2.0
#include "lam_common.hlsli"

// ============================================================================
// Variant B: Laminar-CPM (5x5 Split-Window Ternary Census PatchMatch /
// Jump-Flood Propagation + Bidirectional FB Consistency + Background-Biased
// Hole Fill + Edge-Aware Median + L2-Squared 2D Parabolic Sub-pixel Fit)
// ============================================================================

cbuffer CpmConstants : register(b0) {
    uint2  g_dims;
    float2 g_invDims;
    uint2  g_parentDims;
    float2 g_parentScale; // float2(g_dims) / float2(g_parentDims)
    uint   g_jfaStep;
    uint   g_passFlags;   // bit0: initFromParent, bit1: useTemporal, bit2: thinSeed, bit3: diagonalJfa, bit4: localRefine
    uint   g_hasForward;
    float  g_zeroBias;
};

SamplerState g_linearClamp : register(s0);

Texture2D<float4>           g_tmplCol      : register(t0);
Texture2D<uint>             g_tmplCensus   : register(t1);
Texture2D<float4>           g_targCol      : register(t2);
Texture2D<uint>             g_targCensus   : register(t3);
Texture2D<float2>           g_inFlow       : register(t4); // parent flow (if initFromParent) or current flow
Texture2D<float2>           g_temporalFlow : register(t5);
StructuredBuffer<FrameMeta> g_frameMeta    : register(t6);
Texture2D<float2>           g_inCost       : register(t7); // (bestCost, secondCost)

RWTexture2D<float2>         g_outFlow      : register(u0);
RWTexture2D<float2>         g_outCost      : register(u1);
RWTexture2D<float4>         g_outAux       : register(u2);

// Shared LDS tile for template features (8x8 threads + 2px border = 12x12 = 144 texels).
groupshared float4 s_cpmCol[12][12];
groupshared uint   s_cpmCen[12][12];

void LoadTemplateTileToLds(uint2 gidXY, uint gidx) {
    int2 tileOrigin = int2(gidXY) * 8 - int2(2, 2);
    int2 maxC       = int2(g_dims) - int2(1, 1);

    [unroll]
    for (uint i = 0u; i < 3u; ++i) {
        uint idx = gidx + i * 64u;
        if (idx < 144u) {
            uint ty = idx / 12u;
            uint tx = idx - ty * 12u;
            int2 sp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), maxC);
            s_cpmCol[ty][tx] = g_tmplCol.Load(int3(sp, 0));
            s_cpmCen[ty][tx] = g_tmplCensus.Load(int3(sp, 0));
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// 13-Tap 5x5 4-Quadrant Split-Window Ternary Census (countbits) + Bilinear YCoCg Cost.
// Accumulates all 4 overlapping quadrants + center 3x3 on-the-fly (zero indexable arrays!).
static const int2 kSplitTaps[13] = {
    int2(-1, -1), int2( 0, -1), int2( 1, -1),
    int2(-1,  0), int2( 0,  0), int2( 1,  0),
    int2(-1,  1), int2( 0,  1), int2( 1,  1),
    int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2)
};

float EvalSplitWindowCostLds(int2 p, int lx, int ly, float2 v) {
    int2   maxC   = int2(g_dims) - int2(1, 1);
    int2   iv     = int2(round(v));
    float2 fp     = float2(p) + v;
    float  oobPen = IsInsideBounds(fp, float2(g_dims)) ? 0.0f : 0.30f;

    float4 centerT = s_cpmCol[ly][lx];
    float cTL = 0.0f, wTL = 0.0f;
    float cTR = 0.0f, wTR = 0.0f;
    float cBL = 0.0f, wBL = 0.0f;
    float cBR = 0.0f, wBR = 0.0f;
    float c3  = 0.0f, w3  = 0.0f;

    [loop]
    for (int k = 0; k < 13; ++k) {
        int2 off = kSplitTaps[k];
        float4 tc = s_cpmCol[ly + off.y][lx + off.x];
        uint   tC = s_cpmCen[ly + off.y][lx + off.x];

        int2 q  = clamp(p + off, int2(0, 0), maxC);
        int2 qi = clamp(q + iv, int2(0, 0), maxC);

        float4 sc = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(q) + v, g_invDims), 0.0f);
        uint   sC = g_targCensus.Load(int3(qi, 0));

        float cDist = CensusDistanceNorm(tC, sC);
        float colD  = ColorDiffYCoCg(tc.rgb, sc.rgb);
        float edgD  = abs(tc.w - sc.w);
        float cost  = 0.48f * cDist + 0.46f * colD + 0.06f * edgD;
        float aff   = (off.x == 0 && off.y == 0) ? 1.5f : exp(-ColorDiffYCoCg(centerT.rgb, tc.rgb) * 7.5f);

        if (off.x <= 0 && off.y <= 0) { cTL += aff * cost; wTL += aff; }
        if (off.x >= 0 && off.y <= 0) { cTR += aff * cost; wTR += aff; }
        if (off.x <= 0 && off.y >= 0) { cBL += aff * cost; wBL += aff; }
        if (off.x >= 0 && off.y >= 0) { cBR += aff * cost; wBR += aff; }
        if (abs(off.x) <= 1 && abs(off.y) <= 1) { c3 += aff * cost; w3 += aff; }
    }

    float qTL = cTL / max(wTL, 1e-5f);
    float qTR = cTR / max(wTR, 1e-5f);
    float qBL = cBL / max(wBL, 1e-5f);
    float qBR = cBR / max(wBR, 1e-5f);
    float q3  = c3  / max(w3,  1e-5f);

    float bestQuad = min(min(qTL, qTR), min(qBL, qBR));
    return 0.55f * bestQuad + 0.45f * q3 + oobPen;
}

// Full symmetric 3x3 patch cost at coarsest pyramid level (L4/L5) so periodic cel shapes
// cannot exploit a single split-quadrant alias to jump 3x farther than true motion!
float EvalCoarseSeedCostLds(int2 p, int lx, int ly, float2 v) {
    int2   maxC   = int2(g_dims) - int2(1, 1);
    int2   iv     = int2(round(v));
    float2 fp     = float2(p) + v;
    float  oobPen = IsInsideBounds(fp, float2(g_dims)) ? 0.0f : 0.30f;

    float3 centerRgb = s_cpmCol[ly][lx].rgb;
    float  costSum   = 0.0f;
    float  wSum      = 0.0f;
    [loop]
    for (int dy = -1; dy <= 1; ++dy) {
        [loop]
        for (int dx = -1; dx <= 1; ++dx) {
            float4 tc = s_cpmCol[ly + dy][lx + dx];
            uint   tC = s_cpmCen[ly + dy][lx + dx];
            int2   q  = clamp(p + int2(dx, dy), int2(0, 0), maxC);
            int2   qi = clamp(q + iv, int2(0, 0), maxC);
            float4 sc = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(q) + v, g_invDims), 0.0f);
            uint   sC = g_targCensus.Load(int3(qi, 0));

            float w     = (dx == 0 && dy == 0) ? 2.0f : exp(-ColorDiffYCoCg(centerRgb, tc.rgb) * 7.5f);
            float cDist = CensusDistanceNorm(tC, sC);
            float colD  = ColorDiffYCoCg(tc.rgb, sc.rgb);
            float edgD  = abs(tc.w - sc.w);
            costSum += w * (0.50f * cDist + 0.44f * colD + 0.06f * edgD);
            wSum    += w;
        }
    }
    return costSum / max(wSum, 1e-5f) + oobPen;
}

void ConsiderCandidate(float2 cand, float cost, inout float2 bestV, inout float bestC, inout float secondC) {
    float2 d = cand - bestV;
    float distSq = dot(d, d);
    if (cost < bestC) {
        if (distSq >= 2.25f) {
            secondC = min(secondC, bestC);
        }
        bestC = cost;
        bestV = cand;
    } else if (distSq >= 2.25f && cost < secondC) {
        secondC = cost;
    }
}

// ----------------------------------------------------------------------------
// Pass B1: CS_CpmCoarseSeed
// Coarsest-level CDDC star search + (0,0) + temporal warm-start + anti-alias distance prior.
// ----------------------------------------------------------------------------
static const int2 kCpmStarOffsets[32] = {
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
void CS_CpmCoarseSeed(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    LoadTemplateTileToLds(gid.xy, gidx);

    uint2 uPos = gid.xy * 8u + gtid.xy;
    if (uPos.x >= g_dims.x || uPos.y >= g_dims.y) {
        return;
    }
    int2 p  = int2(uPos);
    int  lx = int(gtid.x) + 2;
    int  ly = int(gtid.y) + 2;

    FrameMeta meta = g_frameMeta[0];
    if (meta.sceneCutFlag != 0u || g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlow[uPos] = float2(0.0f, 0.0f);
        g_outCost[uPos] = float2(1.0f, 1.0f);
        return;
    }

    // Explicit (0,0) anchor first (flicker-gated via dead-zone, relaxed under active camera pan).
    float  effFlick      = EffectiveFlickerFloor(meta.flickerFloor);
    float  prevGlobalSpd = (g_frameMeta[1].sceneCutFlag == 0u)
        ? length(SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY)))
        : 0.0f;
    float  panActive     = smoothstep(0.75f, 1.75f, prevGlobalSpd);
    float2 bestV         = float2(0.0f, 0.0f);
    float  zeroRawCost   = EvalCoarseSeedCostLds(p, lx, ly, bestV);
    float  bestC         = zeroRawCost - (g_zeroBias + 0.35f * effFlick) * (1.0f - panActive);
    float  secondC       = 1.0f;

    // Temporal warm-start (fractional preserved).
    if ((g_passFlags & 2u) != 0u) {
        float2 tv = SanitizeFlow(g_temporalFlow.Load(int3(p, 0)));
        float tc = EvalCoarseSeedCostLds(p, lx, ly, tv);
        ConsiderCandidate(tv, tc, bestV, bestC, secondC);
    }

    // Test half-pixel ring around (0,0) first so small/medium shifts avoid integer coarse aliasing.
    static const float2 kHalfRing[8] = {
        float2(-0.5f,  0.0f), float2( 0.5f,  0.0f), float2( 0.0f, -0.5f), float2( 0.0f,  0.5f),
        float2(-0.5f, -0.5f), float2( 0.5f, -0.5f), float2(-0.5f,  0.5f), float2( 0.5f,  0.5f)
    };
    [loop]
    for (int h = 0; h < 8; ++h) {
        float2 cand = kHalfRing[h];
        float cc = EvalCoarseSeedCostLds(p, lx, ly, cand) + 0.004f * (1.0f - 0.75f * panActive);
        ConsiderCandidate(cand, cc, bestV, bestC, secondC);
    }

    // CDDC star search around (0,0) with static/texture-adaptive anti-alias distance prior:
    // preserves flat HUD & S2 checkerboard static lock while letting fast low-contrast motion flow!
    float cEdge     = s_cpmCol[ly][lx].w;
    float texMask   = smoothstep(0.015f, 0.050f, cEdge);
    float priorGain = (zeroRawCost < 0.040f || effFlick > 0.006f)
        ? (0.009f + 0.35f * effFlick)
        : lerp(0.0015f, 0.009f + 0.35f * effFlick, texMask * (1.0f - 0.80f * panActive));
    [loop]
    for (uint k = 0u; k < 32u; ++k) {
        float2 cand = float2(kCpmStarOffsets[k]);
        float distPrior = priorGain * log2(1.0f + length(cand));
        float cc = EvalCoarseSeedCostLds(p, lx, ly, cand) + distPrior;
        ConsiderCandidate(cand, cc, bestV, bestC, secondC);
    }

    // 2-stage fractional polish around coarse winner: +/-1 & +/-0.5 (8-dir), then +/-0.25 (8-dir)
    // so diagonal large-step cel motion (e.g. (-14, +3) -> (-0.875, +0.1875) at L4) locks accurately!
    float2 baseV = bestV;
    static const float2 kCoarseOff1[8] = {
        float2(-1.0f,  0.0f), float2( 1.0f,  0.0f), float2( 0.0f, -1.0f), float2( 0.0f,  1.0f),
        float2(-0.5f, -0.5f), float2( 0.5f, -0.5f), float2(-0.5f,  0.5f), float2( 0.5f,  0.5f)
    };
    [loop]
    for (int r1 = 0; r1 < 8; ++r1) {
        float2 cand = baseV + kCoarseOff1[r1];
        float distPrior = priorGain * log2(1.0f + length(cand));
        float cc = EvalCoarseSeedCostLds(p, lx, ly, cand) + distPrior;
        ConsiderCandidate(cand, cc, bestV, bestC, secondC);
    }

    baseV = bestV;
    static const float2 kCoarseOff2[8] = {
        float2(-0.5f,  0.0f), float2( 0.5f,  0.0f), float2( 0.0f, -0.5f), float2( 0.0f,  0.5f),
        float2(-0.25f, 0.0f), float2( 0.25f, 0.0f), float2( 0.0f, -0.25f), float2( 0.0f,  0.25f)
    };
    [loop]
    for (int r2 = 0; r2 < 8; ++r2) {
        float2 cand = baseV + kCoarseOff2[r2];
        float distPrior = 0.85f * priorGain * log2(1.0f + length(cand));
        float cc = EvalCoarseSeedCostLds(p, lx, ly, cand) + distPrior;
        ConsiderCandidate(cand, cc, bestV, bestC, secondC);
    }

    g_outFlow[uPos] = SanitizeFlow(bestV);
    g_outCost[uPos] = float2(bestC, max(secondC, bestC));
}

// ----------------------------------------------------------------------------
// Pass B2: CS_CpmJfaPropagate
// Deterministic Jump-Flood PatchMatch propagation with 5x5 split window.
// ----------------------------------------------------------------------------
static const int2 kThinCddcOffsets[16] = {
    int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2),
    int2(-4,  0), int2( 4,  0), int2( 0, -4), int2( 0,  4),
    int2(-6,  0), int2( 6,  0), int2( 0, -6), int2( 0,  6),
    int2(-4, -4), int2( 4, -4), int2(-4,  4), int2( 4,  4)
};

[numthreads(8, 8, 1)]
void CS_CpmJfaPropagate(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    LoadTemplateTileToLds(gid.xy, gidx);

    uint2 uPos = gid.xy * 8u + gtid.xy;
    if (uPos.x >= g_dims.x || uPos.y >= g_dims.y) {
        return;
    }
    int2 p    = int2(uPos);
    int2 maxC = int2(g_dims) - int2(1, 1);
    int  lx   = int(gtid.x) + 2;
    int  ly   = int(gtid.y) + 2;

    FrameMeta meta = g_frameMeta[0];
    if (meta.sceneCutFlag != 0u || g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlow[uPos] = float2(0.0f, 0.0f);
        g_outCost[uPos] = float2(1.0f, 1.0f);
        return;
    }

    bool initFromParent = (g_passFlags & 1u) != 0u;
    bool useTemporal    = (g_passFlags & 2u) != 0u;
    bool thinSeed       = (g_passFlags & 4u) != 0u;
    bool diagJfa        = (g_passFlags & 8u) != 0u;
    bool localRefine    = (g_passFlags & 16u) != 0u;

    // Compute local 3x3 max edge energy so flat textureless interiors inherit propagated flow cleanly.
    float localMaxEdge = s_cpmCol[ly][lx].w;
    [unroll]
    for (int ey = -1; ey <= 1; ++ey) {
        [unroll]
        for (int ex = -1; ex <= 1; ++ex) {
            localMaxEdge = max(localMaxEdge, s_cpmCol[ly + ey][lx + ex].w);
        }
    }
    float texMask = smoothstep(0.018f, 0.055f, localMaxEdge);

    // 1. Anchor explicit (0,0) on initFromParent; on subsequent JFA passes reuse the exact cached
    //    (bestC, secondC) from g_inCost directly (eliminates 2 full 13-tap split-window evals per JFA pass!).
    float  effFlick       = EffectiveFlickerFloor(meta.flickerFloor);
    float  prevGlobalSpd  = (g_frameMeta[1].sceneCutFlag == 0u)
        ? length(SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY)))
        : 0.0f;
    float  panActive      = smoothstep(0.75f, 1.75f, prevGlobalSpd);
    float  panRelaxMul    = 1.0f - panActive;
    float  dispPriorScale = (0.0008f + 0.42f * effFlick) * texMask * panRelaxMul;
    float  zeroBias       = (g_zeroBias + 0.65f * effFlick) * texMask * panRelaxMul;
    float2 bestV          = float2(0.0f, 0.0f);
    float  bestC          = 1e30f;
    float  secondC        = 1.0f;

    if (initFromParent) {
        float rawZeroC = EvalSplitWindowCostLds(p, lx, ly, bestV);
        bestC          = rawZeroC - zeroBias;

        // Test 2x2 coarse parent neighbors scaled continuously (de-unrolled + deduplicated!).
        float2 pc   = (float2(p) + 0.5f) * g_invDims * float2(g_parentDims) - 0.5f;
        int2   c0   = int2(floor(pc));
        int2   maxP = int2(g_parentDims) - int2(1, 1);
        float2 p0V  = float2(1e9f, 1e9f);
        float2 p1V  = float2(1e9f, 1e9f);
        [loop]
        for (int oy = 0; oy <= 1; ++oy) {
            [loop]
            for (int ox = 0; ox <= 1; ++ox) {
                int2 cp = clamp(c0 + int2(ox, oy), int2(0, 0), maxP);
                float2 pv = SanitizeFlow(g_inFlow.Load(int3(cp, 0))) * g_parentScale;
                bool isFirst = (ox == 0 && oy == 0);
                if (!isFirst && (dot(pv, pv) < 1e-6f || dot(pv - p0V, pv - p0V) < 1e-4f || dot(pv - p1V, pv - p1V) < 1e-4f)) {
                    continue;
                }
                float pcCost = (dot(pv, pv) < 1e-6f)
                    ? rawZeroC
                    : (EvalSplitWindowCostLds(p, lx, ly, pv) + dispPriorScale * log2(1.0f + length(pv)));
                if (isFirst) {
                    p0V = pv;
                    if (texMask < 0.15f && pcCost <= rawZeroC + 0.002f) {
                        bestV = pv;
                        bestC = pcCost;
                    } else {
                        ConsiderCandidate(pv, pcCost, bestV, bestC, secondC);
                    }
                } else {
                    if (p1V.x > 1e8f) p1V = pv;
                    ConsiderCandidate(pv, pcCost, bestV, bestC, secondC);
                }
            }
        }

        // Temporal warm-start (skipped on cut+1 via g_frameMeta[1].sceneCutFlag, single loop cuts 1 inline copy).
        if (useTemporal && g_frameMeta[1].sceneCutFlag == 0u) {
            float2 prevTv = float2(1e9f, 1e9f);
            [loop]
            for (uint ti = 0u; ti < 2u; ++ti) {
                int2 tp = (ti == 0u) ? p : clamp(p + int2(round(bestV)), int2(0, 0), maxC);
                float2 tv = SanitizeFlow(g_temporalFlow.Load(int3(tp, 0)));
                if (dot(tv, tv) > 1e-6f && dot(tv - bestV, tv - bestV) > 1e-4f && dot(tv - prevTv, tv - prevTv) > 1e-4f) {
                    ConsiderCandidate(tv, EvalSplitWindowCostLds(p, lx, ly, tv) + dispPriorScale * log2(1.0f + length(tv)), bestV, bestC, secondC);
                    prevTv = tv;
                }
            }
        }

        // Independent wide CDDC seed for thin fast-moving bars missed at L4.
        // Thin bars missed at L4 have clear color residual at bestV (> 0.032) on both Fwd & Bwd,
        // preserving S3 thin-occluder recall while skipping 16 evals on tracked textured backgrounds!
        float flickPen = 1.45f * effFlick;
        if (thinSeed && texMask > 0.25f && bestC > 0.075f + flickPen) {
            float3 bestWarpCol = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p) + bestV, g_invDims), 0.0f).rgb;
            if (ColorDiffYCoCg(s_cpmCol[ly][lx].rgb, bestWarpCol) > 0.032f) {
                [loop]
                for (uint k = 0u; k < 16u; ++k) {
                    float2 cand = float2(kThinCddcOffsets[k]);
                    float jumpPen = 0.055f + 0.011f * length(cand) + flickPen;
                    if (jumpPen >= bestC) continue;
                    float cc = EvalSplitWindowCostLds(p, lx, ly, cand) + jumpPen;
                    ConsiderCandidate(cand, cc, bestV, bestC, secondC);
                }
            }
        }
    } else {
        bestV = SanitizeFlow(g_inFlow.Load(int3(p, 0)));
        float2 curCostPair = g_inCost.Load(int3(p, 0));
        // Top level JFA (after CoarseSeed's symmetric 3x3) re-evaluates split-window cost once;
        // all L3/L2/L1 JFA passes reuse exact cached split-window cost directly!
        bestC = ((g_passFlags & 32u) != 0u)
            ? (EvalSplitWindowCostLds(p, lx, ly, bestV) + dispPriorScale * log2(1.0f + length(bestV)))
            : curCostPair.x;
        secondC = max(curCostPair.y, max(bestC, 0.05f));
    }

    // 2. Deterministic Jump-Flood spatial neighbor propagation ([loop] eliminates 4x code bloat!).
    if (g_jfaStep > 0u) {
        int s = int(g_jfaStep);
        static const int2 kJfaOrtho[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        static const int2 kJfaDiag[4]  = { int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1) };

        float3 centerRgb = s_cpmCol[ly][lx].rgb;
        [loop]
        for (int n = 0; n < 4; ++n) {
            int2 dOff = diagJfa ? (kJfaDiag[n] * s) : (kJfaOrtho[n] * s);
            int2 np   = clamp(p + dOff, int2(0, 0), maxC);
            float2 nv = SanitizeFlow(g_inFlow.Load(int3(np, 0)));
            if (dot(nv - bestV, nv - bestV) > 0.0625f) {
                float celOutlinePen = 0.0f;
                if (texMask < 0.20f) {
                    float colDiffN = ColorDiffYCoCg(centerRgb, g_tmplCol.Load(int3(np, 0)).rgb);
                    if (colDiffN > 0.08f) {
                        celOutlinePen = 0.08f;
                    }
                }
                float nc = EvalSplitWindowCostLds(p, lx, ly, nv) + dispPriorScale * log2(1.0f + length(nv)) + celOutlinePen;
                ConsiderCandidate(nv, nc, bestV, bestC, secondC);
            }
        }
    }

    // 3. Deterministic local CDDC refinement (+/-0.25, +/-0.5, +/-1) ([loop] cuts 12x icache bloat!).
    if (localRefine) {
        float2 centerV = bestV;
        static const float2 kLocOff[12] = {
            float2(-0.25f, 0.0f), float2( 0.25f, 0.0f), float2( 0.0f, -0.25f), float2( 0.0f,  0.25f),
            float2(-0.5f,  0.0f), float2( 0.5f,  0.0f), float2( 0.0f, -0.5f),  float2( 0.0f,  0.5f),
            float2(-1.0f,  0.0f), float2( 1.0f,  0.0f), float2( 0.0f, -1.0f),  float2( 0.0f,  1.0f)
        };
        [loop]
        for (int r = 0; r < 12; ++r) {
            float2 cand = centerV + kLocOff[r];
            float cc = EvalSplitWindowCostLds(p, lx, ly, cand) + dispPriorScale * log2(1.0f + length(cand));
            ConsiderCandidate(cand, cc, bestV, bestC, secondC);
        }
    }

    g_outFlow[uPos] = SanitizeFlow(bestV);
    g_outCost[uPos] = float2(bestC, max(secondC, bestC));
}

// ----------------------------------------------------------------------------
// Pass B3: CS_CpmConsistencyFill
// L2 Forward-Backward consistency separating disocclusion, 4-factor composite
// Confidence, and 8-direction background-biased hole fill.
// ----------------------------------------------------------------------------
Texture2D<float2> g_bwdFlowIn : register(t0);
Texture2D<float2> g_fwdFlowIn : register(t1);
Texture2D<float4> g_currColC  : register(t2);
Texture2D<uint>   g_currCenC  : register(t3);
Texture2D<float4> g_prevColC  : register(t4);
Texture2D<uint>   g_prevCenC  : register(t5);
// t6 = g_frameMeta
// t7 = g_inCost (bestCost, secondCost)

static const int2 kCpmDirs8[8] = {
    int2( 1,  0), int2(-1,  0), int2( 0,  1), int2( 0, -1),
    int2( 1,  1), int2(-1,  1), int2( 1, -1), int2(-1, -1)
};

[numthreads(16, 16, 1)]
void CS_CpmConsistencyFill(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dims.x || dtid.y >= g_dims.y) {
        return;
    }
    int2 p    = int2(dtid.xy);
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

    float2 vBwd    = SanitizeFlow(g_bwdFlowIn.Load(int3(p, 0)));
    float2 prevPos = float2(p) + vBwd;
    bool   oob     = !IsInsideBounds(prevPos, float2(g_dims));

    // 1. Forward-backward consistency (Sundaram relative + absolute criterion).
    float disocc = oob ? 1.0f : 0.0f;
    float fbConf = oob ? 0.0f : 1.0f;
    if (!oob && g_hasForward != 0u) {
        float2 vFwd    = SanitizeFlow(g_fwdFlowIn.SampleLevel(g_linearClamp, PixelToUv(prevPos, g_invDims), 0.0f));
        float2 sumV    = vBwd + vFwd;
        float  fbErrSq = dot(sumV, sumV);
        float  thresh  = 0.022f * (dot(vBwd, vBwd) + dot(vFwd, vFwd)) + 0.70f;
        float  fbRatio = fbErrSq / max(thresh, 0.35f);
        disocc = saturate((fbRatio - 0.75f) / 1.35f);
        fbConf = exp(-0.75f * fbRatio);
    }

    // 2. Photometric + Census residual.
    float4 cCurr = g_currColC.Load(int3(p, 0));
    uint   cenC  = g_currCenC.Load(int3(p, 0));
    float4 cPrev = g_prevColC.SampleLevel(g_linearClamp, PixelToUv(prevPos, g_invDims), 0.0f);
    uint   cenP  = g_prevCenC.Load(int3(clamp(int2(round(prevPos)), int2(0, 0), maxC), 0));

    float photoErr  = ColorDiffYCoCg(cCurr.rgb, cPrev.rgb);
    float cenErr    = CensusDistanceNorm(cenC, cenP);
    float matchErr  = 0.55f * photoErr + 0.45f * cenErr;
    float photoConf = exp(-5.0f * matchErr);

    if (!oob && g_hasForward == 0u) {
        disocc = saturate((matchErr - 0.14f) / 0.22f);
        fbConf = 1.0f - 0.75f * disocc;
    }

    // 3. Uniqueness margin from PatchMatch best vs second-best distinct candidate.
    float2 costPair   = g_inCost.Load(int3(p, 0));
    float  costMargin = max(0.0f, costPair.y - costPair.x);
    float  uniqueness = saturate(costMargin / (max(costPair.x, 0.0f) + 0.055f));

    // 4. Structure tensor aperture reliability.
    float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
    [unroll]
    for (int sy = -1; sy <= 1; ++sy) {
        [unroll]
        for (int sx = -1; sx <= 1; ++sx) {
            int2 q = clamp(p + int2(sx, sy), int2(0, 0), maxC);
            float3 cxp = g_currColC.Load(int3(clamp(q + int2( 1, 0), int2(0, 0), maxC), 0)).rgb;
            float3 cxm = g_currColC.Load(int3(clamp(q + int2(-1, 0), int2(0, 0), maxC), 0)).rgb;
            float3 cyp = g_currColC.Load(int3(clamp(q + int2( 0, 1), int2(0, 0), maxC), 0)).rgb;
            float3 cym = g_currColC.Load(int3(clamp(q + int2( 0,-1), int2(0, 0), maxC), 0)).rgb;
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

    float conf = saturate(fbConf * photoConf * (0.38f + 0.62f * uniqueness) * (0.28f + 0.72f * aperture));

    // 5. Edge-guided background-biased 8-direction hole filling for disoccluded regions.
    float2 outV = vBwd;
    if (disocc > 0.55f) {
        float  bestScore = -1.0f;
        float2 bestFill  = vBwd;
        [loop]
        for (int dir = 0; dir < 8; ++dir) {
            int2 stepDir = kCpmDirs8[dir];
            [loop]
            for (int r = 1; r <= 16; ++r) {
                int2 q = p + stepDir * r;
                if (q.x < 0 || q.y < 0 || q.x > maxC.x || q.y > maxC.y) {
                    break;
                }
                float2 qv = SanitizeFlow(g_bwdFlowIn.Load(int3(q, 0)));
                float2 qpPrev = float2(q) + qv;
                if (!IsInsideBounds(qpPrev, float2(g_dims))) {
                    continue;
                }
                bool qValid = true;
                if (g_hasForward != 0u) {
                    float2 qf = SanitizeFlow(g_fwdFlowIn.SampleLevel(g_linearClamp, PixelToUv(qpPrev, g_invDims), 0.0f));
                    float qErrSq = dot(qv + qf, qv + qf);
                    float qThr   = 0.025f * (dot(qv, qv) + dot(qf, qf)) + 0.75f;
                    qValid = (qErrSq <= qThr);
                }
                if (qValid) {
                    float3 qCol   = g_currColC.Load(int3(q, 0)).rgb;
                    float  colSim = exp(-ColorDiffYCoCg(cCurr.rgb, qCol) * 10.0f);
                    float  distW  = 1.0f / (1.0f + 0.08f * float(r));
                    float  score  = colSim * distW;
                    if (score > bestScore) {
                        bestScore = score;
                        bestFill  = qv;
                    }
                    break;
                }
            }
        }
        if (bestScore > 0.0f) {
            outV = bestFill;
        }
    }

    g_outFlow[dtid.xy] = SanitizeFlow(outV);
    g_outAux[dtid.xy]  = float4(conf, disocc, saturate(matchErr), aperture);
}

// ----------------------------------------------------------------------------
// Helper: Color-weighted 3x3 edge-aware vector median
// ----------------------------------------------------------------------------
float2 ComputeEdgeAwareMedian(int2 p, Texture2D<float2> flowTex, Texture2D<float4> colTex) {
    int2 maxC = int2(g_dims) - int2(1, 1);
    float3 c0 = colTex.Load(int3(p, 0)).rgb;
    float2 vArr[9];
    float  wArr[9];

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int idx = (dy + 1) * 3 + (dx + 1);
            int2 q  = clamp(p + int2(dx, dy), int2(0, 0), maxC);
            vArr[idx] = SanitizeFlow(flowTex.Load(int3(q, 0)));
            float3 cq = colTex.Load(int3(q, 0)).rgb;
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
    return bestV;
}

// ----------------------------------------------------------------------------
// Pass B4 (Pure CPM): CS_CpmMedianParabolic
// Edge-aware weighted median + L2-squared 2D parabolic sub-pixel fit (NO LK!).
// ----------------------------------------------------------------------------
float EvalPhotometricSqPatch3x3(int2 p, float2 v) {
    int2 maxC = int2(g_dims) - int2(1, 1);
    float oobPen = IsInsideBounds(float2(p) + v, float2(g_dims)) ? 0.0f : 0.0625f;
    float3 c0 = g_tmplCol.Load(int3(p, 0)).rgb;
    float sumErr = 0.0f;
    float sumW   = 0.0f;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(p + int2(dx, dy), int2(0, 0), maxC);
            float3 tc = g_tmplCol.Load(int3(q, 0)).rgb;
            float3 sc = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(q) + v, g_invDims), 0.0f).rgb;
            float3 d  = tc - sc;
            float  w  = exp(-ColorDiffYCoCg(c0, tc) * 9.0f);
            sumErr += w * (d.x * d.x + 0.72f * (d.y * d.y + d.z * d.z));
            sumW   += w;
        }
    }
    return sumErr / max(sumW, 1e-5f) + oobPen;
}

[numthreads(16, 16, 1)]
void CS_CpmMedianParabolic(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dims.x || dtid.y >= g_dims.y) {
        return;
    }
    int2 p = int2(dtid.xy);
    FrameMeta meta = g_frameMeta[0];
    if (meta.sceneCutFlag != 0u || g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlow[dtid.xy] = float2(0.0f, 0.0f);
        return;
    }

    float2 vMed = ComputeEdgeAwareMedian(p, g_inFlow, g_tmplCol);
    float  edge = g_tmplCol.Load(int3(p, 0)).w;
    float  texMask  = smoothstep(0.018f, 0.055f, edge);
    float  effFlick = EffectiveFlickerFloor(meta.flickerFloor);

    // 2D parabolic sub-pixel fit centered at vMed with finer step 0.35 px on L2-squared quadratic cost!
    const float h = 0.35f;
    float cZero = EvalPhotometricSqPatch3x3(p, vMed);
    float cXm   = EvalPhotometricSqPatch3x3(p, vMed + float2(-h,  0.0f));
    float cXp   = EvalPhotometricSqPatch3x3(p, vMed + float2( h,  0.0f));
    float cYm   = EvalPhotometricSqPatch3x3(p, vMed + float2( 0.0f, -h));
    float cYp   = EvalPhotometricSqPatch3x3(p, vMed + float2( 0.0f,  h));

    float2 subOff = h * float2(ParabolicOffset1D(cXm, cZero, cXp),
                               ParabolicOffset1D(cYm, cZero, cYp));
    float2 vSub = vMed + subOff;

    float  cSub  = EvalPhotometricSqPatch3x3(p, vSub);
    float2 bestV = (cSub + 1e-6f < cZero) ? vSub : vMed;
    float  bestE = sqrt(max(min(cSub, cZero), 0.0f));

    if (texMask > 0.20f) {
        float prevGlobalSpd = (g_frameMeta[1].sceneCutFlag == 0u)
            ? length(SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY)))
            : 0.0f;
        float panActive  = smoothstep(0.75f, 1.75f, prevGlobalSpd);
        float cOrigin    = sqrt(max(EvalPhotometricSqPatch3x3(p, float2(0.0f, 0.0f)), 0.0f));
        if ((panActive > 0.5f || length(bestV) > 0.75f) && effFlick <= 0.008f) {
            if (cOrigin < 0.045f && cOrigin + 0.003f < bestE && bestE > 1.15f * cOrigin) {
                bestV = float2(0.0f, 0.0f);
            }
        } else {
            float zeroMargin = (g_zeroBias + 0.65f * effFlick) * texMask * (1.0f - panActive);
            float relGate    = (effFlick > 0.008f) ? 0.32f : 0.84f;
            if (cOrigin <= bestE + zeroMargin && bestE > relGate * cOrigin) {
                bestV = float2(0.0f, 0.0f);
            }
        }
    }

    g_outFlow[dtid.xy] = SanitizeFlow(bestV);
}

// ----------------------------------------------------------------------------
// Pass B4b: CS_CpmMedianOnly
// Edge-aware weighted median (used for fwd cleanup and CPM-LK handoff to Stage 5).
// ----------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void CS_CpmMedianOnly(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dims.x || dtid.y >= g_dims.y) {
        return;
    }
    int2 p = int2(dtid.xy);
    if (g_frameMeta[0].sceneCutFlag != 0u || g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlow[dtid.xy] = float2(0.0f, 0.0f);
        return;
    }

    float2 vMed = ComputeEdgeAwareMedian(p, g_inFlow, g_tmplCol);
    g_outFlow[dtid.xy] = SanitizeFlow(vMed);
}
