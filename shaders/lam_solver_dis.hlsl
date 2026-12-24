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

// Color-affinity weighted 3x3 Census + YCoCg + Edge patch cost at integer/fractional displacement.
// Color-affinity weighting stops background motion from dragging across static HUD & foreground edges!
float EvalDisPatchCost(int2 p, float2 v) {
    int2 maxC = int2(g_dims) - int2(1, 1);
    int2 iv   = int2(round(v));
    float2 fp = float2(p) + v;
    float oobPenalty = IsInsideBounds(fp, float2(g_dims)) ? 0.0f : 0.25f;

    float3 centerRgb = g_tmplCol.Load(int3(p, 0)).rgb;
    float costSum = 0.0f;
    float wSum    = 0.0f;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q  = clamp(p + int2(dx, dy), int2(0, 0), maxC);
            int2 qi = clamp(q + iv, int2(0, 0), maxC);

            float4 tc = g_tmplCol.Load(int3(q, 0));
            uint   tC = g_tmplCensus.Load(int3(q, 0));

            float2 uv = PixelToUv(float2(q) + v, g_invDims);
            float4 sc = g_targCol.SampleLevel(g_linearClamp, uv, 0.0f);
            uint   sC = g_targCensus.Load(int3(qi, 0));

            float w = (dx == 0 && dy == 0) ? 2.0f : exp(-ColorDiffYCoCg(centerRgb, tc.rgb) * 7.5f);
            float cDist = CensusDistanceNorm(tC, sC);
            float colD  = ColorDiffYCoCg(tc.rgb, sc.rgb);
            float edgD  = abs(tc.w - sc.w);
            costSum += w * (0.50f * cDist + 0.44f * colD + 0.06f * edgD);
            wSum    += w;
        }
    }
    return costSum / max(wSum, 1e-5f) + oobPenalty;
}

// ----------------------------------------------------------------------------
// Pass A1: CS_DisCoarseSeed
// Coarse CDDC star search (Census + YCoCg) + (0,0) + temporal warm-start.
// ----------------------------------------------------------------------------
static const int2 kDisCddcOffsets[28] = {
    int2(-1, -1), int2( 0, -1), int2( 1, -1), int2(-1,  0),
    int2( 1,  0), int2(-1,  1), int2( 0,  1), int2( 1,  1),
    int2( 0, -2), int2( 2, -2), int2( 2,  0), int2( 2,  2),
    int2( 0,  2), int2(-2,  2), int2(-2,  0), int2(-2, -2),
    int2( 0, -4), int2( 4, -4), int2( 4,  0), int2( 4,  4),
    int2( 0,  4), int2(-4,  4), int2(-4,  0), int2(-4, -4),
    int2( 0, -6), int2( 6,  0), int2( 0,  6), int2(-6,  0)
};

[numthreads(16, 16, 1)]
void CS_DisCoarseSeed(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dims.x || dtid.y >= g_dims.y) {
        return;
    }
    int2 p = int2(dtid.xy);
    FrameMeta meta = g_frameMeta[0];
    if (meta.sceneCutFlag != 0u || g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlow[dtid.xy] = float2(0.0f, 0.0f);
        return;
    }

    // Texture-gated (0,0) baseline (relaxed under active camera pan so low-contrast pan backgrounds flow cleanly!).
    float  cEdge         = g_tmplCol.Load(int3(p, 0)).w;
    float  texMask       = smoothstep(0.015f, 0.050f, cEdge);
    float  prevGlobalSpd = (g_frameMeta[1].sceneCutFlag == 0u)
        ? length(SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY)))
        : 0.0f;
    float  panActive     = smoothstep(0.75f, 1.75f, prevGlobalSpd);
    float2 bestV         = float2(0.0f, 0.0f);
    float  bestC         = EvalDisPatchCost(p, bestV) - (0.0010f + 0.35f * EffectiveFlickerFloor(meta.flickerFloor)) * texMask * (1.0f - panActive);

    // Temporal warm-start candidate.
    if (g_useTemporal != 0u && g_frameMeta[1].sceneCutFlag == 0u) {
        float2 tv = SanitizeFlow(g_temporalFlow.Load(int3(p, 0)));
        if (dot(tv, tv) > 1e-4f) {
            float tc = EvalDisPatchCost(p, tv);
            if (tc < bestC) {
                bestC = tc;
                bestV = tv;
            }
        }
    }

    // Test half-pixel ring around (0,0) first so small/medium shifts avoid integer coarse aliasing.
    static const float2 kHalfRing[8] = {
        float2(-0.5f,  0.0f), float2( 0.5f,  0.0f), float2( 0.0f, -0.5f), float2( 0.0f,  0.5f),
        float2(-0.5f, -0.5f), float2( 0.5f, -0.5f), float2(-0.5f,  0.5f), float2( 0.5f,  0.5f)
    };
    [unroll]
    for (int h = 0; h < 8; ++h) {
        float2 cand = kHalfRing[h];
        float c = EvalDisPatchCost(p, cand) + 0.005f * texMask;
        if (c < bestC) {
            bestC = c;
            bestV = cand;
        }
    }

    // Multi-ring CDDC star around (0,0) with soft anti-alias distance prior.
    [loop]
    for (uint k = 0u; k < 28u; ++k) {
        float2 cand = float2(kDisCddcOffsets[k]);
        float distPrior = 0.010f * log2(1.0f + length(cand));
        float c = EvalDisPatchCost(p, cand) + distPrior;
        if (c < bestC) {
            bestC = c;
            bestV = cand;
        }
    }

    // Refine +/-1 around coarse winner.
    float2 baseV = bestV;
    if (dot(baseV, baseV) > 1.5f) {
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float2 cand = baseV + float2(dx, dy);
                float distPrior = 0.010f * log2(1.0f + length(cand));
                float c = EvalDisPatchCost(p, cand) + distPrior;
                if (c < bestC) {
                    bestC = c;
                    bestV = cand;
                }
            }
        }
    }

    g_outFlow[dtid.xy] = SanitizeFlow(bestV);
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

groupshared float3 s_disCol[14][14];

[numthreads(8, 8, 1)]
void CS_DisRefine(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    int2 tileOrigin = int2(gid.xy) * 8 - int2(3, 3);
    int2 maxC       = int2(g_dims) - int2(1, 1);

    // Load 14x14 template color tile into LDS (196 texels across 64 threads).
    [unroll]
    for (uint iLoad = 0u; iLoad < 4u; ++iLoad) {
        uint idx = gidx + iLoad * 64u;
        if (idx < 196u) {
            uint ty = idx / 14u;
            uint tx = idx - ty * 14u;
            int2 sp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), maxC);
            s_disCol[ty][tx] = g_tmplCol.Load(int3(sp, 0)).rgb;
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

    // Step 1: Candidate initialization competition (texture-gated (0,0) vs parent vs temporal).
    float4 centerFeat    = g_tmplCol.Load(int3(p, 0));
    float  texMask       = smoothstep(0.018f, 0.055f, centerFeat.w);
    float  effFlick      = EffectiveFlickerFloor(meta.flickerFloor);
    float  prevGlobalSpd = (g_frameMeta[1].sceneCutFlag == 0u)
        ? length(SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY)))
        : 0.0f;
    float  panActive     = smoothstep(0.75f, 1.75f, prevGlobalSpd);
    float  effZeroBias   = (g_zeroBias + 0.45f * effFlick) * texMask * (1.0f - panActive);

    float  zeroPatchCost = EvalDisPatchCost(p, float2(0.0f, 0.0f));
    float2 initV = float2(0.0f, 0.0f);
    float  initC = zeroPatchCost - effZeroBias;

    if (g_sameLevelInit != 0u) {
        float2 sv = SanitizeFlow(g_parentFlow.Load(int3(p, 0)));
        float sc = EvalDisPatchCost(p, sv);
        if (sc < initC || (texMask < 0.15f && sc <= zeroPatchCost + 0.002f)) {
            initC = sc;
            initV = sv;
        }
    } else {
        float2 pc = (float2(p) + 0.5f) * g_invDims * float2(g_parentDims) - 0.5f;
        int2 c0   = int2(floor(pc));
        int2 maxP = int2(g_parentDims) - int2(1, 1);
        [loop]
        for (int oy = 0; oy <= 1; ++oy) {
            [loop]
            for (int ox = 0; ox <= 1; ++ox) {
                int2 cp = clamp(c0 + int2(ox, oy), int2(0, 0), maxP);
                float2 pv = SanitizeFlow(g_parentFlow.Load(int3(cp, 0))) * g_parentScale;
                float pcCost = EvalDisPatchCost(p, pv);
                if (pcCost < initC || (texMask < 0.15f && pcCost <= zeroPatchCost + 0.002f && dot(pv, pv) > dot(initV, initV))) {
                    initC = pcCost;
                    initV = pv;
                }
            }
        }
    }

    if (g_useTemporal != 0u && g_frameMeta[1].sceneCutFlag == 0u) {
        float2 tv = SanitizeFlow(g_temporalFlow.Load(int3(p, 0)));
        float tc = EvalDisPatchCost(p, tv);
        if (tc < initC) {
            initC = tc;
            initV = tv;
        }
    }

    if (g_enableThinSeed != 0u && texMask > 0.25f) {
        float flickPen = 1.05f * effFlick;
        [loop]
        for (uint k = 0u; k < 16u; ++k) {
            float2 cand = float2(kThinSeedOffsets[k]);
            float jumpPen = 0.042f + 0.009f * length(cand) + flickPen;
            float cc = EvalDisPatchCost(p, cand) + jumpPen;
            if (cc < initC) {
                initC = cc;
                initV = cand;
            }
        }
    }

    // Step 2: Zero-array LDS-backed Inverse-Compositional Gauss-Newton (DIS).
    float3 centerYcc = s_disCol[ly][lx];
    float  wSum = 0.0f;
    float  hxx = 0.0f, hyy = 0.0f, hxy = 0.0f;
    float2 sumWGradY  = float2(0.0f, 0.0f);
    float2 sumWGradCo = float2(0.0f, 0.0f);
    float2 sumWGradCg = float2(0.0f, 0.0f);

    [loop]
    for (int dy = -2; dy <= 2; ++dy) {
        [loop]
        for (int dx = -2; dx <= 2; ++dx) {
            int tx = lx + dx;
            int ty = ly + dy;
            float3 c = s_disCol[ty][tx];
            float  w = exp(-ColorDiffYCoCg(c, centerYcc) * 7.0f) * exp(-0.18f * float(dx * dx + dy * dy));
            wSum += w;

            float3 gx = 0.5f * (s_disCol[ty][tx + 1] - s_disCol[ty][tx - 1]);
            float3 gy = 0.5f * (s_disCol[ty + 1][tx] - s_disCol[ty - 1][tx]);

            hxx += w * (gx.x * gx.x + 0.65f * (gx.y * gx.y + gx.z * gx.z));
            hyy += w * (gy.x * gy.x + 0.65f * (gy.y * gy.y + gy.z * gy.z));
            hxy += w * (gx.x * gy.x + 0.65f * (gx.y * gy.y + gx.z * gy.z));

            sumWGradY  += w * float2(gx.x, gy.x);
            sumWGradCo += w * float2(gx.y, gy.y);
            sumWGradCg += w * float2(gx.z, gy.z);
        }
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
            for (int dy = -2; dy <= 2; ++dy) {
                [loop]
                for (int dx = -2; dx <= 2; ++dx) {
                    int tx = lx + dx;
                    int ty = ly + dy;
                    float3 c  = s_disCol[ty][tx];
                    float  w  = exp(-ColorDiffYCoCg(c, centerYcc) * 7.0f) * exp(-0.18f * float(dx * dx + dy * dy));
                    float3 gx = 0.5f * (s_disCol[ty][tx + 1] - s_disCol[ty][tx - 1]);
                    float3 gy = 0.5f * (s_disCol[ty + 1][tx] - s_disCol[ty - 1][tx]);

                    float2 uv = PixelToUv(float2(p + int2(dx, dy)) + v, g_invDims);
                    float3 s  = g_targCol.SampleLevel(g_linearClamp, uv, 0.0f).rgb;
                    float3 r  = c - s;

                    sumWR  += w * r;
                    rawB.x += w * (gx.x * r.x + 0.65f * (gx.y * r.y + gx.z * r.z));
                    rawB.y += w * (gy.x * r.x + 0.65f * (gy.y * r.y + gy.z * r.z));
                }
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

    // Step 3: Validate refined vector against initV and explicit (0,0) with OOB penalty
    // and 3-frame TAA shimmer suppression (protecting flat interiors & monotonic slow motion).
    bool prev2Valid = (g_hasPrev2 != 0u) && (g_frameMeta[1].sceneCutFlag == 0u);
    float errZero = 0.0f;
    float errInit = 0.0f;
    float errRef  = 0.0f;
    float oscD1   = 0.0f;
    float oscD2   = 0.0f;
    [loop]
    for (int dy2 = -2; dy2 <= 2; ++dy2) {
        [loop]
        for (int dx2 = -2; dx2 <= 2; ++dx2) {
            float3 c = s_disCol[ly + dy2][lx + dx2];
            float  w = exp(-ColorDiffYCoCg(c, centerYcc) * 7.0f) * exp(-0.18f * float(dx2 * dx2 + dy2 * dy2));
            float3 sZ = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + int2(dx2, dy2)),         g_invDims), 0.0f).rgb;
            float3 sI = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + int2(dx2, dy2)) + initV, g_invDims), 0.0f).rgb;
            float3 sR = g_targCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + int2(dx2, dy2)) + v,     g_invDims), 0.0f).rgb;
            errZero += w * ColorDiffYCoCg(c, sZ);
            errInit += w * ColorDiffYCoCg(c, sI);
            errRef  += w * ColorDiffYCoCg(c, sR);

            if (abs(dx2) <= 1 && abs(dy2) <= 1) {
                oscD1 += ColorDiffYCoCg(c, sZ);
                if (prev2Valid) {
                    int2 q = clamp(p + int2(dx2, dy2), int2(0, 0), maxC);
                    oscD2 += ColorDiffYCoCg(c, g_prev2Col.Load(int3(q, 0)).rgb);
                }
            }
        }
    }
    float oobInit = IsInsideBounds(float2(p) + initV, float2(g_dims)) ? 0.0f : 0.25f;
    float oobRef  = IsInsideBounds(float2(p) + v,     float2(g_dims)) ? 0.0f : 0.25f;
    errZero = errZero * invWSum;
    errInit = errInit * invWSum + oobInit;
    errRef  = errRef  * invWSum + oobRef;

    float2 finalV = v;
    float  finalE = errRef;
    if (errInit <= finalE + 0.00015f) {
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
    if (flickerLocal > 0.52f && length(finalV) < maxJitterLen && panActive < 0.5f) {
        finalV = float2(0.0f, 0.0f);
    } else if (!isMonotonic && texMask > 0.20f) {
        if (panActive > 0.5f) {
            // During active camera pan, ONLY snap back to (0,0) when static strictly beats motion
            // (protects crisp static HUD while preventing exact-tie 1D panning stripes from stalling!).
            if (errZero + 0.0035f < finalE && finalE > errZero * 1.18f) {
                finalV = float2(0.0f, 0.0f);
            }
        } else {
            float zeroMargin = (g_zeroBias + 0.65f * effFlick) * texMask * (1.0f - panActive);
            float relGate    = (effFlick > 0.008f) ? 0.32f : 0.84f;
            if (errZero <= finalE + zeroMargin && finalE > relGate * errZero) {
                finalV = float2(0.0f, 0.0f);
            } else if (g_levelIndex == 1u && length(initV) < 0.12f && length(finalV) < 0.45f && finalE > 0.58f * errZero) {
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

    // 5. Background-biased 8-direction hole filling for disoccluded/OOB pixels.
    float2 outV = vBwd;
    if (disocc > 0.55f) {
        float  bestScore = -1.0f;
        float2 bestFill  = vBwd;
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
                    float3 qCol = g_currCol.Load(int3(q, 0)).rgb;
                    float colSim = exp(-ColorDiffYCoCg(cCurr.rgb, qCol) * 8.0f);
                    // Strong background bias: disoccluded pixels belong to slower uncovered background!
                    float bgBias = 1.0f / (1.0f + 0.36f * length(qv));
                    float distW  = 1.0f / (1.0f + 0.08f * float(r));
                    float score  = colSim * bgBias * distW;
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
            float w = exp(-ColorDiffYCoCg(c0, cq) * 14.0f);
            wArr[idx] = (dx == 0 && dy == 0) ? (w * 1.35f) : w;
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
