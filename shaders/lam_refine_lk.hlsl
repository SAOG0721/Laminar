// SPDX-License-Identifier: MPL-2.0
#include "lam_common.hlsli"

// ============================================================================
// Variant A+B Fusion: Laminar-CPM-LK Stage 5
// Zero-array LDS-backed Inverse-Compositional Gauss-Newton (LK) sub-pixel
// refinement on zero-mean YCoCg gradients + strict OOB / cost-increase guard
// + 3-frame TAA shimmer suppression (protecting flat interiors & slow drift).
// ============================================================================

cbuffer LkConstants : register(b0) {
    uint2  g_dims;
    float2 g_invDims;
    uint2  g_srcFlowDims;
    float2 g_srcToDstScale; // float2(g_dims) / float2(g_srcFlowDims)
    uint   g_numIters;
    uint   g_upsampleInput; // 1 when running at L1 from L2 flow
    uint   g_hasPrev2;
    float  g_zeroBias;
};

SamplerState g_linearClamp : register(s0);

Texture2D<float4>           g_currCol    : register(t0);
Texture2D<float4>           g_prevCol    : register(t1);
Texture2D<float4>           g_prev2Col   : register(t2);
Texture2D<float2>           g_inFlow     : register(t3);
StructuredBuffer<FrameMeta> g_frameMeta  : register(t4);

RWTexture2D<float2>         g_outFlow    : register(u0);

groupshared float3 s_lkCol[14][14];

float EvalQuickColorCost3x3Lds(int2 p, int lx, int ly, float2 v) {
    float oobPen = IsInsideBounds(float2(p) + v, float2(g_dims)) ? 0.0f : 0.25f;
    float3 c0 = s_lkCol[ly][lx];
    float errSum = 0.0f;
    float wSum   = 0.0f;
    [loop]
    for (int dy = -1; dy <= 1; ++dy) {
        [loop]
        for (int dx = -1; dx <= 1; ++dx) {
            float3 tc = s_lkCol[ly + dy][lx + dx];
            float3 sc = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + int2(dx, dy)) + v, g_invDims), 0.0f).rgb;
            float w = exp(-ColorDiffYCoCg(c0, tc) * 9.0f);
            errSum += w * ColorDiffYCoCg(tc, sc);
            wSum   += w;
        }
    }
    return errSum / max(wSum, 1e-5f) + oobPen;
}

[numthreads(8, 8, 1)]
void CS_RefineInverseLK(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    int2 tileOrigin = int2(gid.xy) * 8 - int2(3, 3);
    int2 maxC       = int2(g_dims) - int2(1, 1);

    [unroll]
    for (uint iLoad = 0u; iLoad < 4u; ++iLoad) {
        uint idx = gidx + iLoad * 64u;
        if (idx < 196u) {
            uint ty = idx / 14u;
            uint tx = idx - ty * 14u;
            int2 sp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), maxC);
            s_lkCol[ty][tx] = g_currCol.Load(int3(sp, 0)).rgb;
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

    float centerEdge = g_currCol.Load(int3(p, 0)).w;
    float texMask    = smoothstep(0.018f, 0.055f, centerEdge);
    bool  prev2Valid = (g_hasPrev2 != 0u) && (g_frameMeta[1].sceneCutFlag == 0u);

    // Step 1: Acquire initial flow (direct L2, or conservative edge-aware L2 -> L1 selection).
    float2 initV = float2(0.0f, 0.0f);
    if (g_upsampleInput == 0u) {
        initV = SanitizeFlow(g_inFlow.Load(int3(p, 0)));
    } else {
        float2 sc     = (float2(p) + 0.5f) * g_invDims * float2(g_srcFlowDims) - 0.5f;
        int2   maxS   = int2(g_srcFlowDims) - int2(1, 1);
        int2   cNear  = clamp(int2(round(sc)), int2(0, 0), maxS);
        initV         = SanitizeFlow(g_inFlow.Load(int3(cNear, 0))) * g_srcToDstScale;
        float  bestE  = EvalQuickColorCost3x3Lds(p, lx, ly, initV);

        int2 base = int2(floor(sc));
        [loop]
        for (int oy = 0; oy <= 1; ++oy) {
            [loop]
            for (int ox = 0; ox <= 1; ++ox) {
                int2 sp = clamp(base + int2(ox, oy), int2(0, 0), maxS);
                float2 cand = SanitizeFlow(g_inFlow.Load(int3(sp, 0))) * g_srcToDstScale;
                float ce = EvalQuickColorCost3x3Lds(p, lx, ly, cand);
                // Require clear improvement over nearest parent to prevent L1 boundary speckle.
                if (ce + 0.006f < bestE) {
                    bestE = ce;
                    initV = cand;
                }
            }
        }
    }

    // Step 2: Color-weighted zero-mean 5x5 Hessian & weighted gradient sums from LDS.
    float3 centerYcc  = s_lkCol[ly][lx];
    float  wSum       = 0.0f;
    float  hxx        = 0.0f, hyy = 0.0f, hxy = 0.0f;
    float2 sumWGradY  = float2(0.0f, 0.0f);
    float2 sumWGradCo = float2(0.0f, 0.0f);
    float2 sumWGradCg = float2(0.0f, 0.0f);

    float oscD1Sum = 0.0f;
    float oscD2Sum = 0.0f;

    [loop]
    for (int dy = -2; dy <= 2; ++dy) {
        [loop]
        for (int dx = -2; dx <= 2; ++dx) {
            int tx = lx + dx;
            int ty = ly + dy;
            float3 c = s_lkCol[ty][tx];
            float  w = exp(-ColorDiffYCoCg(c, centerYcc) * 8.5f) * exp(-0.20f * float(dx * dx + dy * dy));
            wSum += w;

            float3 gx = 0.5f * (s_lkCol[ty][tx + 1] - s_lkCol[ty][tx - 1]);
            float3 gy = 0.5f * (s_lkCol[ty + 1][tx] - s_lkCol[ty - 1][tx]);

            hxx += w * (gx.x * gx.x + 0.65f * (gx.y * gx.y + gx.z * gx.z));
            hyy += w * (gy.x * gy.x + 0.65f * (gy.y * gy.y + gy.z * gy.z));
            hxy += w * (gx.x * gy.x + 0.65f * (gx.y * gy.y + gx.z * gy.z));

            sumWGradY  += w * float2(gx.x, gy.x);
            sumWGradCo += w * float2(gx.y, gy.y);
            sumWGradCg += w * float2(gx.z, gy.z);

            if (abs(dx) <= 1 && abs(dy) <= 1) {
                int2 q = clamp(p + int2(dx, dy), int2(0, 0), maxC);
                float3 p1 = g_prevCol.Load(int3(q, 0)).rgb;
                oscD1Sum += ColorDiffYCoCg(c, p1);
                if (prev2Valid) {
                    float3 p2 = g_prev2Col.Load(int3(q, 0)).rgb;
                    oscD2Sum += ColorDiffYCoCg(c, p2);
                }
            }
        }
    }

    float invWSum = 1.0f / max(wSum, 1e-5f);
    // Normalized LM damping matches [0,1] squared gradient scale so smooth sub-pixel motion converges cleanly!
    float damp    = 0.00010f * wSum + 0.010f * (hxx + hyy);
    float dxx     = hxx + damp;
    float dyy     = hyy + damp;
    float det     = dxx * dyy - hxy * hxy;

    // Tighter LK drift bound on L1 (1.0 L1 px == 2.0 full-res px) keeps CPM backbone rock solid.
    const float maxTotalDrift = (g_upsampleInput != 0u) ? 1.00f : 1.50f;

    float2 v = initV;
    if (det > 1e-9f && (hxx + hyy) > 0.00008f * wSum) {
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
                    float3 c  = s_lkCol[ty][tx];
                    float  w  = exp(-ColorDiffYCoCg(c, centerYcc) * 8.5f) * exp(-0.20f * float(dx * dx + dy * dy));
                    float3 gx = 0.5f * (s_lkCol[ty][tx + 1] - s_lkCol[ty][tx - 1]);
                    float3 gy = 0.5f * (s_lkCol[ty + 1][tx] - s_lkCol[ty - 1][tx]);

                    float2 uv = PixelToUv(float2(p + int2(dx, dy)) + v, g_invDims);
                    float3 s  = g_prevCol.SampleLevel(g_linearClamp, uv, 0.0f).rgb;
                    float3 r  = c - s;

                    sumWR  += w * r;
                    rawB.x += w * (gx.x * r.x + 0.65f * (gx.y * r.y + gx.z * r.z));
                    rawB.y += w * (gy.x * r.x + 0.65f * (gy.y * r.y + gy.z * r.z));
                }
            }

            float3 meanR = sumWR * invWSum;
            float2 b  = rawB - (sumWGradY * meanR.x + 0.65f * (sumWGradCo * meanR.y + sumWGradCg * meanR.z));
            float2 dv = float2(iHxx * b.x + iHxy * b.y, iHxy * b.x + iHyy * b.y);
            dv = clamp(dv, float2(-0.75f, -0.75f), float2(0.75f, 0.75f));
            v += dv;

            float2 totalDelta = v - initV;
            float  deltaLen   = length(totalDelta);
            if (deltaLen > maxTotalDrift) {
                v = initV + totalDelta * (maxTotalDrift / deltaLen);
            }

            if (dot(dv, dv) < 1e-5f) {
                break;
            }
        }
    }

    // Step 3: Strict validation with OOB penalty + 3x3 photometric check against incoming CPM vector.
    float errZero = 0.0f;
    float errInit = 0.0f;
    float errRef  = 0.0f;
    [loop]
    for (int dy2 = -2; dy2 <= 2; ++dy2) {
        [loop]
        for (int dx2 = -2; dx2 <= 2; ++dx2) {
            float3 c  = s_lkCol[ly + dy2][lx + dx2];
            float  w  = exp(-ColorDiffYCoCg(c, centerYcc) * 8.5f) * exp(-0.20f * float(dx2 * dx2 + dy2 * dy2));
            float3 sZ = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + int2(dx2, dy2)),         g_invDims), 0.0f).rgb;
            float3 sI = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + int2(dx2, dy2)) + initV, g_invDims), 0.0f).rgb;
            float3 sR = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(float2(p + int2(dx2, dy2)) + v,     g_invDims), 0.0f).rgb;
            errZero += w * ColorDiffYCoCg(c, sZ);
            errInit += w * ColorDiffYCoCg(c, sI);
            errRef  += w * ColorDiffYCoCg(c, sR);
        }
    }
    float oobInit = IsInsideBounds(float2(p) + initV, float2(g_dims)) ? 0.0f : 0.25f;
    float oobRef  = IsInsideBounds(float2(p) + v,     float2(g_dims)) ? 0.0f : 0.25f;
    errZero = errZero * invWSum;
    errInit = errInit * invWSum + oobInit;
    errRef  = errRef  * invWSum + oobRef;

    // Also guard local 3x3 cost so LK never degrades tight local alignment on edges/background.
    float err3Init = EvalQuickColorCost3x3Lds(p, lx, ly, initV);
    float err3Ref  = EvalQuickColorCost3x3Lds(p, lx, ly, v);

    float2 finalV = initV;
    float  finalE = errInit;
    if ((errRef + 0.00015f < errInit) && (err3Ref <= err3Init + 0.0012f)) {
        finalV = v;
        finalE = errRef;
    }

    // 3-frame oscillation check: locks periodic TAA jitter without hurting monotonic slow motion.
    float flickerLocal = 0.0f;
    bool  isMonotonic  = false;
    if (prev2Valid) {
        float d1Avg = oscD1Sum * (1.0f / 9.0f);
        float d2Avg = oscD2Sum * (1.0f / 9.0f);
        if (d1Avg > 0.004f && d2Avg < d1Avg * 0.48f) {
            flickerLocal = saturate((d1Avg - d2Avg) / max(d1Avg, 0.004f));
        }
        isMonotonic = (d1Avg > 0.0010f) && (d2Avg > d1Avg * 1.15f);
    }

    float effFlick      = EffectiveFlickerFloor(meta.flickerFloor);
    float prevGlobalSpd = (g_frameMeta[1].sceneCutFlag == 0u)
        ? length(SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY)))
        : 0.0f;
    float panActive     = smoothstep(0.75f, 1.75f, prevGlobalSpd);
    float maxJitterLen  = (g_upsampleInput != 0u) ? 1.35f : 0.90f;
    if (flickerLocal > 0.52f && length(finalV) < maxJitterLen && panActive < 0.5f) {
        finalV = float2(0.0f, 0.0f);
    } else if (!isMonotonic && texMask > 0.20f) {
        if (panActive > 0.5f) {
            if (errZero + 0.0035f < finalE && finalE > errZero * 1.18f) {
                finalV = float2(0.0f, 0.0f);
            }
        } else {
            float zeroMargin = (g_zeroBias + 0.65f * effFlick) * texMask * (1.0f - panActive);
            float relGate    = (effFlick > 0.008f) ? 0.32f : 0.84f;
            if (errZero <= finalE + zeroMargin && finalE > relGate * errZero) {
                finalV = float2(0.0f, 0.0f);
            } else if (g_upsampleInput != 0u && length(initV) < 0.12f && length(finalV) < 0.45f && finalE > 0.56f * errZero) {
                // Suppress L1 first-frame sharpening-pulse drift when L2 was already static!
                finalV = float2(0.0f, 0.0f);
            }
        }
    }

    g_outFlow[uPos] = SanitizeFlow(finalV);
}
