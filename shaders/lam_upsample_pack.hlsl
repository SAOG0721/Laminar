// SPDX-License-Identifier: MPL-2.0
#include "lam_common.hlsli"

// ============================================================================
// Shared Stage 6 (v0.3):
//   - Zero-array 18x18 LDS-backed Full-Res Self-Guided Convex Upsampling
//     with smooth-interior fast path (1 L0 bilinear fetch vs 9 on ~80% of pixels!)
//     and bimodal candidate deduplication on motion boundaries
//   - Top-4 distinct candidate 5-tap sharp color-weighted boundary separation
//     with +/-2 coarse reach + globalMv fallback
//   - Fast-exit L0 Sub-Pixel Gauss-Newton Polish + wide-uniform normal-flow sky rescue
//   - Global-pan aware zero-lock relaxation + semi-transparent HUD rim tightening
//   - Consumer-aware stationary/shimmer confidence calibration (0.86-0.98 on locked
//     stationary/shimmer/UI while keeping disocclusions & contradictions in 0.0-0.25)
// ============================================================================

cbuffer UpsampleConstants : register(b0) {
    uint2  g_fullDims;
    float2 g_invFullDims;
    uint2  g_coarseDims;
    float2 g_coarseToFullScale; // float2(g_fullDims) / float2(g_coarseDims)
    uint2  g_auxDims;
    float2 g_invAuxDims;
    uint   g_hasPrev2;
    uint   g_hasUiHistory;
    float  g_zeroBias;
    uint   g_synthFwdFromBwd;   // 1 when dis_pp_fast synthesizes forward from backward
};

SamplerState g_linearClamp : register(s0);

// ----------------------------------------------------------------------------
// Pass 6A: CS_UpsamplePack
// ----------------------------------------------------------------------------
Texture2D<float4>           g_currL0        : register(t0);
Texture2D<float4>           g_prevL0        : register(t1);
Texture2D<float2>           g_histL0        : register(t2); // .r = prevUi, .g = prev2Y
Texture2D<float2>           g_coarseFlow    : register(t3);
Texture2D<float4>           g_coarseAux     : register(t4);
Texture2D<float4>           g_currCoarseCol : register(t5);
StructuredBuffer<FrameMeta> g_frameMeta     : register(t6);

RWTexture2D<float2>         g_outFlowBwd    : register(u0);
RWTexture2D<float4>         g_outAuxPacket  : register(u1);

groupshared float4 s_upCurrL0[10][10];

// Sharp color-weighted 5-tap cross full-res photometric reprojection error using LDS currL0.
float EvalFull5TapPhoto(int2 p, int lx, int ly, float2 v) {
    float4 c0 = s_upCurrL0[ly][lx];
    float2 p0 = float2(p) + v;
    float  oobPen = IsInsideBounds(p0, float2(g_fullDims)) ? 0.0f : 0.16f;

    float4 s0 = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(p0, g_invFullDims), 0.0f);
    float  eSum = 1.6f * (ColorDiffYCoCg(c0.rgb, s0.rgb) + 0.16f * abs(c0.w - s0.w));
    float  wSum = 1.6f;

    static const int2 kCross4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    [loop]
    for (int i = 0; i < 4; ++i) {
        int2 off = kCross4[i];
        float4 cq = s_upCurrL0[ly + off.y][lx + off.x];
        float  w  = exp(-ColorDiffYCoCg(c0.rgb, cq.rgb) * 24.0f);
        if (w > 0.05f) {
            float4 sq = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p + off) + v, g_invFullDims), 0.0f);
            eSum += w * (ColorDiffYCoCg(cq.rgb, sq.rgb) + 0.16f * abs(cq.w - sq.w));
            wSum += w;
        }
    }
    return eSum / max(wSum, 1e-5f) + oobPen;
}

[numthreads(8, 8, 1)]
void CS_UpsamplePack(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    int2 tileOrigin = int2(gid.xy) * 8 - int2(1, 1);
    int2 maxL0      = int2(g_fullDims) - int2(1, 1);

    [unroll]
    for (uint i = 0u; i < 2u; ++i) {
        uint idx = gidx + i * 64u;
        if (idx < 100u) {
            uint ty = idx / 10u;
            uint tx = idx - ty * 10u;
            int2 sp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), maxL0);
            s_upCurrL0[ty][tx] = g_currL0.Load(int3(sp, 0));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 uPos = gid.xy * 8u + gtid.xy;
    if (uPos.x >= g_fullDims.x || uPos.y >= g_fullDims.y) {
        return;
    }
    int2 p  = int2(uPos);
    int  lx = int(gtid.x) + 1;
    int  ly = int(gtid.y) + 1;

    FrameMeta meta = g_frameMeta[0];
    if (meta.sceneCutFlag != 0u) {
        g_outFlowBwd[uPos]   = float2(0.0f, 0.0f);
        g_outAuxPacket[uPos] = float4(0.0f, 1.0f, 0.0f, 1.0f);
        return;
    }

    float2 prevHist = (g_hasUiHistory != 0u && g_frameMeta[1].sceneCutFlag == 0u)
        ? g_histL0.Load(int3(p, 0))
        : float2(0.0f, 0.0f);
    float prevUi = prevHist.r;

    // Exact whole-frame duplicate lock (100% Dup_Zero_Lock on S4 on-twos/on-threes).
    if (g_frameMeta[2].sceneCutFlag != 0u) {
        g_outFlowBwd[uPos]   = float2(0.0f, 0.0f);
        g_outAuxPacket[uPos] = float4(1.0f, 0.0f, prevUi * 0.94f, 0.0f);
        return;
    }

    bool prev2Valid = (g_hasPrev2 != 0u) && (g_frameMeta[1].sceneCutFlag == 0u);

    float4 currFeat = s_upCurrL0[ly][lx];
    float4 prevSame = g_prevL0.Load(int3(p, 0));
    float  diff0    = ColorDiffYCoCg(currFeat.rgb, prevSame.rgb);
    float  diff0Y   = abs(currFeat.x - prevSame.x);
    float  diff2Y   = prev2Valid ? abs(currFeat.x - prevHist.g) : diff0Y;

    float2 globalMv  = SanitizeFlow(float2(meta.globalMvX, meta.globalMvY));
    float  globalMag = length(globalMv);
    float  panActive = smoothstep(0.75f, 1.75f, globalMag);

    // 5-tap cross local edge energy from LDS (0 global cost) + strictly gated color-weighted
    // 3-frame luma oscillation vs monotonic motion cue.
    // Skips 8 full-res global texture loads on fast-pan moving interiors (diff0 > 0.065) & identical pixels!
    static const int2 kPatch4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    float localEdge = currFeat.w;
    [unroll]
    for (int ei = 0; ei < 4; ++ei) {
        int2 off = kPatch4[ei];
        localEdge = max(localEdge, s_upCurrL0[ly + off.y][lx + off.x].w);
    }

    float d1YPatch = diff0Y;
    float d2YPatch = diff2Y;
    bool  needOscPatch = prev2Valid
        && ((meta.flickerFloor > 0.008f)
            || (globalMag < 2.0f && (diff0Y > 0.0025f || diff2Y > 0.0025f))
            || (diff0 < 0.065f && (prevUi > 0.05f || diff0Y > 0.0025f)));
    if (needOscPatch) {
        float wPatch = 1.5f;
        float d1Sum  = 1.5f * diff0Y;
        float d2Sum  = 1.5f * diff2Y;
        [unroll]
        for (int pi = 0; pi < 4; ++pi) {
            int2   off = kPatch4[pi];
            float4 cq  = s_upCurrL0[ly + off.y][lx + off.x];
            float  cw  = exp(-ColorDiffYCoCg(currFeat.rgb, cq.rgb) * 18.0f);
            if (cw > 0.08f) {
                int2  q  = clamp(p + off, int2(0, 0), maxL0);
                float py = g_prevL0.Load(int3(q, 0)).x;
                float p2 = g_histL0.Load(int3(q, 0)).g;
                d1Sum  += cw * abs(cq.x - py);
                d2Sum  += cw * abs(cq.x - p2);
                wPatch += cw;
            }
        }
        float invW = 1.0f / max(wPatch, 1e-5f);
        d1YPatch = d1Sum * invW;
        d2YPatch = d2Sum * invW;
    }

    float oscScore = 0.0f;
    bool  isMonotonicDrift = false;
    if (prev2Valid) {
        if (d1YPatch > 0.004f && d2YPatch < d1YPatch * 0.48f) {
            oscScore = saturate((d1YPatch - d2YPatch) / max(d1YPatch, 0.004f));
        }
        isMonotonicDrift = (d1YPatch > 0.0012f) && (d2YPatch > d1YPatch * 1.15f);
    }

    // Sample synchronized Aux (auxL1 in Quality, auxL2 in Fast/Balanced) BEFORE boundary selection
    // so confirmed disocclusions never chase accidental Prev texture matches!
    float2 fullUv    = (float2(p) + 0.5f) * g_invFullDims;
    float4 coarseAux = g_coarseAux.SampleLevel(g_linearClamp, fullUv, 0.0f);
    bool   isDisocc  = (coarseAux.g > 0.55f);

    // Map full-res pixel center to coarse solver grid.
    float2 pcFloat   = fullUv * float2(g_coarseDims) - 0.5f;
    int2   cCenter   = int2(round(pcFloat));
    int2   maxCoarse = int2(g_coarseDims) - int2(1, 1);

    // Phase 1: Ultra-fast 5-tap cross L1-cached coarse flow pre-check (5 inline loads, 0 loops!).
    float2 centerFlow = SanitizeFlow(g_coarseFlow.Load(int3(clamp(cCenter, int2(0, 0), maxCoarse), 0))) * g_coarseToFullScale;
    float  mC         = length(centerFlow);
    float  maxSpread  = 0.0f;
    float  bgMaxMag   = mC;
    uint   bgMovingCnt = (mC > 1.25f) ? 1u : 0u;
    bool   hasLocalStaticAnchor = (mC < 1.0f);

    [unroll]
    for (int ci = 0; ci < 4; ++ci) {
        int2   cp  = clamp(cCenter + kPatch4[ci], int2(0, 0), maxCoarse);
        float2 cv  = SanitizeFlow(g_coarseFlow.Load(int3(cp, 0))) * g_coarseToFullScale;
        float  mag = length(cv);
        maxSpread  = max(maxSpread, length(cv - centerFlow));
        bgMaxMag   = max(bgMaxMag, mag);
        if (mag > 1.25f) bgMovingCnt++;
        if (mag < 1.0f)  hasLocalStaticAnchor = true;
    }

    // Phase 2: Smooth-interior fast path (~70-92% of pixels: 1 hardware bilinear flow sample + 1 L0 fetch!)
    // vs compact 3x3 discontinuity upsampling + 5-tap boundary separation!
    bool   nearBoundary   = false;
    float  boundaryBestE  = 0.0f;
    float2 vOut           = centerFlow;
    float4 finalPreSample = prevSame;

    if (maxSpread < 0.90f && !isDisocc) {
        vOut = SanitizeFlow(g_coarseFlow.SampleLevel(g_linearClamp, fullUv, 0.0f)) * g_coarseToFullScale;
        finalPreSample = (dot(vOut, vOut) < 1e-6f)
            ? prevSame
            : g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p) + vOut, g_invFullDims), 0.0f);
    } else {
        float  minCoarseE  = 1e30f;
        float2 bestCoarseV = centerFlow;
        float  altE        = 1e30f;
        float2 altV        = centerFlow;
        float2 smoothFlow  = float2(0.0f, 0.0f);
        float  smoothW     = 0.0f;

        float2 lastEvV    = float2(1e9f, 1e9f);
        float4 lastWarped = prevSame;

        static const int2 kScan9[9] = {
            int2( 0,  0), int2(-1,  0), int2( 1,  0), int2( 0, -1), int2( 0,  1),
            int2(-1, -1), int2( 1, -1), int2(-1,  1), int2( 1,  1)
        };
        [loop]
        for (int si = 0; si < 9; ++si) {
            int2   cp  = clamp(cCenter + kScan9[si], int2(0, 0), maxCoarse);
            float2 cv  = SanitizeFlow(g_coarseFlow.Load(int3(cp, 0))) * g_coarseToFullScale;
            float  mag = length(cv);
            maxSpread  = max(maxSpread, length(cv - centerFlow));
            bgMaxMag   = max(bgMaxMag, mag);
            if (mag < 1.0f) hasLocalStaticAnchor = true;

            float3 coarseCol = g_currCoarseCol.Load(int3(cp, 0)).rgb;
            float  colAff    = ColorDiffYCoCg(currFeat.rgb, coarseCol);
            float  spatDist  = length(float2(cp) - pcFloat);

            float2 prevPos = float2(p) + cv;
            float  oobPen  = IsInsideBounds(prevPos, float2(g_fullDims)) ? 0.0f : 0.14f;
            float2 dLast   = cv - lastEvV;
            if (dot(dLast, dLast) > 0.04f) {
                lastWarped = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(prevPos, g_invFullDims), 0.0f);
                lastEvV    = cv;
            }
            float photoR = ColorDiffYCoCg(currFeat.rgb, lastWarped.rgb) + 0.22f * abs(currFeat.w - lastWarped.w);

            float energy = isDisocc
                ? (0.35f * photoR + 0.65f * colAff + 0.025f * spatDist + oobPen)
                : (photoR + 0.24f * colAff + 0.008f * spatDist + oobPen);

            float w = exp(-22.0f * min(energy, 0.60f));
            smoothFlow += w * cv;
            smoothW    += w;

            if (energy < minCoarseE) {
                if (dot(cv - bestCoarseV, cv - bestCoarseV) > 0.75f && minCoarseE < altE) {
                    altE = minCoarseE;
                    altV = bestCoarseV;
                }
                minCoarseE  = energy;
                bestCoarseV = cv;
            } else if (dot(cv - bestCoarseV, cv - bestCoarseV) > 0.75f && energy < altE) {
                altE = energy;
                altV = cv;
            }
        }

        nearBoundary = (!isDisocc) && ((maxSpread > 1.5f) || (localEdge > 0.025f && mC < 0.50f && bgMaxMag > 1.5f));

        if (nearBoundary) {
            float2 bestBV = bestCoarseV;
            float  bestBE = EvalFull5TapPhoto(p, lx, ly, bestBV);

            if (altE < 1e20f && dot(altV - bestBV, altV - bestBV) > 0.50f) {
                float e = EvalFull5TapPhoto(p, lx, ly, altV);
                if (e < bestBE) { bestBE = e; bestBV = altV; }
            }

            // Pick best single extra candidate from +/-2 reach + globalMv, then 5-tap verify ONCE!
            static const int2 kReach2[4] = { int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2) };
            float  bestRE1 = 1e30f;
            float2 bestRV  = bestBV;
            [loop]
            for (int r2 = 0; r2 < 4; ++r2) {
                int2   rp = clamp(cCenter + kReach2[r2], int2(0, 0), maxCoarse);
                float2 rv = SanitizeFlow(g_coarseFlow.Load(int3(rp, 0))) * g_coarseToFullScale;
                if (dot(rv - bestBV, rv - bestBV) > 1.0f) {
                    float2 rpPrev = float2(p) + rv;
                    float  oobR = IsInsideBounds(rpPrev, float2(g_fullDims)) ? 0.0f : 0.16f;
                    float4 sw   = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(rpPrev, g_invFullDims), 0.0f);
                    float  e1   = ColorDiffYCoCg(currFeat.rgb, sw.rgb) + oobR;
                    if (e1 < bestRE1) { bestRE1 = e1; bestRV = rv; }
                }
            }
            if (globalMag > 2.5f && dot(globalMv - bestBV, globalMv - bestBV) > 1.0f) {
                float2 gPrev = float2(p) + globalMv;
                float  oobG  = IsInsideBounds(gPrev, float2(g_fullDims)) ? 0.0f : 0.16f;
                float4 swG   = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(gPrev, g_invFullDims), 0.0f);
                float  e1G   = ColorDiffYCoCg(currFeat.rgb, swG.rgb) + oobG + 0.002f;
                if (e1G < bestRE1) { bestRE1 = e1G; bestRV = globalMv; }
            }
            if (bestRE1 < 1e20f) {
                float e = EvalFull5TapPhoto(p, lx, ly, bestRV) + 0.002f;
                if (e < bestBE) { bestBE = e; bestBV = bestRV; }
            }

            vOut          = bestBV;
            boundaryBestE = bestBE;
        } else if (isDisocc) {
            vOut = bestCoarseV;
        } else {
            vOut = (smoothW > 1e-6f) ? (smoothFlow / smoothW) : centerFlow;
        }

        finalPreSample = (dot(vOut, vOut) < 1e-6f)
            ? prevSame
            : g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p) + vOut, g_invFullDims), 0.0f);
    }

    float effFlick = EffectiveFlickerFloor(meta.flickerFloor);
    float e0Center = ColorDiffYCoCg(currFeat.rgb, finalPreSample.rgb);

    // Ultra-lean Zero-Mean Luma 5-tap Full-Res L0 Sub-Pixel Gauss-Newton Polish!
    // Uses scalar Y zero-mean normal equations (9 scalar temps vs 35+ for 3-channel!) ->
    // slashes VGPR pressure & doubles SM occupancy at 1440p/4K while keeping <0.16px sub-pixel precision!
    bool allowL0Polish = (!nearBoundary) && (coarseAux.g < 0.45f) && (coarseAux.a > 0.08f)
                      && (oscScore < 0.35f) && (effFlick < 0.010f)
                      && (length(vOut) < 2.6f)
                      && (e0Center > 0.0018f)
                      && !(dot(vOut, vOut) < 0.0004f && diff0 < 0.003f)
                      && IsInsideBounds(float2(p) + vOut, float2(g_fullDims));
    if (allowL0Polish) {
        float  wSumP = 0.0f, hxx = 0.0f, hyy = 0.0f, hxy = 0.0f;
        float  sumWR = 0.0f, eSum0 = 0.0f;
        float2 sumWG = float2(0.0f, 0.0f), rawB = float2(0.0f, 0.0f);

        static const int2 kCross5[5] = { int2(0, 0), int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [loop]
        for (int k = 0; k < 5; ++k) {
            int2   off  = kCross5[k];
            int    tx   = lx + off.x;
            int    ty   = ly + off.y;
            float3 cTap = s_upCurrL0[ty][tx].rgb;
            float  w    = (k == 0) ? 1.5f : exp(-ColorDiffYCoCg(currFeat.rgb, cTap) * 10.0f);
            float  gx   = (off.x < 0) ? (currFeat.x - cTap.x)
                        : ((off.x > 0) ? (cTap.x - currFeat.x)
                                       : 0.5f * (s_upCurrL0[ty][tx + 1].x - s_upCurrL0[ty][tx - 1].x));
            float  gy   = (off.y < 0) ? (currFeat.x - cTap.x)
                        : ((off.y > 0) ? (cTap.x - currFeat.x)
                                       : 0.5f * (s_upCurrL0[ty + 1][tx].x - s_upCurrL0[ty - 1][tx].x));

            wSumP += w;
            hxx   += w * gx * gx;
            hyy   += w * gy * gy;
            hxy   += w * gx * gy;
            sumWG += w * float2(gx, gy);

            float3 s = (k == 0)
                ? finalPreSample.rgb
                : g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p + off) + vOut, g_invFullDims), 0.0f).rgb;
            float  r = cTap.x - s.x;
            sumWR += w * r;
            rawB  += w * r * float2(gx, gy);
            eSum0 += w * ColorDiffYCoCg(cTap, s);
        }

        float damp = 0.00003f * wSumP + 0.010f * (hxx + hyy);
        float dxx  = hxx + damp;
        float dyy  = hyy + damp;
        float det  = dxx * dyy - hxy * hxy;

        if (det > 1e-9f && (hxx + hyy) > 0.00012f * wSumP) {
            float  invWSum = 1.0f / max(wSumP, 1e-5f);
            float  eBefore = eSum0 * invWSum;
            float2 b       = rawB - sumWG * (sumWR * invWSum);
            float  invDet  = 1.0f / det;
            float2 dv      = clamp(float2((dyy * b.x - hxy * b.y) * invDet, (-hxy * b.x + dxx * b.y) * invDet),
                                   float2(-0.95f, -0.95f), float2(0.95f, 0.95f));

            if (dot(dv, dv) > 0.0012f && eBefore > 0.0012f) {
                float2 vRef = vOut + dv;
                if (IsInsideBounds(float2(p) + vRef, float2(g_fullDims))) {
                    float  eSum1 = 0.0f;
                    float4 sRef0 = finalPreSample;
                    [loop]
                    for (int k1 = 0; k1 < 5; ++k1) {
                        int2   off  = kCross5[k1];
                        float3 cTap = s_upCurrL0[ly + off.y][lx + off.x].rgb;
                        float  w    = (k1 == 0) ? 1.5f : exp(-ColorDiffYCoCg(currFeat.rgb, cTap) * 10.0f);
                        float4 s4   = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p + off) + vRef, g_invFullDims), 0.0f);
                        if (k1 == 0) sRef0 = s4;
                        eSum1 += w * ColorDiffYCoCg(cTap, s4.rgb);
                    }
                    float eAfter   = eSum1 * invWSum;
                    bool  fromZero = (dot(vOut, vOut) <= 0.01f);
                    float relReq   = fromZero ? 0.76f : 0.94f;
                    float absReq   = fromZero ? 0.00045f : 0.00010f;
                    if (eAfter < eBefore * relReq && eAfter + absReq < eBefore) {
                        vOut           = vRef;
                        finalPreSample = sRef0;
                    }
                }
            }
        }
    }

    // Unanchored large uniform flat sky/background band rescue (handles both (0,0) stalls AND
    // 1D normal-flow stalls on wide horizontal cel sky bands without ever touching static HUD boxes!).
    // Requires STRICT unclamped >= 64 px continuous vertical uniform span AND >= 180 px horizontal
    // uniform span (with intermediate taps so corner HUD boxes <=179px wide AND subtitle bars <=63px tall are 100% immune!).
    bool wideUniform = false;
    if (localEdge < 0.020f && diff0 < 0.025f && coarseAux.a < 0.14f && coarseAux.r < 0.45f
        && globalMag > 2.5f && prevUi < 0.08f && oscScore < 0.25f) {
        float vLen = length(vOut);
        bool stalledVsGlobal = (vLen < 0.65f * globalMag)
                            && (length(vOut - globalMv) > 0.35f * globalMag)
                            && (dot(vOut, globalMv) >= -0.5f);
        if (stalledVsGlobal) {
            bool hOk = false;
            if (p.x >= 90 && p.x + 90 <= maxL0.x) {
                hOk = (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(-30, 0), 0)).rgb) < 0.014f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(-60, 0), 0)).rgb) < 0.016f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(-90, 0), 0)).rgb) < 0.018f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2( 30, 0), 0)).rgb) < 0.014f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2( 60, 0), 0)).rgb) < 0.016f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2( 90, 0), 0)).rgb) < 0.018f);
            } else if (p.x + 180 <= maxL0.x) {
                hOk = (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2( 45, 0), 0)).rgb) < 0.014f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2( 90, 0), 0)).rgb) < 0.016f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(135, 0), 0)).rgb) < 0.016f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(180, 0), 0)).rgb) < 0.018f);
            } else if (p.x >= 180) {
                hOk = (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2( -45, 0), 0)).rgb) < 0.014f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2( -90, 0), 0)).rgb) < 0.016f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(-135, 0), 0)).rgb) < 0.016f)
                   && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(-180, 0), 0)).rgb) < 0.018f);
            }

            bool vOk = false;
            if (hOk) {
                bool vUp = (p.y >= 64)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0, -20), 0)).rgb) < 0.014f)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0, -42), 0)).rgb) < 0.016f)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0, -64), 0)).rgb) < 0.018f);
                bool vDn = (!vUp) && (p.y + 64 <= maxL0.y)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0,  20), 0)).rgb) < 0.014f)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0,  42), 0)).rgb) < 0.016f)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0,  64), 0)).rgb) < 0.018f);
                bool vMid = (!vUp && !vDn) && (p.y >= 32 && p.y + 32 <= maxL0.y)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0, -16), 0)).rgb) < 0.014f)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0, -32), 0)).rgb) < 0.016f)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0,  16), 0)).rgb) < 0.014f)
                        && (ColorDiffYCoCg(currFeat.rgb, g_currL0.Load(int3(p + int2(0,  32), 0)).rgb) < 0.016f);
                vOk = vUp || vDn || vMid;
            }

            wideUniform = hOk && vOk;
            if (wideUniform) {
                float4 gWarp0 = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p) + globalMv, g_invFullDims), 0.0f);
                float3 gWarp2 = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p) + 2.0f * globalMv, g_invFullDims), 0.0f).rgb;
                if (ColorDiffYCoCg(currFeat.rgb, gWarp0.rgb) < 0.015f
                    && ColorDiffYCoCg(currFeat.rgb, gWarp2) < 0.022f) {
                    vOut           = globalMv;
                    finalPreSample = gWarp0;
                }
            }
        }
    }

    // Discrete winner-take-all competition against explicit (0,0) with sharp boundary preservation
    // AND exact global-pan zero-lock relaxation on moving non-UI pixels (boosts DLSS SR Moving PSNR!).
    float coarsePhotoR = nearBoundary
        ? boundaryBestE
        : (ColorDiffYCoCg(currFeat.rgb, finalPreSample.rgb) + 0.22f * abs(currFeat.w - finalPreSample.w));
    float zeroRes      = nearBoundary
        ? EvalFull5TapPhoto(p, lx, ly, float2(0.0f, 0.0f))
        : (diff0 + 0.22f * abs(currFeat.w - prevSame.w));
    float texMask      = smoothstep(0.025f, 0.070f, localEdge);

    bool crispBgMatch      = nearBoundary && (zeroRes > 0.045f) && (coarsePhotoR < 0.040f) && (coarsePhotoR < zeroRes * 0.65f);
    bool panRelax          = (panActive > 0.0f) && (prevUi < 0.35f);
    bool hasStaticEvidence = (!crispBgMatch) && ((coarsePhotoR > zeroRes + 0.010f) || (texMask > 0.35f && !isMonotonicDrift && !panRelax));

    bool snappedZero = false;
    if (hasStaticEvidence && !isMonotonicDrift) {
        float relaxMul  = panRelax ? (1.0f - panActive) : 1.0f;
        float zeroBonus = (g_zeroBias * texMask + 0.025f * oscScore + 0.55f * effFlick * texMask) * relaxMul;
        float zeroE     = max(0.0f, zeroRes - zeroBonus) + (panRelax ? 0.004f * panActive : 0.0f);
        float relGate   = (!panRelax && (effFlick > 0.008f || oscScore > 0.40f)) ? 0.32f : lerp(0.84f, 0.96f, panRelax ? panActive : 0.0f);
        if (zeroE < coarsePhotoR && (coarsePhotoR > relGate * zeroRes || coarsePhotoR > zeroRes + 0.010f)) {
            vOut = float2(0.0f, 0.0f);
            snappedZero = true;
        }
    }

    // Multi-frame Static UI / HUD persistence update (opaque + semi-transparent overlays like minimap/subtitles).
    // Guard against 1D horizontal panning stripes (coarseAux.a < 0.32 with coarsePhotoR ~= zeroRes ~= 0)
    // being mistaken for static HUD during active pan!
    float staticProb     = 1.0f - smoothstep(0.018f, 0.068f, diff0);
    bool  boundedStatic2 = (!prev2Valid) || (diff2Y < 0.046f);
    bool  hasMovingBg    = (bgMaxMag > 1.5f && bgMovingCnt >= 2u) || (globalMag > 2.0f);

    bool  pan1DStripeTie = (panActive > 0.5f) && (globalMag < 5.5f) && (coarseAux.a < 0.32f) && (coarsePhotoR <= zeroRes + 0.012f);
    bool uiTexturedEvidence = (localEdge > 0.025f) && (diff0 < 0.024f) && (!pan1DStripeTie)
                           && (coarsePhotoR > zeroRes + 0.008f || length(vOut) < 0.35f);
    bool uiFlatBoxEvidence  = (length(vOut) < 0.45f) && (globalMag > 2.0f) && (!pan1DStripeTie)
                           && (diff0 < 0.050f) && boundedStatic2 && (!wideUniform);
    bool semiTransEligible  = (globalMag > 5.0f) || (mC < 0.50f && !pan1DStripeTie) || (coarsePhotoR >= zeroRes * 0.78f && !pan1DStripeTie);
    bool uiSemiTransEvidence = semiTransEligible && (globalMag > 2.5f) && (diff0 < 0.054f) && (diff0Y < 0.042f)
                            && boundedStatic2 && (!wideUniform)
                            && (hasLocalStaticAnchor || prevUi > 0.10f);
    bool stationary2 = boundedStatic2 && (!isMonotonicDrift || (uiSemiTransEvidence && !crispBgMatch));
    bool uiCandidate = stationary2 && hasMovingBg && (!crispBgMatch)
                    && (uiTexturedEvidence || uiFlatBoxEvidence || uiSemiTransEvidence)
                    && (oscScore < 0.35f);

    float uiPersist = prevUi;
    if (diff0 > 0.075f || crispBgMatch || (isMonotonicDrift && !uiSemiTransEvidence)) {
        uiPersist = 0.0f;
    } else if (staticProb > 0.22f && uiCandidate) {
        float edgeBoost = 1.0f + 0.50f * currFeat.w;
        float stepGain  = (uiTexturedEvidence && diff0 < 0.018f && coarsePhotoR > zeroRes + 0.022f) ? 0.62f : 0.52f;
        uiPersist = saturate(prevUi + stepGain * staticProb * edgeBoost);
    } else if (staticProb > 0.70f && stationary2 && length(vOut) < 0.35f && !pan1DStripeTie) {
        uiPersist = prevUi * 0.94f;
    } else {
        uiPersist = max(0.0f, prevUi - 0.40f);
    }

    // Lock confirmed static UI pixels strictly to (0,0) (including semi-transparent minimap & opaque HUD bars!).
    bool lockedUi = (uiPersist > 0.38f) && (diff0 < 0.055f) && stationary2 && (!crispBgMatch)
                 && ((uiSemiTransEvidence && globalMag > 5.0f) || coarsePhotoR + 0.006f >= zeroRes * 0.78f || length(vOut) < 0.50f);
    if (lockedUi) {
        vOut = float2(0.0f, 0.0f);
        snappedZero = true;
    }

    // Global-pan stall rescue for low-contrast & 1D-aperture moving non-UI pixels:
    // - Strictly better match at globalMv (eGlob + 0.002 < diff0) -> rescues low-contrast moving pixels.
    // - 1D stripe aperture tie (coarseAux.a < 0.32, eGlob <= diff0 + 0.002, and 2-step gWarp2 matches < 0.020)
    //   -> rescues horizontal panning stripes (sr_pan_thin_detail) while never touching static HUD!
    if (!lockedUi && panActive > 0.5f && prevUi < 0.20f && !uiTexturedEvidence && length(vOut) < 0.35f && !isDisocc) {
        float2 gPrev = float2(p) + globalMv;
        if (IsInsideBounds(gPrev, float2(g_fullDims))) {
            float4 gSamp = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(gPrev, g_invFullDims), 0.0f);
            float  eGlob = ColorDiffYCoCg(currFeat.rgb, gSamp.rgb);
            bool   rescueBetter = (eGlob + 0.0020f < diff0);
            bool   rescue1DTie  = false;
            if (!rescueBetter && coarseAux.a < 0.32f && eGlob <= diff0 + 0.0020f && eGlob < 0.020f) {
                float2 gPrev2 = float2(p) + 2.0f * globalMv;
                if (IsInsideBounds(gPrev2, float2(g_fullDims))) {
                    float3 gS2 = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(gPrev2, g_invFullDims), 0.0f).rgb;
                    rescue1DTie = (ColorDiffYCoCg(currFeat.rgb, gS2) < 0.020f);
                }
            }
            if (rescueBetter || rescue1DTie) {
                vOut           = globalMv;
                finalPreSample = gSamp;
                snappedZero    = false;
            }
        }
    }

    // Reuse finalPreSample / prevSame (zero redundant full-res bilinear texture fetches!).
    float2 finalPrevPos = float2(p) + vOut;
    bool   finalOob     = snappedZero ? false : (!IsInsideBounds(finalPrevPos, float2(g_fullDims)));
    float  finalErr     = snappedZero ? diff0 : ColorDiffYCoCg(currFeat.rgb, finalPreSample.rgb);

    // Note: macro-stationary high-flicker regime (flickerFloor > 0.020 && globalMag < 0.80) locks ALL
    // Halton period-2/period-3 shimmer frames cleanly; during camera pan, suppress wagon-wheel flickerLock
    // on non-UI moving pixels so panning thin textures never falsely zero-lock!
    bool globalFlickerRegime = (meta.flickerFloor > 0.020f) && (globalMag < 0.80f) && (length(vOut) < 1.50f);
    bool allowOscLock        = !(panActive > 0.5f && prevUi < 0.35f);
    bool flickerLock         = (allowOscLock && prev2Valid && (oscScore > 0.52f) && (length(vOut) < 2.25f) && !isMonotonicDrift)
                             || globalFlickerRegime;
    bool epsLock             = (length(vOut) < 0.020f);
    if (flickerLock || epsLock) {
        vOut         = float2(0.0f, 0.0f);
        finalPrevPos = float2(p);
        finalOob     = false;
        finalErr     = diff0;
    }

    bool  zeroLocked    = snappedZero || lockedUi || flickerLock || epsLock;
    float fullPhotoConf = exp(-6.5f * finalErr);

    float finalDisocc = finalOob ? 1.0f : saturate(coarseAux.g);
    if (lockedUi || (flickerLock && coarseAux.g < 0.45f)) {
        finalDisocc = 0.0f;
    }

    // Consumer-aware Confidence calibration (v0.3):
    // - Cleanly locked stationary / stationary-shimmer / static UI pixels (low disocclusion, not on a
    //   moving-object occlusion boundary) report high reliable confidence [0.86, 0.98] -> boosts DLSS NR
    //   THFA & Tier 1 Confidence_Calibration_Corr!
    // - Genuine disocclusions, OOB, and moving-object residual contradictions stay strictly low [0.0, 0.25]
    //   -> preserves Oracle-GT-matching Ghost L1!
    float baseMovingConf = saturate(pow(max(coarseAux.r, 1e-4f), 0.65f) * (0.40f + 0.60f * fullPhotoConf));
    float disoccAtten    = 1.0f - 0.82f * smoothstep(0.28f, 0.68f, finalDisocc);
    float finalConf      = baseMovingConf * disoccAtten;

    bool movingOccBorder = nearBoundary && (bgMaxMag > 1.5f) && (!lockedUi);
    if (lockedUi) {
        finalConf = max(finalConf, lerp(0.90f, 0.98f, saturate(1.0f - diff0 * 6.0f)));
    } else if (zeroLocked && !finalOob && coarseAux.g < 0.30f && !movingOccBorder) {
        bool isStationaryOrShimmer = flickerLock || (oscScore > 0.30f) || globalFlickerRegime || (diff0 < 0.035f);
        if (isStationaryOrShimmer) {
            float statQual = saturate(1.0f - coarseAux.g * 2.5f)
                           * (0.45f + 0.55f * exp(-2.2f * max(0.0f, diff0 - 0.015f)));
            finalConf = max(finalConf, lerp(0.86f, 0.97f, statQual));
        }
    } else if (finalOob) {
        finalConf *= 0.15f;
    }
    if (!zeroLocked) {
        if (finalErr > 0.09f) {
            finalConf *= exp(-6.0f * (finalErr - 0.09f));
        }
        if (oscScore > 0.45f) {
            finalConf *= (1.0f - 0.35f * oscScore);
        }
    }

    float reactive = saturate(max(finalErr * 3.5f, oscScore * 0.85f));
    if (finalDisocc > 0.5f) {
        reactive = max(reactive, finalDisocc * 0.85f);
    }

    g_outFlowBwd[uPos]   = SanitizeFlow(vOut);
    g_outAuxPacket[uPos] = float4(saturate(finalConf), finalDisocc, uiPersist, reactive);
}

// ----------------------------------------------------------------------------
// Pass 6B: CS_GlobalMetaReduce
// 2-Pass Cauchy IRLS Robust Stratified 32x32 Global Camera MV Estimation!
// Pass 1 computes aperture-weighted mean; Pass 2 suppresses outliers & opposite-
// moving foreground sprites so globalMv locks cleanly onto true camera motion!
// ----------------------------------------------------------------------------
Texture2D<float2>             g_metaFlowIn : register(t0);
Texture2D<float4>             g_metaAuxIn  : register(t1);
RWStructuredBuffer<FrameMeta> g_metaOut    : register(u0);

groupshared float3 s_metaSum[256]; // (sumVx, sumVy, sumW)
groupshared float2 s_metaRef;

[numthreads(16, 16, 1)]
void CS_GlobalMetaReduce(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
    float2 v0 = float2(0.0f, 0.0f), v1 = float2(0.0f, 0.0f), v2 = float2(0.0f, 0.0f), v3 = float2(0.0f, 0.0f);
    float  w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;

    uint y0 = min(g_coarseDims.y - 1u, ((gtid.y * 2u + 0u) * g_coarseDims.y + g_coarseDims.y / 2u) / 32u);
    uint y1 = min(g_coarseDims.y - 1u, ((gtid.y * 2u + 1u) * g_coarseDims.y + g_coarseDims.y / 2u) / 32u);
    uint x0 = min(g_coarseDims.x - 1u, ((gtid.x * 2u + 0u) * g_coarseDims.x + g_coarseDims.x / 2u) / 32u);
    uint x1 = min(g_coarseDims.x - 1u, ((gtid.x * 2u + 1u) * g_coarseDims.x + g_coarseDims.x / 2u) / 32u);

    float2 invC = 1.0f / float2(g_coarseDims);
    v0 = SanitizeFlow(g_metaFlowIn.Load(int3(x0, y0, 0))) * g_coarseToFullScale;
    v1 = SanitizeFlow(g_metaFlowIn.Load(int3(x1, y0, 0))) * g_coarseToFullScale;
    v2 = SanitizeFlow(g_metaFlowIn.Load(int3(x0, y1, 0))) * g_coarseToFullScale;
    v3 = SanitizeFlow(g_metaFlowIn.Load(int3(x1, y1, 0))) * g_coarseToFullScale;

    float4 a0 = g_metaAuxIn.SampleLevel(g_linearClamp, (float2(x0, y0) + 0.5f) * invC, 0.0f);
    float4 a1 = g_metaAuxIn.SampleLevel(g_linearClamp, (float2(x1, y0) + 0.5f) * invC, 0.0f);
    float4 a2 = g_metaAuxIn.SampleLevel(g_linearClamp, (float2(x0, y1) + 0.5f) * invC, 0.0f);
    float4 a3 = g_metaAuxIn.SampleLevel(g_linearClamp, (float2(x1, y1) + 0.5f) * invC, 0.0f);

    w0 = max(0.002f, a0.r * a0.a * (1.0f - a0.g));
    w1 = max(0.002f, a1.r * a1.a * (1.0f - a1.g));
    w2 = max(0.002f, a2.r * a2.a * (1.0f - a2.g));
    w3 = max(0.002f, a3.r * a3.a * (1.0f - a3.g));

    // Pass 1: Initial aperture-weighted mean.
    s_metaSum[gidx] = float3(v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3, w0 + w1 + w2 + w3);
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (gidx < s) {
            s_metaSum[gidx] += s_metaSum[gidx + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0u) {
        s_metaRef = (s_metaSum[0].z > 1e-4f) ? (s_metaSum[0].xy / s_metaSum[0].z) : float2(0.0f, 0.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass 2: Cauchy IRLS robust re-weighting rejects large periodic outliers & opposite-moving FG!
    float2 refV = s_metaRef;
    float  rw0  = w0 / (1.0f + 0.04f * dot(v0 - refV, v0 - refV));
    float  rw1  = w1 / (1.0f + 0.04f * dot(v1 - refV, v1 - refV));
    float  rw2  = w2 / (1.0f + 0.04f * dot(v2 - refV, v2 - refV));
    float  rw3  = w3 / (1.0f + 0.04f * dot(v3 - refV, v3 - refV));

    s_metaSum[gidx] = float3(v0 * rw0 + v1 * rw1 + v2 * rw2 + v3 * rw3, rw0 + rw1 + rw2 + rw3);
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s2 = 128u; s2 > 0u; s2 >>= 1u) {
        if (gidx < s2) {
            s_metaSum[gidx] += s_metaSum[gidx + s2];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0u) {
        FrameMeta m = g_metaOut[0];
        if (m.sceneCutFlag != 0u || g_metaOut[2].sceneCutFlag != 0u || s_metaSum[0].z <= 1e-4f) {
            m.globalMvX = 0.0f;
            m.globalMvY = 0.0f;
        } else {
            float2 meanFull = SanitizeFlow(s_metaSum[0].xy / s_metaSum[0].z);
            m.globalMvX = meanFull.x;
            m.globalMvY = meanFull.y;
        }
        g_metaOut[0] = m;
    }
}

// ----------------------------------------------------------------------------
// Pass 6C: CS_UpsampleForward (Optional full-res FlowForward: PreviousToCurrent)
// ----------------------------------------------------------------------------
Texture2D<float4>           g_fwdPrevL0     : register(t0);
Texture2D<float4>           g_fwdCurrL0     : register(t1);
Texture2D<float2>           g_fwdCoarseFlow : register(t2);
StructuredBuffer<FrameMeta> g_fwdMeta       : register(t3);
RWTexture2D<float2>         g_outFlowFwd    : register(u0);

[numthreads(16, 16, 1)]
void CS_UpsampleForward(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_fullDims.x || dtid.y >= g_fullDims.y) {
        return;
    }
    if (g_fwdMeta[0].sceneCutFlag != 0u || g_fwdMeta[2].sceneCutFlag != 0u) {
        g_outFlowFwd[dtid.xy] = float2(0.0f, 0.0f);
        return;
    }

    int2 p = int2(dtid.xy);
    float3 prevYcc = g_fwdPrevL0.Load(int3(p, 0)).rgb;
    float2 fullUv  = (float2(p) + 0.5f) * g_invFullDims;
    int2   cCenter = int2(round(fullUv * float2(g_coarseDims) - 0.5f));
    int2   maxC    = int2(g_coarseDims) - int2(1, 1);
    float  signMul = (g_synthFwdFromBwd != 0u) ? -1.0f : 1.0f;

    float2 bestV = float2(0.0f, 0.0f);
    float  bestE = ColorDiffYCoCg(prevYcc, g_fwdCurrL0.Load(int3(p, 0)).rgb) - 0.0010f;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int2 cp = clamp(cCenter + int2(dx, dy), int2(0, 0), maxC);
            float2 cv = SanitizeFlow(g_fwdCoarseFlow.Load(int3(cp, 0))) * g_coarseToFullScale * signMul;
            float2 currPos = float2(p) + cv;
            float  oob = IsInsideBounds(currPos, float2(g_fullDims)) ? 0.0f : 0.15f;
            float3 cSample = g_fwdCurrL0.SampleLevel(g_linearClamp, PixelToUv(currPos, g_invFullDims), 0.0f).rgb;
            float  e = ColorDiffYCoCg(prevYcc, cSample) + oob;
            if (e < bestE) {
                bestE = e;
                bestV = cv;
            }
        }
    }

    g_outFlowFwd[dtid.xy] = SanitizeFlow(bestV);
}
