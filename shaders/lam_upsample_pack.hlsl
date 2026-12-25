// SPDX-License-Identifier: MPL-2.0
#include "lam_common.hlsli"

// ============================================================================
// Shared Stage 6 (v0.3.1):
//   - Zero-array 10x10 LDS-backed Full-Res Self-Guided Convex Upsampling
//     with smooth-interior fast path (1 L0 bilinear fetch vs 9 on ~80% of pixels!)
//     and bimodal candidate deduplication on motion boundaries
//   - Top-4 distinct candidate 5-tap sharp color-weighted boundary separation
//     with +/-2 coarse reach + globalMv fallback
//   - Fast-exit L0 Sub-Pixel Gauss-Newton Polish + wide-uniform normal-flow sky rescue
//   - Global-pan aware zero-lock relaxation + semi-transparent HUD rim tightening
//   - Lean output contract: emits dense FlowBackward (R16G16F) and archives
//     internal L0 history (uiPersist, prevY) into ping-pong R8G8_UNORM histL0
//     (eliminating Stage1_SnapshotHistL0 and external AuxMaskPacket!)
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
RWTexture2D<float2>         g_outHistL0     : register(u1); // .r = uiPersist, .g = prevY (next frame's prev2Y)

groupshared float4 s_upCurrL0[10][10];
groupshared float2 s_upCoarseFlow[7][7];

// Compact [loop] 4-neighbor static check (avoids 3x unrolled copies & cuts VGPRs/slots!).
uint CountStaticCrossNbrs(int2 p, int lx, int ly, int2 maxL0, float thr) {
    static const int2 kNbr4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    uint cnt = 0u;
    [loop]
    for (int i = 0; i < 4; ++i) {
        int2   off = kNbr4[i];
        int2   qn  = clamp(p + off, int2(0, 0), maxL0);
        float3 cq  = s_upCurrL0[ly + off.y][lx + off.x].rgb;
        float3 pq  = g_prevL0.Load(int3(qn, 0)).rgb;
        if (ColorDiffYCoCg(cq, pq) < thr) cnt++;
    }
    return cnt;
}

// Compact helper for anti-aliased coarse uniform band verification (cuts 5 loops -> 1, -200 slots & -5 VGPRs!).
bool CheckCoarseUniformRun(int2 cc, int2 dir, int step, int endOff, int count, float3 refRgb) {
    [loop]
    for (int i = 1; i <= count; ++i) {
        int dOff = (i == count) ? endOff : (i * step);
        float tol = (i == 1) ? 0.016f : ((i < count) ? 0.018f : 0.020f);
        float4 ct = g_currCoarseCol.Load(int3(cc + dir * dOff, 0));
        if (ct.w >= 0.025f || ColorDiffYCoCg(refRgb, ct.rgb) >= tol) {
            return false;
        }
    }
    return true;
}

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
        float  w  = exp(-ColorDiffYCoCg(c0.rgb, cq.rgb) * 12.0f);
        if (w > 0.03f) {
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
    int2 maxCoarse  = int2(g_coarseDims) - int2(1, 1);

    // Preload 10x10 full-res L0 tile into LDS (100 texels across 64 threads, 1600 B LDS).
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

    // Preload 7x7 pre-scaled coarse flow tile (covers both L2 1/4x and L1 1/2x + +/-1 halo, 392 B LDS!).
    float2 minUv     = (float2(gid.xy * 8u) + 0.5f) * g_invFullDims;
    int2   cMin      = clamp(int2(round(minUv * float2(g_coarseDims) - 0.5f)), int2(0, 0), maxCoarse);
    int2   cTileBase = cMin - int2(1, 1);
    if (gidx < 49u) {
        uint cy = gidx / 7u;
        uint cx = gidx - cy * 7u;
        int2 cp = clamp(cTileBase + int2(cx, cy), int2(0, 0), maxCoarse);
        s_upCoarseFlow[cy][cx] = SanitizeFlow(g_coarseFlow.Load(int3(cp, 0))) * g_coarseToFullScale;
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
        g_outFlowBwd[uPos] = float2(0.0f, 0.0f);
        g_outHistL0[uPos]  = float2(0.0f, 0.0f);
        return;
    }

    float2 prevHist = (g_hasUiHistory != 0u && g_frameMeta[1].sceneCutFlag == 0u)
        ? g_histL0.Load(int3(p, 0))
        : float2(0.0f, 0.0f);
    float prevUi = prevHist.r;

    // Exact whole-frame duplicate lock (100% Dup_Zero_Lock on S4 on-twos/on-threes).
    if (g_frameMeta[2].sceneCutFlag != 0u) {
        float prevY = g_prevL0.Load(int3(p, 0)).x;
        g_outFlowBwd[uPos] = float2(0.0f, 0.0f);
        g_outHistL0[uPos]  = float2(prevUi * 0.94f, prevY);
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

    static const int2 kPatch4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };

    // Sample synchronized Aux (auxL1 in Quality, auxL2 in Fast/Balanced) + LDS Phase 1 5-tap coarse flow
    // BEFORE oscillation patch / localEdge so smooth moving interiors can early-exit in ~30 cycles!
    float2 fullUv    = (float2(p) + 0.5f) * g_invFullDims;
    float4 coarseAux = g_coarseAux.SampleLevel(g_linearClamp, fullUv, 0.0f);
    bool   isDisocc  = (coarseAux.g > 0.55f);

    float2 pcFloat = fullUv * float2(g_coarseDims) - 0.5f;
    int2   cCenter = clamp(int2(round(pcFloat)), int2(0, 0), maxCoarse);
    int2   cl      = clamp(cCenter - cTileBase, int2(1, 1), int2(5, 5));

    // Phase 1: Zero-global-load 5-tap cross coarse flow pre-check directly from LDS!
    float2 centerFlow = s_upCoarseFlow[cl.y][cl.x];
    float  mC         = length(centerFlow);
    float  maxSpread  = 0.0f;
    float  bgMaxMag   = mC;
    uint   bgMovingCnt     = (mC > 1.25f) ? 1u : 0u;
    uint   staticCoarseCnt = (mC < 1.0f)  ? 1u : 0u;

    [unroll]
    for (int ci = 0; ci < 4; ++ci) {
        int2   off = kPatch4[ci];
        float2 cv  = s_upCoarseFlow[cl.y + off.y][cl.x + off.x];
        float  mag = length(cv);
        maxSpread  = max(maxSpread, length(cv - centerFlow));
        bgMaxMag   = max(bgMaxMag, mag);
        if (mag > 1.25f) bgMovingCnt++;
        if (mag < 1.0f)  staticCoarseCnt++;
    }

    // Warp-coherent early exit on smooth coherent moving interiors (~75-95% of pixels!):
    // When every coarse neighbor moves coherently (spread < 0.90, !isDisocc, >= 2.6 px, not stalled vs globalMv),
    // prevUi < 0.18, and pixel is NOT multi-frame stationary (diff0 >= 0.020 || diff2Y >= 0.022),
    // all downstream stages (L0 polish, wideUniform, zero-snap, uiPersist, pan-rescue, flickerLock)
    // are provably no-ops -> skip finalPreSample & retire entire warp immediately!
    bool notMultiFrameStatic = (diff0 >= 0.020f) || (prev2Valid && diff2Y >= 0.022f);
    if (maxSpread < 0.90f && !isDisocc && mC >= 2.65f && bgMovingCnt >= 5u && staticCoarseCnt == 0u
        && prevUi < 0.18f && notMultiFrameStatic && meta.flickerFloor <= 0.020f) {
        float2 vFast = SanitizeFlow(g_coarseFlow.SampleLevel(g_linearClamp, fullUv, 0.0f)) * g_coarseToFullScale;
        float  vFastSq = dot(vFast, vFast);
        if (vFastSq >= 6.76f && vFastSq >= 0.4225f * globalMag * globalMag) {
            g_outFlowBwd[uPos] = vFast;
            g_outHistL0[uPos]  = float2(0.0f, prevSame.x);
            return;
        }
    }

    // Keep physical +/-4 full-res px static HUD anchor reach identical between Quality (L1) and Balanced (L2).
    if (staticCoarseCnt == 0u && g_coarseToFullScale.x < 3.0f && diff0 < 0.045f) {
        [loop]
        for (int ci2 = 0; ci2 < 4; ++ci2) {
            int2   cp2 = clamp(cCenter + kPatch4[ci2] * 2, int2(0, 0), maxCoarse);
            float2 cv2 = SanitizeFlow(g_coarseFlow.Load(int3(cp2, 0))) * g_coarseToFullScale;
            if (length(cv2) < 1.0f) staticCoarseCnt++;
        }
    }

    // 5-tap cross local edge energy from LDS (0 global cost).
    float localEdge = currFeat.w;
    [unroll]
    for (int ei = 0; ei < 4; ++ei) {
        int2 off = kPatch4[ei];
        localEdge = max(localEdge, s_upCurrL0[ly + off.y][lx + off.x].w);
    }

    // Strictly gated 3-frame luma oscillation vs monotonic motion cue:
    // Only executes on stationary/slow/flicker/UI pixels where oscScore or monotonicDrift can act!
    float d1YPatch = diff0Y;
    float d2YPatch = diff2Y;
    bool  needOscPatch = prev2Valid
        && ((meta.flickerFloor > 0.008f)
            || (mC < 2.5f && (diff0Y > 0.0025f || diff2Y > 0.0025f))
            || (diff0 < 0.045f && prevUi > 0.08f));
    if (needOscPatch) {
        float wPatch = 1.5f;
        float d1Sum  = 1.5f * diff0Y;
        float d2Sum  = 1.5f * diff2Y;
        [loop]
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
            int2   off = kScan9[si];
            int2   cp  = clamp(cCenter + off, int2(0, 0), maxCoarse);
            float2 cv  = s_upCoarseFlow[cl.y + off.y][cl.x + off.x];
            float  mag = length(cv);
            maxSpread  = max(maxSpread, length(cv - centerFlow));
            bgMaxMag   = max(bgMaxMag, mag);
            if (si >= 5 && mag < 1.0f) staticCoarseCnt++;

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
            // When majority of coarse neighborhood is moving, prevent a lone coarse (0,0) hole
            // from winning on dark-concrete noise ties and spawning a cloud of 1px L0 holes!
            float zeroHolePen = (!isDisocc && bgMovingCnt >= 3u && mag < 0.5f && (diff0 > 0.006f || localEdge < 0.030f))
                ? 0.022f : 0.0f;

            float energy = isDisocc
                ? (0.35f * photoR + 0.65f * colAff + 0.025f * spatDist + oobPen)
                : (photoR + 0.24f * colAff + 0.008f * spatDist + oobPen + zeroHolePen);

            float w = exp((staticCoarseCnt > 0u ? -22.0f : -16.0f) * min(energy, 0.60f));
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

        float spreadThr = (staticCoarseCnt > 0u) ? 1.5f : max(1.8f, 0.25f * bgMaxMag);
        nearBoundary = (!isDisocc) && ((maxSpread > spreadThr) || (localEdge > 0.025f && mC < 0.50f && bgMaxMag > 1.5f));

        if (nearBoundary) {
            float2 bestBV = bestCoarseV;
            float  bestBE = EvalFull5TapPhoto(p, lx, ly, bestBV);

            if (altE < 1e20f && dot(altV - bestBV, altV - bestBV) > 0.50f) {
                float e = EvalFull5TapPhoto(p, lx, ly, altV);
                bool bestIsZero = (length(bestBV) < 0.5f);
                bool altIsZero  = (length(altV)   < 0.5f);
                if (bgMovingCnt >= 2u && bestIsZero != altIsZero) {
                    // Majority moving coarse neighborhood: require spatially coherent static HUD proof
                    // (>= 2 static cross neighbors + strong 5-tap margin, or bit-identical crisp HUD border tie)
                    // so lone dark moving speckles never snap while opaque 1-2px static borders lock cleanly.
                    float  eZero = bestIsZero ? bestBE : e;
                    float  eMov  = bestIsZero ? e      : bestBE;
                    float2 vMov  = bestIsZero ? altV   : bestBV;
                    bool   staticWins = (eZero < 0.004f) && (diff0 < 0.004f) && (localEdge > 0.16f)
                                     && (globalMag > 2.5f) && (eMov >= eZero)
                                     && (staticCoarseCnt >= 2u || length(vMov - globalMv) > 2.0f);
                    if (!staticWins && eZero < 0.045f && eMov > max(eZero * 1.45f, eZero + 0.025f)) {
                        staticWins = (CountStaticCrossNbrs(p, lx, ly, maxL0, 0.032f) >= 2u);
                    }
                    if (bestIsZero && !staticWins) { bestBE = e; bestBV = altV; }
                    else if (altIsZero && staticWins) { bestBE = e; bestBV = altV; }
                } else if (e < bestBE) {
                    bestBE = e; bestBV = altV;
                }
            }

            // Pick best single extra candidate from +/-2 reach + globalMv, then 5-tap verify ONCE!
            // Never clone a (0,0) hole from +/-2 coarse pixels away into a moving neighborhood!
            static const int2 kReach2[4] = { int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2) };
            float  bestRE1 = 1e30f;
            float2 bestRV  = bestBV;
            [loop]
            for (int r2 = 0; r2 < 4; ++r2) {
                int2   rp = clamp(cCenter + kReach2[r2], int2(0, 0), maxCoarse);
                float2 rv = SanitizeFlow(g_coarseFlow.Load(int3(rp, 0))) * g_coarseToFullScale;
                if (bgMovingCnt >= 3u && length(rv) < 0.5f) continue;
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
                if (bgMovingCnt >= 2u && length(bestBV) < 0.5f && length(bestRV) >= 1.25f) {
                    bool staticWins = ((bestBE < 0.004f) && (diff0 < 0.004f) && (localEdge > 0.16f)
                                       && (globalMag > 2.5f) && (e >= bestBE)
                                       && (staticCoarseCnt >= 2u || length(bestRV - globalMv) > 2.0f))
                                   || ((bestBE < 0.045f) && (e > max(bestBE * 1.45f, bestBE + 0.025f)));
                    if (!staticWins) { bestBE = e; bestBV = bestRV; }
                } else if (e < bestBE) {
                    bestBE = e; bestBV = bestRV;
                }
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
                    float4 sRef0 = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p) + vRef, g_invFullDims), 0.0f);
                    float  eSum1 = 1.5f * ColorDiffYCoCg(currFeat.rgb, sRef0.rgb);
                    [loop]
                    for (int k1 = 0; k1 < 4; ++k1) {
                        int2   off  = kPatch4[k1];
                        float3 cTap = s_upCurrL0[ly + off.y][lx + off.x].rgb;
                        float  w    = exp(-ColorDiffYCoCg(currFeat.rgb, cTap) * 10.0f);
                        if (w > 0.05f) {
                            float3 s3 = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(float2(p + off) + vRef, g_invFullDims), 0.0f).rgb;
                            eSum1 += w * ColorDiffYCoCg(cTap, s3);
                        }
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

    // Unanchored large uniform flat sky/background band rescue via compact CheckCoarseUniformRun helper.
    bool wideUniform = false;
    if (localEdge < 0.020f && diff0 < 0.025f && coarseAux.a < 0.14f && coarseAux.r < 0.45f
        && globalMag > 2.5f && prevUi < 0.08f && oscScore < 0.25f
        && dot(vOut, vOut) < 0.4225f * globalMag * globalMag) {
        if (length(vOut - globalMv) > 0.35f * globalMag && dot(vOut, globalMv) >= -0.5f) {
            uint hHalfU = max(uint(round(90.0f / max(g_coarseToFullScale.x, 1.0f))), g_coarseDims.x / 8u);
            uint vSpanU = max(uint(round(64.0f / max(g_coarseToFullScale.y, 1.0f))), g_coarseDims.y / 6u);
            int  hHalf  = int(hHalfU);
            int  hStep  = int(max(1u, hHalfU / 3u));
            int  vSpan  = int(vSpanU);
            int  vStep  = int(max(1u, vSpanU / 3u));
            int  vHalf  = int(max(1u, vSpanU >> 1u));

            float4 c0C = g_currCoarseCol.Load(int3(cCenter, 0));
            bool hOk = false;
            if (c0C.w < 0.025f && ColorDiffYCoCg(currFeat.rgb, c0C.rgb) < 0.016f) {
                if (cCenter.x >= hHalf && cCenter.x + hHalf <= maxCoarse.x) {
                    hOk = CheckCoarseUniformRun(cCenter, int2(-1, 0), hStep, hHalf, 3, currFeat.rgb)
                       && CheckCoarseUniformRun(cCenter, int2( 1, 0), hStep, hHalf, 3, currFeat.rgb);
                } else if (cCenter.x + 2 * hHalf <= maxCoarse.x || cCenter.x >= 2 * hHalf) {
                    int sgn = (cCenter.x + 2 * hHalf <= maxCoarse.x) ? 1 : -1;
                    hOk = CheckCoarseUniformRun(cCenter, int2(sgn, 0), int(max(1u, hHalfU >> 1u)), 2 * hHalf, 4, currFeat.rgb);
                }
            }

            bool vOk = false;
            int  vCheckY = 0;
            if (hOk) {
                if (cCenter.y >= vSpan && CheckCoarseUniformRun(cCenter, int2(0, -1), vStep, vSpan, 3, currFeat.rgb)) {
                    vOk = true;
                    vCheckY = -vHalf;
                }
                if (!vOk && cCenter.y + vSpan <= maxCoarse.y && CheckCoarseUniformRun(cCenter, int2(0, 1), vStep, vSpan, 3, currFeat.rgb)) {
                    vOk = true;
                    vCheckY = vHalf;
                }
                if (!vOk && cCenter.y >= vHalf && cCenter.y + vHalf <= maxCoarse.y) {
                    int vQtr = int(max(1u, vSpanU >> 2u));
                    if (CheckCoarseUniformRun(cCenter, int2(0, -1), vQtr, vHalf, 2, currFeat.rgb)
                        && CheckCoarseUniformRun(cCenter, int2(0,  1), vQtr, vHalf, 2, currFeat.rgb)) {
                        vOk = true;
                        vCheckY = -vQtr;
                    }
                }
                // Verify 2D rectangular uniformity (not just a '+' cross sneaking between static UI header icons!).
                if (vOk) {
                    int2 cRow2 = int2(cCenter.x, clamp(cCenter.y + vCheckY, 0, maxCoarse.y));
                    if (cRow2.x >= hHalf && cRow2.x + hHalf <= maxCoarse.x) {
                        vOk = CheckCoarseUniformRun(cRow2, int2(-1, 0), hStep, hHalf, 3, currFeat.rgb)
                           && CheckCoarseUniformRun(cRow2, int2( 1, 0), hStep, hHalf, 3, currFeat.rgb);
                    } else if (cRow2.x + 2 * hHalf <= maxCoarse.x || cRow2.x >= 2 * hHalf) {
                        int sgn2 = (cRow2.x + 2 * hHalf <= maxCoarse.x) ? 1 : -1;
                        vOk = CheckCoarseUniformRun(cRow2, int2(sgn2, 0), int(max(1u, hHalfU >> 1u)), 2 * hHalf, 4, currFeat.rgb);
                    }
                }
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

    // Spatially coherent 5-tap / coarse-consensus competition against explicit (0,0):
    // Eliminates the 1x1 unfiltered zero-snap lottery on moving 3D/2D interiors (H1) while
    // preserving genuine static HUD edges/thin crosshairs and stationary S2 TAA shimmer lock!
    float vOutLen      = length(vOut);
    float coarsePhotoR = nearBoundary
        ? boundaryBestE
        : (ColorDiffYCoCg(currFeat.rgb, finalPreSample.rgb) + 0.22f * abs(currFeat.w - finalPreSample.w));
    float zeroRes      = nearBoundary
        ? EvalFull5TapPhoto(p, lx, ly, float2(0.0f, 0.0f))
        : (diff0 + 0.22f * abs(currFeat.w - prevSame.w));
    float texMask      = smoothstep(0.025f, 0.070f, localEdge);

    bool hasLocalStaticAnchor = (staticCoarseCnt > 0u);
    bool movingNeighborhood = (bgMovingCnt >= 4u) && (!hasLocalStaticAnchor) && (vOutLen > 1.25f);
    bool crispBgMatch       = nearBoundary && (zeroRes > 0.045f) && (coarsePhotoR < 0.040f) && (coarsePhotoR < zeroRes * 0.65f);
    bool panRelax           = (panActive > 0.0f) && (prevUi < 0.48f);

    if (!crispBgMatch && !isMonotonicDrift) {
        if (!movingNeighborhood && vOutLen <= 1.50f) {
            // Stationary / slow / S2 TAA shimmer regime: keep full static-lock strength.
            bool hasStaticEvidence = (coarsePhotoR > zeroRes + 0.010f) || (texMask > 0.35f && !panRelax);
            if (hasStaticEvidence) {
                float relaxMul  = panRelax ? (1.0f - panActive) : 1.0f;
                float zeroBonus = (g_zeroBias * texMask + 0.025f * oscScore + 0.55f * effFlick * texMask) * relaxMul;
                float zeroE     = max(0.0f, zeroRes - zeroBonus) + (panRelax ? 0.004f * panActive : 0.0f);
                float relGate   = (!panRelax && (effFlick > 0.008f || oscScore > 0.40f)) ? 0.32f : lerp(0.84f, 0.96f, panRelax ? panActive : 0.0f);
                if (zeroE < coarsePhotoR && (coarsePhotoR > relGate * zeroRes || coarsePhotoR > zeroRes + 0.010f)) {
                    vOut    = float2(0.0f, 0.0f);
                    vOutLen = 0.0f;
                }
            }
        } else {
            // Shared 5-tap coherent static-snap verification for BOTH movingNeighborhood (thin HUD strokes)
            // and Regime B (fast pixel near coarse static anchor) -> saves 2 inline EvalFull5TapPhoto copies!
            bool allowHighFlick = (!movingNeighborhood) && (effFlick > 0.008f || oscScore > 0.40f);
            bool prePass = movingNeighborhood
                ? (diff0 < 0.020f && prev2Valid && diff2Y < 0.022f && (nearBoundary || coarsePhotoR > diff0 + 0.045f))
                : ((diff0 < 0.042f || allowHighFlick) && (nearBoundary || coarsePhotoR > zeroRes + 0.022f));
            if (prePass) {
                uint reqNbr = movingNeighborhood ? 3u : 2u;
                float nThr  = movingNeighborhood ? 0.025f : 0.036f;
                uint sNbr   = allowHighFlick ? 4u : CountStaticCrossNbrs(p, lx, ly, maxL0, nThr);
                if (sNbr >= reqNbr) {
                    float warp5 = nearBoundary ? coarsePhotoR : EvalFull5TapPhoto(p, lx, ly, vOut);
                    float zero5 = nearBoundary ? zeroRes      : EvalFull5TapPhoto(p, lx, ly, float2(0.0f, 0.0f));
                    float zCap  = movingNeighborhood ? 0.022f : 0.045f;
                    float mMul  = movingNeighborhood ? 2.25f  : 1.45f;
                    float mAdd  = movingNeighborhood ? 0.060f : 0.028f;
                    if ((zero5 < zCap || allowHighFlick) && warp5 > max(zero5 * mMul, zero5 + mAdd)) {
                        vOut         = float2(0.0f, 0.0f);
                        vOutLen      = 0.0f;
                        coarsePhotoR = warp5;
                        zeroRes      = zero5;
                    }
                }
            }
        }
    }

    // Multi-frame Static UI / HUD persistence update (opaque + semi-transparent overlays like minimap/subtitles).
    // Preserves strict multi-frame confirmation (stepGain <= 0.42 < 0.50 -> never latches 1-frame moving glitches)
    // while locking crisp bit-identical 1D static borders and anchored semi-transparent HUD panels by Frame 2.
    float staticProb     = 1.0f - smoothstep(0.012f, 0.032f, diff0);
    float semiProb       = 1.0f - smoothstep(0.032f, 0.068f, diff0);
    bool  boundedStatic2 = (!prev2Valid) || (diff2Y < 0.048f);
    bool  hasMovingBg    = (bgMaxMag > 1.5f && bgMovingCnt >= 2u) || (globalMag > 2.0f);

    // Lift globalMag<5.5 cap on pan1DStripeTie for V~=P periodic stripes ONLY when p+globalMv matches
    // (eGlob<0.025) AND half-step p+0.5*globalMv hits opposite stripe phase (eHalfGlob>0.045) —
    // strictly distinguishes moving V~=P periodic stripes from both 2D HUD (fails eGlob) and
    // parallel static 1D HUD borders (constant along tangent -> eHalfGlob~=0)!
    bool periodicFullP = false;
    if (panActive > 0.5f && globalMag >= 5.5f && localEdge > 0.035f && coarseAux.a < 0.40f
        && staticCoarseCnt == 0u && vOutLen > 0.50f * globalMag
        && diff0 < 0.032f && coarsePhotoR <= zeroRes + 0.015f) {
        float2 gP1 = float2(p) + globalMv;
        float2 gPh = float2(p) + 0.5f * globalMv;
        if (IsInsideBounds(gP1, float2(g_fullDims)) && IsInsideBounds(gPh, float2(g_fullDims))) {
            float eG1 = ColorDiffYCoCg(currFeat.rgb, g_prevL0.SampleLevel(g_linearClamp, PixelToUv(gP1, g_invFullDims), 0.0f).rgb);
            float eGh = ColorDiffYCoCg(currFeat.rgb, g_prevL0.SampleLevel(g_linearClamp, PixelToUv(gPh, g_invFullDims), 0.0f).rgb);
            periodicFullP = (eG1 < 0.025f) && (eGh > 0.045f);
        }
    }

    bool pan1DStripeTie      = (panActive > 0.5f) && ((globalMag < 5.5f) || periodicFullP) && (coarseAux.a < 0.38f) && (coarsePhotoR <= zeroRes + 0.012f);
    bool crispStaticEdgeTie  = (localEdge > 0.16f) && (diff0 < 0.004f) && (!prev2Valid || diff2Y < 0.004f)
                            && (globalMag > 2.5f) && (!pan1DStripeTie) && (coarsePhotoR + 0.002f >= zeroRes)
                            && (staticCoarseCnt >= 2u || length(vOut - globalMv) > 2.0f);
    if (crispStaticEdgeTie) {
        vOut    = float2(0.0f, 0.0f);
        vOutLen = 0.0f;
    }
    bool uiTexturedEvidence  = ((localEdge > 0.025f) && (diff0 < 0.024f) && (!pan1DStripeTie)
                            && (coarsePhotoR > zeroRes + 0.018f || vOutLen < 0.35f)) || crispStaticEdgeTie;
    bool uiFlatBoxEvidence   = (vOutLen < 0.35f) && (globalMag > 2.0f) && (!pan1DStripeTie)
                            && (diff0 < 0.028f) && boundedStatic2 && (!wideUniform);
    bool flatStaticHudHold   = (prevUi >= 0.18f) && (globalMag > 2.0f) && (diff0 < 0.008f) && (localEdge < 0.020f)
                            && boundedStatic2 && (!wideUniform) && (coarsePhotoR + 0.004f >= zeroRes);
    bool semiTransBoxAnchor  = (globalMag > 5.0f) && (staticCoarseCnt >= 2u);
    bool semiTransEligible   = (!movingNeighborhood) && (!pan1DStripeTie)
                            && ((mC < 0.75f) || (coarsePhotoR > zeroRes + 0.015f) || semiTransBoxAnchor);
    float semiDiffCap        = semiTransBoxAnchor ? 0.058f : 0.052f;
    bool uiSemiTransEvidence = semiTransEligible && (globalMag > 2.5f) && (diff0 < semiDiffCap) && (diff0Y < 0.048f)
                            && boundedStatic2 && (!wideUniform)
                            && (hasLocalStaticAnchor || prevUi > 0.20f);
    bool stationary2 = boundedStatic2 && (!isMonotonicDrift || (uiSemiTransEvidence && !crispBgMatch));
    bool uiCandidate = stationary2 && hasMovingBg && (!crispBgMatch)
                    && (uiTexturedEvidence || uiFlatBoxEvidence || flatStaticHudHold || uiSemiTransEvidence)
                    && (oscScore < 0.35f);

    float uiPersist = prevUi;
    bool semiHoldGlitch = (prevUi > 0.50f) && (!movingNeighborhood) && semiTransBoxAnchor && (diff0 < 0.085f) && (!crispBgMatch);
    if (semiHoldGlitch && diff0 >= semiDiffCap) {
        uiPersist = max(0.0f, prevUi - 0.18f);
    } else if (diff0 > 0.068f || crispBgMatch || (isMonotonicDrift && !uiSemiTransEvidence)
        || (movingNeighborhood && !flatStaticHudHold && !crispStaticEdgeTie && (diff0 > 0.008f || coarsePhotoR + 0.004f < zeroRes))) {
        uiPersist = 0.0f;
    } else if (uiCandidate) {
        float probUse = uiSemiTransEvidence
            ? max(staticProb, semiProb)
            : staticProb;
        if (probUse > 0.22f) {
            float edgeBoost = 1.0f + 0.15f * currFeat.w;
            float stepGain  = (crispStaticEdgeTie || (uiSemiTransEvidence && semiTransBoxAnchor && !flatStaticHudHold))
                ? 0.42f : 0.24f;
            uiPersist = saturate(prevUi + stepGain * probUse * edgeBoost);
        } else {
            uiPersist = max(0.0f, prevUi - 0.28f);
        }
    } else if (staticProb > 0.70f && stationary2 && vOutLen < 0.35f && !pan1DStripeTie) {
        uiPersist = prevUi * 0.94f;
    } else {
        uiPersist = max(0.0f, prevUi - 0.28f);
    }

    // Lock confirmed multi-frame static UI pixels strictly to (0,0) (opaque HUD bars & semi-transparent minimap).
    bool lockedUi = (uiPersist > 0.50f) && (diff0 < semiDiffCap) && stationary2 && (!crispBgMatch)
                 && (!movingNeighborhood || flatStaticHudHold || crispStaticEdgeTie || (diff0 < 0.018f && coarsePhotoR > zeroRes + 0.040f))
                 && (flatStaticHudHold || crispStaticEdgeTie
                     || (uiSemiTransEvidence && globalMag > 5.0f && !movingNeighborhood)
                     || coarsePhotoR + 0.004f >= zeroRes * 0.85f
                     || vOutLen < 0.40f);
    if (lockedUi) {
        vOut    = float2(0.0f, 0.0f);
        vOutLen = 0.0f;
    }

    // Evaluate L0 flicker-alias residual check before global-pan stall rescue so coarsePhotoR/zeroRes
    // expire before the rescue texture-fetch register peak (keeps dcl_temps=29, zero spills).
    bool macroFlickerAliasBad = (meta.flickerFloor > 0.020f) && (globalMag < 0.80f)
                             && (coarsePhotoR > max(zeroRes * 0.32f, 0.04f));

    // Global-pan stall rescue for low-contrast & 1D-aperture moving non-UI pixels:
    // - Strictly better match at globalMv (eGlob + 0.002 < diff0) -> rescues low-contrast moving pixels.
    // - 1D stripe aperture tie requires motion/edge proof (diff0 > 0.004 || (localEdge > 0.025 && bgMovingCnt >= 1))
    //   so bit-identical flat static UI header bars NEVER bleed globalMv!
    if (!lockedUi && panActive > 0.5f && prevUi < 0.20f && !uiTexturedEvidence && vOutLen < 0.35f && !isDisocc) {
        float2 gPrev = float2(p) + globalMv;
        if (IsInsideBounds(gPrev, float2(g_fullDims))) {
            float4 gSamp = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(gPrev, g_invFullDims), 0.0f);
            float  eGlob = ColorDiffYCoCg(currFeat.rgb, gSamp.rgb);
            bool   rescueBetter = (diff0 > 0.004f) && (eGlob + 0.0020f < diff0);
            bool   rescue1DTie  = false;
            bool   allow1DTie   = (diff0 > 0.004f) || (localEdge > 0.025f && bgMovingCnt >= 1u) || periodicFullP;
            float  eGlobCap     = periodicFullP ? 0.025f : 0.020f;
            float  eGlobSlack   = periodicFullP ? 0.0060f : 0.0020f;
            if (!rescueBetter && allow1DTie && coarseAux.a < 0.38f && eGlob <= diff0 + eGlobSlack && eGlob < eGlobCap) {
                float2 gPrev2 = float2(p) + 2.0f * globalMv;
                if (IsInsideBounds(gPrev2, float2(g_fullDims))) {
                    float3 gS2 = g_prevL0.SampleLevel(g_linearClamp, PixelToUv(gPrev2, g_invFullDims), 0.0f).rgb;
                    rescue1DTie = (ColorDiffYCoCg(currFeat.rgb, gS2) < eGlobCap);
                }
            }
            if (rescueBetter || rescue1DTie) {
                vOut = globalMv;
            }
        }
    }

    // Note: macro-stationary high-flicker regime (flickerFloor > 0.020 && globalMag < 0.80) locks ALL
    // Halton period-2/period-3 shimmer frames cleanly (and catches L2-aliased 1.5..3px checkerboards at L0);
    // during camera pan or coherent moving neighborhoods, suppress wagon-wheel flickerLock on non-UI pixels.
    bool globalFlickerRegime = (meta.flickerFloor > 0.020f) && (globalMag < 0.80f)
                            && ((length(vOut) < 1.50f) || (macroFlickerAliasBad && length(vOut) < 3.0f));
    bool allowOscLock        = !(panActive > 0.5f && prevUi < 0.48f) && (!movingNeighborhood);
    bool flickerLock         = (allowOscLock && prev2Valid && (oscScore > 0.52f) && (length(vOut) < 2.25f) && !isMonotonicDrift)
                             || globalFlickerRegime;
    bool epsLock             = (length(vOut) < 0.020f);
    if (flickerLock || epsLock) {
        vOut = float2(0.0f, 0.0f);
    }

    g_outFlowBwd[uPos] = SanitizeFlow(vOut);
    g_outHistL0[uPos]  = float2(uiPersist, prevSame.x);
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
groupshared uint   s_metaMovCnt[256];
groupshared float2 s_metaRef;
groupshared uint   s_excludeStatic;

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

    float m0 = length(v0);
    float m1 = length(v1);
    float m2 = length(v2);
    float m3 = length(v3);

    // Pre-pass: count clearly moving samples (|v| >= 1.0 px). When >= 25% of sampled coarse pixels
    // are moving (>= 256 / 1024), exclude static pixels (|v| < 0.5 px) so Quality L1 static boosts
    // or partial static HUD/UI bars NEVER collapse globalMv to ~0.25 px!
    uint movCnt = ((m0 >= 1.0f) ? 1u : 0u) + ((m1 >= 1.0f) ? 1u : 0u)
                + ((m2 >= 1.0f) ? 1u : 0u) + ((m3 >= 1.0f) ? 1u : 0u);
    s_metaMovCnt[gidx] = movCnt;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint sm = 128u; sm > 0u; sm >>= 1u) {
        if (gidx < sm) {
            s_metaMovCnt[gidx] += s_metaMovCnt[gidx + sm];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0u) {
        s_excludeStatic = (s_metaMovCnt[0] >= 256u) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (s_excludeStatic != 0u) {
        if (m0 < 0.5f) w0 = 0.0f;
        if (m1 < 0.5f) w1 = 0.0f;
        if (m2 < 0.5f) w2 = 0.0f;
        if (m3 < 0.5f) w3 = 0.0f;
    }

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
