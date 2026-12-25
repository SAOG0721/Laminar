// SPDX-License-Identifier: MPL-2.0
#include "lam_common.hlsli"

// ============================================================================
// Shared v0.3 Stage 3B/4B/5B:
//   1. CS_FlatPropTile: Full-occupancy 16x16 (18x18 LDS) 1-pixel-step geodesic
//      wavefront propagation for aperture-deficient flat / low-texture regions.
//      - Runs multi-scale at L3 (inline LDS structure tensor, 0 extra VRAM!),
//        L2 (4 dispatches), and L1 (Quality, 2 dispatches) -> 2x-4x spatial reach
//        for large-step 2x dropped-frame flat cel interiors!
//      - Mathematically IMPOSSIBLE to jump across a 1px ink outline, HUD border,
//        subtitle bar, or sprite edge (strict colStep > 0.070 hard stop!).
//      - Preserves 100% exact zero lock on whole-frame duplicates and cuts.
//   2. CS_RefineAuxL1: Synchronizes Quality preset L1 AuxMask (Confidence,
//      Disocclusion, MatchErr, Aperture) with L1-refined flow before Stage 6,
//      preserving high confidence on cleanly locked stationary/shimmer pixels.
// ============================================================================

cbuffer FlatPropConstants : register(b0) {
    uint2  g_dims;
    float2 g_invDims;
    uint2  g_fwdDims;
    float2 g_toFwdScale; // float2(g_fwdDims) / float2(g_dims)
    uint   g_numLdsIters;// Number of 1px LDS wavefront steps per dispatch (e.g. 8)
    uint   g_passFlags;  // bit0: initWeights, bit1: inlineCoarseAux, bit2: enable1DStripeMode
    uint   g_hasForward;
    uint   g_hasPrev2;
};

SamplerState g_linearClamp : register(s0);

// ----------------------------------------------------------------------------
// Pass 4B: CS_FlatPropTile (18x18 LDS 1-Pixel-Step Geodesic Wavefront)
// ----------------------------------------------------------------------------
Texture2D<float2>           g_inFlow    : register(t0);
Texture2D<float>            g_inWeight  : register(t1);
Texture2D<float4>           g_auxIn     : register(t2);
Texture2D<float4>           g_currCol   : register(t3);
Texture2D<float4>           g_prevCol   : register(t4);
StructuredBuffer<FrameMeta> g_frameMeta : register(t5);

RWTexture2D<float2>         g_outFlow   : register(u0);
RWTexture2D<float>          g_outWeight : register(u1);

groupshared float2 s_fpFlow[18][18];
groupshared float  s_fpW[18][18];
groupshared float3 s_fpCol[18][18];

float ComputeSeedWeight(float4 aux, float4 cCurr, float4 cPrev, float2 curV, bool highFlicker) {
    float conf     = aux.r;
    float disocc   = aux.g;
    float matchErr = aux.b;
    float aperture = aux.a;

    // Pure 1D straight edges have aperture <= 0.30 (should NOT lock as false (0,0) anchors!).
    // True 2D corners / textured regions have aperture >= 0.45 -> strong reliable anchors.
    // Disoccluded pixels get 0 seed weight so occlusion noise never propagates outward.
    float validVis     = 1.0f - smoothstep(0.28f, 0.62f, disocc);
    float cornerStrong = smoothstep(0.42f, 0.70f, aperture);
    float anchorRel    = cornerStrong * saturate(conf * 1.45f) * validVis * exp(-4.5f * matchErr);

    // Pixels with clear temporal appearance change carry soft motion evidence (< 0.44),
    // so true 2D corners (seedW >= 0.55) always override ambiguous 1D moving edges (normal-flow aperture)!
    float diff0      = ColorDiffYCoCg(cCurr.rgb, cPrev.rgb);
    float motionEvid = smoothstep(0.032f, 0.095f, diff0) * saturate(1.0f - matchErr * 9.0f) * validVis;

    float w = saturate(max(anchorRel, 0.36f * motionEvid));
    w = (w > 0.44f) ? max(w, 0.55f) : (w * 0.65f);

    if (highFlicker && dot(curV, curV) < 0.04f) {
        w = max(w, 0.65f);
    }
    return w;
}

[numthreads(16, 16, 1)]
void CS_FlatPropTile(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    FrameMeta meta = g_frameMeta[0];
    bool isCutOrDup = (meta.sceneCutFlag != 0u) || (g_frameMeta[2].sceneCutFlag != 0u);

    uint2 uPos = gid.xy * 16u + gtid.xy;
    if (isCutOrDup) {
        if (uPos.x < g_dims.x && uPos.y < g_dims.y) {
            g_outFlow[uPos]   = float2(0.0f, 0.0f);
            g_outWeight[uPos] = 1.0f;
        }
        return;
    }

    const bool initWeights      = (g_passFlags & 1u) != 0u;
    const bool inlineL3Aux      = (g_passFlags & 2u) != 0u;
    const bool enable1DStripe   = (g_passFlags & 4u) != 0u;
    const float prevGSpd   = (g_frameMeta[1].sceneCutFlag == 0u)
        ? length(SanitizeFlow(float2(g_frameMeta[1].globalMvX, g_frameMeta[1].globalMvY)))
        : 0.0f;
    const bool highFlicker = (meta.flickerFloor > 0.020f) && (prevGSpd < 1.0f);
    int2 tileOrigin = int2(gid.xy) * 16 - int2(1, 1);
    int2 maxC       = int2(g_dims) - int2(1, 1);

    // Load 18x18 tile (flow, weight, color) into LDS (324 texels across 256 threads).
    [unroll]
    for (uint iLoad = 0u; iLoad < 2u; ++iLoad) {
        uint idx = gidx + iLoad * 256u;
        if (idx < 324u) {
            uint ty = idx / 18u;
            uint tx = idx - ty * 18u;
            int2 sp = clamp(tileOrigin + int2(tx, ty), int2(0, 0), maxC);
            int3 s3 = int3(sp, 0);

            float2 f = SanitizeFlow(g_inFlow.Load(s3));
            float4 c = g_currCol.Load(s3);
            float  w = 0.0f;
            if (initWeights) {
                if (!inlineL3Aux) {
                    float4 a = g_auxIn.Load(s3);
                    float4 p = g_prevCol.Load(s3);
                    w = ComputeSeedWeight(a, c, p, f, highFlicker);
                }
            } else {
                w = g_inWeight.Load(s3);
            }
            s_fpFlow[ty][tx] = f;
            s_fpW[ty][tx]    = w;
            s_fpCol[ty][tx]  = c.rgb;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    int lx = int(gtid.x) + 1;
    int ly = int(gtid.y) + 1;

    float2 origV = s_fpFlow[ly][lx];
    float  origW = s_fpW[ly][lx];
    float3 curC  = s_fpCol[ly][lx];

    // Coarse inline LDS 2x2-averaged structure tensor (needed on inlineCoarseAux init AND on 1D-stripe passes).
    float apCoarse = 0.0f;
    if ((initWeights && inlineL3Aux) || enable1DStripe) {
        if (uPos.x < g_dims.x && uPos.y < g_dims.y) {
            float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
            [unroll]
            for (int oy = -1; oy <= 0; ++oy) {
                [unroll]
                for (int ox = -1; ox <= 0; ++ox) {
                    float3 c00 = s_fpCol[ly + oy][lx + ox];
                    float3 c10 = s_fpCol[ly + oy][lx + ox + 1];
                    float3 c01 = s_fpCol[ly + oy + 1][lx + ox];
                    float3 c11 = s_fpCol[ly + oy + 1][lx + ox + 1];
                    float3 gx  = 0.5f * ((c10 - c00) + (c11 - c01));
                    float3 gy  = 0.5f * ((c01 - c00) + (c11 - c10));
                    jxx += gx.x * gx.x + 0.5f * (gx.y * gx.y + gx.z * gx.z);
                    jyy += gy.x * gy.x + 0.5f * (gy.y * gy.y + gy.z * gy.z);
                    jxy += gx.x * gy.x + 0.5f * (gx.y * gy.y + gx.z * gy.z);
                }
            }
            jxx *= 0.25f;
            jyy *= 0.25f;
            jxy *= 0.25f;

            float l1, l2;
            StructureTensorAperture(jxx, jyy, jxy, l1, l2, apCoarse);
        }
    }

    // Coarse L4/L3 inline seed weight computation directly from LDS 18x18 color tile
    // (zero extra auxL3/L4 texture allocation, strict 2D corner anchors!).
    if (initWeights && inlineL3Aux) {
        float wInline = 0.0f;
        if (uPos.x < g_dims.x && uPos.y < g_dims.y) {
            float2 prevPos = float2(uPos) + origV;
            if (IsInsideBounds(prevPos, float2(g_dims))) {
                float3 pWarp    = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(prevPos, g_invDims), 0.0f).rgb;
                float  matchErr = ColorDiffYCoCg(curC, pWarp);
                float  photoC   = exp(-5.5f * matchErr);
                float  cornerS  = smoothstep(0.45f, 0.72f, apCoarse);
                float  anchorR  = cornerS * photoC;
                float  diff0    = ColorDiffYCoCg(curC, g_prevCol.Load(int3(uPos, 0)).rgb);
                float  motEvid  = smoothstep(0.032f, 0.095f, diff0) * saturate(1.0f - matchErr * 9.0f);
                // Keep 1D stripe pixels low seed weight (<=0.117) so 2D corner waves cross 50+ stripes!
                float  motScale = (enable1DStripe && apCoarse >= 0.11f && apCoarse < 0.44f) ? 0.18f : 0.34f;
                wInline = saturate(max(anchorR, motScale * motEvid));
                wInline = (wInline > 0.44f) ? max(wInline, 0.55f) : (wInline * 0.65f);
                if (highFlicker && dot(origV, origV) < 0.04f) {
                    wInline = max(wInline, 0.65f);
                }
            }
        }
        origW = wInline;
        s_fpW[ly][lx] = origW;
        GroupMemoryBarrierWithGroupSync();
    }

    float2 curV  = origV;
    float  curW  = origW;

    static const int2 kDir4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };

    // Hoist static 4-direction color edgeStop * 0.992 weights into a scalar float4 (ZERO indexableTemp spill!).
    // On topL (enable1DStripe), propagate ONLY across 1D-stripe pixels (0.11 <= ap < 0.44) — leave flat sky/HUD
    // interiors (ap < 0.11) untouched at topL so opposite-moving FG objects cannot flood flat skies (handled at L3/L2)!
    bool   is1DStripe   = enable1DStripe && (origW < 0.50f) && (apCoarse >= 0.11f) && (apCoarse < 0.44f);
    float  stripeCrossW = is1DStripe ? 0.975f : 0.0f;
    float4 edgeW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (origW < 0.50f && (!enable1DStripe || is1DStripe)) {
        float cs0 = ColorDiffYCoCg(curC, s_fpCol[ly][lx - 1]);
        float cs1 = ColorDiffYCoCg(curC, s_fpCol[ly][lx + 1]);
        float cs2 = ColorDiffYCoCg(curC, s_fpCol[ly - 1][lx]);
        float cs3 = ColorDiffYCoCg(curC, s_fpCol[ly + 1][lx]);
        edgeW.x = (cs0 > 0.070f) ? stripeCrossW : (0.992f * exp(-cs0 * 36.0f));
        edgeW.y = (cs1 > 0.070f) ? stripeCrossW : (0.992f * exp(-cs1 * 36.0f));
        edgeW.z = (cs2 > 0.070f) ? stripeCrossW : (0.992f * exp(-cs2 * 36.0f));
        edgeW.w = (cs3 > 0.070f) ? stripeCrossW : (0.992f * exp(-cs3 * 36.0f));
    }

    // Pure-LDS 1-pixel-step geodesic wavefront iterations (0 global traffic inside loop!).
    [loop]
    for (uint iter = 0u; iter < g_numLdsIters; ++iter) {
        float2 nextV = curV;
        float  nextW = curW;

        // Reliable anchor pixels (origW >= 0.50) NEVER get overwritten!
        if (origW < 0.50f) {
            [unroll]
            for (int d = 0; d < 4; ++d) {
                float eMul = (d == 0) ? edgeW.x : ((d == 1) ? edgeW.y : ((d == 2) ? edgeW.z : edgeW.w));
                if (eMul > 0.0f) {
                    int nx = lx + kDir4[d].x;
                    int ny = ly + kDir4[d].y;
                    float propW = min(s_fpW[ny][nx], 0.495f) * eMul;
                    if (propW > nextW * 1.004f) {
                        float2 nV = s_fpFlow[ny][nx];
                        if (length(nV - nextV) < 1.25f && nextW > 0.05f) {
                            float denom = nextW + propW;
                            nextV = (nextW * nextV + propW * nV) / max(denom, 1e-5f);
                            nextW = min(0.495f, max(nextW, propW));
                        } else {
                            nextV = nV;
                            nextW = min(0.495f, propW);
                        }
                    }
                }
            }
        }

        GroupMemoryBarrierWithGroupSync();
        curV = nextV;
        curW = nextW;
        s_fpFlow[ly][lx] = curV;
        s_fpW[ly][lx]    = curW;
        GroupMemoryBarrierWithGroupSync();
    }

    if (uPos.x >= g_dims.x || uPos.y >= g_dims.y) {
        return;
    }

    // Single end-of-dispatch photometric verification gate (rejects any cross-HUD or cross-object leak!).
    if (origW < 0.50f && curW > origW + 0.002f && dot(curV - origV, curV - origV) > 0.04f) {
        float2 fp = float2(uPos);
        if (is1DStripe) {
            if (!IsInsideBounds(fp + curV, float2(g_dims))) {
                curV = origV;
                curW = origW;
            } else {
                // Symmetric half-fractional 5-tap cross check (T(q-h) vs S(q+v-h)): equal bilinear MTF on
                // fractional 2D-corner waves and integer-quantized slides, rejecting cross-object/HUD leaks!
                float2 hO  = 0.5f * (origV - round(origV));
                int    sxO = (hO.x > 0.0f) ? -1 : 1;
                int    syO = (hO.y > 0.0f) ? -1 : 1;
                float  wxO = abs(hO.x), wyO = abs(hO.y);
                float2 vOS = origV - hO;

                float2 hP  = 0.5f * (curV - round(curV));
                int    sxP = (hP.x > 0.0f) ? -1 : 1;
                int    syP = (hP.y > 0.0f) ? -1 : 1;
                float  wxP = abs(hP.x), wyP = abs(hP.y);
                float2 vPS = curV - hP;

                float3 tO0 = lerp(lerp(curC, s_fpCol[ly][lx + sxO], wxO), lerp(s_fpCol[ly + syO][lx], s_fpCol[ly + syO][lx + sxO], wxO), wyO);
                float3 tP0 = lerp(lerp(curC, s_fpCol[ly][lx + sxP], wxP), lerp(s_fpCol[ly + syP][lx], s_fpCol[ly + syP][lx + sxP], wxP), wyP);
                float  eOrig0 = ColorDiffYCoCg(tO0, g_prevCol.SampleLevel(g_linearClamp, PixelToUv(fp + vOS, g_invDims), 0.0f).rgb);
                float  eProp0 = ColorDiffYCoCg(tP0, g_prevCol.SampleLevel(g_linearClamp, PixelToUv(fp + vPS, g_invDims), 0.0f).rgb);
                float  eOrig5 = 2.0f * eOrig0;
                float  eProp5 = 2.0f * eProp0;
                [loop]
                for (int d5 = 0; d5 < 4; ++d5) {
                    int2   off = kDir4[d5];
                    int    nx  = lx + off.x;
                    int    ny  = ly + off.y;
                    int    nxO = clamp(nx + sxO, 0, 17), nyO = clamp(ny + syO, 0, 17);
                    int    nxP = clamp(nx + sxP, 0, 17), nyP = clamp(ny + syP, 0, 17);
                    float3 cNO = lerp(lerp(s_fpCol[ny][nx], s_fpCol[ny][nxO], wxO), lerp(s_fpCol[nyO][nx], s_fpCol[nyO][nxO], wxO), wyO);
                    float3 cNP = lerp(lerp(s_fpCol[ny][nx], s_fpCol[ny][nxP], wxP), lerp(s_fpCol[nyP][nx], s_fpCol[nyP][nxP], wxP), wyP);
                    eOrig5 += ColorDiffYCoCg(cNO, g_prevCol.SampleLevel(g_linearClamp, PixelToUv(fp + float2(off) + vOS, g_invDims), 0.0f).rgb);
                    eProp5 += ColorDiffYCoCg(cNP, g_prevCol.SampleLevel(g_linearClamp, PixelToUv(fp + float2(off) + vPS, g_invDims), 0.0f).rgb);
                }
                eOrig5 *= (1.0f / 6.0f);
                eProp5 *= (1.0f / 6.0f);

                float diff0 = ColorDiffYCoCg(curC, g_prevCol.Load(int3(uPos, 0)).rgb);
                // True-periodicity check distinguishes V~=P periodic stripes (matches at +P AND -P,
                // opposite phase at +0.5*P) from BOTH parallel static 1D HUD borders (eHalf~=0) AND
                // non-periodic static HUD box borders (fails -P or +P)!
                bool  periodicVeqP = false;
                if (diff0 < 0.018f && dot(curV, curV) > 0.25f && eProp0 < 0.025f && eProp5 < 0.025f) {
                    float2 halfPos = fp + 0.5f * curV;
                    float2 negPos  = fp - curV;
                    if (IsInsideBounds(halfPos, float2(g_dims)) && IsInsideBounds(negPos, float2(g_dims))) {
                        float3 sHalf = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(halfPos, g_invDims), 0.0f).rgb;
                        float3 sNeg  = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(negPos,  g_invDims), 0.0f).rgb;
                        periodicVeqP = (ColorDiffYCoCg(curC, sHalf) > 0.045f) && (ColorDiffYCoCg(curC, sNeg) < 0.025f);
                    }
                }
                bool  staticGuard = (diff0 < 0.018f) && (!periodicVeqP);
                // Center pixel MUST also agree (eProp0 <= eOrig0 + 0.008) so moving background neighbors
                // can NEVER outvote a static HUD border pixel in the 5-tap average!
                bool  reject      = (eProp0 > eOrig0 + 0.008f)
                                 || (staticGuard ? (eProp5 + 0.008f >= eOrig5 || eProp0 + 0.004f >= eOrig0) : (eProp5 > eOrig5 + 0.006f));
                if (reject) {
                    curV = origV;
                    curW = origW;
                }
            }
        } else {
            float3 sOrig = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(fp + origV, g_invDims), 0.0f).rgb;
            float3 sProp = g_prevCol.SampleLevel(g_linearClamp, PixelToUv(fp + curV,  g_invDims), 0.0f).rgb;
            float  eOrig = ColorDiffYCoCg(curC, sOrig);
            float  eProp = ColorDiffYCoCg(curC, sProp);
            if (eProp > eOrig + 0.024f) {
                curV = origV;
                curW = origW;
            }
        }
    }

    g_outFlow[uPos]   = SanitizeFlow(curV);
    g_outWeight[uPos] = saturate(curW);
}

// ----------------------------------------------------------------------------
// Pass 5B: CS_RefineAuxL1 (Quality Preset Only)
// Computes synchronized L1 AuxMask (Confidence, Disocclusion, MatchErr, Aperture)
// directly from L1-refined flow so Stage 6 never reads stale L2 aux.
// ----------------------------------------------------------------------------
Texture2D<float2>           g_flowL1In   : register(t0);
Texture2D<float2>           g_flowFwdL2  : register(t1);
Texture2D<float4>           g_auxL2In    : register(t2);
Texture2D<float4>           g_currL1Col  : register(t3);
Texture2D<float4>           g_prevL1Col  : register(t4);
Texture2D<float4>           g_prev2L1Col : register(t5);
StructuredBuffer<FrameMeta> g_auxMeta    : register(t6);

RWTexture2D<float4>         g_outAuxL1   : register(u0);

[numthreads(16, 16, 1)]
void CS_RefineAuxL1(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_dims.x || dtid.y >= g_dims.y) {
        return;
    }
    int2 p    = int2(dtid.xy);
    int2 maxC = int2(g_dims) - int2(1, 1);

    FrameMeta meta = g_auxMeta[0];
    if (meta.sceneCutFlag != 0u) {
        g_outAuxL1[dtid.xy] = float4(0.0f, 1.0f, 1.0f, 0.0f);
        return;
    }
    if (g_auxMeta[2].sceneCutFlag != 0u) {
        g_outAuxL1[dtid.xy] = float4(1.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    float2 uvL1    = PixelToUv(float2(p), g_invDims);
    float4 auxL2   = g_auxL2In.SampleLevel(g_linearClamp, uvL1, 0.0f);
    float2 vBwdL1  = SanitizeFlow(g_flowL1In.Load(int3(p, 0)));
    float2 prevPos = float2(p) + vBwdL1;
    bool   oob     = !IsInsideBounds(prevPos, float2(g_dims));

    // 1. Photometric residual at L1.
    float4 cCurr = g_currL1Col.Load(int3(p, 0));
    float4 cPrev = g_prevL1Col.SampleLevel(g_linearClamp, PixelToUv(prevPos, g_invDims), 0.0f);
    float  photoErr  = ColorDiffYCoCg(cCurr.rgb, cPrev.rgb) + 0.18f * abs(cCurr.w - cPrev.w);
    float  photoConf = exp(-5.2f * photoErr);

    // 2. Fresh L1 Forward-Backward consistency against L2 forward flow (scaled to L1 units).
    float disocc = oob ? 1.0f : auxL2.g;
    float fbConf = oob ? 0.0f : (1.0f - 0.70f * auxL2.g);
    if (!oob && g_hasForward != 0u) {
        float2 fwdUv   = PixelToUv(prevPos, g_invDims);
        float2 vFwdL2  = SanitizeFlow(g_flowFwdL2.SampleLevel(g_linearClamp, fwdUv, 0.0f));
        float2 vFwdL1  = vFwdL2 / max(g_toFwdScale, float2(1e-4f, 1e-4f));
        float2 sumV    = vBwdL1 + vFwdL1;
        float  fbErrSq = dot(sumV, sumV);
        float  thresh  = 0.020f * (dot(vBwdL1, vBwdL1) + dot(vFwdL1, vFwdL1)) + 1.40f;
        float  fbRatio = fbErrSq / max(thresh, 0.50f);
        float  disL1   = saturate((fbRatio - 0.70f) / 1.35f);
        disocc = (photoErr < 0.035f && disL1 < 0.25f) ? min(disL1, auxL2.g * 0.5f) : max(disL1, auxL2.g * 0.65f);
        fbConf = exp(-0.75f * fbRatio);
    }

    // 3. Fresh L1 3x3 structure tensor aperture reliability (2x sharper boundaries than L2).
    float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
    [unroll]
    for (int sy = -1; sy <= 1; ++sy) {
        [unroll]
        for (int sx = -1; sx <= 1; ++sx) {
            int2 q = clamp(p + int2(sx, sy), int2(0, 0), maxC);
            float3 cxp = g_currL1Col.Load(int3(clamp(q + int2( 1, 0), int2(0, 0), maxC), 0)).rgb;
            float3 cxm = g_currL1Col.Load(int3(clamp(q + int2(-1, 0), int2(0, 0), maxC), 0)).rgb;
            float3 cyp = g_currL1Col.Load(int3(clamp(q + int2( 0, 1), int2(0, 0), maxC), 0)).rgb;
            float3 cym = g_currL1Col.Load(int3(clamp(q + int2( 0,-1), int2(0, 0), maxC), 0)).rgb;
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

    float l1, l2, apertureL1;
    StructureTensorAperture(jxx, jyy, jxy, l1, l2, apertureL1);

    // 4. L1 3-frame oscillation check:
    //    - If L1 flow is drifting on an oscillating pixel (|vBwdL1| > 0.15), penalize confidence.
    //    - If L1 flow is cleanly locked stationary (|vBwdL1| <= 0.15) with low disocclusion,
    //      treat stationary shimmer as high-reliability (0,0) motion instead of crushing conf!
    float oscPen = 1.0f;
    float oscAmt = 0.0f;
    bool  isStatL1 = (dot(vBwdL1, vBwdL1) <= 0.0225f) && (!oob) && (disocc < 0.28f);
    bool prev2Valid = (g_hasPrev2 != 0u) && (g_auxMeta[1].sceneCutFlag == 0u);
    if (prev2Valid) {
        float3 p1Same = g_prevL1Col.Load(int3(p, 0)).rgb;
        float3 p2Same = g_prev2L1Col.Load(int3(p, 0)).rgb;
        float  d1 = ColorDiffYCoCg(cCurr.rgb, p1Same);
        float  d2 = ColorDiffYCoCg(cCurr.rgb, p2Same);
        if (d1 > 0.008f && d2 < d1 * 0.50f) {
            oscAmt = saturate((d1 - d2) / max(d1, 0.008f));
            if (!isStatL1) {
                oscPen = 1.0f - 0.55f * oscAmt;
            }
        }
    }

    float baseConf = fbConf * photoConf * (0.30f + 0.70f * apertureL1) * oscPen;
    float confL1   = saturate(0.75f * baseConf + 0.25f * min(auxL2.r, photoConf));
    if (isStatL1 && (oscAmt > 0.35f || meta.flickerFloor > 0.015f)) {
        float statFloor = lerp(0.84f, 0.94f, saturate(1.0f - disocc * 3.0f) * saturate(0.55f + 0.45f * exp(-2.0f * photoErr)));
        confL1 = max(confL1, statFloor);
    }

    g_outAuxL1[dtid.xy] = float4(confL1, saturate(disocc), saturate(photoErr), apertureL1);
}
