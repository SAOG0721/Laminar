"""Tier 1 optical flow metric evaluator (GT intrinsic, S1-S4 stress suites, and No-GT self-supervised).

Authoritative convention: FlowBackward is CurrentToPrevious in SourcePixels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

if __package__ is None or __package__ == "":
    import io_flow  # type: ignore
else:
    from . import io_flow


@dataclass
class FrameEvalInput:
    """Inputs for evaluating a single frame pair (prev_img -> curr_img)."""

    pair_index: int
    prev_img: np.ndarray
    curr_img: np.ndarray
    pred_flow_bwd: np.ndarray
    pred_flow_fwd: Optional[np.ndarray] = None
    pred_aux: Optional[io_flow.AuxMaskPacket] = None
    pred_scene_cut: Optional[bool] = None
    gt_flow_bwd: Optional[np.ndarray] = None
    gt_flow_fwd: Optional[np.ndarray] = None
    gt_disocc: Optional[np.ndarray] = None        # bool or [0,1] float
    gt_ui_mask: Optional[np.ndarray] = None       # bool or [0,1] float
    gt_motion_edge: Optional[np.ndarray] = None   # bool or [0,1] float
    gt_thin_mask: Optional[np.ndarray] = None     # bool or [0,1] float
    is_flicker: bool = False
    is_duplicate: bool = False
    is_cadence_recovery: bool = False
    is_scene_cut: bool = False
    is_post_scene_cut: bool = False


def _to_bool_mask(mask: Optional[np.ndarray], shape: Tuple[int, int]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    m = np.asarray(mask)
    if m.dtype == np.bool_:
        return m
    if np.issubdtype(m.dtype, np.floating):
        return m >= 0.5
    return m >= 128


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not np.any(mask):
        return mask.copy()
    k = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _compute_gt_motion_edge(gt_flow: np.ndarray) -> np.ndarray:
    u, v = gt_flow[..., 0], gt_flow[..., 1]
    du_dx = np.abs(np.diff(u, axis=1, prepend=u[:, :1]))
    du_dy = np.abs(np.diff(u, axis=0, prepend=u[:1, :]))
    dv_dx = np.abs(np.diff(v, axis=1, prepend=v[:, :1]))
    dv_dy = np.abs(np.diff(v, axis=0, prepend=v[:1, :]))
    grad = np.sqrt(du_dx ** 2 + du_dy ** 2 + dv_dx ** 2 + dv_dy ** 2)
    speed = np.sqrt(u * u + v * v)
    return grad > np.maximum(1.5, 0.15 * speed)


def _spearman_corr_fast(x: np.ndarray, y: np.ndarray, max_samples: int = 100_000) -> float:
    """Pure-NumPy Spearman rank correlation handling constant vectors cleanly."""
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    valid = np.isfinite(xf) & np.isfinite(yf)
    xf, yf = xf[valid], yf[valid]
    n = xf.size
    if n < 3:
        return 0.0
    if n > max_samples:
        step = max(1, n // max_samples)
        xf = xf[::step]
        yf = yf[::step]
        n = xf.size
    if np.std(xf) < 1e-12 or np.std(yf) < 1e-12:
        return 0.0

    def _avg_ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        sorted_arr = arr[order]
        ranks = np.empty(arr.size, dtype=np.float64)
        # Handle ties via average rank
        _, idx_start, counts = np.unique(sorted_arr, return_index=True, return_counts=True)
        for s, c in zip(idx_start, counts):
            avg_r = s + 0.5 * (c - 1)
            ranks[order[s : s + c]] = avg_r
        return ranks

    rx = _avg_ranks(xf)
    ry = _avg_ranks(yf)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def _binary_iou_f1(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    inter = int(np.count_nonzero(p & g))
    union = int(np.count_nonzero(p | g))
    p_sum = int(np.count_nonzero(p))
    g_sum = int(np.count_nonzero(g))
    if union == 0:
        return 1.0, 1.0
    iou = inter / float(union)
    f1 = (2.0 * inter) / float(p_sum + g_sum) if (p_sum + g_sum) > 0 else 0.0
    return float(iou), float(f1)


def compute_fb_consistency(
    flow_bwd: np.ndarray,
    flow_fwd: np.ndarray,
    alpha1: float = 0.01,
    alpha2: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute forward-backward consistency residual e_fb, UnFlow inlier mask, and in_bounds mask.

    flow_bwd is defined on Curr (Curr -> Prev).
    flow_fwd is defined on Prev (Prev -> Curr).
    Residual: ||flow_bwd(p) + flow_fwd(p + flow_bwd(p))||_2.
    """
    bwd, valid_bwd = io_flow.sanitize_flow(flow_bwd)
    fwd, _ = io_flow.sanitize_flow(flow_fwd)
    warped_fwd, in_bounds = io_flow.warp_backward(fwd, bwd, interpolation=cv2.INTER_LINEAR, border_mode=cv2.BORDER_REPLICATE)
    fb_vec = bwd + warped_fwd
    e_fb = np.sqrt(fb_vec[..., 0] ** 2 + fb_vec[..., 1] ** 2).astype(np.float32)

    bwd_sq = bwd[..., 0] ** 2 + bwd[..., 1] ** 2
    fwd_sq = warped_fwd[..., 0] ** 2 + warped_fwd[..., 1] ** 2
    inlier = valid_bwd & in_bounds & ((e_fb * e_fb) <= (alpha1 * (bwd_sq + fwd_sq) + alpha2))
    return e_fb, inlier, (valid_bwd & in_bounds)


def evaluate_frame_pair(inp: FrameEvalInput) -> Dict[str, Any]:
    """Evaluate all applicable Tier 1 metrics on a single frame pair."""
    h, w = inp.curr_img.shape[:2]
    pred_bwd, pred_valid = io_flow.sanitize_flow(inp.pred_flow_bwd)
    pred_mag = np.sqrt(pred_bwd[..., 0] ** 2 + pred_bwd[..., 1] ** 2)

    res: Dict[str, Any] = {
        "pair_index": inp.pair_index,
        "is_scene_cut": inp.is_scene_cut,
        "is_duplicate": inp.is_duplicate,
        "is_cadence_recovery": inp.is_cadence_recovery,
        "is_post_scene_cut": inp.is_post_scene_cut,
    }

    gt_disocc = _to_bool_mask(inp.gt_disocc, (h, w))
    gt_ui = _to_bool_mask(inp.gt_ui_mask, (h, w))
    gt_edge = _to_bool_mask(inp.gt_motion_edge, (h, w))
    gt_thin = _to_bool_mask(inp.gt_thin_mask, (h, w))

    # --- Forward-Backward consistency (No-GT) ---
    fb_inlier: Optional[np.ndarray] = None
    fb_disocc_est: Optional[np.ndarray] = None
    if inp.pred_flow_fwd is not None:
        e_fb, fb_inlier, fb_bounds = compute_fb_consistency(pred_bwd, inp.pred_flow_fwd)
        fb_disocc_est = ~fb_inlier
        if not inp.is_scene_cut:
            eval_fb_mask = fb_bounds & (~gt_disocc if gt_disocc is not None else fb_inlier)
            if np.any(eval_fb_mask):
                res["fb_consistency_epe"] = float(e_fb[eval_fb_mask].mean())
            res["fb_inlier_pct"] = float(fb_inlier.mean() * 100.0)
        else:
            res["fb_inlier_pct"] = float(fb_inlier.mean() * 100.0)

    # --- Scene cut detection signal ---
    if inp.pred_scene_cut is not None:
        res["detected_scene_cut"] = bool(inp.pred_scene_cut)
    elif inp.pred_aux is not None:
        res["detected_scene_cut"] = bool(
            float(inp.pred_aux.disocclusion.mean()) > 0.70 or float(inp.pred_aux.confidence.mean()) < 0.25
        )
    elif fb_inlier is not None:
        res["detected_scene_cut"] = bool(float(fb_inlier.mean()) < 0.25)
    else:
        res["detected_scene_cut"] = None

    # --- Masked Photometric Warp Quality (No-GT) ---
    if not inp.is_scene_cut:
        warped, in_bounds = io_flow.warp_backward(inp.prev_img, pred_bwd)
        if gt_disocc is not None:
            warp_mask = in_bounds & (~gt_disocc)
        elif fb_inlier is not None:
            warp_mask = in_bounds & fb_inlier
        else:
            warp_mask = in_bounds
        if np.any(warp_mask):
            res["masked_warp_psnr"] = io_flow.compute_psnr(inp.curr_img, warped, mask=warp_mask)
            res["masked_warp_ssim"] = io_flow.compute_ssim(inp.curr_img, warped, mask=warp_mask)
            res["masked_warp_census"] = io_flow.compute_census_error(inp.curr_img, warped, mask=warp_mask)

    # --- GT Metrics (skip flow EPE on hard scene cuts where GT flow is undefined) ---
    if inp.gt_flow_bwd is not None and not inp.is_scene_cut:
        gt_bwd, gt_valid = io_flow.sanitize_flow(inp.gt_flow_bwd)
        valid = gt_valid & pred_valid
        if np.any(valid):
            diff = pred_bwd - gt_bwd
            epe = np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2)
            gt_speed = np.sqrt(gt_bwd[..., 0] ** 2 + gt_bwd[..., 1] ** 2)

            epe_v = epe[valid]
            spd_v = gt_speed[valid]

            res["epe_mean"] = float(epe_v.mean())
            res["epe_p95"] = float(np.percentile(epe_v, 95.0))
            res["fl_1px_pct"] = float((epe_v > 1.0).mean() * 100.0)
            res["fl_3px_pct"] = float((epe_v > 3.0).mean() * 100.0)
            fl_all = (epe_v >= 3.0) & (epe_v >= 0.05 * spd_v)
            res["fl_all_pct"] = float(fl_all.mean() * 100.0)

            # Average Angular Error (Middlebury)
            u_p, v_p = pred_bwd[..., 0][valid], pred_bwd[..., 1][valid]
            u_g, v_g = gt_bwd[..., 0][valid], gt_bwd[..., 1][valid]
            num = u_p * u_g + v_p * v_g + 1.0
            den = np.sqrt(u_p * u_p + v_p * v_p + 1.0) * np.sqrt(u_g * u_g + v_g * v_g + 1.0)
            cos_a = np.clip(num / np.maximum(den, 1e-12), -1.0, 1.0)
            res["aae_deg"] = float(np.rad2deg(np.arccos(cos_a)).mean())

            # Speed-bucketed EPE
            buckets = {
                "s0": spd_v < 0.05,
                "s0_2": (spd_v >= 0.05) & (spd_v <= 2.0),
                "s2_10": (spd_v > 2.0) & (spd_v <= 10.0),
                "s10_40": (spd_v > 10.0) & (spd_v <= 40.0),
                "s40_plus": spd_v > 40.0,
            }
            sb_res: Dict[str, Optional[float]] = {}
            for bname, bmask in buckets.items():
                sb_res[bname] = float(epe_v[bmask].mean()) if np.any(bmask) else None
            res["speed_buckets"] = sb_res

            # Boundary EPE @ 3px
            edge_mask = gt_edge if gt_edge is not None else _compute_gt_motion_edge(gt_bwd)
            if np.any(edge_mask):
                b3 = _dilate_mask(edge_mask, 3) & valid
                if np.any(b3):
                    res["boundary_epe_3px"] = float(epe[b3].mean())

            # S1: Static HUD metrics
            if gt_ui is not None and np.any(gt_ui):
                ui_v = gt_ui & valid
                if np.any(ui_v):
                    ui_mag = pred_mag[ui_v]
                    res["hud_leakage_pct"] = float((ui_mag > 0.25).mean() * 100.0)
                    res["hud_leakage_01_pct"] = float((ui_mag > 0.10).mean() * 100.0)
                    res["hud_leakage_05_pct"] = float((ui_mag > 0.50).mean() * 100.0)
                    res["hud_mean_epe"] = float(epe[ui_v].mean())
                    res["hud_p99_epe"] = float(np.percentile(epe[ui_v], 99.0))

                # 8px ring outside HUD (excluding disoccluded pixels where BG just emerged)
                ring8 = _dilate_mask(gt_ui, 8) & (~gt_ui) & valid
                if gt_disocc is not None:
                    ring8 = ring8 & (~gt_disocc)
                if np.any(ring8):
                    res["bg_drag_halo_epe"] = float(epe[ring8].mean())

                # Halo radius (distance up to 16px where EPE > 1.0 px)
                dist_outside = cv2.distanceTransform((~gt_ui).astype(np.uint8), cv2.DIST_L2, 3)
                ring16 = (dist_outside > 0.0) & (dist_outside <= 16.0) & valid
                if gt_disocc is not None:
                    ring16 = ring16 & (~gt_disocc)
                bad_halo = ring16 & (epe > 1.0)
                res["bg_drag_halo_radius_px"] = (
                    float(np.percentile(dist_outside[bad_halo], 95.0)) if np.any(bad_halo) else 0.0
                )

                if inp.pred_aux is not None:
                    ui_iou, _ = _binary_iou_f1(inp.pred_aux.static_ui >= 0.5, gt_ui)
                    res["ui_mask_iou"] = ui_iou

            # S2: Flicker / Shimmer zero-motion false positive metrics
            if inp.is_flicker or float(spd_v.max()) < 0.05:
                m_v = pred_mag[valid]
                res["zm_fpr_01"] = float((m_v > 0.10).mean() * 100.0)
                res["zm_fpr_025"] = float((m_v > 0.25).mean() * 100.0)
                res["zm_fpr_05"] = float((m_v > 0.50).mean() * 100.0)
                res["zm_fpr_10"] = float((m_v > 1.00).mean() * 100.0)
                res["static_mean_drift"] = float(m_v.mean())
                res["static_p99_drift"] = float(np.percentile(m_v, 99.0))
                if inp.pred_aux is not None:
                    res["sccr_pct"] = float((inp.pred_aux.confidence[valid] < 0.5).mean() * 100.0)

            # S3: Thin occluder recall
            if gt_thin is not None and np.any(gt_thin):
                th_v = gt_thin & valid
                if np.any(th_v):
                    res["thin_occluder_recall"] = float((epe[th_v] < 1.5).mean())

            # Disocclusion IoU & F1 (prefer AuxMaskPacket, fallback to FB-consistency)
            if gt_disocc is not None and np.any(gt_disocc):
                if inp.pred_aux is not None:
                    d_iou, d_f1 = _binary_iou_f1(inp.pred_aux.disocclusion >= 0.5, gt_disocc)
                    res["disocc_iou"] = d_iou
                    res["occlusion_f1"] = d_f1
                    res["disocc_source"] = "aux"
                elif fb_disocc_est is not None:
                    d_iou, d_f1 = _binary_iou_f1(fb_disocc_est, gt_disocc)
                    res["disocc_iou"] = d_iou
                    res["occlusion_f1"] = d_f1
                    res["disocc_source"] = "fb_consistency"

            # Aux Confidence Calibration Spearman correlation: corr(confidence, 1/(1+EPE))
            if inp.pred_aux is not None:
                inv_epe = 1.0 / (1.0 + epe[valid])
                res["confidence_calibration_corr"] = _spearman_corr_fast(
                    inp.pred_aux.confidence[valid], inv_epe
                )

            # S4: Duplicate Zero-Lock & Flat-Region Interior EPE
            if inp.is_duplicate:
                res["dup_zero_lock_pct"] = float((pred_mag[valid] < 0.05).mean() * 100.0)
            else:
                gray = cv2.cvtColor(inp.curr_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                gmag = np.sqrt(gx * gx + gy * gy)
                flat = (gmag < 8.0) & valid
                if np.any(flat):
                    res["flat_region_epe"] = float(epe[flat].mean())

            if inp.is_cadence_recovery:
                res["cadence_recovery_epe"] = float(epe_v.mean())
            if inp.is_post_scene_cut:
                res["scenecut_reset_epe"] = float(epe_v.mean())

    return res


def evaluate_sequence(
    pair_inputs: Sequence[FrameEvalInput],
    suite_name: str = "",
) -> Dict[str, Any]:
    """Evaluate an entire sequence of frame pairs and aggregate all Tier 1 metrics."""
    per_frame = [evaluate_frame_pair(p) for p in pair_inputs]

    def _mean_key(key: str) -> Optional[float]:
        vals = [f[key] for f in per_frame if key in f and f[key] is not None and np.isfinite(f[key])]
        return round(float(np.mean(vals)), 5) if vals else None

    agg: Dict[str, Any] = {
        "suite": suite_name,
        "num_pairs": len(pair_inputs),
    }

    scalar_keys = [
        "epe_mean",
        "epe_p95",
        "fl_1px_pct",
        "fl_3px_pct",
        "fl_all_pct",
        "aae_deg",
        "boundary_epe_3px",
        "hud_leakage_pct",
        "hud_leakage_01_pct",
        "hud_leakage_05_pct",
        "hud_mean_epe",
        "hud_p99_epe",
        "bg_drag_halo_epe",
        "bg_drag_halo_radius_px",
        "ui_mask_iou",
        "zm_fpr_01",
        "zm_fpr_025",
        "zm_fpr_05",
        "zm_fpr_10",
        "static_mean_drift",
        "static_p99_drift",
        "sccr_pct",
        "thin_occluder_recall",
        "disocc_iou",
        "occlusion_f1",
        "confidence_calibration_corr",
        "dup_zero_lock_pct",
        "flat_region_epe",
        "cadence_recovery_epe",
        "scenecut_reset_epe",
        "masked_warp_psnr",
        "masked_warp_ssim",
        "masked_warp_census",
        "fb_consistency_epe",
        "fb_inlier_pct",
    ]
    for k in scalar_keys:
        val = _mean_key(k)
        if val is not None:
            agg[k] = val

    # Speed buckets aggregate
    sb_agg: Dict[str, Optional[float]] = {}
    for bname in ("s0", "s0_2", "s2_10", "s10_40", "s40_plus"):
        bvals = [
            f["speed_buckets"][bname]
            for f in per_frame
            if "speed_buckets" in f and f["speed_buckets"].get(bname) is not None
        ]
        sb_agg[bname] = round(float(np.mean(bvals)), 5) if bvals else None
    if any(v is not None for v in sb_agg.values()):
        agg["speed_buckets"] = sb_agg

    # Disocclusion source tag
    sources = [f["disocc_source"] for f in per_frame if "disocc_source" in f]
    if sources:
        agg["disocc_source"] = sources[0]

    # Temporal Flow Jitter (TFJ) across consecutive non-scene-cut triplets
    tfj_vals: List[float] = []
    for i in range(2, len(pair_inputs)):
        if pair_inputs[i].is_scene_cut or pair_inputs[i - 1].is_scene_cut or pair_inputs[i - 2].is_scene_cut:
            continue
        f2, _ = io_flow.sanitize_flow(pair_inputs[i].pred_flow_bwd)
        f1, _ = io_flow.sanitize_flow(pair_inputs[i - 1].pred_flow_bwd)
        f0, _ = io_flow.sanitize_flow(pair_inputs[i - 2].pred_flow_bwd)
        dd = f2 - 2.0 * f1 + f0
        tfj_vals.append(float(np.sqrt(dd[..., 0] ** 2 + dd[..., 1] ** 2).mean()))
    if tfj_vals:
        agg["tfj"] = round(float(np.mean(tfj_vals)), 5)

    # Scene-cut detection rate & accuracy
    scd_flags = [
        bool(f["detected_scene_cut"])
        for f in per_frame
        if f.get("detected_scene_cut") is not None
    ]
    if scd_flags:
        agg["scd_rate"] = round(sum(1 for flag in scd_flags if flag) / float(len(scd_flags)), 5)

    has_any_cut = any(p.is_scene_cut for p in pair_inputs)
    if has_any_cut:
        scd_pairs = [
            (bool(p.is_scene_cut), f["detected_scene_cut"])
            for p, f in zip(pair_inputs, per_frame)
            if f.get("detected_scene_cut") is not None
        ]
        if scd_pairs:
            correct = sum(1 for gt_c, pred_c in scd_pairs if gt_c == pred_c)
            agg["scenecut_scd_accuracy"] = round(correct / float(len(scd_pairs)), 5)

    agg["per_frame"] = per_frame
    return agg
