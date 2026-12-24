"""Deterministic synthetic game stress-test dataset generator (S0-S4) for Project Laminar.

Generates 5 suites with exact analytical Ground Truth (CurrentToPrevious in SourcePixels):
  - S0_subpixel_multispeed : Subpixel drifts (0.25, 0.6 px) + 5 speed buckets + zoom/pan
  - S1_static_hud          : Fast-moving game scene + crisp static HUD/crosshair/minimap/subtitles
  - S2_flicker_shimmer     : Stationary high-freq foliage/fence/checkerboard + TAA jitter & flicker
  - S3_thin_occluder_disocc: Fast pan (+18 px) + thin fast sword/pole (-24 px) + large pillar disocc
  - S4_anime_cadence       : Flat cel-shaded anime + dark ink outlines + on-twos/dups + scene cut

Built-in self-check verifies Warp(Prev, GT_FlowBackward) vs Curr achieves PSNR >= 30 dB
on non-disoccluded pixels for every non-scene-cut non-flicker frame.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import io_flow  # type: ignore
else:
    from . import io_flow


# ---------------------------------------------------------------------------
# Procedural Texture Builders (fast, crisp, multi-scale, deterministic)
# ---------------------------------------------------------------------------

def _fbm_noise(h: int, w: int, rng: np.random.Generator, octaves: Tuple[int, ...] = (4, 8, 16, 32, 64)) -> np.ndarray:
    """Fast multi-octave smooth value noise in [0, 1] via bicubic upsampling."""
    acc = np.zeros((h, w), dtype=np.float32)
    weight_sum = 0.0
    weight = 1.0
    for grid in octaves:
        gh = max(2, h // grid)
        gw = max(2, w // grid)
        coarse = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += weight * up
        weight_sum += weight
        weight *= 0.55
    acc /= max(weight_sum, 1e-6)
    return np.clip(acc, 0.0, 1.0)


def _make_game_background(h: int, w: int, rng: np.random.Generator, theme: str = "courtyard") -> np.ndarray:
    """Build a richly textured, bandlimited procedural game-like canvas (RGB float32 [0,255])."""
    n1 = _fbm_noise(h, w, rng, (64, 32, 16, 8, 4))
    n2 = _fbm_noise(h, w, rng, (48, 24, 12, 6, 3))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if theme == "courtyard":
        # Warm stone & mossy tiles with architectural grid lines
        base = np.stack([
            85.0 + 95.0 * n1 + 35.0 * n2,
            92.0 + 88.0 * n1 + 25.0 * (1.0 - n2),
            78.0 + 70.0 * n2 + 30.0 * n1,
        ], axis=-1)
        # Stone masonry joints (smoothly bandlimited)
        row_id = np.floor(yy / 44.0)
        brick_x = (xx + (row_id % 2) * 38.0) % 76.0
        brick_y = yy % 44.0
        mortar = (np.abs(brick_x - 2.0) < 2.0) | (np.abs(brick_y - 2.0) < 2.0)
        mortar_f = cv2.GaussianBlur(mortar.astype(np.float32), (3, 3), 0.8)
        base *= (1.0 - 0.35 * mortar_f[..., None])
        # Diagonal sunlight shaft & dappled moss patches
        sun = 0.85 + 0.25 * np.sin((xx * 0.011 + yy * 0.007) * 2.0)
        base *= sun[..., None]
        moss = np.clip((n2 - 0.58) * 3.0, 0.0, 1.0)
        base[..., 1] += 38.0 * moss
        base[..., 0] -= 18.0 * moss
    elif theme == "sci_fi":
        # Detailed metallic sci-fi corridor / outdoor canyon
        base = np.stack([
            55.0 + 75.0 * n1 + 45.0 * n2,
            72.0 + 85.0 * n2 + 30.0 * n1,
            95.0 + 95.0 * n1 + 25.0 * n2,
        ], axis=-1)
        # Tech panel seams + rivets + glowing accents
        panel = ((xx % 96.0) < 3.0) | ((yy % 64.0) < 3.0)
        panel_f = cv2.GaussianBlur(panel.astype(np.float32), (3, 3), 0.7)
        base *= (1.0 - 0.45 * panel_f[..., None])
        stripe = np.sin(xx * 0.09 + n1 * 4.0) * np.cos(yy * 0.07 - n2 * 3.0)
        base[..., 0] += 25.0 * np.clip(stripe, 0.0, 1.0)
        base[..., 2] += 30.0 * np.clip(-stripe, 0.0, 1.0)
    else:
        # Forest / canyon game backdrop for S3 pan
        base = np.stack([
            68.0 + 90.0 * n1 + 40.0 * np.sin(xx * 0.025 + n2 * 5.0),
            88.0 + 85.0 * n2 + 35.0 * np.cos(yy * 0.03 + n1 * 4.0),
            64.0 + 75.0 * (1.0 - n1) + 25.0 * n2,
        ], axis=-1)
        # Vertical tree-trunk / rock strata cues for strong horizontal flow matching
        strata = 0.5 + 0.5 * np.sin(xx * 0.075 + 2.5 * n1) * np.sin(yy * 0.045 + 2.0 * n2)
        base += (strata[..., None] - 0.5) * 48.0

    # Add crisp mid-high frequency texture features (dots/pebbles/painted signs)
    img_u8 = np.clip(base, 12, 245).astype(np.uint8)
    for _ in range(180):
        cx = int(rng.integers(20, w - 20))
        cy = int(rng.integers(20, h - 20))
        rad = int(rng.integers(6, 26))
        col = tuple(int(v) for v in rng.integers(35, 235, size=3))
        cv2.circle(img_u8, (cx, cy), rad, col, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(img_u8, (cx, cy), rad, (25, 25, 30), thickness=1, lineType=cv2.LINE_AA)
    for _ in range(90):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        dx, dy = int(rng.integers(-80, 80)), int(rng.integers(-80, 80))
        col = tuple(int(v) for v in rng.integers(30, 240, size=3))
        cv2.line(img_u8, (x1, y1), (x1 + dx, y1 + dy), col, thickness=2, lineType=cv2.LINE_AA)

    # Mild Gaussian bandlimit so bilinear warp PSNR stays very high (>40 dB)
    out = cv2.GaussianBlur(img_u8.astype(np.float32), (3, 3), 0.65)
    return np.clip(out, 0.0, 255.0)


def _make_textured_sprite(h: int, w: int, rng: np.random.Generator, palette: Tuple[int, int, int]) -> np.ndarray:
    """Create a richly textured rectangular sprite (RGB float32 [0, 255])."""
    n1 = _fbm_noise(h, w, rng, (16, 8, 4, 2))
    n2 = _fbm_noise(h, w, rng, (12, 6, 3))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r0, g0, b0 = palette
    img = np.stack([
        r0 * (0.65 + 0.55 * n1) + 30.0 * np.sin(xx * 0.25 + yy * 0.12),
        g0 * (0.65 + 0.55 * n2) + 25.0 * np.cos(xx * 0.18 - yy * 0.22),
        b0 * (0.65 + 0.55 * (0.5 * n1 + 0.5 * n2)) + 25.0 * np.sin(yy * 0.30),
    ], axis=-1)
    u8 = np.clip(img, 15, 245).astype(np.uint8)
    # Crisp structural markings on sprite for unambiguous optical flow locking
    cv2.rectangle(u8, (3, 3), (w - 4, h - 4), (235, 235, 235), 2, lineType=cv2.LINE_AA)
    cv2.line(u8, (6, 6), (w - 7, h - 7), (30, 30, 35), 2, lineType=cv2.LINE_AA)
    cv2.line(u8, (w - 7, 6), (6, h - 7), (245, 210, 60), 2, lineType=cv2.LINE_AA)
    if min(h, w) >= 24:
        cv2.circle(u8, (w // 2, h // 2), max(4, min(h, w) // 5), (250, 250, 250), 2, lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(u8.astype(np.float32), (3, 3), 0.55)


def _compute_motion_edge(flow_bwd: np.ndarray) -> np.ndarray:
    """Compute exact motion discontinuity edge map (uint8 0/255)."""
    u = flow_bwd[..., 0]
    v = flow_bwd[..., 1]
    du_dx = np.abs(np.diff(u, axis=1, prepend=u[:, :1]))
    du_dy = np.abs(np.diff(u, axis=0, prepend=u[:1, :]))
    dv_dx = np.abs(np.diff(v, axis=1, prepend=v[:, :1]))
    dv_dy = np.abs(np.diff(v, axis=0, prepend=v[:1, :]))
    grad_mag = np.sqrt(du_dx ** 2 + du_dy ** 2 + dv_dx ** 2 + dv_dy ** 2)
    speed = np.sqrt(u * u + v * v)
    thresh = np.maximum(1.5, 0.15 * speed)
    return (grad_mag > thresh).astype(np.uint8) * 255


def _compute_disocclusion(
    layer_curr: np.ndarray,
    layer_prev: np.ndarray,
    flow_bwd: np.ndarray,
) -> np.ndarray:
    """Compute analytical disocclusion mask on Curr (uint8 0/255).

    A pixel (x, y) in Curr is disoccluded if its backward source (x + u, y + v)
    falls outside the frame OR any of the 4 bilinear sampling taps in Prev belongs
    to a different layer than layer_curr(x, y) (meaning it was occluded in Prev).
    """
    h, w = layer_curr.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xp = gx + flow_bwd[..., 0]
    yp = gy + flow_bwd[..., 1]

    oob = (xp < 0.0) | (xp > float(w - 1)) | (yp < 0.0) | (yp > float(h - 1))
    x0 = np.clip(np.floor(xp).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(yp).astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    mismatch = (
        (layer_prev[y0, x0] != layer_curr)
        | (layer_prev[y0, x1] != layer_curr)
        | (layer_prev[y1, x0] != layer_curr)
        | (layer_prev[y1, x1] != layer_curr)
    )
    return (oob | mismatch).astype(np.uint8) * 255


# ---------------------------------------------------------------------------
# Generic Multi-Layer Exact Renderer
# ---------------------------------------------------------------------------

def _render_bg_layer(
    canvas: np.ndarray,
    h: int,
    w: int,
    pad_x: int,
    pad_y: int,
    tx: float,
    ty: float,
    scale: float = 1.0,
) -> np.ndarray:
    """Sample background canvas at exact continuous world coordinates."""
    cx, cy = w * 0.5, h * 0.5
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wx = pad_x + cx + (gx - cx) / scale - tx
    wy = pad_y + cy + (gy - cy) / scale - ty
    return cv2.remap(canvas, wx, wy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def _bg_analytical_flows(
    h: int,
    w: int,
    tx_prev: float,
    ty_prev: float,
    s_prev: float,
    tx_curr: float,
    ty_curr: float,
    s_curr: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact backward (Curr->Prev) and forward (Prev->Curr) flows for affine zoom+pan BG."""
    cx, cy = w * 0.5, h * 0.5
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    # Backward: wx(p_prev, prev) == wx(p_curr, curr)
    x_prev = cx + s_prev * ((gx - cx) / s_curr - (tx_curr - tx_prev))
    y_prev = cy + s_prev * ((gy - cy) / s_curr - (ty_curr - ty_prev))
    flow_bwd = np.stack([x_prev - gx, y_prev - gy], axis=-1).astype(np.float32)

    # Forward: wx(p_curr, curr) == wx(p_prev, prev)
    x_curr = cx + s_curr * ((gx - cx) / s_prev + (tx_curr - tx_prev))
    y_curr = cy + s_curr * ((gy - cy) / s_prev + (ty_curr - ty_prev))
    flow_fwd = np.stack([x_curr - gx, y_curr - gy], axis=-1).astype(np.float32)
    return flow_bwd, flow_fwd


def _paste_moving_sprite(
    frame: np.ndarray,
    layer_id_map: np.ndarray,
    sprite: np.ndarray,
    x0: float,
    y0: float,
    layer_id: int,
    shape: str = "rect",
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Subpixel-accurate sprite placement returning exact boolean mask on the frame."""
    h, w = frame.shape[:2]
    sh, sw = sprite.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    if abs(angle_deg) < 1e-4:
        lx = gx - x0
        ly = gy - y0
    else:
        rad = np.deg2rad(angle_deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        cx = x0 + sw * 0.5
        cy = y0 + sh * 0.5
        dx = gx - cx
        dy = gy - cy
        lx = dx * c + dy * s + sw * 0.5
        ly = -dx * s + dy * c + sh * 0.5

    if shape == "circle":
        rx = (lx - sw * 0.5) / max(sw * 0.5 - 1.0, 1.0)
        ry = (ly - sh * 0.5) / max(sh * 0.5 - 1.0, 1.0)
        inside = (rx * rx + ry * ry) <= 1.0
    else:
        inside = (lx >= 0.0) & (lx <= float(sw - 1)) & (ly >= 0.0) & (ly <= float(sh - 1))

    if not np.any(inside):
        return inside

    # Remap only inside bounding box for speed
    ys, xs = np.where(inside)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    sub_lx = lx[y_min:y_max, x_min:x_max].astype(np.float32)
    sub_ly = ly[y_min:y_max, x_min:x_max].astype(np.float32)
    sampled = cv2.remap(sprite, sub_lx, sub_ly, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    sub_mask = inside[y_min:y_max, x_min:x_max]
    frame[y_min:y_max, x_min:x_max][sub_mask] = sampled[sub_mask]
    layer_id_map[y_min:y_max, x_min:x_max][sub_mask] = layer_id
    return inside


# ---------------------------------------------------------------------------
# Suite S0: Sub-pixel + Multi-speed + Smooth Zoom/Pan
# ---------------------------------------------------------------------------

def generate_s0_subpixel_multispeed(out_dir: Path, width: int, height: int, num_frames: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 100)
    pad_x, pad_y = 200, 150
    bg_canvas = _make_game_background(height + 2 * pad_y, width + 2 * pad_x, rng, theme="courtyard")

    # 6 sprites covering 0, 0.25, 0.6, 6.5, 22, 46 px/frame
    sx = width / 960.0
    sy = height / 540.0
    objects = [
        # (name, x_init, y_init, w, h, dx, dy, palette, shape)
        ("static_monolith", 40 * sx, 38 * sy, int(110 * sx), int(95 * sy), 0.0, 0.0, (160, 155, 145), "rect"),
        ("subpix_025", 200 * sx, 38 * sy, int(115 * sx), int(95 * sy), 0.25, 0.0, (80, 175, 210), "rect"),
        ("subpix_060", 370 * sx, 38 * sy, int(115 * sx), int(95 * sy), -0.60, 0.15, (215, 140, 75), "rect"),
        ("med_speed_6p5", 120 * sx, 185 * sy, int(125 * sx), int(105 * sy), 6.5, -1.5, (115, 200, 105), "circle"),
        ("fast_speed_22", 690 * sx, 190 * sy, int(125 * sx), int(105 * sy), -22.0, 3.0, (215, 85, 110), "rect"),
        ("vfast_speed_46", 90 * sx, 355 * sy, int(130 * sx), int(115 * sy), 46.0, -3.5, (175, 105, 225), "rect"),
    ]
    sprites = [
        _make_textured_sprite(max(16, oh), max(16, ow), rng, pal)
        for (_, _, _, ow, oh, _, _, pal, _) in objects
    ]

    frames: List[np.ndarray] = []
    layers: List[np.ndarray] = []
    bg_params: List[Tuple[float, float, float]] = []

    for t in range(num_frames):
        # Smooth zoom + fractional sub-pixel pan
        tx = 0.35 * t
        ty = -0.25 * t
        scale = 1.0 + 0.004 * t
        bg_params.append((tx, ty, scale))

        frame = _render_bg_layer(bg_canvas, height, width, pad_x, pad_y, tx, ty, scale)
        layer_map = np.zeros((height, width), dtype=np.int32)

        for idx, (obj, spr) in enumerate(zip(objects, sprites), start=1):
            _, x_init, y_init, _, _, dx, dy, _, shape = obj
            _paste_moving_sprite(frame, layer_map, spr, x_init + dx * t, y_init + dy * t, idx, shape=shape)

        frames.append(np.clip(np.round(frame), 0, 255).astype(np.uint8))
        layers.append(layer_map)

    return _finalize_suite(
        out_dir=out_dir,
        suite_name="S0_subpixel_multispeed",
        description="Rich textured scene with exact sub-pixel drifts (0.25/0.6 px), all 5 speed buckets (0 to >40 px), and smooth zoom/pan.",
        frames=frames,
        layers=layers,
        bg_params=bg_params,
        obj_velocities={idx: (obj[5], obj[6]) for idx, obj in enumerate(objects, start=1)},
        is_flicker=False,
    )


# ---------------------------------------------------------------------------
# Suite S1: Static HUD / UI / Crosshair / Minimap / Subtitles
# ---------------------------------------------------------------------------

def _build_static_hud(width: int, height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render static game HUD -> (hud_rgb float32, hud_alpha float32 [0,1], ui_mask uint8 0/255)."""
    hud_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    hud_alpha = np.zeros((height, width), dtype=np.float32)
    ui_mask = np.zeros((height, width), dtype=np.uint8)

    sx, sy = width / 960.0, height / 540.0

    # 1. Top-right semi-transparent minimap box
    mx0, my0 = int(760 * sx), int(22 * sy)
    mx1, my1 = int(936 * sx), int(156 * sy)
    cv2.rectangle(hud_rgb, (mx0, my0), (mx1, my1), (22, 32, 42), -1)
    hud_alpha[my0:my1 + 1, mx0:mx1 + 1] = 0.82
    ui_mask[my0:my1 + 1, mx0:mx1 + 1] = 255
    # Crisp opaque minimap grid, roads, border, player icon
    for gx in range(mx0 + 22, mx1, 24):
        cv2.line(hud_rgb, (gx, my0 + 2), (gx, my1 - 2), (55, 85, 100), 1)
        hud_alpha[my0 + 2:my1 - 2, gx] = 1.0
    for gy in range(my0 + 20, my1, 22):
        cv2.line(hud_rgb, (mx0 + 2, gy), (mx1 - 2, gy), (55, 85, 100), 1)
        hud_alpha[gy, mx0 + 2:mx1 - 2] = 1.0
    cv2.line(hud_rgb, (mx0 + 18, my1 - 20), (mx1 - 15, my0 + 26), (170, 210, 230), 2)
    cv2.circle(hud_rgb, ((mx0 + mx1) // 2, (my0 + my1) // 2), 5, (60, 240, 120), -1)
    cv2.rectangle(hud_rgb, (mx0, my0), (mx1, my1), (210, 225, 240), 2)
    # Mark opaque border + roads
    border_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(border_mask, (mx0, my0), (mx1, my1), 255, 2)
    cv2.line(border_mask, (mx0 + 18, my1 - 20), (mx1 - 15, my0 + 26), 255, 2)
    cv2.circle(border_mask, ((mx0 + mx1) // 2, (my0 + my1) // 2), 6, 255, -1)
    hud_alpha[border_mask > 0] = 1.0

    # 2. Bottom-left opaque HUD health / mana / skill bar panel
    hx0, hy0 = int(24 * sx), int(430 * sy)
    hx1, hy1 = int(275 * sx), int(516 * sy)
    cv2.rectangle(hud_rgb, (hx0, hy0), (hx1, hy1), (20, 24, 30), -1)
    cv2.rectangle(hud_rgb, (hx0, hy0), (hx1, hy1), (180, 190, 205), 2)
    # Health bar & mana bar
    cv2.rectangle(hud_rgb, (hx0 + 12, hy0 + 14), (hx1 - 45, hy0 + 32), (210, 45, 55), -1)
    cv2.rectangle(hud_rgb, (hx0 + 12, hy0 + 40), (hx1 - 80, hy0 + 54), (45, 145, 230), -1)
    cv2.putText(hud_rgb, "HP 840/1000", (hx0 + 16, hy0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * sx, (250, 250, 250), 1, cv2.LINE_AA)
    # 4 skill boxes
    for k in range(4):
        bx0 = hx0 + 12 + k * int(56 * sx)
        by0 = hy0 + 60
        bx1 = bx0 + int(44 * sx)
        by1 = hy1 - 8
        cv2.rectangle(hud_rgb, (bx0, by0), (bx1, by1), (48, 56, 70), -1)
        cv2.rectangle(hud_rgb, (bx0, by0), (bx1, by1), (220, 200, 120), 1)
        cv2.putText(hud_rgb, str(k + 1), (bx0 + 14, by1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sx, (245, 245, 245), 1, cv2.LINE_AA)
    hud_alpha[hy0:hy1 + 1, hx0:hx1 + 1] = 1.0
    ui_mask[hy0:hy1 + 1, hx0:hx1 + 1] = 255

    # 3. Top-left compact status badge
    tx0, ty0 = int(24 * sx), int(22 * sy)
    tx1, ty1 = int(158 * sx), int(58 * sy)
    cv2.rectangle(hud_rgb, (tx0, ty0), (tx1, ty1), (18, 22, 28), -1)
    cv2.rectangle(hud_rgb, (tx0, ty0), (tx1, ty1), (130, 220, 160), 1)
    cv2.putText(hud_rgb, "AMMO 28/120", (tx0 + 8, ty0 + int(24 * sy)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sx, (140, 245, 165), 1, cv2.LINE_AA)
    hud_alpha[ty0:ty1 + 1, tx0:tx1 + 1] = 1.0
    ui_mask[ty0:ty1 + 1, tx0:tx1 + 1] = 255

    # 4. Center crisp 1-2 px crosshair
    cx, cy = width // 2, height // 2
    arm = int(16 * sx)
    gap = int(5 * sx)
    ch_mask = np.zeros((height, width), dtype=np.uint8)
    for (p1, p2) in [
        ((cx - arm, cy), (cx - gap, cy)),
        ((cx + gap, cy), (cx + arm, cy)),
        ((cx, cy - arm), (cx, cy - gap)),
        ((cx, cy + gap), (cx, cy + arm)),
    ]:
        cv2.line(hud_rgb, p1, p2, (25, 25, 25), 3)
        cv2.line(hud_rgb, p1, p2, (80, 255, 110), 1)
        cv2.line(ch_mask, p1, p2, 255, 3)
    hud_rgb[cy - 1:cy + 2, cx - 1:cx + 2] = (255, 255, 255)
    ch_mask[cy - 1:cy + 2, cx - 1:cx + 2] = 255
    hud_alpha[ch_mask > 0] = 1.0
    ui_mask[ch_mask > 0] = 255

    # 5. Bottom-center crisp subtitle text with dark backing bar
    sub_text = "OBJECTIVE: SECURE THE BRIDGE - 00:42"
    font = cv2.FONT_HERSHEY_SIMPLEX
    fscale = 0.56 * sx
    (tw, th), baseline = cv2.getTextSize(sub_text, font, fscale, 2)
    sx0 = (width - tw) // 2 - 14
    sx1 = (width + tw) // 2 + 14
    sy0 = int(474 * sy)
    sy1 = sy0 + th + baseline + 14
    cv2.rectangle(hud_rgb, (sx0, sy0), (sx1, sy1), (12, 14, 18), -1)
    hud_alpha[sy0:sy1 + 1, sx0:sx1 + 1] = 0.90
    ui_mask[sy0:sy1 + 1, sx0:sx1 + 1] = 255
    text_mask = np.zeros((height, width), dtype=np.uint8)
    org = ((width - tw) // 2, sy0 + th + 7)
    cv2.putText(hud_rgb, sub_text, org, font, fscale, (250, 245, 215), 2, cv2.LINE_AA)
    cv2.putText(text_mask, sub_text, org, font, fscale, 255, 2, cv2.LINE_AA)
    hud_alpha[text_mask > 0] = 1.0

    return hud_rgb.astype(np.float32), hud_alpha, ui_mask


def generate_s1_static_hud(out_dir: Path, width: int, height: int, num_frames: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 200)
    pad_x, pad_y = 280, 140
    bg_canvas = _make_game_background(height + 2 * pad_y, width + 2 * pad_x, rng, theme="sci_fi")
    mid_spr = _make_textured_sprite(int(110 * height / 540.0), int(130 * width / 960.0), rng, (220, 115, 70))

    hud_rgb, hud_alpha, ui_mask = _build_static_hud(width, height)
    ui_bool = ui_mask > 0

    bg_dx, bg_dy = 14.5, -3.5
    mid_dx, mid_dy = -10.0, 2.0
    mid_x0, mid_y0 = width * 0.62, height * 0.34

    frames: List[np.ndarray] = []
    layers: List[np.ndarray] = []
    bg_params: List[Tuple[float, float, float]] = []

    for t in range(num_frames):
        tx, ty = bg_dx * t, bg_dy * t
        bg_params.append((tx, ty, 1.0))
        frame = _render_bg_layer(bg_canvas, height, width, pad_x, pad_y, tx, ty, 1.0)
        layer_map = np.zeros((height, width), dtype=np.int32)
        _paste_moving_sprite(frame, layer_map, mid_spr, mid_x0 + mid_dx * t, mid_y0 + mid_dy * t, layer_id=1)

        # Alpha-blend static HUD on top; HUD has layer_id = 100 and GT flow = 0
        a = hud_alpha[..., None]
        frame = frame * (1.0 - a) + hud_rgb * a
        layer_map[ui_bool] = 100

        frames.append(np.clip(np.round(frame), 0, 255).astype(np.uint8))
        layers.append(layer_map)

    return _finalize_suite(
        out_dir=out_dir,
        suite_name="S1_static_hud",
        description="Fast-moving detailed game background + crisp static HUD panels, semi-transparent minimap, thin crosshair, and subtitles.",
        frames=frames,
        layers=layers,
        bg_params=bg_params,
        obj_velocities={1: (mid_dx, mid_dy), 100: (0.0, 0.0)},
        ui_masks=[ui_mask for _ in range(num_frames)],
        is_flicker=False,
    )


# ---------------------------------------------------------------------------
# Suite S2: Flicker / Shimmer / TAA Sub-pixel Jitter (Zero Net Motion)
# ---------------------------------------------------------------------------

def _halton(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def generate_s2_flicker_shimmer(out_dir: Path, width: int, height: int, num_frames: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 300)
    # Build 2x oversampled static high-frequency master canvas for crisp TAA jitter sampling
    oh, ow = height * 2, width * 2
    canvas = np.zeros((oh, ow, 3), dtype=np.float32)
    hy, hx = oh // 2, ow // 2

    # Q1 (top-left): dense high-frequency procedural foliage/leaves
    fol_n = _fbm_noise(hy, hx, rng, (16, 8, 4, 2))
    q1 = np.stack([
        35.0 + 75.0 * fol_n,
        85.0 + 130.0 * fol_n,
        30.0 + 55.0 * fol_n,
    ], axis=-1).astype(np.uint8)
    for _ in range(900):
        lx = int(rng.integers(0, hx))
        ly = int(rng.integers(0, hy))
        ax1 = int(rng.integers(3, 10))
        ax2 = int(rng.integers(2, 5))
        ang = float(rng.uniform(0, 180))
        col = (int(rng.integers(25, 95)), int(rng.integers(95, 225)), int(rng.integers(20, 75)))
        cv2.ellipse(q1, (lx, ly), (ax1, ax2), ang, 0, 360, col, -1)
    canvas[:hy, :hx] = q1

    # Q2 (top-right): diagonal 1-2px thin wire fence & parallel slats
    q2 = np.full((hy, ow - hx, 3), (45, 55, 68), dtype=np.uint8)
    for k in range(-hy, ow - hx + hy, 14):
        cv2.line(q2, (k, 0), (k + hy, hy), (225, 232, 240), 2)
        cv2.line(q2, (k + hy, 0), (k, hy), (185, 195, 205), 2)
    canvas[:hy, hx:] = q2

    # Q3 (bottom-left): high-frequency checkerboard & thin horizontal Moire stripes
    yy, xx = np.mgrid[0:oh - hy, 0:hx]
    cb = ((xx // 6) + (yy // 6)) % 2
    stripes = (yy // 4) % 2
    q3 = np.where((xx < hx // 2)[..., None], cb[..., None] * 210 + 25, stripes[..., None] * 215 + 20).astype(np.float32)
    canvas[hy:, :hx] = np.repeat(q3, 3, axis=2)

    # Q4 (bottom-right): fine brick / shingle texture with metallic specular points
    q4_n = _fbm_noise(oh - hy, ow - hx, rng, (16, 8, 4, 2))
    q4 = np.stack([
        130.0 + 70.0 * q4_n,
        78.0 + 45.0 * q4_n,
        58.0 + 35.0 * q4_n,
    ], axis=-1)
    yy4, xx4 = np.mgrid[0:oh - hy, 0:ow - hx]
    mortar = ((yy4 % 16) < 2) | (((xx4 + ((yy4 // 16) % 2) * 16) % 32) < 2)
    q4[mortar] *= 0.42
    canvas[hy:, hx:] = np.clip(q4, 0, 255)

    # Specular sparkle coordinates
    sparkle_pts = [(int(rng.integers(10, width - 10)), int(rng.integers(10, height - 10))) for _ in range(85)]

    gx, gy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    frames: List[np.ndarray] = []
    for t in range(num_frames):
        # Periodic TAA Halton(2, 3) subpixel jitter in [-0.35, +0.35] px (zero net motion)
        jx = (_halton(t + 1, 2) - 0.5) * 0.70
        jy = (_halton(t + 1, 3) - 0.5) * 0.70
        mx = (gx + jx) * 2.0
        my = (gy + jy) * 2.0
        sampled = cv2.remap(canvas, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        # Alternating subtle sharpening pulse (common TAA sharpening shimmer)
        if t % 2 == 1:
            blur = cv2.GaussianBlur(sampled, (3, 3), 1.0)
            sampled = sampled + 0.45 * (sampled - blur)

        # Global subtle exposure flicker (+/- 3%)
        exposure = 1.0 + 0.03 * float(np.sin(2.1 * t + 0.4))
        sampled = sampled * exposure

        # Isolated specular sparkle glints
        for idx, (sx_pt, sy_pt) in enumerate(sparkle_pts):
            if (idx + t) % 3 == 0:
                sampled[sy_pt - 1:sy_pt + 2, sx_pt - 1:sx_pt + 2] = np.minimum(
                    sampled[sy_pt - 1:sy_pt + 2, sx_pt - 1:sx_pt + 2] + 65.0, 255.0
                )

        frames.append(np.clip(np.round(sampled), 0, 255).astype(np.uint8))

    zero_layer = np.zeros((height, width), dtype=np.int32)
    return _finalize_suite(
        out_dir=out_dir,
        suite_name="S2_flicker_shimmer",
        description="Stationary high-frequency foliage/fence/checkerboard/brick with TAA +/-0.35px sub-pixel jitter, sharpening & exposure flicker (zero net motion).",
        frames=frames,
        layers=[zero_layer for _ in range(num_frames)],
        bg_params=[(0.0, 0.0, 1.0) for _ in range(num_frames)],
        obj_velocities={},
        is_flicker=True,
    )


# ---------------------------------------------------------------------------
# Suite S3: Thin Occluder + Fast Pan + Wide Disocclusion Bands
# ---------------------------------------------------------------------------

def generate_s3_thin_occluder_disocc(out_dir: Path, width: int, height: int, num_frames: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 400)
    pad_x, pad_y = 320, 120
    bg_canvas = _make_game_background(height + 2 * pad_y, width + 2 * pad_x, rng, theme="canyon")

    sx, sy = width / 960.0, height / 540.0
    # 1. Large foreground stone pillar (creates wide ~22px disocclusion band)
    pillar_w = max(40, int(112 * sx))
    pillar_h = height
    pillar_spr = _make_textured_sprite(pillar_h, pillar_w, rng, (135, 125, 118))

    # 2. Thin fast-moving metallic sword/bar (11 px wide, moving opposite at -24 px/frame!)
    sword_w = max(8, min(14, int(round(11 * sx))))
    sword_h = int(380 * sy)
    sword_spr = _make_textured_sprite(sword_h, sword_w, rng, (215, 225, 240))
    # Bright bevel ridge down center of sword
    sword_spr[:, sword_w // 2 - 1:sword_w // 2 + 1] = np.array([245.0, 248.0, 255.0], dtype=np.float32)

    # 3. Second thin angled lance/bar (10 px wide, moving opposite at -20 px/frame, +3 px/frame)
    lance_w = max(8, min(14, int(round(10 * sx))))
    lance_h = int(310 * sy)
    lance_spr = _make_textured_sprite(lance_h, lance_w, rng, (230, 175, 70))

    bg_dx = 18.0
    pillar_dx, pillar_dy = -4.0, 0.0
    sword_dx, sword_dy = -24.0, 0.0
    lance_dx, lance_dy = -20.0, 3.0

    pillar_x0 = 265.0 * sx
    sword_x0 = 760.0 * sx
    sword_y0 = 75.0 * sy
    lance_x0 = 610.0 * sx
    lance_y0 = 110.0 * sy

    frames: List[np.ndarray] = []
    layers: List[np.ndarray] = []
    thin_masks: List[np.ndarray] = []
    bg_params: List[Tuple[float, float, float]] = []

    for t in range(num_frames):
        tx = bg_dx * t
        bg_params.append((tx, 0.0, 1.0))
        frame = _render_bg_layer(bg_canvas, height, width, pad_x, pad_y, tx, 0.0, 1.0)
        layer_map = np.zeros((height, width), dtype=np.int32)

        _paste_moving_sprite(frame, layer_map, pillar_spr, pillar_x0 + pillar_dx * t, 0.0, layer_id=1)
        m_sword = _paste_moving_sprite(frame, layer_map, sword_spr, sword_x0 + sword_dx * t, sword_y0 + sword_dy * t, layer_id=2)
        m_lance = _paste_moving_sprite(
            frame, layer_map, lance_spr, lance_x0 + lance_dx * t, lance_y0 + lance_dy * t, layer_id=3, angle_deg=14.0
        )

        thin_u8 = ((m_sword | m_lance) & ((layer_map == 2) | (layer_map == 3))).astype(np.uint8) * 255
        thin_masks.append(thin_u8)
        frames.append(np.clip(np.round(frame), 0, 255).astype(np.uint8))
        layers.append(layer_map)

    return _finalize_suite(
        out_dir=out_dir,
        suite_name="S3_thin_occluder_disocc",
        description="Fast camera pan (+18 px/f) + thin fast-moving foreground sword/lance (10-11 px wide, -24/-20 px/f) + large foreground pillar disocclusion.",
        frames=frames,
        layers=layers,
        bg_params=bg_params,
        obj_velocities={
            1: (pillar_dx, pillar_dy),
            2: (sword_dx, sword_dy),
            3: (lance_dx, lance_dy),
        },
        thin_masks=thin_masks,
        is_flicker=False,
    )


# ---------------------------------------------------------------------------
# Suite S4: 2D Cel-Shaded Anime + Duplicate Cadence + Scene Cut
# ---------------------------------------------------------------------------

def _make_anime_bg_canvas(h: int, w: int, scene: str = "day") -> np.ndarray:
    """Create crisp flat cel-shaded anime background canvas with dark ink outlines."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if scene == "day":
        # Flat banded cel sky
        img[: int(h * 0.28)] = (98, 178, 242)
        img[int(h * 0.28) : int(h * 0.52)] = (146, 208, 250)
        img[int(h * 0.52) : int(h * 0.68)] = (198, 232, 252)
        # Cel clouds with dark outlines
        for cx in range(110, w - 80, 230):
            cy = int(h * 0.24) + (cx % 55)
            cv2.ellipse(img, (cx, cy), (78, 28), 0, 0, 360, (248, 250, 255), -1)
            cv2.ellipse(img, (cx + 42, cy + 8), (52, 22), 0, 0, 360, (248, 250, 255), -1)
            cv2.ellipse(img, (cx, cy), (78, 28), 0, 0, 360, (42, 52, 72), 2, lineType=cv2.LINE_AA)
        # Flat distant mountains
        for mx in range(-60, w + 180, 220):
            pts = np.array([[mx, int(h * 0.72)], [mx + 125, int(h * 0.42)], [mx + 250, int(h * 0.72)]], np.int32)
            cv2.fillPoly(img, [pts], (92, 138, 165))
            pts_sh = np.array([[mx + 125, int(h * 0.42)], [mx + 175, int(h * 0.72)], [mx + 250, int(h * 0.72)]], np.int32)
            cv2.fillPoly(img, [pts_sh], (72, 112, 142))
            cv2.polylines(img, [pts], True, (26, 32, 44), 3, lineType=cv2.LINE_AA)
        # Flat emerald foreground hills + road
        img[int(h * 0.68) :] = (94, 186, 112)
        cv2.line(img, (0, int(h * 0.68)), (w, int(h * 0.68)), (25, 35, 30), 3)
        for tx in range(80, w - 40, 150):
            ty = int(h * 0.68)
            cv2.rectangle(img, (tx - 9, ty - 45), (tx + 9, ty + 18), (118, 76, 52), -1)
            cv2.rectangle(img, (tx - 9, ty - 45), (tx + 9, ty + 18), (25, 22, 22), 2)
            cv2.circle(img, (tx, ty - 56), 34, (64, 168, 86), -1)
            cv2.circle(img, (tx, ty - 56), 34, (22, 34, 24), 3, lineType=cv2.LINE_AA)
        img[int(h * 0.84) :] = (165, 162, 158)
        cv2.line(img, (0, int(h * 0.84)), (w, int(h * 0.84)), (25, 25, 30), 3)
        for rx in range(40, w, 110):
            cv2.rectangle(img, (rx, int(h * 0.90)), (rx + 56, int(h * 0.93)), (248, 242, 210), -1)
            cv2.rectangle(img, (rx, int(h * 0.90)), (rx + 56, int(h * 0.93)), (30, 30, 35), 2)
    else:
        # Scene B (post-cut): Sunset / night anime skyline
        img[: int(h * 0.35)] = (36, 32, 78)
        img[int(h * 0.35) : int(h * 0.58)] = (128, 56, 98)
        img[int(h * 0.58) : int(h * 0.76)] = (232, 128, 76)
        img[int(h * 0.76) :] = (32, 36, 54)
        # Flat sunset disk
        cv2.circle(img, (w // 2, int(h * 0.62)), 72, (252, 224, 128), -1)
        cv2.circle(img, (w // 2, int(h * 0.62)), 72, (48, 26, 44), 3, lineType=cv2.LINE_AA)
        # Flat buildings with dark outlines and glowing flat windows
        bx = 20
        heights_cycle = [180, 240, 145, 285, 195, 220, 160, 260]
        bi = 0
        while bx < w - 40:
            bw = 78 + (bi % 3) * 22
            bh = heights_cycle[bi % len(heights_cycle)]
            top = int(h * 0.86) - bh
            col = (52, 56, 86) if bi % 2 == 0 else (68, 62, 98)
            cv2.rectangle(img, (bx, top), (bx + bw, int(h * 0.86)), col, -1)
            cv2.rectangle(img, (bx + bw // 2, top), (bx + bw, int(h * 0.86)), (38, 40, 66), -1)
            cv2.rectangle(img, (bx, top), (bx + bw, int(h * 0.86)), (16, 16, 26), 3)
            for wy in range(top + 18, int(h * 0.84) - 14, 28):
                for wx in range(bx + 12, bx + bw - 14, 22):
                    wcol = (250, 224, 112) if (wx + wy + bi) % 3 != 0 else (85, 195, 240)
                    cv2.rectangle(img, (wx, wy), (wx + 11, wy + 15), wcol, -1)
                    cv2.rectangle(img, (wx, wy), (wx + 11, wy + 15), (18, 18, 28), 1)
            bx += bw + 14
            bi += 1
    return img.astype(np.float32)


def _make_anime_cel_character(h: int, w: int, variant: str = "mecha") -> np.ndarray:
    """Create a flat cel-shaded anime character/glider sprite with crisp dark ink outlines."""
    img = np.full((h, w, 3), (242, 244, 248), dtype=np.uint8)
    if variant == "mecha":
        # Two-tone crimson/white cel-shaded body
        img[:, : w // 2] = (232, 72, 82)
        img[:, w // 2 :] = (182, 42, 56)
        cv2.rectangle(img, (12, 14), (w - 13, h // 3), (246, 248, 252), -1)
        cv2.rectangle(img, (w // 2, 14), (w - 13, h // 3), (206, 214, 228), -1)
        # Visor
        cv2.rectangle(img, (20, 24), (w - 21, h // 3 - 10), (70, 232, 242), -1)
        cv2.rectangle(img, (20, 24), (w - 21, h // 3 - 10), (20, 22, 28), 3)
        # Chest emblem
        pts = np.array([[w // 2, h // 2 - 18], [w - 22, h // 2 + 28], [22, h // 2 + 28]], np.int32)
        cv2.fillPoly(img, [pts], (250, 212, 68))
        cv2.polylines(img, [pts], True, (20, 22, 28), 3, lineType=cv2.LINE_AA)
        cv2.rectangle(img, (2, 2), (w - 3, h - 3), (18, 20, 26), 4)
    else:
        # Sleek cyan/gold glider for Scene B
        img[: h // 2, :] = (66, 212, 236)
        img[h // 2 :, :] = (42, 152, 192)
        cv2.rectangle(img, (16, 16), (w - 17, h - 17), (252, 206, 72), -1)
        cv2.rectangle(img, (16, h // 2), (w - 17, h - 17), (218, 152, 42), -1)
        cv2.rectangle(img, (16, 16), (w - 17, h - 17), (18, 20, 28), 3)
        cv2.rectangle(img, (2, 2), (w - 3, h - 3), (16, 18, 26), 4)
    return img.astype(np.float32)


def generate_s4_anime_cadence(out_dir: Path, width: int, height: int, num_frames: int, seed: int) -> Dict[str, Any]:
    """Generate S4 anime cadence: moved -> dup -> dup -> moved (recovery) -> scene_cut -> moved -> moved."""
    num_frames = max(num_frames, 7)
    pad_x, pad_y = 240, 80
    bg_a = _make_anime_bg_canvas(height + 2 * pad_y, width + 2 * pad_x, scene="day")
    bg_b = _make_anime_bg_canvas(height + 2 * pad_y, width + 2 * pad_x, scene="night")

    sx, sy = width / 960.0, height / 540.0
    char_a = _make_anime_cel_character(int(175 * sy), int(130 * sx), variant="mecha")
    char_b = _make_anime_cel_character(int(115 * sy), int(165 * sx), variant="glider")

    # Timeline per frame t (scene_id, bg_tx, bg_ty, char_x, char_y, transition_kind_from_prev)
    # Transitions: t=1 moved, t=2 dup, t=3 dup, t=4 cadence_recovery, t=5 scene_cut, t=6 post_scene_cut, t=7+ moved
    timeline = []
    bg_tx_a, char_x_a = 0.0, 560.0 * sx
    bg_tx_b, char_x_b = 0.0, 180.0 * sx
    for t in range(num_frames):
        if t == 0:
            timeline.append(("A", bg_tx_a, 0.0, char_x_a, 240.0 * sy, "initial"))
        elif t == 1:
            bg_tx_a += 10.0
            char_x_a -= 16.0
            timeline.append(("A", bg_tx_a, 0.0, char_x_a, 240.0 * sy, "moved"))
        elif t in (2, 3):
            # Exact duplicate frames (on-threes hold!)
            timeline.append(("A", bg_tx_a, 0.0, char_x_a, 240.0 * sy, "duplicate"))
        elif t == 4:
            # Cadence recovery frame after duplicates
            bg_tx_a += 14.0
            char_x_a -= 20.0
            timeline.append(("A", bg_tx_a, 0.0, char_x_a, 240.0 * sy, "cadence_recovery"))
        elif t == 5:
            # Hard scene cut to Scene B
            timeline.append(("B", bg_tx_b, 0.0, char_x_b, 175.0 * sy, "scene_cut"))
        elif t == 6:
            bg_tx_b -= 12.0
            char_x_b += 18.0
            timeline.append(("B", bg_tx_b, 0.0, char_x_b, 175.0 * sy, "post_scene_cut"))
        else:
            bg_tx_b -= 12.0
            char_x_b += 18.0
            timeline.append(("B", bg_tx_b, 0.0, char_x_b, 175.0 * sy, "moved"))

    frames: List[np.ndarray] = []
    layers: List[np.ndarray] = []
    for scene_id, btx, bty, cx, cy, _ in timeline:
        canvas = bg_a if scene_id == "A" else bg_b
        spr = char_a if scene_id == "A" else char_b
        frame = _render_bg_layer(canvas, height, width, pad_x, pad_y, btx, bty, 1.0)
        layer_map = np.zeros((height, width), dtype=np.int32)
        _paste_moving_sprite(frame, layer_map, spr, cx, cy, layer_id=1)
        frames.append(np.clip(np.round(frame), 0, 255).astype(np.uint8))
        layers.append(layer_map)

    # Write frames & GT manually because of scene cut & variable step cadence
    frames_dir = out_dir / "frames"
    gt_dir = out_dir / "gt"
    frames_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    for t, fr in enumerate(frames):
        io_flow.write_rgb(frames_dir / f"frame_{t:04d}.png", fr)

    pairs_meta: List[Dict[str, Any]] = []
    sanity_results: List[Dict[str, Any]] = []
    for t in range(1, num_frames):
        sc_p, btx_p, bty_p, cx_p, cy_p, _ = timeline[t - 1]
        sc_c, btx_c, bty_c, cx_c, cy_c, kind = timeline[t]
        is_cut = kind == "scene_cut"
        is_dup = kind == "duplicate"
        is_rec = kind == "cadence_recovery"
        is_post_cut = kind == "post_scene_cut"

        if is_cut:
            flow_bwd = np.zeros((height, width, 2), dtype=np.float32)
            flow_fwd = np.zeros((height, width, 2), dtype=np.float32)
            disocc = np.full((height, width), 255, dtype=np.uint8)
            motion_edge = np.zeros((height, width), dtype=np.uint8)
        else:
            flow_bwd, flow_fwd = _bg_analytical_flows(height, width, btx_p, bty_p, 1.0, btx_c, bty_c, 1.0)
            dx_obj, dy_obj = cx_c - cx_p, cy_c - cy_p
            curr_obj = layers[t] == 1
            prev_obj = layers[t - 1] == 1
            flow_bwd[curr_obj] = (-dx_obj, -dy_obj)
            flow_fwd[prev_obj] = (dx_obj, dy_obj)
            disocc = _compute_disocclusion(layers[t], layers[t - 1], flow_bwd)
            motion_edge = _compute_motion_edge(flow_bwd)

        ui_mask = np.zeros((height, width), dtype=np.uint8)
        io_flow.write_flo(gt_dir / f"flow_bwd_{t:04d}.flo", flow_bwd)
        io_flow.write_flo(gt_dir / f"flow_fwd_{t:04d}.flo", flow_fwd)
        io_flow.write_mask(gt_dir / f"disocc_{t:04d}.png", disocc)
        io_flow.write_mask(gt_dir / f"ui_mask_{t:04d}.png", ui_mask)
        io_flow.write_mask(gt_dir / f"motion_edge_{t:04d}.png", motion_edge)

        psnr_val: Optional[float] = None
        if not is_cut:
            warped, in_bounds = io_flow.warp_backward(frames[t - 1], flow_bwd)
            valid = in_bounds & (disocc == 0)
            psnr_val = io_flow.compute_psnr(frames[t], warped, mask=valid)
            sanity_results.append({"pair_index": t, "psnr_db": round(psnr_val, 3), "passed": psnr_val >= 30.0})
            if psnr_val < 30.0:
                raise RuntimeError(
                    f"GT Warp sanity check FAILED on S4_anime_cadence pair {t}: PSNR={psnr_val:.2f} dB < 30.0 dB"
                )

        pairs_meta.append({
            "index": t,
            "prev_frame": f"frames/frame_{t - 1:04d}.png",
            "curr_frame": f"frames/frame_{t:04d}.png",
            "flow_bwd": f"gt/flow_bwd_{t:04d}.flo",
            "flow_fwd": f"gt/flow_fwd_{t:04d}.flo",
            "disocc": f"gt/disocc_{t:04d}.png",
            "ui_mask": f"gt/ui_mask_{t:04d}.png",
            "motion_edge": f"gt/motion_edge_{t:04d}.png",
            "transition": kind,
            "is_duplicate": is_dup,
            "is_cadence_recovery": is_rec,
            "is_scene_cut": is_cut,
            "is_post_scene_cut": is_post_cut,
            "gt_warp_psnr_db": round(psnr_val, 3) if psnr_val is not None else None,
        })

    manifest = {
        "suite": "S4_anime_cadence",
        "description": "Flat cel-shaded 2D anime with dark ink outlines, duplicate-frame on-threes cadence, cadence recovery, and hard scene cut.",
        "resolution": [width, height],
        "num_frames": num_frames,
        "frames_dir": "frames",
        "gt_dir": "gt",
        "mv_direction": "current_to_previous",
        "mv_unit": "source_pixels",
        "gt_available": True,
        "is_flicker": False,
        "has_hud": False,
        "has_thin_occluder": False,
        "has_anime_cadence": True,
        "sanity_check": {
            "min_psnr_db": round(min(r["psnr_db"] for r in sanity_results), 3),
            "mean_psnr_db": round(float(np.mean([r["psnr_db"] for r in sanity_results])), 3),
            "all_passed": all(r["passed"] for r in sanity_results),
            "pairs": sanity_results,
        },
        "pairs": pairs_meta,
    }
    (out_dir / "clip_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Common Suite Finalizer & GT Warp Sanity Check
# ---------------------------------------------------------------------------

def _finalize_suite(
    out_dir: Path,
    suite_name: str,
    description: str,
    frames: List[np.ndarray],
    layers: List[np.ndarray],
    bg_params: List[Tuple[float, float, float]],
    obj_velocities: Dict[int, Tuple[float, float]],
    ui_masks: Optional[List[np.ndarray]] = None,
    thin_masks: Optional[List[np.ndarray]] = None,
    is_flicker: bool = False,
) -> Dict[str, Any]:
    height, width = frames[0].shape[:2]
    num_frames = len(frames)
    frames_dir = out_dir / "frames"
    gt_dir = out_dir / "gt"
    frames_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    for t, fr in enumerate(frames):
        io_flow.write_rgb(frames_dir / f"frame_{t:04d}.png", fr)

    pairs_meta: List[Dict[str, Any]] = []
    sanity_results: List[Dict[str, Any]] = []

    for t in range(1, num_frames):
        tx_p, ty_p, s_p = bg_params[t - 1]
        tx_c, ty_c, s_c = bg_params[t]
        flow_bwd, flow_fwd = _bg_analytical_flows(height, width, tx_p, ty_p, s_p, tx_c, ty_c, s_c)

        for lid, (dx, dy) in obj_velocities.items():
            flow_bwd[layers[t] == lid] = (-dx, -dy)
            flow_fwd[layers[t - 1] == lid] = (dx, dy)

        if is_flicker:
            disocc = np.zeros((height, width), dtype=np.uint8)
            motion_edge = np.zeros((height, width), dtype=np.uint8)
        else:
            disocc = _compute_disocclusion(layers[t], layers[t - 1], flow_bwd)
            motion_edge = _compute_motion_edge(flow_bwd)

        ui_m = ui_masks[t] if ui_masks is not None else np.zeros((height, width), dtype=np.uint8)
        io_flow.write_flo(gt_dir / f"flow_bwd_{t:04d}.flo", flow_bwd)
        io_flow.write_flo(gt_dir / f"flow_fwd_{t:04d}.flo", flow_fwd)
        io_flow.write_mask(gt_dir / f"disocc_{t:04d}.png", disocc)
        io_flow.write_mask(gt_dir / f"ui_mask_{t:04d}.png", ui_m)
        io_flow.write_mask(gt_dir / f"motion_edge_{t:04d}.png", motion_edge)

        thin_rel: Optional[str] = None
        if thin_masks is not None:
            io_flow.write_mask(gt_dir / f"thin_mask_{t:04d}.png", thin_masks[t])
            thin_rel = f"gt/thin_mask_{t:04d}.png"

        warped, in_bounds = io_flow.warp_backward(frames[t - 1], flow_bwd)
        valid = in_bounds & (disocc == 0)
        psnr_val = io_flow.compute_psnr(frames[t], warped, mask=valid)

        if not is_flicker:
            passed = psnr_val >= 30.0
            sanity_results.append({"pair_index": t, "psnr_db": round(psnr_val, 3), "passed": passed})
            if not passed:
                raise RuntimeError(
                    f"GT Warp sanity check FAILED on {suite_name} pair {t}: PSNR={psnr_val:.2f} dB < 30.0 dB"
                )
        else:
            sanity_results.append({"pair_index": t, "psnr_db": round(psnr_val, 3), "passed": True, "skipped_flicker": True})

        pair_entry: Dict[str, Any] = {
            "index": t,
            "prev_frame": f"frames/frame_{t - 1:04d}.png",
            "curr_frame": f"frames/frame_{t:04d}.png",
            "flow_bwd": f"gt/flow_bwd_{t:04d}.flo",
            "flow_fwd": f"gt/flow_fwd_{t:04d}.flo",
            "disocc": f"gt/disocc_{t:04d}.png",
            "ui_mask": f"gt/ui_mask_{t:04d}.png",
            "motion_edge": f"gt/motion_edge_{t:04d}.png",
            "is_duplicate": False,
            "is_cadence_recovery": False,
            "is_scene_cut": False,
            "is_post_scene_cut": False,
            "gt_warp_psnr_db": round(psnr_val, 3),
        }
        if thin_rel is not None:
            pair_entry["thin_mask"] = thin_rel
        pairs_meta.append(pair_entry)

    manifest = {
        "suite": suite_name,
        "description": description,
        "resolution": [width, height],
        "num_frames": num_frames,
        "frames_dir": "frames",
        "gt_dir": "gt",
        "mv_direction": "current_to_previous",
        "mv_unit": "source_pixels",
        "gt_available": True,
        "is_flicker": is_flicker,
        "has_hud": ui_masks is not None,
        "has_thin_occluder": thin_masks is not None,
        "has_anime_cadence": False,
        "sanity_check": {
            "min_psnr_db": round(min(r["psnr_db"] for r in sanity_results), 3),
            "mean_psnr_db": round(float(np.mean([r["psnr_db"] for r in sanity_results])), 3),
            "all_passed": all(r["passed"] for r in sanity_results),
            "pairs": sanity_results,
        },
        "pairs": pairs_meta,
    }
    (out_dir / "clip_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

SUITE_GENERATORS = {
    "S0_subpixel_multispeed": generate_s0_subpixel_multispeed,
    "S1_static_hud": generate_s1_static_hud,
    "S2_flicker_shimmer": generate_s2_flicker_shimmer,
    "S3_thin_occluder_disocc": generate_s3_thin_occluder_disocc,
    "S4_anime_cadence": generate_s4_anime_cadence,
}


def generate_all_suites(
    out_root: str | Path,
    width: int = 960,
    height: int = 540,
    num_frames: int = 8,
    seed: int = 2026,
    suites: Optional[List[str]] = None,
) -> Dict[str, Any]:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    selected = suites or list(SUITE_GENERATORS.keys())
    summary: Dict[str, Any] = {
        "dataset_version": "1.0",
        "resolution": [width, height],
        "num_frames": num_frames,
        "seed": seed,
        "suites": {},
    }
    for name in selected:
        if name not in SUITE_GENERATORS:
            raise ValueError(f"Unknown suite '{name}'. Choose from {list(SUITE_GENERATORS)}")
        gen = SUITE_GENERATORS[name]
        manifest = gen(out_root / name, width=width, height=height, num_frames=num_frames, seed=seed)
        sc = manifest["sanity_check"]
        status = "PASS" if sc["all_passed"] else "FAIL"
        tag = " (flicker info)" if manifest["is_flicker"] else ""
        print(
            f"[laminar-bench] {name:26s} | {width}x{height} x {manifest['num_frames']}f | "
            f"GT Warp PSNR min={sc['min_psnr_db']:5.2f} dB mean={sc['mean_psnr_db']:5.2f} dB [{status}{tag}]"
        )
        summary["suites"][name] = {
            "manifest": f"{name}/clip_manifest.json",
            "sanity_check": sc,
        }
    (out_root / "dataset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Project Laminar synthetic game stress-test suites (S0-S4).")
    parser.add_argument("--out", type=str, required=True, help="Output root directory for generated suites.")
    parser.add_argument("--width", type=int, default=960, help="Frame width (default: 960).")
    parser.add_argument("--height", type=int, default=540, help="Frame height (default: 540).")
    parser.add_argument("--frames", type=int, default=8, help="Frames per suite (default: 8).")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026).")
    parser.add_argument("--suites", nargs="*", default=None, help="Optional subset of suite names to generate.")
    args = parser.parse_args()
    generate_all_suites(args.out, width=args.width, height=args.height, num_frames=args.frames, seed=args.seed, suites=args.suites)


if __name__ == "__main__":
    main()
