"""Optical flow I/O, backward-warp, Middlebury visualization, and image metric utilities.

Authoritative Coordinate & Sign Contract (Project Laminar / Magpie 0.7.2):
  - FlowBackward: CurrentToPrevious in SourcePixels (+X right, +Y down).
  - Definition: Curr(x, y) ~= Prev(x + mv.x, y + mv.y).
  - Sanity check: If an object moves RIGHT by +5 px from Prev to Curr
    (Curr(x + 5, y) = Prev(x, y)), then at (x + 5, y) in Curr, mv.x = -5.0.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

FLO_MAGIC = 202021.25
FLO_MAGIC_BYTES = b"PIEH"
FLOW_UNKNOWN_THRESH = 1e9


@dataclass
class AuxMaskPacket:
    """Decoded AuxMaskPacket from RGBA8 PNG (all float32 in [0, 1], shape HxW)."""

    confidence: np.ndarray        # R channel
    disocclusion: np.ndarray      # G channel
    static_ui: np.ndarray         # B channel
    reactive_residual: np.ndarray # A channel


# ---------------------------------------------------------------------------
# Binary .flo / .pfm / .flo5 / .npy / KITTI PNG flow I/O
# ---------------------------------------------------------------------------

def read_flo(path: str | os.PathLike) -> np.ndarray:
    """Read a Middlebury binary .flo file into float32 array of shape (H, W, 2)."""
    path = Path(path)
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) != 12:
            raise ValueError(f"Invalid .flo file (too short): {path}")
        magic, width, height = struct.unpack("<fii", header)
        if abs(magic - FLO_MAGIC) > 1e-4:
            raise ValueError(
                f"Invalid .flo magic {magic} (expected {FLO_MAGIC}) in {path}"
            )
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid .flo dimensions {width}x{height} in {path}")
        data = np.fromfile(f, dtype="<f4", count=width * height * 2)
        if data.size != width * height * 2:
            raise ValueError(
                f"Truncated .flo payload in {path}: got {data.size}, expected {width * height * 2}"
            )
    return data.reshape((height, width, 2)).astype(np.float32, copy=False)


def write_flo(path: str | os.PathLike, flow: np.ndarray) -> None:
    """Write a float32 (H, W, 2) flow array to Middlebury binary .flo format."""
    arr = np.asarray(flow, dtype="<f4")
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"Expected flow shape (H, W, 2), got {arr.shape}")
    height, width = arr.shape[:2]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<fii", FLO_MAGIC, int(width), int(height)))
        np.ascontiguousarray(arr).tofile(f)


def read_pfm(path: str | os.PathLike) -> np.ndarray:
    """Read a PFM file (PF -> 3ch flow/RGB or Pf -> 1ch scalar).

    Note: PFM rows are stored bottom-to-top; this function flips vertically to
    standard top-to-bottom image order. For 3-channel flow PFMs, returns (H, W, 2).
    """
    path = Path(path)
    with path.open("rb") as f:
        header = f.readline().decode("ascii").rstrip()
        if header == "PF":
            channels = 3
        elif header == "Pf":
            channels = 1
        else:
            raise ValueError(f"Not a valid PFM file ({header!r}): {path}")
        dim_line = f.readline().decode("ascii")
        while dim_line.startswith("#"):
            dim_line = f.readline().decode("ascii")
        m = re.match(r"^(\d+)\s+(\d+)\s*$", dim_line)
        if not m:
            raise ValueError(f"Malformed PFM dimensions {dim_line!r} in {path}")
        width, height = int(m.group(1)), int(m.group(2))
        scale = float(f.readline().decode("ascii").rstrip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, dtype=f"{endian}f4")
    expected = width * height * channels
    if data.size != expected:
        raise ValueError(f"Truncated PFM in {path}: got {data.size}, expected {expected}")
    if channels == 3:
        arr = data.reshape((height, width, 3))
        arr = np.flipud(arr)
        return np.ascontiguousarray(arr[..., :2], dtype=np.float32)
    arr = data.reshape((height, width))
    return np.ascontiguousarray(np.flipud(arr), dtype=np.float32)


def write_pfm(path: str | os.PathLike, flow_or_scalar: np.ndarray) -> None:
    """Write (H, W, 2) flow (padded to 3ch PF) or (H, W) scalar (Pf) as little-endian PFM."""
    arr = np.asarray(flow_or_scalar, dtype="<f4")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        h, w = arr.shape
        flipped = np.ascontiguousarray(np.flipud(arr))
        with path.open("wb") as f:
            f.write(f"Pf\n{w} {h}\n-1.0\n".encode("ascii"))
            flipped.tofile(f)
    elif arr.ndim == 3 and arr.shape[2] in (2, 3):
        h, w, c = arr.shape
        if c == 2:
            padded = np.zeros((h, w, 3), dtype="<f4")
            padded[..., :2] = arr
            arr3 = padded
        else:
            arr3 = arr
        flipped = np.ascontiguousarray(np.flipud(arr3))
        with path.open("wb") as f:
            f.write(f"PF\n{w} {h}\n-1.0\n".encode("ascii"))
            flipped.tofile(f)
    else:
        raise ValueError(f"Unsupported PFM shape: {arr.shape}")


def read_flo5(path: str | os.PathLike) -> np.ndarray:
    """Read Spring .flo5 (HDF5) optical flow file into float32 (H, W, 2)."""
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Reading .flo5 files requires optional dependency 'h5py'. "
            "Install h5py or convert .flo5 to .flo/.npy."
        ) from exc
    with h5py.File(str(path), "r") as f:
        if "flow" not in f:
            raise KeyError(f"Dataset 'flow' not found in {path}; keys={list(f.keys())}")
        arr = np.asarray(f["flow"][:], dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"Unexpected .flo5 shape {arr.shape} in {path}")
    return arr


def read_kitti_flow_png(path: str | os.PathLike) -> Tuple[np.ndarray, np.ndarray]:
    """Read KITTI 16-bit PNG flow -> (flow float32 HxWx2, valid bool HxW)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] < 3 or raw.dtype != np.uint16:
        raise ValueError(f"Invalid KITTI 16-bit flow PNG: {path}")
    # OpenCV loads BGR: B=valid, G=v, R=u
    u = (raw[..., 2].astype(np.float32) - 32768.0) / 64.0
    v = (raw[..., 1].astype(np.float32) - 32768.0) / 64.0
    valid = raw[..., 0] > 0
    flow = np.stack([u, v], axis=-1)
    return flow, valid


def read_flow(path: str | os.PathLike) -> np.ndarray:
    """Read optical flow from .flo, .npy, .pfm, .flo5, or KITTI 16-bit .png."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".flo":
        return read_flo(p)
    if ext == ".npy":
        arr = np.load(str(p)).astype(np.float32, copy=False)
        if arr.ndim != 3 or arr.shape[2] != 2:
            raise ValueError(f"Expected .npy flow shape (H, W, 2), got {arr.shape}")
        return arr
    if ext == ".pfm":
        return read_pfm(p)
    if ext == ".flo5":
        return read_flo5(p)
    if ext == ".png":
        flow, _ = read_kitti_flow_png(p)
        return flow
    raise ValueError(f"Unsupported flow extension '{ext}' for {p}")


def write_flow(path: str | os.PathLike, flow: np.ndarray) -> None:
    """Write optical flow by extension (.flo, .npy, .pfm)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".flo":
        write_flo(p, flow)
    elif ext == ".npy":
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(p), np.asarray(flow, dtype=np.float32))
    elif ext == ".pfm":
        write_pfm(p, flow)
    else:
        raise ValueError(f"Unsupported output flow extension '{ext}' for {p}")


def sanitize_flow(flow: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (sanitized_flow, valid_mask) zeroing out NaN/Inf and >1e9 sentinel values."""
    arr = np.asarray(flow, dtype=np.float32)
    valid = (
        np.isfinite(arr[..., 0])
        & np.isfinite(arr[..., 1])
        & (np.abs(arr[..., 0]) < FLOW_UNKNOWN_THRESH)
        & (np.abs(arr[..., 1]) < FLOW_UNKNOWN_THRESH)
    )
    clean = np.where(valid[..., None], arr, 0.0).astype(np.float32, copy=False)
    return clean, valid


# ---------------------------------------------------------------------------
# Image & AuxMaskPacket I/O
# ---------------------------------------------------------------------------

def read_rgb(path: str | os.PathLike) -> np.ndarray:
    """Read image as RGB uint8 (H, W, 3)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def write_rgb(path: str | os.PathLike, img: np.ndarray) -> None:
    """Write RGB uint8 (H, W, 3) image as lossless PNG."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB").save(str(p))


def read_mask(path: str | os.PathLike) -> np.ndarray:
    """Read single-channel 8-bit mask as float32 in [0, 1] (H, W)."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return arr


def write_mask(path: str | os.PathLike, mask: np.ndarray) -> None:
    """Write boolean or float [0, 1] mask as 8-bit grayscale PNG."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    m = np.asarray(mask)
    if m.dtype == np.bool_:
        u8 = m.astype(np.uint8) * 255
    elif np.issubdtype(m.dtype, np.floating):
        u8 = np.clip(np.round(m * 255.0), 0, 255).astype(np.uint8)
    else:
        u8 = np.clip(m, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(str(p))


def read_aux_packet(path: str | os.PathLike) -> AuxMaskPacket:
    """Read AuxMaskPacket RGBA8 PNG (R=Conf, G=Disocc, B=StaticUI, A=ReactiveResidual)."""
    with Image.open(path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    return AuxMaskPacket(
        confidence=rgba[..., 0],
        disocclusion=rgba[..., 1],
        static_ui=rgba[..., 2],
        reactive_residual=rgba[..., 3],
    )


def write_aux_packet(path: str | os.PathLike, packet: AuxMaskPacket) -> None:
    """Write AuxMaskPacket as RGBA8 PNG."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.stack(
        [
            packet.confidence,
            packet.disocclusion,
            packet.static_ui,
            packet.reactive_residual,
        ],
        axis=-1,
    )
    u8 = np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGBA").save(str(p))


# ---------------------------------------------------------------------------
# Backward Warp (CurrentToPrevious)
# ---------------------------------------------------------------------------

def warp_backward(
    prev_img: np.ndarray,
    flow_bwd: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp prev_img into current frame coordinates using backward flow (CurrentToPrevious).

    Computes warped(x, y) = prev_img(x + flow_bwd[y, x, 0], y + flow_bwd[y, x, 1]).
    Returns (warped_img, in_bounds_mask).
    """
    h, w = prev_img.shape[:2]
    clean_flow, valid = sanitize_flow(flow_bwd)
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    map_x = grid_x + clean_flow[..., 0]
    map_y = grid_y + clean_flow[..., 1]
    in_bounds = (
        valid
        & (map_x >= 0.0)
        & (map_x <= float(w - 1))
        & (map_y >= 0.0)
        & (map_y <= float(h - 1))
    )
    warped = cv2.remap(
        prev_img,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=border_mode,
    )
    return warped, in_bounds


# ---------------------------------------------------------------------------
# Visualization: Middlebury Color Wheel, EPE Heatmap, Aux Strips
# ---------------------------------------------------------------------------

def _make_middlebury_colorwheel() -> np.ndarray:
    """Create the standard Baker et al. (IJCV 2011) 55-bin Middlebury color wheel (RGB)."""
    ry, yg, gc, cb, bm, mr = 15, 6, 4, 11, 13, 6
    ncols = ry + yg + gc + cb + bm + mr
    wheel = np.zeros((ncols, 3), dtype=np.float32)
    col = 0
    # RY
    wheel[col : col + ry, 0] = 255
    wheel[col : col + ry, 1] = np.floor(255 * np.arange(ry) / ry)
    col += ry
    # YG
    wheel[col : col + yg, 0] = 255 - np.floor(255 * np.arange(yg) / yg)
    wheel[col : col + yg, 1] = 255
    col += yg
    # GC
    wheel[col : col + gc, 1] = 255
    wheel[col : col + gc, 2] = np.floor(255 * np.arange(gc) / gc)
    col += gc
    # CB
    wheel[col : col + cb, 1] = 255 - np.floor(255 * np.arange(cb) / cb)
    wheel[col : col + cb, 2] = 255
    col += cb
    # BM
    wheel[col : col + bm, 2] = 255
    wheel[col : col + bm, 0] = np.floor(255 * np.arange(bm) / bm)
    col += bm
    # MR
    wheel[col : col + mr, 2] = 255 - np.floor(255 * np.arange(mr) / mr)
    wheel[col : col + mr, 0] = 255
    return wheel / 255.0


_MIDDLEBURY_WHEEL = _make_middlebury_colorwheel()


def flow_to_rgb(
    flow: np.ndarray,
    max_flow: Optional[float] = None,
    clip_percentile: float = 99.0,
) -> np.ndarray:
    """Visualize (H, W, 2) flow using the standard Middlebury color wheel -> RGB uint8."""
    clean, valid = sanitize_flow(flow)
    u = clean[..., 0]
    v = clean[..., 1]
    rad = np.sqrt(u * u + v * v)
    if max_flow is None:
        if np.any(valid):
            max_flow = float(np.percentile(rad[valid], clip_percentile))
        else:
            max_flow = 1.0
    max_flow = max(float(max_flow), 1e-5)

    u_n = u / max_flow
    v_n = v / max_flow
    rad_n = np.clip(np.sqrt(u_n * u_n + v_n * v_n), 0.0, 1.0)
    angle = np.arctan2(-v_n, -u_n) / np.pi  # [-1, 1]
    ncols = _MIDDLEBURY_WHEEL.shape[0]
    fk = (angle + 1.0) * 0.5 * (ncols - 1)
    k0 = np.floor(fk).astype(np.int32) % ncols
    k1 = (k0 + 1) % ncols
    f = fk - np.floor(fk)

    rgb = np.empty((flow.shape[0], flow.shape[1], 3), dtype=np.float32)
    for c in range(3):
        col0 = _MIDDLEBURY_WHEEL[k0, c]
        col1 = _MIDDLEBURY_WHEEL[k1, c]
        col = (1.0 - f) * col0 + f * col1
        # Increase saturation with radius; zero flow is pure white
        rgb[..., c] = 1.0 - rad_n * (1.0 - col)

    rgb[~valid] = 0.0
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def epe_to_heatmap(
    epe: np.ndarray,
    max_epe: float = 10.0,
    log_scale: bool = True,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render per-pixel EPE error map to an RGB uint8 heatmap (Turbo colormap)."""
    arr = np.asarray(epe, dtype=np.float32)
    arr = np.where(np.isfinite(arr), np.maximum(arr, 0.0), max_epe)
    if log_scale:
        norm = np.log1p(arr) / np.log1p(max(max_epe, 1e-3))
    else:
        norm = arr / max(max_epe, 1e-3)
    norm_u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if valid_mask is not None:
        rgb[~np.asarray(valid_mask, dtype=bool)] = 0
    return rgb


def aux_packet_to_rgb(packet: AuxMaskPacket) -> np.ndarray:
    """Render AuxMaskPacket as a 2x2 or color-coded overlay RGB uint8 image.

    Returns a crisp composite RGB where:
      - Base grayscale = Confidence
      - Red overlay = DisocclusionMask
      - Cyan overlay = StaticUIMask
      - Yellow tint = ReactiveResidual
    """
    conf = np.clip(packet.confidence, 0.0, 1.0)
    disocc = np.clip(packet.disocclusion, 0.0, 1.0)
    ui = np.clip(packet.static_ui, 0.0, 1.0)
    react = np.clip(packet.reactive_residual, 0.0, 1.0)

    r = np.clip(conf * 0.55 + disocc * 0.85 + react * 0.35, 0.0, 1.0)
    g = np.clip(conf * 0.55 + ui * 0.75 + react * 0.35, 0.0, 1.0)
    b = np.clip(conf * 0.55 + ui * 0.85, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Image Quality Utilities (PSNR, SSIM, 7x7 Census Error)
# ---------------------------------------------------------------------------

def compute_psnr(
    img1: np.ndarray,
    img2: np.ndarray,
    mask: Optional[np.ndarray] = None,
    data_range: float = 255.0,
) -> float:
    """Compute PSNR (dB) between two images, optionally restricted to a boolean mask."""
    a = np.asarray(img1, dtype=np.float64)
    b = np.asarray(img2, dtype=np.float64)
    diff2 = (a - b) ** 2
    if diff2.ndim == 3:
        diff2 = diff2.mean(axis=2)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return float("nan")
        mse = float(diff2[m].mean())
    else:
        mse = float(diff2.mean())
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((data_range * data_range) / mse))


def compute_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    mask: Optional[np.ndarray] = None,
    data_range: float = 255.0,
) -> float:
    """Compute Wang et al. (2004) SSIM (Gaussian window 11x11, sigma=1.5), optionally masked."""
    a = np.asarray(img1, dtype=np.float32)
    b = np.asarray(img2, dtype=np.float32)
    if a.ndim == 3:
        # Compute luma SSIM (Rec.709) for speed and perceptual alignment
        a = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
        b = 0.2126 * b[..., 0] + 0.7152 * b[..., 1] + 0.0722 * b[..., 2]

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = np.maximum(cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1_sq, 0.0)
    sigma2_sq = np.maximum(cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2_sq, 0.0)
    sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu12

    num = (2.0 * mu12 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return float("nan")
        return float(ssim_map[m].mean())
    return float(ssim_map.mean())


def compute_census_error(
    img1: np.ndarray,
    img2: np.ndarray,
    mask: Optional[np.ndarray] = None,
    radius: int = 3,
) -> float:
    """Compute normalized 7x7 Census Transform Hamming distance in [0, 1] (exposure-invariant)."""
    def _to_gray(img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        return arr

    g1 = _to_gray(img1)
    g2 = _to_gray(img2)
    h, w = g1.shape
    p1 = np.pad(g1, radius, mode="edge")
    p2 = np.pad(g2, radius, mode="edge")

    hamming = np.zeros((h, w), dtype=np.float32)
    bits = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            y0 = radius + dy
            x0 = radius + dx
            b1 = p1[y0 : y0 + h, x0 : x0 + w] > g1
            b2 = p2[y0 : y0 + h, x0 : x0 + w] > g2
            hamming += (b1 != b2)
            bits += 1

    norm_err = hamming / float(max(bits, 1))
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return float("nan")
        return float(norm_err[m].mean())
    return float(norm_err.mean())
