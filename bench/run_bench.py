"""Main Tier 1 benchmark orchestrator for Project Laminar (laminar-bench).

Runs selected optical flow methods (built-in CPU references, Project Laminar v0.3 CLI,
optional Project Laminar v0.2 / v0.1 CLIs, and repeatable generic clean-room external CLI groups
speaking the standard sequence + --bench protocol) across synthetic suites S0-S4 (plus
optional external .flo/.flo5/.pfm/.npy datasets), optionally runs a 1080p/1440p/4K GPU
performance matrix via `--bench`, and produces polished Chinese + English bilingual outputs:
  - scorecard.json
  - summary.md        (full Chinese + English bilingual Markdown report)
  - pareto.png        (2x2 bilingual multi-family Quality vs GPU Latency & Gaming Stress Pareto Frontier,
                       with Laminar v0.3 bold solid markers, v0.2 semi-transparent + v0.2 -> v0.3 arrows,
                       and v0.1 small hollow reference markers)
  - gpu_scaling.png   (bilingual 1080p / 1440p / 4K GPU P50 Latency & 1440p VRAM scaling comparison)
  - visuals/<suite>_strip.png (bilingual flow/EPE/Aux comparison strips)
  - report.html       (self-contained bilingual HTML with 双语/中文/EN toggle, sortable tables & KPI cards)
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import baselines  # type: ignore
    import io_flow  # type: ignore
    import metrics  # type: ignore
else:
    from . import baselines, io_flow, metrics


def configure_bilingual_matplotlib() -> None:
    """Configure matplotlib CJK + Latin fonts cleanly on Windows/Linux with zero tofu boxes."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


configure_bilingual_matplotlib()


GPU_BENCH_RESOLUTIONS = [
    ("1080p", 1920, 1080),
    ("1440p", 2560, 1440),
    ("4K", 3840, 2160),
]

# family -> (color_hex, marker, visual_tier)
# visual_tier: "focus" (v0.3 bold solid), "semi" (v0.2 medium semi-transparent),
#              "hollow" (v0.1 small hollow), "vendor" (NVOF/AMDOF/External), "ref" (OpenCV/Zero)
FAMILY_STYLES: Dict[str, Tuple[str, str, str]] = {
    "Laminar v0.5.0 (DIS++)": ("#00e5ff", "o", "focus_v050"),
    "Laminar v0.5.0 (CPM)": ("#3b82f6", "D", "focus_v050"),
    "Laminar v0.5.0 (CPM-LK)": ("#e879f9", "s", "focus_v050"),
    "Laminar v0.4.1 (DIS++)": ("#00e5ff", "o", "focus_v041"),
    "Laminar v0.4.1 (CPM)": ("#3b82f6", "D", "focus_v041"),
    "Laminar v0.4.1 (CPM-LK)": ("#e879f9", "s", "focus_v041"),
    "Laminar v0.4 (DIS++)": ("#00e5ff", "o", "focus_v04"),
    "Laminar v0.4 (CPM)": ("#3b82f6", "D", "focus_v04"),
    "Laminar v0.4 (CPM-LK)": ("#e879f9", "s", "focus_v04"),
    "Laminar v0.3 (DIS++)": ("#00e5ff", "o", "focus"),
    "Laminar v0.3 (CPM)": ("#3b82f6", "D", "focus"),
    "Laminar v0.3 (CPM-LK)": ("#e879f9", "s", "focus"),
    "Laminar v0.2 (DIS++)": ("#22d3ee", "o", "semi"),
    "Laminar v0.2 (CPM)": ("#60a5fa", "D", "semi"),
    "Laminar v0.2 (CPM-LK)": ("#c084fc", "s", "semi"),
    "Laminar v0.1 (DIS++)": ("#22d3ee", "o", "hollow"),
    "Laminar v0.1 (CPM)": ("#60a5fa", "D", "hollow"),
    "Laminar v0.1 (CPM-LK)": ("#c084fc", "s", "hollow"),
    "NVIDIA OF (Magpie 0.7.2)": ("#84cc16", "^", "vendor"),
    "AMD OF (Magpie 0.7.2)": ("#fb7185", "v", "vendor"),
    "External CLI": ("#38bdf8", "h", "vendor"),
    "OpenCV DIS (CPU)": ("#f59e0b", "P", "ref"),
    "Zero Baseline": ("#94a3b8", "X", "ref"),
    # Legacy aliases for backwards-compatible scorecards
    "Laminar-DIS++": ("#22d3ee", "o", "semi"),
    "Laminar-CPM": ("#60a5fa", "D", "semi"),
    "Laminar-CPM-LK": ("#c084fc", "s", "semi"),
    "NVIDIA OF (Magpie)": ("#84cc16", "^", "vendor"),
    "AMD OF (Magpie)": ("#fb7185", "v", "vendor"),
    "OpenCV CPU": ("#f59e0b", "P", "ref"),
}

REPRESENTATIVE_STRIP_PRIORITY: Tuple[str, ...] = (
    "nvof_performance",
    "nvof_highest_quality",
    "amdof_quality",
    "amdof_higher_quality",
    "laminar_v050_dis_pp_balanced",
    "laminar_v050_dis_pp_quality",
    "laminar_v050_cpm_lk_quality",
    "laminar_v041_dis_pp_balanced",
    "laminar_v041_dis_pp_quality",
    "laminar_v041_cpm_lk_quality",
    "laminar_v04_dis_pp_balanced",
    "laminar_v04_dis_pp_quality",
    "laminar_v04_cpm_lk_quality",
    "laminar_v03_dis_pp_balanced",
    "laminar_v03_cpm_lk_balanced",
    "laminar_v03_cpm_lk_quality",
    "laminar_v02_dis_pp_balanced",
    "laminar_v02_cpm_lk_balanced",
    "laminar_dis_pp_balanced",
    "laminar_cpm_balanced",
    "laminar_cpm_lk_balanced",
    "laminar_v01_cpm_lk_balanced",
    "laminar_v01_dis_pp_balanced",
    "opencv_dis_medium",
)

SUITE_BILINGUAL_TITLES: Dict[str, Tuple[str, str]] = {
    "S0": ("S0 亚像素与多速度梯度", "S0 Sub-pixel & Multi-Speed"),
    "S1": ("S1 静态 HUD 叠加防泄漏", "S1 Static HUD Overlay"),
    "S2": ("S2 静止闪烁与微抖动抑制", "S2 Flicker & Shimmer Suppression"),
    "S3": ("S3 细小前景遮挡与去遮挡", "S3 Thin Occluder & Disocclusion"),
    "S4": ("S4 动画拍率、重复帧与切镜", "S4 Anime Cadence & Scene Cut"),
}


def _suite_bilingual(sname: str) -> Tuple[str, str]:
    for key, pair in SUITE_BILINGUAL_TITLES.items():
        if key in sname:
            return pair
    return (sname, sname)


def _method_family(method_name: str, mdata: Optional[Dict[str, Any]] = None) -> str:
    if isinstance(mdata, dict) and mdata.get("family"):
        fam = str(mdata["family"])
        # Upgrade legacy labels gently if recognized
        legacy_map = {
            "Laminar-DIS++": "Laminar v0.2 (DIS++)",
            "Laminar-CPM": "Laminar v0.2 (CPM)",
            "Laminar-CPM-LK": "Laminar v0.2 (CPM-LK)",
            "NVIDIA OF (Magpie)": "NVIDIA OF (Magpie 0.7.2)",
            "AMD OF (Magpie)": "AMD OF (Magpie 0.7.2)",
            "OpenCV CPU": "OpenCV DIS (CPU)",
        }
        return legacy_map.get(fam, fam)
    return baselines.get_method_family(method_name)


def _family_style(family: str) -> Tuple[str, str, str]:
    """Return (color_hex, marker, visual_tier) for a canonical family."""
    return FAMILY_STYLES.get(family, ("#38bdf8", "h", "vendor"))


def _effective_visual_tier(
    tier: str, has_v03: bool, has_v04: bool = False, has_v041: bool = False, has_v050: bool = False
) -> str:
    """Resolve visual hierarchy tier cleanly across v0.1..v0.5.0 scorecards."""
    if tier == "focus_v050":
        return "focus"
    if has_v050:
        if tier == "focus_v041":
            return "semi"
        if tier == "focus_v04":
            return "hollow" if has_v041 else "semi"
        if tier in ("focus", "semi"):
            return "hollow"
        return tier
    if tier == "focus_v041":
        return "focus"
    if has_v041:
        if tier == "focus_v04":
            return "semi"
        if tier == "focus":
            return "hollow" if has_v04 else "semi"
        if tier == "semi":
            return "hollow" if (has_v04 or has_v03) else "semi"
        return tier
    if tier == "focus_v04":
        return "focus"
    if has_v04:
        if tier == "focus":
            return "semi"
        if tier == "semi":
            return "hollow"
        return tier
    if tier == "semi" and not has_v03:
        return "focus"
    return tier


def _short_method_label(method_name: str) -> str:
    known = {
        "laminar_v050_dis_pp_fast": "v0.5.0 DIS++ Fast",
        "laminar_v050_dis_pp_balanced": "v0.5.0 DIS++ Bal",
        "laminar_v050_dis_pp_quality": "v0.5.0 DIS++ Qual",
        "laminar_v050_cpm_fast": "v0.5.0 CPM Fast",
        "laminar_v050_cpm_balanced": "v0.5.0 CPM Bal",
        "laminar_v050_cpm_quality": "v0.5.0 CPM Qual",
        "laminar_v050_cpm_lk_fast": "v0.5.0 CPM-LK Fast",
        "laminar_v050_cpm_lk_balanced": "v0.5.0 CPM-LK Bal",
        "laminar_v050_cpm_lk_quality": "v0.5.0 CPM-LK Qual",
        "laminar_v041_dis_pp_fast": "v0.4.1 DIS++ Fast",
        "laminar_v041_dis_pp_balanced": "v0.4.1 DIS++ Bal",
        "laminar_v041_dis_pp_quality": "v0.4.1 DIS++ Qual",
        "laminar_v041_cpm_fast": "v0.4.1 CPM Fast",
        "laminar_v041_cpm_balanced": "v0.4.1 CPM Bal",
        "laminar_v041_cpm_quality": "v0.4.1 CPM Qual",
        "laminar_v041_cpm_lk_fast": "v0.4.1 CPM-LK Fast",
        "laminar_v041_cpm_lk_balanced": "v0.4.1 CPM-LK Bal",
        "laminar_v041_cpm_lk_quality": "v0.4.1 CPM-LK Qual",
        "laminar_v04_dis_pp_fast": "v0.4 DIS++ Fast",
        "laminar_v04_dis_pp_balanced": "v0.4 DIS++ Bal",
        "laminar_v04_dis_pp_quality": "v0.4 DIS++ Qual",
        "laminar_v04_cpm_fast": "v0.4 CPM Fast",
        "laminar_v04_cpm_balanced": "v0.4 CPM Bal",
        "laminar_v04_cpm_quality": "v0.4 CPM Qual",
        "laminar_v04_cpm_lk_fast": "v0.4 CPM-LK Fast",
        "laminar_v04_cpm_lk_balanced": "v0.4 CPM-LK Bal",
        "laminar_v04_cpm_lk_quality": "v0.4 CPM-LK Qual",
        "laminar_v03_dis_pp_fast": "v0.3 DIS++ Fast",
        "laminar_v03_dis_pp_balanced": "v0.3 DIS++ Bal",
        "laminar_v03_dis_pp_quality": "v0.3 DIS++ Qual",
        "laminar_v03_cpm_fast": "v0.3 CPM Fast",
        "laminar_v03_cpm_balanced": "v0.3 CPM Bal",
        "laminar_v03_cpm_quality": "v0.3 CPM Qual",
        "laminar_v03_cpm_lk_fast": "v0.3 CPM-LK Fast",
        "laminar_v03_cpm_lk_balanced": "v0.3 CPM-LK Bal",
        "laminar_v03_cpm_lk_quality": "v0.3 CPM-LK Qual",
        "laminar_v02_dis_pp_fast": "v0.2 DIS++ Fast",
        "laminar_v02_dis_pp_balanced": "v0.2 DIS++ Bal",
        "laminar_v02_dis_pp_quality": "v0.2 DIS++ Qual",
        "laminar_v02_cpm_fast": "v0.2 CPM Fast",
        "laminar_v02_cpm_balanced": "v0.2 CPM Bal",
        "laminar_v02_cpm_quality": "v0.2 CPM Qual",
        "laminar_v02_cpm_lk_fast": "v0.2 CPM-LK Fast",
        "laminar_v02_cpm_lk_balanced": "v0.2 CPM-LK Bal",
        "laminar_v02_cpm_lk_quality": "v0.2 CPM-LK Qual",
        "laminar_v01_dis_pp_fast": "v0.1 DIS++ Fast",
        "laminar_v01_dis_pp_balanced": "v0.1 DIS++ Bal",
        "laminar_v01_dis_pp_quality": "v0.1 DIS++ Qual",
        "laminar_v01_cpm_fast": "v0.1 CPM Fast",
        "laminar_v01_cpm_balanced": "v0.1 CPM Bal",
        "laminar_v01_cpm_quality": "v0.1 CPM Qual",
        "laminar_v01_cpm_lk_fast": "v0.1 CPM-LK Fast",
        "laminar_v01_cpm_lk_balanced": "v0.1 CPM-LK Bal",
        "laminar_v01_cpm_lk_quality": "v0.1 CPM-LK Qual",
        "laminar_dis_pp_fast": "DIS++ Fast",
        "laminar_dis_pp_balanced": "DIS++ Bal",
        "laminar_dis_pp_quality": "DIS++ Qual",
        "laminar_cpm_fast": "CPM Fast",
        "laminar_cpm_balanced": "CPM Bal",
        "laminar_cpm_quality": "CPM Qual",
        "laminar_cpm_lk_fast": "CPM-LK Fast",
        "laminar_cpm_lk_balanced": "CPM-LK Bal",
        "laminar_cpm_lk_quality": "CPM-LK Qual",
        "nvof_performance": "NVOF Perf",
        "nvof_balanced": "NVOF Bal",
        "nvof_quality": "NVOF Qual",
        "nvof_high_quality": "NVOF HighQ",
        "nvof_highest_quality": "NVOF Highest",
        "amdof_performance": "AMDOF Perf",
        "amdof_quality": "AMDOF Qual",
        "amdof_higher_quality": "AMDOF HigherQ",
        "opencv_dis_fast": "OCV DIS Fast",
        "opencv_dis_medium": "OCV DIS Med",
        "opencv_dis_ultrafast": "OCV DIS UFast",
        "opencv_farneback": "OCV Farneback",
        "zero": "Zero",
    }
    if method_name in known:
        return known[method_name]
    return method_name.replace("laminar_", "").replace("_", " ")


def _sort_methods_by_family(method_names: Sequence[str], scorecard: Optional[Dict[str, Any]] = None) -> List[str]:
    order_idx = {fam: i for i, fam in enumerate(baselines.FAMILY_ORDER)}
    methods_map = scorecard.get("methods", {}) if isinstance(scorecard, dict) else {}

    def _key(item: Tuple[int, str]) -> Tuple[int, int]:
        orig_idx, mname = item
        fam = _method_family(mname, methods_map.get(mname))
        return (order_idx.get(fam, len(order_idx)), orig_idx)

    return [m for _, m in sorted(enumerate(method_names), key=_key)]


def select_representative_strip_methods(method_names: Sequence[str], max_methods: int = 9) -> List[str]:
    """Select crisp representative tiers for visual strips when evaluating large method matrices."""
    names = list(method_names)
    if len(names) <= max_methods:
        return names

    selected: List[str] = []
    name_set = set(names)
    for pref in REPRESENTATIVE_STRIP_PRIORITY:
        if pref in name_set and pref not in selected:
            selected.append(pref)
            if len(selected) >= max_methods:
                return selected

    represented_families = {baselines.get_method_family(m) for m in selected}
    by_family: Dict[str, List[str]] = {}
    for m in names:
        fam = baselines.get_method_family(m)
        if fam == "Zero Baseline":
            continue
        by_family.setdefault(fam, []).append(m)

    for fam in baselines.FAMILY_ORDER:
        if fam in represented_families or fam not in by_family:
            continue
        members = by_family[fam]
        pick = members[len(members) // 2]
        selected.append(pick)
        represented_families.add(fam)
        if len(selected) >= max_methods:
            break

    return selected


# ---------------------------------------------------------------------------
# S2 False-Positive Scene-Cut Zeroing Detector & v0.1 -> v0.2 Pairing
# ---------------------------------------------------------------------------

def detect_s2_scd_zeroing_methods(scorecard: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Detect methods whose S2 ZM-FPR == 0 is caused by false-positive scene-cut zeroing (scd_rate > 0.5).

    Returns a dict mapping method_name -> {'scd_rate': float, 'zm_fpr_025': float, 'suite': str}.
    """
    flagged: Dict[str, Dict[str, Any]] = {}
    for mname, mdata in scorecard.get("methods", {}).items():
        if mname == "zero":
            continue
        suites = mdata.get("suites", {})
        s2_name = None
        s2_data: Dict[str, Any] = {}
        for sname, sd in suites.items():
            if "S2" in sname:
                s2_name = sname
                s2_data = sd
                break
        if not s2_data:
            continue

        zm = s2_data.get("zm_fpr_025")
        if zm is None or not np.isfinite(zm) or float(zm) > 1e-6:
            continue

        scd_rate = s2_data.get("scd_rate")
        if scd_rate is None:
            per_frame = s2_data.get("per_frame", [])
            if isinstance(per_frame, list):
                flags = [
                    bool(pf["detected_scene_cut"])
                    for pf in per_frame
                    if isinstance(pf, dict) and pf.get("detected_scene_cut") is not None
                ]
                if flags:
                    scd_rate = sum(1 for fl in flags if fl) / float(len(flags))

        if scd_rate is not None and np.isfinite(scd_rate) and float(scd_rate) > 0.5:
            flagged[mname] = {
                "method": mname,
                "family": _method_family(mname, mdata),
                "suite": s2_name or "S2_flicker_shimmer",
                "scd_rate": round(float(scd_rate), 4),
                "zm_fpr_025": round(float(zm), 4),
            }
    return flagged


def find_v01_v02_pairs(method_names: Sequence[str]) -> List[Tuple[str, str, str]]:
    """Find matching (v01_method, v02_method, variant_key) pairs for trajectory visualization."""
    by_variant: Dict[str, Dict[str, str]] = {}
    for m in method_names:
        parsed = baselines.get_laminar_version_and_variant(m)
        if parsed is None:
            continue
        ver, variant = parsed
        by_variant.setdefault(variant, {})[ver] = m
    pairs: List[Tuple[str, str, str]] = []
    for variant, vmap in by_variant.items():
        if "v01" in vmap and "v02" in vmap:
            pairs.append((vmap["v01"], vmap["v02"], variant))
    return pairs


def find_version_trajectory_pairs(
    method_names: Sequence[str],
) -> Tuple[Optional[str], Optional[str], List[Tuple[str, str, str]]]:
    """Select the primary Laminar version transition for trajectory arrows.

    Prioritizes `v0.2 -> v0.3` when both are present, falling back cleanly to `v0.1 -> v0.2`
    (or `v0.1 -> v0.3`) on legacy two-version scorecards.
    Returns `(src_ver_label, dst_ver_label, [(src_method, dst_method, variant), ...])`.
    """
    by_variant: Dict[str, Dict[str, str]] = {}
    for m in method_names:
        parsed = baselines.get_laminar_version_and_variant(m)
        if parsed is None:
            continue
        ver, variant = parsed
        by_variant.setdefault(variant, {})[ver] = m

    for src_k, dst_k, src_lbl, dst_lbl in (
        ("v041", "v050", "v0.4.1", "v0.5.0"),
        ("v04", "v050", "v0.4.0", "v0.5.0"),
        ("v03", "v050", "v0.3", "v0.5.0"),
        ("v04", "v041", "v0.4.0", "v0.4.1"),
        ("v03", "v041", "v0.3", "v0.4.1"),
        ("v02", "v041", "v0.2", "v0.4.1"),
        ("v03", "v04", "v0.3", "v0.4"),
        ("v02", "v03", "v0.2", "v0.3"),
        ("v01", "v02", "v0.1", "v0.2"),
        ("v01", "v03", "v0.1", "v0.3"),
    ):
        pairs = [
            (vmap[src_k], vmap[dst_k], variant)
            for variant, vmap in by_variant.items()
            if src_k in vmap and dst_k in vmap
        ]
        if pairs:
            return src_lbl, dst_lbl, pairs
    return None, None, []


# ---------------------------------------------------------------------------
# Pareto Frontier & Game-Hard Stress Composite Helpers
# ---------------------------------------------------------------------------

def compute_pareto_frontier(
    points: Sequence[Tuple[str, float, float]],
    minimize_x: bool = True,
    minimize_y: bool = True,
) -> List[Tuple[str, float, float]]:
    """Compute the exact empirical non-dominated Pareto frontier sorted by increasing x."""
    valid: List[Tuple[str, float, float]] = [
        (name, float(x), float(y))
        for name, x, y in points
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)
    ]
    if not valid:
        return []

    sx = 1.0 if minimize_x else -1.0
    sy = 1.0 if minimize_y else -1.0

    eps = 1e-12
    frontier: List[Tuple[str, float, float]] = []
    for i, (ni, xi, yi) in enumerate(valid):
        cxi, cyi = sx * xi, sy * yi
        dominated = False
        for j, (_, xj, yj) in enumerate(valid):
            if i == j:
                continue
            cxj, cyj = sx * xj, sy * yj
            if cxj <= cxi + eps and cyj <= cyi + eps and (cxj < cxi - eps or cyj < cyi - eps):
                dominated = True
                break
        if not dominated:
            frontier.append((ni, xi, yi))

    frontier.sort(key=lambda t: (t[1], t[2] if minimize_y else -t[2]))
    return frontier


def extract_method_stress_metrics(method_entry: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Extract S0-S3 gaming stress metrics and composite Game-Hard Stress Score (lower=better)."""
    suites = method_entry.get("suites", {})
    overall = method_entry.get("overall", {})

    def _find_suite(prefix: str) -> Dict[str, Any]:
        for sname, sdata in suites.items():
            if prefix in sname:
                return sdata
        return {}

    s0 = _find_suite("S0")
    s1 = _find_suite("S1")
    s2 = _find_suite("S2")
    s3 = _find_suite("S3")

    s0_s40 = s0.get("speed_buckets", {}).get("s40_plus")
    if s0_s40 is None:
        s0_s40 = overall.get("speed_buckets", {}).get("s40_plus")
    s1_hud = s1.get("hud_leakage_pct")
    s2_zm = s2.get("zm_fpr_025")
    s3_bepe = s3.get("boundary_epe_3px")
    s3_thin = s3.get("thin_occluder_recall")

    terms: List[float] = []
    if s0_s40 is not None and np.isfinite(s0_s40):
        terms.append(float(s0_s40) / 10.0)
    if s1_hud is not None and np.isfinite(s1_hud):
        terms.append(float(s1_hud) / 25.0)
    if s2_zm is not None and np.isfinite(s2_zm):
        terms.append(float(s2_zm) / 25.0)
    if s3_bepe is not None and np.isfinite(s3_bepe):
        terms.append(float(s3_bepe) / 10.0)
    if s3_thin is not None and np.isfinite(s3_thin):
        terms.append(1.0 - float(np.clip(s3_thin, 0.0, 1.0)))

    composite = round(float(np.mean(terms)), 4) if terms else None
    return {
        "s0_s40_plus": float(s0_s40) if s0_s40 is not None and np.isfinite(s0_s40) else None,
        "s1_hud_leak_pct": float(s1_hud) if s1_hud is not None and np.isfinite(s1_hud) else None,
        "s2_zm_fpr_025": float(s2_zm) if s2_zm is not None and np.isfinite(s2_zm) else None,
        "s3_boundary_epe_3px": float(s3_bepe) if s3_bepe is not None and np.isfinite(s3_bepe) else None,
        "s3_thin_recall_pct": (
            round(float(s3_thin) * 100.0, 2) if s3_thin is not None and np.isfinite(s3_thin) else None
        ),
        "game_hard_stress_score": composite,
    }


def _get_gpu_res_timing(scorecard: Dict[str, Any], method_name: str, res_label: str) -> Dict[str, Any]:
    raw = scorecard.get("gpu_perf", {}).get(method_name, {}).get(res_label, {})
    if not isinstance(raw, dict) or not raw:
        return {}
    if "core_kernel_ms_p50" not in raw and raw.get("passes"):
        return baselines.normalize_gpu_timing(raw)
    return raw


def _compute_report_pareto_sets(scorecard: Dict[str, Any]) -> Tuple[set[str], set[str]]:
    """Compute Pareto-optimal method sets for (1) 1080p EPE vs Latency and (2) Game-Hard Stress vs Latency."""
    gpu_perf = scorecard.get("gpu_perf", {})
    has_gpu_1080 = any("1080p" in rmap for rmap in gpu_perf.values())

    epe_pts: List[Tuple[str, float, float]] = []
    stress_pts: List[Tuple[str, float, float]] = []

    for mname, mdata in scorecard.get("methods", {}).items():
        if mname == "zero":
            continue
        ov = mdata.get("overall", {})
        t1080 = _get_gpu_res_timing(scorecard, mname, "1080p")
        if has_gpu_1080:
            lat = t1080.get("total_ms_p50")
            if lat is None:
                continue
        else:
            lat = ov.get("runtime_ms_p50")
            if lat is None:
                continue

        epe = ov.get("mean_epe")
        if epe is not None and np.isfinite(epe):
            epe_pts.append((mname, float(lat), float(epe)))

        stress = ov.get("game_hard_stress_score")
        if stress is None:
            stress = extract_method_stress_metrics(mdata).get("game_hard_stress_score")
        if stress is not None and np.isfinite(stress):
            stress_pts.append((mname, float(lat), float(stress)))

    epe_front = {p[0] for p in compute_pareto_frontier(epe_pts, minimize_x=True, minimize_y=True)}
    stress_front = {p[0] for p in compute_pareto_frontier(stress_pts, minimize_x=True, minimize_y=True)}
    return epe_front, stress_front


# ---------------------------------------------------------------------------
# Dataset Discovery & Loading (S0-S4 manifests + external .flo datasets)
# ---------------------------------------------------------------------------

def _load_clip_from_manifest(clip_dir: Path) -> Dict[str, Any]:
    manifest = json.loads((clip_dir / "clip_manifest.json").read_text(encoding="utf-8"))
    frames_dir = clip_dir / manifest.get("frames_dir", "frames")
    frame_paths = sorted(frames_dir.glob("*.png"))
    if not frame_paths:
        seen: List[Path] = []
        for p in manifest["pairs"]:
            for key in ("prev_frame", "curr_frame"):
                fp = clip_dir / p[key]
                if fp not in seen:
                    seen.append(fp)
        frame_paths = seen
    return {
        "name": manifest.get("suite", clip_dir.name),
        "dir": clip_dir,
        "manifest": manifest,
        "frame_paths": frame_paths,
    }


def _load_external_clip(clip_dir: Path) -> Dict[str, Any]:
    """Load an external dataset directory (manifest or flat PNG + .flo/.flo5/.pfm/.npy)."""
    if (clip_dir / "clip_manifest.json").exists():
        return _load_clip_from_manifest(clip_dir)

    frames_dir = clip_dir / "frames" if (clip_dir / "frames").is_dir() else clip_dir
    frame_paths = sorted(
        p for p in frames_dir.glob("*.png")
        if not any(tag in p.stem.lower() for tag in ("disocc", "mask", "edge", "aux", "occ"))
    )
    if len(frame_paths) < 2:
        raise FileNotFoundError(f"External dataset '{clip_dir}' must contain at least 2 frame PNGs.")

    gt_dir = clip_dir / "gt" if (clip_dir / "gt").is_dir() else clip_dir
    flow_files: List[Path] = []
    for ext in (".flo", ".flo5", ".pfm", ".npy"):
        found = sorted(p for p in gt_dir.glob(f"*{ext}") if "fwd" not in p.stem.lower())
        if found:
            flow_files = found
            break

    pairs: List[Dict[str, Any]] = []
    for idx in range(1, len(frame_paths)):
        entry: Dict[str, Any] = {
            "index": idx,
            "prev_frame": str(frame_paths[idx - 1].relative_to(clip_dir)),
            "curr_frame": str(frame_paths[idx].relative_to(clip_dir)),
            "is_duplicate": False,
            "is_cadence_recovery": False,
            "is_scene_cut": False,
            "is_post_scene_cut": False,
        }
        if idx - 1 < len(flow_files):
            entry["flow_bwd"] = str(flow_files[idx - 1].relative_to(clip_dir))
        pairs.append(entry)

    manifest = {
        "suite": clip_dir.name,
        "description": f"External dataset loaded from {clip_dir}",
        "mv_direction": "current_to_previous",
        "mv_unit": "source_pixels",
        "gt_available": len(flow_files) > 0,
        "is_flicker": False,
        "pairs": pairs,
    }
    return {
        "name": clip_dir.name,
        "dir": clip_dir,
        "manifest": manifest,
        "frame_paths": frame_paths,
    }


def discover_clips(data_root: Path, extra_datasets: Sequence[Path] = ()) -> List[Dict[str, Any]]:
    clips: List[Dict[str, Any]] = []
    if (data_root / "clip_manifest.json").exists():
        clips.append(_load_clip_from_manifest(data_root))
    else:
        for sub in sorted(data_root.iterdir()):
            if sub.is_dir() and (sub / "clip_manifest.json").exists():
                clips.append(_load_clip_from_manifest(sub))
    for ext_dir in extra_datasets:
        ext_path = Path(ext_dir)
        if (ext_path / "clip_manifest.json").exists() or any(ext_path.glob("*.png")) or (ext_path / "frames").is_dir():
            clips.append(_load_external_clip(ext_path))
        else:
            for sub in sorted(ext_path.iterdir()):
                if sub.is_dir():
                    clips.append(_load_external_clip(sub))
    if not clips:
        raise FileNotFoundError(f"No valid benchmark clips found in {data_root}")
    return clips


# ---------------------------------------------------------------------------
# Bilingual Visual Diff Strip Generator (Pillow CJK + OpenCV fallback)
# ---------------------------------------------------------------------------

_PIL_FONT_CACHE: Dict[Tuple[int, bool], Any] = {}


def _get_pil_cjk_font(size: int, bold: bool = False) -> Any:
    if not _HAS_PIL:
        return None
    key = (size, bold)
    if key in _PIL_FONT_CACHE:
        return _PIL_FONT_CACHE[key]

    candidates = (
        [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]
        if bold
        else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyhbd.ttc"]
    )
    font = None
    for path in candidates:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size=size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    _PIL_FONT_CACHE[key] = font
    return font


def _annotate_tile(img: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    """Add a clean dark header strip with crisp Chinese + English label text on top of an RGB tile."""
    h, w = img.shape[:2]
    bar_h = 38 if subtitle else 26
    canvas = np.full((h + bar_h, w, 3), (18, 22, 28), dtype=np.uint8)
    canvas[bar_h:, :] = img

    if _HAS_PIL:
        pil_img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(pil_img)
        f_title = _get_pil_cjk_font(13, bold=True)
        draw.text((8, 4), title, font=f_title, fill=(242, 246, 252))
        if subtitle:
            f_sub = _get_pil_cjk_font(11, bold=False)
            draw.text((8, 21), subtitle, font=f_sub, fill=(165, 205, 238))
        return np.asarray(pil_img, dtype=np.uint8)

    cv2.putText(canvas, title.encode("ascii", "ignore").decode("ascii"), (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 245, 250), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle.encode("ascii", "ignore").decode("ascii"), (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 200, 230), 1, cv2.LINE_AA)
    return canvas


def _resize_tile(img: np.ndarray, target_w: int = 360) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= target_w:
        return img
    target_h = max(1, int(round(h * (target_w / float(w)))))
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)


def build_suite_visual_strip(
    suite_name: str,
    curr_rgb: np.ndarray,
    gt_flow: Optional[np.ndarray],
    method_outputs: Dict[str, Dict[str, Any]],
    out_path: Path,
    tile_w: Optional[int] = None,
) -> Path:
    """Create a bilingual multi-row comparison strip: Flow Color Wheel + EPE Heatmap (+ Aux if present)."""
    if tile_w is None:
        tile_w = 275 if len(method_outputs) > 6 else 340

    if gt_flow is not None:
        clean_gt, valid_gt = io_flow.sanitize_flow(gt_flow)
        gt_mag = np.sqrt(clean_gt[..., 0] ** 2 + clean_gt[..., 1] ** 2)
        scale_max = max(float(np.percentile(gt_mag[valid_gt], 99.0)) if np.any(valid_gt) else 1.0, 2.0)
    else:
        mags = []
        for mo in method_outputs.values():
            f, v = io_flow.sanitize_flow(mo["flow_bwd"])
            if np.any(v):
                mags.append(float(np.percentile(np.sqrt(f[..., 0] ** 2 + f[..., 1] ** 2)[v], 99.0)))
        scale_max = max(mags) if mags else 5.0

    zh_suite, _ = _suite_bilingual(suite_name)
    row1_tiles = [_annotate_tile(_resize_tile(curr_rgb, tile_w), zh_suite, "当前帧 Current Frame")]
    if gt_flow is not None:
        gt_vis = io_flow.flow_to_rgb(gt_flow, max_flow=scale_max)
        row1_tiles.append(_annotate_tile(_resize_tile(gt_vis, tile_w), "真值光流 GT Flow", f"量程 scale={scale_max:.1f} px"))

    row2_tiles = [_annotate_tile(np.full_like(_resize_tile(curr_rgb, tile_w), (24, 28, 34)), "误差热力图 EPE Heatmap", "对数 Log [0 .. 10 px] Turbo")]
    if gt_flow is not None:
        th, tw = _resize_tile(curr_rgb, tile_w).shape[:2]
        grad_x = np.linspace(0.0, 10.0, tw, dtype=np.float32)[None, :].repeat(th, axis=0)
        cbar = io_flow.epe_to_heatmap(grad_x, max_epe=10.0, log_scale=True)
        cv2.putText(cbar, "0 px", (8, th - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(cbar, "10+ px", (tw - 62, th - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        row2_tiles.append(_annotate_tile(cbar, "误差色阶 Colorbar", "蓝 0 px -> 红 10+ px"))

    has_any_aux = any(mo.get("aux") is not None for mo in method_outputs.values())
    row3_tiles: List[np.ndarray] = []
    if has_any_aux:
        blank_tile = np.full_like(_resize_tile(curr_rgb, tile_w), (24, 28, 34))
        row3_tiles.append(_annotate_tile(blank_tile, "辅助掩码 AuxMaskPacket", "灰=置信 红=去遮挡 青=UI"))
        if gt_flow is not None:
            row3_tiles.append(_annotate_tile(blank_tile, "通道定义 Channel Key", "R=Conf G=Disocc B=UI A=React"))

    for mname, mo in method_outputs.items():
        pred_flow = mo["flow_bwd"]
        epe_val = mo.get("epe_mean")
        sub = f"EPE={epe_val:.3f} px" if epe_val is not None else "无真值 No GT"
        f_vis = io_flow.flow_to_rgb(pred_flow, max_flow=scale_max)
        short = _short_method_label(mname)
        row1_tiles.append(_annotate_tile(_resize_tile(f_vis, tile_w), short, sub))

        if gt_flow is not None:
            p_clean, _ = io_flow.sanitize_flow(pred_flow)
            g_clean, g_valid = io_flow.sanitize_flow(gt_flow)
            epe_map = np.sqrt((p_clean[..., 0] - g_clean[..., 0]) ** 2 + (p_clean[..., 1] - g_clean[..., 1]) ** 2)
            heat = io_flow.epe_to_heatmap(epe_map, max_epe=10.0, log_scale=True, valid_mask=g_valid)
            fl1 = mo.get("fl_1px_pct")
            hsub = f"Fl-1px={fl1:.1f}%" if fl1 is not None else ""
            row2_tiles.append(_annotate_tile(_resize_tile(heat, tile_w), f"{short} 误差 EPE", hsub))
        else:
            row2_tiles.append(_annotate_tile(np.full_like(_resize_tile(curr_rgb, tile_w), (24, 28, 34)), f"{short} EPE", "N/A"))

        if has_any_aux:
            aux = mo.get("aux")
            if aux is not None:
                aux_vis = io_flow.aux_packet_to_rgb(aux)
                row3_tiles.append(_annotate_tile(_resize_tile(aux_vis, tile_w), f"{short} 掩码 Aux", "置信/去遮挡/UI"))
            else:
                row3_tiles.append(_annotate_tile(np.full_like(_resize_tile(curr_rgb, tile_w), (24, 28, 34)), f"{short} Aux", "未输出 Not emitted"))

    def _concat_row(tiles: List[np.ndarray], gap: int = 4) -> np.ndarray:
        th = max(t.shape[0] for t in tiles)
        sep = np.full((th, gap, 3), (12, 14, 18), dtype=np.uint8)
        parts: List[np.ndarray] = []
        for i, t in enumerate(tiles):
            if t.shape[0] < th:
                pad = np.full((th - t.shape[0], t.shape[1], 3), (18, 22, 28), dtype=np.uint8)
                t = np.vstack([t, pad])
            if i > 0:
                parts.append(sep)
            parts.append(t)
        return np.hstack(parts)

    rows = [_concat_row(row1_tiles), _concat_row(row2_tiles)]
    if row3_tiles:
        rows.append(_concat_row(row3_tiles))

    h_gap = np.full((4, rows[0].shape[1], 3), (12, 14, 18), dtype=np.uint8)
    combined = rows[0]
    for r in rows[1:]:
        combined = np.vstack([combined, h_gap, r])

    io_flow.write_rgb(out_path, combined)
    return out_path


# ---------------------------------------------------------------------------
# Non-Overlapping Annotation Placer & Bilingual 2x2 Multi-Family Pareto Chart
# ---------------------------------------------------------------------------

def _visual_text_len(text: str) -> float:
    """Estimate normalized width units where CJK glyphs take ~1.7x ASCII width."""
    total = 0.0
    for ch in text:
        total += 1.75 if ord(ch) > 127 else 1.0
    return total


def _place_non_overlapping_labels(
    ax: plt.Axes,
    items: Sequence[Dict[str, Any]],
    fontsize: Optional[float] = None,
    reserved_boxes: Sequence[Tuple[float, float, float, float]] = (),
) -> None:
    """Greedily place crisp non-overlapping callout labels in axes-fraction coordinates.

    `reserved_boxes` accepts axes-fraction obstacle rectangles `(x0, y0, x1, y1)` such as
    ideal-zone callouts, [SCD!] banners, or horizontal reference badges so no label ever
    touches or collides with static annotations even across 20-26 methods.
    """
    if not items:
        return

    if fontsize is None:
        if len(items) >= 22:
            fontsize = 6.55
        elif len(items) >= 17:
            fontsize = 6.75
        else:
            fontsize = 7.0

    data_to_axes = ax.transData + ax.transAxes.inverted()
    axes_to_data = ax.transAxes + ax.transData.inverted()

    def _to_norm(x: float, y: float) -> Tuple[float, float]:
        nx, ny = data_to_axes.transform((x, y))
        return float(nx), float(ny)

    def _to_data(nx: float, ny: float) -> Tuple[float, float]:
        dx, dy = axes_to_data.transform((nx, ny))
        return float(dx), float(dy)

    marker_norms = [_to_norm(it["x"], it["y"]) for it in items]

    angles = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
    radii = (0.044, 0.075, 0.112, 0.155, 0.205, 0.262, 0.325, 0.395)
    candidates: List[Tuple[float, float, float]] = []
    for r in radii:
        for ang in angles:
            candidates.append((r * 1.15 * float(np.cos(ang)), r * 0.95 * float(np.sin(ang)), r))

    def _priority(it: Dict[str, Any]) -> Tuple[int, float, float]:
        if it.get("is_pareto"):
            p = 0
        else:
            tier = str(it.get("tier", "hollow" if it.get("is_v01") else "vendor"))
            p = {"focus": 1, "vendor": 2, "ref": 2, "semi": 3, "hollow": 4}.get(tier, 2)
        return (p, float(it["x"]), float(it["y"]))

    ordered = sorted(items, key=_priority)
    placed_boxes: List[Tuple[float, float, float, float]] = list(reserved_boxes)

    fs_scale = fontsize / 7.0

    for it in ordered:
        mx, my = _to_norm(it["x"], it["y"])
        text = str(it["label"])
        tier = str(it.get("tier", "hollow" if it.get("is_v01") else "vendor"))
        is_v01 = bool(it.get("is_v01")) or tier == "hollow"
        is_semi = tier == "semi"
        is_focus = tier == "focus"
        eff_fs = fontsize - (0.45 if is_v01 else (0.20 if is_semi else 0.0))

        vlen = _visual_text_len(text)
        bw = max(0.068, min(0.34, (0.0110 * vlen + 0.026) * (eff_fs / 7.0)))
        bh = 0.043 * max(fs_scale, 0.90)

        best_score = float("inf")
        best_cx = float(np.clip(mx + 0.06, 0.5 * bw + 0.014, 0.986 - 0.5 * bw))
        best_cy = float(np.clip(my + 0.05, 0.5 * bh + 0.018, 0.980 - 0.5 * bh))

        for ox, oy, rad in candidates:
            cx = mx + ox
            cy = my + oy
            bx0, bx1 = cx - 0.5 * bw, cx + 0.5 * bw
            by0, by1 = cy - 0.5 * bh, cy + 0.5 * bh

            out_pen = 0.0
            if bx0 < 0.012:
                out_pen += 140.0 * (0.012 - bx0) + 48.0
            if bx1 > 0.988:
                out_pen += 140.0 * (bx1 - 0.988) + 48.0
            if by0 < 0.018:
                out_pen += 140.0 * (0.018 - by0) + 48.0
            if by1 > 0.980:
                out_pen += 140.0 * (by1 - 0.980) + 48.0

            penalty = rad * 1.55 + out_pen

            for idx_b, (px0, py0, px1, py1) in enumerate(placed_boxes):
                pad = 0.011 if idx_b < len(reserved_boxes) else 0.008
                ov_x = min(bx1, px1) - max(bx0, px0)
                ov_y = min(by1, py1) - max(by0, py0)
                if ov_x > -pad and ov_y > -pad:
                    mult = 220.0 if idx_b < len(reserved_boxes) else 155.0
                    base_hit = 24.0 if idx_b < len(reserved_boxes) else 15.0
                    penalty += mult * max(ov_x + pad, 0.0) * max(ov_y + pad, 0.0) + base_hit

            for kmx, kmy in marker_norms:
                if (bx0 - 0.016) <= kmx <= (bx1 + 0.016) and (by0 - 0.018) <= kmy <= (by1 + 0.018):
                    penalty += 5.5

            if penalty < best_score:
                best_score = penalty
                best_cx, best_cy = cx, cy

        best_cx = float(np.clip(best_cx, 0.5 * bw + 0.012, 0.988 - 0.5 * bw))
        best_cy = float(np.clip(best_cy, 0.5 * bh + 0.018, 0.980 - 0.5 * bh))
        placed_boxes.append((best_cx - 0.5 * bw, best_cy - 0.5 * bh, best_cx + 0.5 * bw, best_cy + 0.5 * bh))
        tx, ty = _to_data(best_cx, best_cy)
        is_p = bool(it.get("is_pareto"))

        if is_p:
            edge_col = "#facc15"
            text_col = "#fef08a"
            box_alpha = 0.94
            box_lw = 0.95
            line_col = "#facc15"
            line_alpha = 0.85
            line_lw = 0.85
            z_ord = 8
        elif is_focus:
            edge_col = it.get("color", "#00e5ff")
            text_col = "#f8fafc"
            box_alpha = 0.94
            box_lw = 0.85
            line_col = edge_col
            line_alpha = 0.82
            line_lw = 0.72
            z_ord = 7
        elif is_semi:
            edge_col = "#64748b"
            text_col = "#cbd5e1"
            box_alpha = 0.82
            box_lw = 0.50
            line_col = "#64748b"
            line_alpha = 0.60
            line_lw = 0.55
            z_ord = 5.5
        elif is_v01:
            edge_col = "#475569"
            text_col = "#94a3b8"
            box_alpha = 0.76
            box_lw = 0.48
            line_col = "#475569"
            line_alpha = 0.50
            line_lw = 0.50
            z_ord = 5
        else:
            edge_col = it.get("color", "#475569")
            text_col = "#e2e8f0"
            box_alpha = 0.88
            box_lw = 0.55
            line_col = "#64748b"
            line_alpha = 0.72
            line_lw = 0.58
            z_ord = 6

        ax.annotate(
            text,
            xy=(it["x"], it["y"]),
            xytext=(tx, ty),
            fontsize=eff_fs,
            fontweight="bold" if (is_p or is_focus) else "normal",
            color=text_col,
            ha="center",
            va="center",
            clip_on=True,
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="#0f141b",
                edgecolor=edge_col,
                alpha=box_alpha,
                linewidth=box_lw,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=line_col,
                linewidth=line_lw,
                alpha=line_alpha,
                shrinkA=2,
                shrinkB=4,
            ),
            zorder=z_ord,
        )


def build_pareto_chart(scorecard: Dict[str, Any], out_path: Path) -> Path:
    """Build a publication-quality bilingual 2x2 multi-family GPU Pareto Frontier figure (`pareto.png`).

    Visual encoding:
      - Laminar v0.3 (DIS++ / CPM / CPM-LK): bold solid vibrant markers (focus of the chart!)
      - Laminar v0.2 (DIS++ / CPM / CPM-LK): medium semi-transparent markers with subtle v0.2 -> v0.3 trajectory arrows
      - Laminar v0.1 (DIS++ / CPM / CPM-LK): small hollow reference markers
      - NVIDIA OF (Magpie 0.7.2): lime-green triangles (^)
      - AMD OF (Magpie 0.7.2): coral inverted triangles (v)
      - OpenCV DIS (CPU) & Zero Baseline: amber/slate markers
    """
    configure_bilingual_matplotlib()
    methods = _sort_methods_by_family(list(scorecard.get("methods", {}).keys()), scorecard)
    gpu_perf = scorecard.get("gpu_perf", {})
    has_gpu_1080 = any("1080p" in rmap for rmap in gpu_perf.values())
    has_v050 = any(_method_family(m, scorecard["methods"].get(m)).startswith("Laminar v0.5.0") for m in methods)
    has_v041 = any(_method_family(m, scorecard["methods"].get(m)).startswith("Laminar v0.4.1") for m in methods)
    has_v04 = any(_method_family(m, scorecard["methods"].get(m)).startswith("Laminar v0.4 (") for m in methods)
    has_v03 = any(_method_family(m, scorecard["methods"].get(m)).startswith("Laminar v0.3") for m in methods)
    traj_src_lbl, traj_dst_lbl, traj_pairs = find_version_trajectory_pairs(methods)
    s2_scd_flags = detect_s2_scd_zeroing_methods(scorecard)

    gpu_name = ""
    for rmap in gpu_perf.values():
        for tdata in rmap.values():
            if tdata.get("gpu_name"):
                gpu_name = str(tdata["gpu_name"])
                break
        if gpu_name:
            break

    fig, axes = plt.subplots(2, 2, figsize=(18.6, 13.2), dpi=160)
    fig.patch.set_facecolor("#0f141b")
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    present_families: List[str] = []
    has_any_core_connector = False
    has_any_traj_arrow = False

    def _record_family(fam: str) -> None:
        if fam not in present_families:
            present_families.append(fam)

    def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor("#161d27")
        ax.set_title(title, color="#f8fafc", fontsize=11.0, fontweight="bold", pad=9)
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=9.4)
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=9.4)
        ax.grid(True, which="both", linestyle=":", color="#334155", alpha=0.80)
        ax.tick_params(colors="#cbd5e1", labelsize=8.6)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    def _scatter_panel(
        ax: plt.Axes,
        pts: List[Dict[str, Any]],
        frontier: List[Tuple[str, float, float]],
        xlabel: str,
        ylabel: str,
        title: str,
        ref_hline: Optional[Tuple[float, str]] = None,
        ideal_box: Optional[Tuple[float, float, float, float, str]] = None,
        y_floor: Optional[float] = 0.0,
        y_ceil: Optional[float] = None,
        x_floor: Optional[float] = 0.0,
        use_symlog_xy: bool = False,
        bottom_note: Optional[str] = None,
    ) -> None:
        nonlocal has_any_core_connector, has_any_traj_arrow
        _style_ax(ax, title, xlabel, ylabel)
        if not pts:
            ax.text(
                0.5, 0.5, "数据不足 / Insufficient data for this panel",
                transform=ax.transAxes, ha="center", va="center", color="#94a3b8", fontsize=11,
            )
            return

        front_names = {f[0] for f in frontier}
        pts_by_name = {p["name"]: p for p in pts}

        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        for p in pts:
            cx = p.get("core_x")
            if cx is not None and np.isfinite(cx):
                xs.append(float(cx))

        x_min_raw, x_max_raw = min(xs), max(xs)
        y_min_raw, y_max_raw = min(ys), max(ys)
        x_span = max(x_max_raw - x_min_raw, 0.25)
        y_span = max(y_max_raw - y_min_raw, 0.30)

        if use_symlog_xy and (x_max_raw > 30.0 or y_max_raw > 30.0):
            ax.set_xscale("symlog", linthresh=12.0, linscale=1.5)
            ax.set_yscale("symlog", linthresh=12.0, linscale=1.5)
            xlim_lo = -0.8
            xlim_hi = max(x_max_raw * 1.48, 25.0)
            ylim_lo = -0.8
            ylim_hi = max(y_max_raw * 1.48, 25.0)
        else:
            xlim_lo = x_min_raw - 0.11 * x_span
            if x_floor is not None:
                xlim_lo = max(x_floor - 0.03 * x_span, xlim_lo)
            xlim_hi = x_max_raw + 0.19 * x_span

            ylim_lo = y_min_raw - 0.15 * y_span
            if y_floor is not None:
                ylim_lo = max(y_floor - 0.03 * y_span, ylim_lo)
            top_pad = 0.34 * y_span if ideal_box is not None else 0.20 * y_span
            ylim_hi = y_max_raw + top_pad
            if y_ceil is not None:
                ylim_hi = min(y_ceil, ylim_hi)

        reserved_boxes: List[Tuple[float, float, float, float]] = []

        if ref_hline is not None:
            ry, rlbl = ref_hline
            if np.isfinite(ry):
                if ry <= y_max_raw * 1.45:
                    ylim_lo = min(ylim_lo, ry - 0.08 * y_span)
                    ylim_hi = max(ylim_hi, ry + 0.14 * y_span)

        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)

        data_to_axes = ax.transData + ax.transAxes.inverted()

        if ref_hline is not None:
            ry, rlbl = ref_hline
            if np.isfinite(ry):
                if ry <= y_max_raw * 1.45:
                    ax.axhline(ry, color="#f59e0b", linestyle=":", linewidth=1.35, alpha=0.85, zorder=2)
                    ax.text(
                        0.985, ry, f" {rlbl}: {ry:.2f} ",
                        transform=ax.get_yaxis_transform(),
                        color="#fbbf24", fontsize=7.4, va="bottom", ha="right",
                        bbox=dict(boxstyle="round,pad=0.14", fc="#0f141b", ec="#f59e0b", alpha=0.86, lw=0.6),
                        zorder=5,
                    )
                    _, rny = data_to_axes.transform((xlim_hi, ry))
                    reserved_boxes.append((0.68, float(rny) - 0.01, 0.995, float(rny) + 0.065))
                else:
                    ax.text(
                        0.985, 0.965, f"参考 ↑ {rlbl}: {ry:.2f} (超出量程)",
                        transform=ax.transAxes,
                        color="#fbbf24", fontsize=7.4, va="top", ha="right",
                        bbox=dict(boxstyle="round,pad=0.18", fc="#0f141b", ec="#f59e0b", alpha=0.88, lw=0.7),
                        zorder=8,
                    )
                    reserved_boxes.append((0.60, 0.90, 0.995, 0.99))

        if ideal_box is not None:
            ix0, iy0, iw, ih, ilbl = ideal_box
            vx0 = max(ix0, xlim_lo)
            vx1 = min(ix0 + iw, xlim_hi)
            vy0 = max(iy0, ylim_lo)
            vy1 = min(iy0 + ih, ylim_hi)
            if vx1 > vx0 and vy1 > vy0:
                rect = mpatches.Rectangle(
                    (vx0, vy0), vx1 - vx0, vy1 - vy0,
                    facecolor="#10b981", alpha=0.09, edgecolor="#34d399", linestyle="--", linewidth=1.0, zorder=1,
                )
                ax.add_patch(rect)
                tx_data = vx0 + 0.04 * (vx1 - vx0)
                ty_data = vy1 - 0.03 * (vy1 - vy0)
                ax.text(
                    tx_data, ty_data, ilbl,
                    color="#6ee7b7", fontsize=7.1, fontweight="bold", va="top", ha="left", clip_on=True, zorder=2,
                )
                # Register the ideal-zone header text box as a strict obstacle so labels never touch it
                nx0, ny1 = data_to_axes.transform((tx_data, ty_data))
                lines = ilbl.split("\n")
                max_vlen = max(_visual_text_len(ln) for ln in lines)
                est_w = min(0.42, max(0.20, 0.0112 * max_vlen + 0.035))
                est_h = 0.046 * len(lines) + 0.022
                reserved_boxes.append((max(0.0, float(nx0) - 0.015), max(0.0, float(ny1) - est_h), min(1.0, float(nx0) + est_w), min(1.0, float(ny1) + 0.018)))

        if bottom_note:
            ax.text(
                0.015, 0.975, bottom_note,
                transform=ax.transAxes,
                color="#fbbf24", fontsize=7.0, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.20", fc="#1c1917", ec="#f59e0b", alpha=0.92, lw=0.75),
                zorder=9,
            )
            n_lines = bottom_note.count("\n") + 1
            reserved_boxes.append((0.005, max(0.0, 0.98 - (0.048 * n_lines + 0.025)), 0.62, 0.995))

        # Draw Core Kernel -> End-to-End horizontal connectors
        for p in pts:
            cx = p.get("core_x")
            if cx is not None and np.isfinite(cx) and abs(p["x"] - cx) >= 0.03:
                has_any_core_connector = True
                ax.plot(
                    [cx, p["x"]], [p["y"], p["y"]],
                    linestyle="--", color=p["color"], linewidth=1.2, alpha=0.70, zorder=3,
                )
                ax.scatter(
                    [cx], [p["y"]],
                    s=42, facecolors="#0f141b", edgecolors=p["color"], marker="o", linewidths=1.3, zorder=4,
                )

        # Draw subtle version trajectory arrows (v0.2 -> v0.3 when v0.3 present, else v0.1 -> v0.2)
        for m_src, m_dst, _ in traj_pairs:
            if m_src in pts_by_name and m_dst in pts_by_name:
                p1, p2 = pts_by_name[m_src], pts_by_name[m_dst]
                if abs(p2["x"] - p1["x"]) + abs(p2["y"] - p1["y"]) > 1e-6:
                    has_any_traj_arrow = True
                    ax.annotate(
                        "",
                        xy=(p2["x"], p2["y"]),
                        xytext=(p1["x"], p1["y"]),
                        arrowprops=dict(
                            arrowstyle="-|>,head_length=0.45,head_width=0.25",
                            color=p2["color"],
                            lw=1.40,
                            alpha=0.70,
                            linestyle="-",
                            connectionstyle="arc3,rad=0.10",
                            shrinkA=6,
                            shrinkB=8,
                        ),
                        zorder=4.5,
                    )

        # Draw empirical Pareto frontier polyline
        if len(frontier) >= 2:
            ax.plot(
                [f[1] for f in frontier],
                [f[2] for f in frontier],
                linestyle="--", color="#facc15", linewidth=1.9, alpha=0.92, zorder=3,
            )

        # Scatter points: 3-tier hierarchy (v0.3 bold solid, v0.2 medium semi-transparent, v0.1 small hollow)
        for p in pts:
            is_p = p["name"] in front_names
            tier = p["tier"]
            _record_family(p["family"])
            if is_p:
                ring_s = 250 if tier == "focus" else 215
                ax.scatter(
                    [p["x"]], [p["y"]],
                    s=ring_s, facecolors="none", edgecolors="#facc15", marker="o", linewidths=1.75, zorder=4.2,
                )
            if tier == "hollow":
                ax.scatter(
                    [p["x"]], [p["y"]],
                    s=54 if (has_v03 or has_v04) else 78,
                    facecolors="#0f141b",
                    edgecolors=p["color"],
                    marker=p["marker"],
                    linewidths=1.55,
                    alpha=0.72,
                    zorder=4.8,
                )
            elif tier == "semi":
                ax.scatter(
                    [p["x"]], [p["y"]],
                    s=82,
                    c=[p["color"]],
                    marker=p["marker"],
                    edgecolors="#cbd5e1",
                    linewidths=0.85,
                    alpha=0.56,
                    zorder=5.2,
                )
            elif tier == "focus":
                ax.scatter(
                    [p["x"]], [p["y"]],
                    s=132 if is_p else 116,
                    c=[p["color"]],
                    marker=p["marker"],
                    edgecolors="#ffffff",
                    linewidths=1.35,
                    alpha=1.0,
                    zorder=6.0,
                )
            else:
                ax.scatter(
                    [p["x"]], [p["y"]],
                    s=102 if is_p else 88,
                    c=[p["color"]],
                    marker=p["marker"],
                    edgecolors="#ffffff",
                    linewidths=1.0,
                    alpha=0.95,
                    zorder=5.5,
                )

        label_items = [
            {
                "x": p["x"],
                "y": p["y"],
                "label": p["label"],
                "is_pareto": p["name"] in front_names,
                "is_v01": p["tier"] == "hollow",
                "tier": p["tier"],
                "color": p["color"],
            }
            for p in pts
        ]
        _place_non_overlapping_labels(ax, label_items, reserved_boxes=reserved_boxes)

    # --- Panel A: Overall Mean EPE vs 1080p GPU P50 Latency ---
    pts_a: List[Dict[str, Any]] = []
    ocv_med_epe: Optional[float] = None
    for m in methods:
        mdata = scorecard["methods"][m]
        ov = mdata.get("overall", {})
        epe = ov.get("mean_epe")
        if m == "opencv_dis_medium" and epe is not None and np.isfinite(epe):
            ocv_med_epe = float(epe)
        if m == "zero" or epe is None or not np.isfinite(epe):
            continue
        t1080 = _get_gpu_res_timing(scorecard, m, "1080p")
        if has_gpu_1080:
            lat = t1080.get("total_ms_p50")
            if lat is None:
                continue
        else:
            lat = ov.get("runtime_ms_p50")
            if lat is None:
                continue
        fam = _method_family(m, mdata)
        col, mk, raw_tier = _family_style(fam)
        tier = _effective_visual_tier(raw_tier, has_v03, has_v04, has_v041, has_v050)
        core_ms = t1080.get("core_kernel_ms_p50")
        lbl = f"{_short_method_label(m)}"
        if core_ms is not None and abs(float(lat) - float(core_ms)) >= 0.03:
            lbl += f" ({core_ms:.2f}/{lat:.2f}ms)"
        pts_a.append({
            "name": m, "x": float(lat), "y": float(epe), "core_x": core_ms,
            "family": fam, "color": col, "marker": mk, "tier": tier, "label": lbl,
        })
    front_a = compute_pareto_frontier([(p["name"], p["x"], p["y"]) for p in pts_a], minimize_x=True, minimize_y=True)
    x_label_lat = (
        "1080p GPU P50 延迟 (ms, 越低越好) | 1080p GPU P50 Latency (ms, lower=better)"
        if has_gpu_1080
        else "序列 P50 延迟 (ms, 越低越好) | Sequence P50 Latency (ms, lower=better)"
    )
    _scatter_panel(
        ax_a, pts_a, front_a,
        xlabel=x_label_lat,
        ylabel="综合平均误差 Mean EPE (px, 越低越好)",
        title="A. 综合精度 vs 1080p GPU 延迟 | Overall Accuracy vs. 1080p GPU Latency",
        ref_hline=(ocv_med_epe, "OpenCV DIS Med CPU") if (has_gpu_1080 and ocv_med_epe is not None) else None,
        y_floor=0.0,
    )

    # --- Panel B: Game-Hard Stress Composite vs 1080p GPU P50 Latency ---
    pts_b: List[Dict[str, Any]] = []
    ocv_med_stress: Optional[float] = None
    for m in methods:
        mdata = scorecard["methods"][m]
        ov = mdata.get("overall", {})
        sm = extract_method_stress_metrics(mdata)
        stress = ov.get("game_hard_stress_score")
        if stress is None:
            stress = sm.get("game_hard_stress_score")
        if m == "opencv_dis_medium" and stress is not None and np.isfinite(stress):
            ocv_med_stress = float(stress)
        if m == "zero" or stress is None or not np.isfinite(stress):
            continue
        t1080 = _get_gpu_res_timing(scorecard, m, "1080p")
        if has_gpu_1080:
            lat = t1080.get("total_ms_p50")
            if lat is None:
                continue
        else:
            lat = ov.get("runtime_ms_p50")
            if lat is None:
                continue
        fam = _method_family(m, mdata)
        col, mk, raw_tier = _family_style(fam)
        tier = _effective_visual_tier(raw_tier, has_v03, has_v04, has_v041, has_v050)
        core_ms = t1080.get("core_kernel_ms_p50")
        pts_b.append({
            "name": m, "x": float(lat), "y": float(stress), "core_x": core_ms,
            "family": fam, "color": col, "marker": mk, "tier": tier, "label": _short_method_label(m),
        })
    front_b = compute_pareto_frontier([(p["name"], p["x"], p["y"]) for p in pts_b], minimize_x=True, minimize_y=True)
    _scatter_panel(
        ax_b, pts_b, front_b,
        xlabel=x_label_lat,
        ylabel="游戏高难压力综合分 Game-Hard Stress (越低越好)",
        title="B. 游戏高难压力综合分 (S0-S3) vs 延迟 | Game-Hard Stress vs. Latency",
        ref_hline=(ocv_med_stress, "OpenCV DIS Med CPU") if (has_gpu_1080 and ocv_med_stress is not None) else None,
        y_floor=0.0,
    )

    # --- Panel C: S1 HUD Leak (%) vs S2 Shimmer ZM-FPR (%) ---
    pts_c: List[Dict[str, Any]] = []
    for m in methods:
        mdata = scorecard["methods"][m]
        sm = extract_method_stress_metrics(mdata)
        hud = sm.get("s1_hud_leak_pct")
        zm = sm.get("s2_zm_fpr_025")
        if hud is None or zm is None:
            continue
        fam = _method_family(m, mdata)
        col, mk, raw_tier = _family_style(fam)
        tier = _effective_visual_tier(raw_tier, has_v03, has_v04, has_v041, has_v050)
        if m == "zero":
            lbl = "Zero (平凡零解)"
        elif m in s2_scd_flags:
            lbl = f"{_short_method_label(m)} [SCD!]"
        else:
            lbl = _short_method_label(m)
        pts_c.append({
            "name": m, "x": float(hud), "y": float(zm),
            "family": fam, "color": col, "marker": mk, "tier": tier, "label": lbl,
        })
    front_c = compute_pareto_frontier(
        [(p["name"], p["x"], p["y"]) for p in pts_c if p["name"] != "zero" and p["name"] not in s2_scd_flags],
        minimize_x=True, minimize_y=True,
    )
    panel_c_note = (
        "[SCD!] = S2 误触发切镜清零 (scd=1 -> MV=0)，非真实抗闪烁\n"
        "[SCD!] = S2 false-positive scene-cut zeroing (not true shimmer suppression)"
        if s2_scd_flags
        else None
    )
    _scatter_panel(
        ax_c, pts_c, front_c,
        xlabel="S1 静态 HUD 泄漏 >0.25px (%, 越低越好, symlog) | S1 HUD Leak",
        ylabel="S2 闪烁误运动 ZM-FPR >0.25px (%, 越低越好, symlog)",
        title="C. 静态 UI 与防闪烁稳定性 | S1 HUD Leak vs. S2 Shimmer False Motion",
        ideal_box=(0.0, 0.0, 8.0, 8.0, "理想 DLSS/FG 稳定区\nIdeal Zone (<8% leak & shimmer)"),
        y_floor=0.0,
        use_symlog_xy=True,
        bottom_note=panel_c_note,
    )

    # --- Panel D: S3 Boundary EPE@3px (px) vs S3 Thin Occluder Recall (%) ---
    pts_d: List[Dict[str, Any]] = []
    for m in methods:
        mdata = scorecard["methods"][m]
        sm = extract_method_stress_metrics(mdata)
        bepe = sm.get("s3_boundary_epe_3px")
        thin = sm.get("s3_thin_recall_pct")
        if bepe is None or thin is None:
            continue
        fam = _method_family(m, mdata)
        col, mk, raw_tier = _family_style(fam)
        tier = _effective_visual_tier(raw_tier, has_v03, has_v04, has_v041, has_v050)
        pts_d.append({
            "name": m, "x": float(bepe), "y": float(thin),
            "family": fam, "color": col, "marker": mk, "tier": tier, "label": _short_method_label(m),
        })
    front_d = compute_pareto_frontier([(p["name"], p["x"], p["y"]) for p in pts_d], minimize_x=True, minimize_y=False)
    _scatter_panel(
        ax_d, pts_d, front_d,
        xlabel="S3 运动边界误差 B-EPE@3px (px, 越低越好) | Boundary EPE",
        ylabel="S3 细小前景召回率 Thin Recall (%, 越高越好)",
        title="D. 帧生成边缘锐度与细小前景 | S3 Boundary EPE vs. Thin Occluder Recall",
        ideal_box=(0.0, 50.0, 6.0, 50.0, "理想锐利帧生成区\nIdeal Sharp FG (<6px, >50%)"),
        y_floor=0.0,
        y_ceil=108.0,
    )

    # Build unified bilingual top legend
    legend_handles: List[Line2D] = []
    ordered_fams = [f for f in baselines.FAMILY_ORDER if f in present_families] + [
        f for f in present_families if f not in baselines.FAMILY_ORDER
    ]
    for fam in ordered_fams:
        col, mk, raw_tier = _family_style(fam)
        tier = _effective_visual_tier(raw_tier, has_v03, has_v04, has_v041, has_v050)
        if tier == "hollow":
            legend_handles.append(
                Line2D([0], [0], marker=mk, color="none", markerfacecolor="#0f141b", markeredgecolor=col,
                       markeredgewidth=1.55, markersize=6.8, alpha=0.80, label=fam)
            )
        elif tier == "semi":
            legend_handles.append(
                Line2D([0], [0], marker=mk, color="none", markerfacecolor=col, markeredgecolor="#cbd5e1",
                       markeredgewidth=0.85, markersize=7.8, alpha=0.58, label=fam)
            )
        elif tier == "focus":
            legend_handles.append(
                Line2D([0], [0], marker=mk, color="none", markerfacecolor=col, markeredgecolor="#ffffff",
                       markeredgewidth=1.25, markersize=9.2, label=fam)
            )
        else:
            legend_handles.append(
                Line2D([0], [0], marker=mk, color="none", markerfacecolor=col, markeredgecolor="#ffffff",
                       markersize=8.2, label=fam)
            )
    legend_handles.append(
        Line2D([0], [0], linestyle="--", color="#facc15", linewidth=2.0, marker="o",
               markerfacecolor="none", markeredgecolor="#facc15", markersize=8.0,
               label="帕累托前沿 | Pareto Frontier (★)")
    )
    if has_any_traj_arrow and traj_src_lbl and traj_dst_lbl:
        arr_c = "#00e5ff" if traj_dst_lbl in ("v0.3", "v0.4", "v0.4.1", "v0.5.0") else "#38bdf8"
        legend_handles.append(
            Line2D([0], [0], linestyle="-", color=arr_c,
                   linewidth=1.6, marker=">",
                   markerfacecolor=arr_c,
                   markeredgecolor=arr_c,
                   markersize=5.8,
                   label=f"{traj_src_lbl} → {traj_dst_lbl} 演进轨迹 | Trajectory")
        )
    if has_any_core_connector:
        legend_handles.append(
            Line2D([0], [0], linestyle="--", color="#94a3b8", linewidth=1.4, marker="o",
                   markerfacecolor="#0f141b", markeredgecolor="#cbd5e1", markersize=6.2,
                   label="○--● Core 核心耗时 → E2E 端到端")
        )

    gpu_tag = f"  |  GPU: {gpu_name}" if gpu_name else ""
    fig.suptitle(
        f"Project Laminar — 多家族光流帕累托前沿 | Multi-Family Optical Flow Pareto Frontier{gpu_tag}",
        color="#f8fafc", fontsize=14.0, fontweight="bold", y=0.988,
    )
    leg_ncol = min(len(legend_handles), 6 if len(legend_handles) >= 11 else 5)
    leg_rows = (len(legend_handles) + leg_ncol - 1) // max(leg_ncol, 1)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=leg_ncol,
        facecolor="#161d27",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=8.0 if leg_rows >= 3 else 8.3,
        framealpha=0.95,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    top_margin = 0.835 if leg_rows >= 3 else (0.860 if leg_rows == 2 else 0.885)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.055, top=top_margin, wspace=0.16, hspace=0.26)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Bilingual GPU Scaling Chart Generator (1080p / 1440p / 4K Latency & 1440p VRAM)
# ---------------------------------------------------------------------------

def build_gpu_scaling_chart(scorecard: Dict[str, Any], out_path: Path) -> Optional[Path]:
    """Generate bilingual `gpu_scaling.png`: 1080p / 1440p / 4K GPU P50 Latency (ms) & 1440p VRAM (MB)."""
    configure_bilingual_matplotlib()
    gpu_perf = scorecard.get("gpu_perf", {})
    if not gpu_perf:
        return None

    gpu_methods = _sort_methods_by_family(list(gpu_perf.keys()), scorecard)
    if not gpu_methods:
        return None

    gpu_name = ""
    for m in gpu_methods:
        for tdata in gpu_perf[m].values():
            if tdata.get("gpu_name"):
                gpu_name = str(tdata["gpu_name"])
                break
        if gpu_name:
            break

    n = len(gpu_methods)
    has_v050_gpu = any(
        _method_family(m, scorecard.get("methods", {}).get(m)).startswith("Laminar v0.5.0")
        for m in gpu_methods
    )
    has_v041_gpu = any(
        _method_family(m, scorecard.get("methods", {}).get(m)).startswith("Laminar v0.4.1")
        for m in gpu_methods
    )
    has_v04_gpu = any(
        _method_family(m, scorecard.get("methods", {}).get(m)).startswith("Laminar v0.4 (")
        for m in gpu_methods
    )
    has_v03_gpu = any(
        _method_family(m, scorecard.get("methods", {}).get(m)).startswith("Laminar v0.3")
        for m in gpu_methods
    )
    focus_prefix_gpu = "Laminar v0.5.0" if has_v050_gpu else ("Laminar v0.4.1" if has_v041_gpu else ("Laminar v0.4 (" if has_v04_gpu else "Laminar v0.3"))
    semi_prefix_gpu = (
        ("Laminar v0.4.1" if has_v041_gpu else ("Laminar v0.4 (" if has_v04_gpu else "Laminar v0.3"))
        if has_v050_gpu
        else (("Laminar v0.4 (" if has_v04_gpu else "Laminar v0.3") if has_v041_gpu else ("Laminar v0.3" if has_v04_gpu else "Laminar v0.2"))
    )

    def _is_hist_gpu_bar(m_id: str, fam: str) -> bool:
        if baselines.is_laminar_v01(m_id):
            return True
        if has_v050_gpu:
            return (
                fam.startswith("Laminar v0.2")
                or fam.startswith("Laminar v0.3")
                or (has_v041_gpu and fam.startswith("Laminar v0.4 ("))
            )
        return (
            ((has_v04_gpu or has_v041_gpu) and fam.startswith("Laminar v0.2"))
            or (has_v041_gpu and has_v04_gpu and fam.startswith("Laminar v0.3"))
        )
    fig_h = max(6.8, 0.44 * n + 2.8)
    fig, (ax_lat, ax_vram) = plt.subplots(
        1, 2, figsize=(17.0, fig_h), dpi=150, sharey=True,
        gridspec_kw={"width_ratios": [1.75, 1.0]},
    )
    fig.patch.set_facecolor("#0f141b")
    for ax in (ax_lat, ax_vram):
        ax.set_facecolor("#161d27")
        ax.grid(True, axis="x", linestyle=":", color="#334155", alpha=0.80)
        ax.tick_params(colors="#cbd5e1", labelsize=8.6)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    y_pos = np.arange(n, dtype=np.float64)
    bar_h = 0.25
    res_specs = [
        ("1080p", -bar_h, "#38bdf8", "1080p 端到端 P50"),
        ("1440p", 0.0, "#818cf8", "1440p 端到端 P50"),
        ("4K", +bar_h, "#f472b6", "4K 端到端 P50"),
    ]

    max_lat = 0.5
    has_core_markers = False

    for rlabel, y_off, col, leg_lbl in res_specs:
        vals: List[float] = []
        core_pts_x: List[float] = []
        core_pts_y: List[float] = []
        for idx, m in enumerate(gpu_methods):
            tdata = _get_gpu_res_timing(scorecard, m, rlabel)
            v = tdata.get("total_ms_p50")
            vf = float(v) if (v is not None and np.isfinite(v)) else 0.0
            vals.append(vf)
            if vf > max_lat:
                max_lat = vf
            c_ms = tdata.get("core_kernel_ms_p50")
            if c_ms is not None and np.isfinite(c_ms):
                core_pts_x.append(float(c_ms))
                core_pts_y.append(float(y_pos[idx] + y_off))
                has_core_markers = True

        bars = ax_lat.barh(
            y_pos + y_off, vals, height=bar_h * 0.90, color=col, alpha=0.92,
            edgecolor="#0f141b", linewidth=0.5, label=leg_lbl, zorder=3,
        )
        for idx, (bar, vf) in enumerate(zip(bars, vals)):
            m_id = gpu_methods[idx]
            fam = _method_family(m_id, scorecard.get("methods", {}).get(m_id))
            if _is_hist_gpu_bar(m_id, fam):
                bar.set_alpha(0.45)
                bar.set_hatch("///")
            elif (has_v050_gpu or has_v041_gpu or has_v04_gpu or has_v03_gpu) and fam.startswith(semi_prefix_gpu):
                bar.set_alpha(0.64)
                bar.set_hatch("..")
            elif fam.startswith(focus_prefix_gpu):
                bar.set_alpha(0.98)
                bar.set_edgecolor("#ffffff")
                bar.set_linewidth(0.55)
            if vf > 0.0:
                ax_lat.text(
                    vf + max_lat * 0.018, bar.get_y() + bar.get_height() * 0.5,
                    f"{vf:.2f}", va="center", ha="left",
                    color="#f8fafc" if fam.startswith(focus_prefix_gpu) else "#cbd5e1",
                    fontsize=7.3, fontweight="bold" if fam.startswith(focus_prefix_gpu) else "normal",
                )
        if core_pts_x:
            ax_lat.scatter(
                core_pts_x, core_pts_y,
                s=34, marker="D", facecolors="#fef08a", edgecolors="#0f141b", linewidths=0.7, zorder=5,
            )

    vram_vals: List[float] = []
    vram_cols: List[str] = []
    vram_res_used = "1440p"
    for m in gpu_methods:
        tdata = _get_gpu_res_timing(scorecard, m, "1440p")
        if not tdata:
            tdata = _get_gpu_res_timing(scorecard, m, "1080p")
            vram_res_used = "1080p"
        vv = tdata.get("vram_textures_mb")
        vram_vals.append(float(vv) if (vv is not None and np.isfinite(vv)) else 0.0)
        fam = _method_family(m, scorecard.get("methods", {}).get(m))
        vram_cols.append(_family_style(fam)[0])

    max_vram = max(max(vram_vals, default=10.0), 10.0)
    vbars = ax_vram.barh(
        y_pos, vram_vals, height=0.62, color=vram_cols, alpha=0.88,
        edgecolor="#ffffff", linewidth=0.5, zorder=3,
    )
    for idx, (bar, vv) in enumerate(zip(vbars, vram_vals)):
        m_id = gpu_methods[idx]
        fam = _method_family(m_id, scorecard.get("methods", {}).get(m_id))
        if _is_hist_gpu_bar(m_id, fam):
            bar.set_alpha(0.42)
            bar.set_hatch("///")
        elif (has_v050_gpu or has_v041_gpu or has_v04_gpu or has_v03_gpu) and fam.startswith(semi_prefix_gpu):
            bar.set_alpha(0.62)
            bar.set_hatch("..")
        elif fam.startswith(focus_prefix_gpu):
            bar.set_alpha(0.98)
            bar.set_linewidth(0.85)
        if vv > 0.0:
            ax_vram.text(
                vv + max_vram * 0.018, bar.get_y() + bar.get_height() * 0.5,
                f"{vv:.1f} MB", va="center", ha="left", color="#e2e8f0", fontsize=7.8, fontweight="bold",
            )

    prev_fam = None
    for idx, m in enumerate(gpu_methods):
        fam = _method_family(m, scorecard.get("methods", {}).get(m))
        if prev_fam is not None and fam != prev_fam:
            for ax in (ax_lat, ax_vram):
                ax.axhline(idx - 0.5, color="#475569", linestyle="-", linewidth=0.9, alpha=0.75, zorder=2)
        prev_fam = fam

    y_labels = [f"{_short_method_label(m)}  [{_method_family(m, scorecard.get('methods', {}).get(m))}]" for m in gpu_methods]
    ax_lat.set_yticks(y_pos)
    ax_lat.set_yticklabels(y_labels, color="#f1f5f9", fontsize=8.0 if n > 20 else 8.4, fontweight="bold")
    for tick_lbl, m_id in zip(ax_lat.get_yticklabels(), gpu_methods):
        fam = _method_family(m_id, scorecard.get("methods", {}).get(m_id))
        if fam.startswith(focus_prefix_gpu):
            tick_lbl.set_color("#67e8f9" if "DIS++" in fam else "#f0abfc")
        elif _is_hist_gpu_bar(m_id, fam):
            tick_lbl.set_color("#94a3b8")
    ax_lat.invert_yaxis()

    ax_lat.set_xlim(0.0, max_lat * 1.18)
    ax_vram.set_xlim(0.0, max_vram * 1.26)
    ax_lat.set_xlabel("GPU 帧耗时 P50 (ms, 越低越好) | GPU Frame Time P50 (ms)", color="#cbd5e1", fontsize=9.5)
    ax_vram.set_xlabel(f"{vram_res_used} 显存占用 (MB, 越低越好) | Allocated VRAM (MB)", color="#cbd5e1", fontsize=9.5)
    ax_lat.set_title("多分辨率 GPU 延迟扩展 | 1080p / 1440p / 4K E2E P50 ms", color="#f8fafc", fontsize=11.0, fontweight="bold", pad=8)
    ax_vram.set_title(f"{vram_res_used} 纹理与工作集显存 | Working-Set VRAM (MB)", color="#f8fafc", fontsize=11.0, fontweight="bold", pad=8)

    lat_handles, _ = ax_lat.get_legend_handles_labels()
    if has_core_markers:
        lat_handles.append(
            Line2D([0], [0], marker="D", color="none", markerfacecolor="#fef08a",
                   markeredgecolor="#0f141b", markersize=6.5, label="Core 核心耗时 (D3D12_OF_Core)")
        )
    if (has_v050_gpu or has_v041_gpu or has_v04_gpu or has_v03_gpu) and any(_method_family(m, scorecard.get("methods", {}).get(m)).startswith(semi_prefix_gpu) for m in gpu_methods):
        semi_disp = semi_prefix_gpu.replace(" (", "").strip()
        lat_handles.append(
            mpatches.Patch(facecolor="#64748b", edgecolor="#cbd5e1", hatch="..", alpha=0.65,
                           label=f"点纹 = {semi_disp} 参考")
        )
    if any(_is_hist_gpu_bar(m, _method_family(m, scorecard.get("methods", {}).get(m))) for m in gpu_methods):
        lat_handles.append(
            mpatches.Patch(facecolor="#64748b", edgecolor="#cbd5e1", hatch="///", alpha=0.50,
                           label="斜线 = 历史版本参考 (v0.1–v0.4)" if has_v050_gpu else ("斜线 = 历史版本参考 (v0.1–v0.3)" if has_v041_gpu else ("斜线 = Laminar v0.1/v0.2 参考" if has_v04_gpu else "斜线 = Laminar v0.1 参考")))
        )

    gpu_tag = f" ({gpu_name})" if gpu_name else ""
    fig.suptitle(
        f"GPU 分辨率延迟扩展与显存占用 | GPU Latency Scaling & VRAM Footprint{gpu_tag}",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.legend(
        handles=lat_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.948),
        ncol=min(len(lat_handles), 6),
        facecolor="#1e293b",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=8.1,
        framealpha=0.95,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.900])
    fig.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Bilingual Markdown Summary & Self-Contained Interactive HTML Report Builders
# ---------------------------------------------------------------------------

def _fmt(val: Optional[float], digits: int = 3, suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "-"
    return f"{val:.{digits}f}{suffix}"


def _compute_executive_takeaways(scorecard: Dict[str, Any]) -> Dict[str, Any]:
    """Compute concise executive highlights (best EPE, fastest GPU, best Game-Hard, version delta)."""
    methods = [m for m in scorecard.get("methods", {}) if m != "zero"]
    best_epe: Optional[Tuple[str, float]] = None
    best_stress: Optional[Tuple[str, float]] = None
    fastest_1080: Optional[Tuple[str, float]] = None

    for m in methods:
        mdata = scorecard["methods"][m]
        ov = mdata.get("overall", {})
        epe = ov.get("mean_epe")
        if epe is not None and np.isfinite(epe):
            if best_epe is None or float(epe) < best_epe[1]:
                best_epe = (m, float(epe))
        st = ov.get("game_hard_stress_score")
        if st is None:
            st = extract_method_stress_metrics(mdata).get("game_hard_stress_score")
        if st is not None and np.isfinite(st):
            if best_stress is None or float(st) < best_stress[1]:
                best_stress = (m, float(st))
        t1080 = _get_gpu_res_timing(scorecard, m, "1080p")
        lat = t1080.get("total_ms_p50")
        if lat is not None and np.isfinite(lat):
            if fastest_1080 is None or float(lat) < fastest_1080[1]:
                fastest_1080 = (m, float(lat))

    src_lbl, dst_lbl, pairs = find_version_trajectory_pairs(methods)
    v_deltas: List[Dict[str, Any]] = []
    for m_src, m_dst, variant in pairs:
        e1 = scorecard["methods"][m_src]["overall"].get("mean_epe")
        e2 = scorecard["methods"][m_dst]["overall"].get("mean_epe")
        s1 = scorecard["methods"][m_src]["overall"].get("game_hard_stress_score")
        s2 = scorecard["methods"][m_dst]["overall"].get("game_hard_stress_score")
        l1 = _get_gpu_res_timing(scorecard, m_src, "1080p").get("total_ms_p50")
        l2 = _get_gpu_res_timing(scorecard, m_dst, "1080p").get("total_ms_p50")
        v_deltas.append({
            "variant": variant,
            "src": m_src,
            "dst": m_dst,
            "epe_src": e1,
            "epe_dst": e2,
            "epe_delta": (float(e2) - float(e1)) if (e1 is not None and e2 is not None) else None,
            "stress_src": s1,
            "stress_dst": s2,
            "stress_delta": (float(s2) - float(s1)) if (s1 is not None and s2 is not None) else None,
            "lat_src": l1,
            "lat_dst": l2,
        })

    return {
        "best_epe": best_epe,
        "best_stress": best_stress,
        "fastest_1080": fastest_1080,
        "delta_src_label": src_lbl,
        "delta_dst_label": dst_lbl,
        "version_deltas": v_deltas,
        "v01_v02_deltas": v_deltas if (src_lbl == "v0.1" and dst_lbl == "v0.2") else [],
    }


def build_summary_markdown(scorecard: Dict[str, Any], out_path: Path) -> Path:
    methods = _sort_methods_by_family(list(scorecard["methods"].keys()), scorecard)
    epe_front, stress_front = _compute_report_pareto_sets(scorecard)
    s2_scd_flags = detect_s2_scd_zeroing_methods(scorecard)
    takeaways = _compute_executive_takeaways(scorecard)

    lines: List[str] = [
        "# Project Laminar — 多家族光流基准测试总报告 | Multi-Family Optical Flow Benchmark Summary",
        "",
        f"- **测试时间 | Timestamp (UTC)**: `{scorecard['timestamp_utc']}`",
        f"- **数据集路径 | Dataset**: `{scorecard['dataset_root']}`",
        f"- **参测方案 ({len(methods)}) | Methods**: {', '.join(f'`{m}`' for m in methods)}",
        "- **帕累托标记 | Pareto Markers**: `★` = 1080p 综合 Mean EPE vs 延迟帕累托最优 | `✦` = 游戏高难压力综合分 vs 延迟帕累托最优",
        "- **游戏高难压力综合分 | Game-Hard Stress Composite** (越低越好 / lower=better): 5 项归一化惩罚均值 (`S0 s40+/10`, `S1 HUD%/25`, `S2 ZM-FPR%/25`, `S3 B-EPE/10`, `1 - S3 Thin Recall`)。",
        "",
    ]

    # Executive Highlights
    lines.append("## 0. 核心结论速览 | Executive Highlights")
    lines.append("")
    if takeaways["best_epe"]:
        m, v = takeaways["best_epe"]
        lines.append(f"- **最高综合精度 | Best Overall Accuracy (Mean EPE)**: `{m}` (`{v:.3f} px`)")
    if takeaways["best_stress"]:
        m, v = takeaways["best_stress"]
        lines.append(f"- **最佳游戏高难鲁棒性 | Best Game-Hard Stress**: `{m}` (`{v:.3f}`)")
    if takeaways["fastest_1080"]:
        m, v = takeaways["fastest_1080"]
        lines.append(f"- **最快 1080p GPU 端到端 | Fastest 1080p GPU E2E**: `{m}` (`{v:.3f} ms`)")

    if takeaways["version_deltas"]:
        sl = takeaways["delta_src_label"] or "v0.2"
        dl = takeaways["delta_dst_label"] or "v0.3"
        lines.extend([
            "",
            f"### Laminar {sl} → {dl} 演进对比 | Version Delta Summary",
            "",
            f"| 变体 Variant | {sl} EPE | {dl} EPE | ΔEPE | {sl} Stress | {dl} Stress | ΔStress | {sl} 1080p ms | {dl} 1080p ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for d in takeaways["version_deltas"]:
            de = f"{d['epe_delta']:+.3f}" if d["epe_delta"] is not None else "-"
            ds = f"{d['stress_delta']:+.3f}" if d["stress_delta"] is not None else "-"
            lines.append(
                f"| `{d['variant']}` | {_fmt(d['epe_src'])} | {_fmt(d['epe_dst'])} | {de} | "
                f"{_fmt(d['stress_src'])} | {_fmt(d['stress_dst'])} | {ds} | "
                f"{_fmt(d['lat_src'])} | {_fmt(d['lat_dst'])} |"
            )

    if s2_scd_flags:
        flagged_desc = ", ".join(
            f"`{m}` (scd_rate={info['scd_rate']*100:.0f}%, ZM-FPR={info['zm_fpr_025']:.2f}%)"
            for m, info in s2_scd_flags.items()
        )
        lines.extend([
            "",
            "> **⚠️ 诚实指标说明 — S2 切镜误触发清零 | Honest Annotation — S2 False-Positive `scd=1` Zeroing**",
            f"> 检测到以下方案在 **S2 静止闪烁场景** 中以高比例误报切镜 (`scd_rate > 50%`) 且 `S2 ZM-FPR == 0.00%`：{flagged_desc}。",
            "> 其 `ZM-FPR = 0%` 并非真实的亚像素闪烁抑制，而是因高频亮度闪烁误触发切镜检测 (`scd=1`) 导致整帧光流被强制清零；在真实游戏消费端中，误触发切镜会引发帧生成掉帧/闪断与时域历史重置。",
            "> *English*: The flagged method(s) above exhibit `S2 scd_rate > 50%` with `S2 ZM-FPR == 0.00%`. Their zero false-motion rate is caused by false-positive scene-cut resets (`scd=1`, forcing zero MV output) rather than genuine shimmer suppression; in real production consumers, false scene cuts drop generated frames and reset temporal history.",
        ])

    lines.extend([
        "",
        "## 1. 多家族综合总表 | Unified Multi-Family Scorecard",
        "",
        "| 家族 Family | 方案 Method | Mean EPE | Fl-1px% | 高难综合 Game-Hard | S0 s40+ | S1 HUD% | S2 ZM-FPR% | S3 B-EPE | S3 Thin% | Warp PSNR | 1080p E2E ms | 1080p Core ms | 1440p E2E ms | 4K E2E ms | 1440p VRAM MB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for mname in methods:
        mdata = scorecard["methods"][mname]
        ov = mdata["overall"]
        fam = _method_family(mname, mdata)
        sm = extract_method_stress_metrics(mdata)
        stress = ov.get("game_hard_stress_score")
        if stress is None:
            stress = sm.get("game_hard_stress_score")

        t1080 = _get_gpu_res_timing(scorecard, mname, "1080p")
        t1440 = _get_gpu_res_timing(scorecard, mname, "1440p")
        t4k = _get_gpu_res_timing(scorecard, mname, "4K")

        badges = ""
        if mname in epe_front:
            badges += " ★"
        if mname in stress_front:
            badges += " ✦"

        e2e_1080 = t1080.get("total_ms_p50")
        core_1080 = t1080.get("core_kernel_ms_p50")
        e2e_1440 = t1440.get("total_ms_p50")
        e2e_4k = t4k.get("total_ms_p50")
        vram_1440 = t1440.get("vram_textures_mb", t1080.get("vram_textures_mb"))

        zm_str = _fmt(sm.get("s2_zm_fpr_025"), 2)
        if mname in s2_scd_flags:
            zm_str += " ⚠️(SCD=1)"

        lines.append(
            f"| {fam} | `{mname}`{badges} | {_fmt(ov.get('mean_epe'))} | {_fmt(ov.get('mean_fl_1px_pct'), 2)} | "
            f"{_fmt(stress, 3)} | {_fmt(sm.get('s0_s40_plus'), 2)} | {_fmt(sm.get('s1_hud_leak_pct'), 2)} | "
            f"{zm_str} | {_fmt(sm.get('s3_boundary_epe_3px'), 2)} | "
            f"{_fmt(sm.get('s3_thin_recall_pct'), 1)} | {_fmt(ov.get('mean_warp_psnr'), 2)} | "
            f"{_fmt(e2e_1080, 3)} | {_fmt(core_1080, 3)} | {_fmt(e2e_1440, 3)} | "
            f"{_fmt(e2e_4k, 3)} | {_fmt(vram_1440, 1)} |"
        )

    lines.extend(["", "## 2. 分场景详细指标 | Per-Suite EPE / Fl-1px / Stress Breakdown", ""])
    suites = scorecard["suites"]
    for sname in suites:
        zh_t, en_t = _suite_bilingual(sname)
        lines.append(f"### `{sname}` — {zh_t} | {en_t}")
        lines.append("")
        if "S1" in sname:
            lines.append("| 方案 Method | EPE | Fl-1px% | B-EPE@3px | HUD Leak>0.25% | HUD Mean EPE | BG Halo EPE (8px) | UI Mask IoU | Warp PSNR |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for mname in methods:
                s = scorecard["methods"][mname]["suites"].get(sname, {})
                lines.append(
                    f"| `{mname}` | {_fmt(s.get('epe_mean'))} | {_fmt(s.get('fl_1px_pct'), 2)} | "
                    f"{_fmt(s.get('boundary_epe_3px'))} | {_fmt(s.get('hud_leakage_pct'), 2)} | "
                    f"{_fmt(s.get('hud_mean_epe'))} | {_fmt(s.get('bg_drag_halo_epe'))} | "
                    f"{_fmt(s.get('ui_mask_iou'))} | {_fmt(s.get('masked_warp_psnr'), 2)} |"
                )
        elif "S2" in sname:
            lines.append("| 方案 Method | ZM-FPR >0.1% | ZM-FPR >0.25% | ZM-FPR >0.5% | ZM-FPR >1.0% | Static Mean Drift | TFJ | SCD Rate% | Warp PSNR |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for mname in methods:
                s = scorecard["methods"][mname]["suites"].get(sname, {})
                scd_r = s.get("scd_rate")
                if scd_r is None and mname in s2_scd_flags:
                    scd_r = s2_scd_flags[mname]["scd_rate"]
                zm025 = _fmt(s.get("zm_fpr_025"), 2) + (" ⚠️" if mname in s2_scd_flags else "")
                scd_str = f"{scd_r * 100.0:.1f}%" if (scd_r is not None and np.isfinite(scd_r)) else "-"
                lines.append(
                    f"| `{mname}` | {_fmt(s.get('zm_fpr_01'), 2)} | {zm025} | "
                    f"{_fmt(s.get('zm_fpr_05'), 2)} | {_fmt(s.get('zm_fpr_10'), 2)} | "
                    f"{_fmt(s.get('static_mean_drift'), 4)} | {_fmt(s.get('tfj'), 4)} | {scd_str} | {_fmt(s.get('masked_warp_psnr'), 2)} |"
                )
        elif "S3" in sname:
            lines.append("| 方案 Method | EPE | Fl-1px% | B-EPE@3px | Thin Recall | Disocc IoU | Occ F1 | Conf Corr | Warp PSNR |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for mname in methods:
                s = scorecard["methods"][mname]["suites"].get(sname, {})
                lines.append(
                    f"| `{mname}` | {_fmt(s.get('epe_mean'))} | {_fmt(s.get('fl_1px_pct'), 2)} | "
                    f"{_fmt(s.get('boundary_epe_3px'))} | {_fmt(s.get('thin_occluder_recall'))} | "
                    f"{_fmt(s.get('disocc_iou'))} | {_fmt(s.get('occlusion_f1'))} | "
                    f"{_fmt(s.get('confidence_calibration_corr'))} | {_fmt(s.get('masked_warp_psnr'), 2)} |"
                )
        elif "S4" in sname:
            lines.append("| 方案 Method | EPE | Flat EPE | Dup Zero-Lock% | Cadence Rec EPE | Post-Cut EPE | SCD Acc | Warp PSNR |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for mname in methods:
                s = scorecard["methods"][mname]["suites"].get(sname, {})
                lines.append(
                    f"| `{mname}` | {_fmt(s.get('epe_mean'))} | {_fmt(s.get('flat_region_epe'))} | "
                    f"{_fmt(s.get('dup_zero_lock_pct'), 2)} | {_fmt(s.get('cadence_recovery_epe'))} | "
                    f"{_fmt(s.get('scenecut_reset_epe'))} | {_fmt(s.get('scenecut_scd_accuracy'))} | "
                    f"{_fmt(s.get('masked_warp_psnr'), 2)} |"
                )
        else:
            lines.append("| 方案 Method | EPE | Fl-1px% | Fl-3px% | s0 | s0_2 | s2_10 | s10_40 | s40+ | B-EPE@3px | Warp PSNR |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for mname in methods:
                s = scorecard["methods"][mname]["suites"].get(sname, {})
                sb = s.get("speed_buckets", {})
                lines.append(
                    f"| `{mname}` | {_fmt(s.get('epe_mean'))} | {_fmt(s.get('fl_1px_pct'), 2)} | {_fmt(s.get('fl_3px_pct'), 2)} | "
                    f"{_fmt(sb.get('s0'))} | {_fmt(sb.get('s0_2'))} | {_fmt(sb.get('s2_10'))} | {_fmt(sb.get('s10_40'))} | "
                    f"{_fmt(sb.get('s40_plus'))} | {_fmt(s.get('boundary_epe_3px'))} | {_fmt(s.get('masked_warp_psnr'), 2)} |"
                )
        lines.append("")

    if scorecard.get("gpu_perf"):
        lines.extend([
            "## 3. GPU 分辨率性能矩阵 | GPU Resolution Matrix (`--bench`, E2E vs. Core Kernel)",
            "",
            "| 家族 Family | 方案 Method | GPU | 分辨率 Resolution | E2E Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | Core Kernel P50 (ms) | VRAM (MB) |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ])
        gpu_methods = _sort_methods_by_family(list(scorecard["gpu_perf"].keys()), scorecard)
        for mname in gpu_methods:
            fam = _method_family(mname, scorecard["methods"].get(mname))
            res_map = scorecard["gpu_perf"][mname]
            for rlabel, raw_tdata in res_map.items():
                tdata = baselines.normalize_gpu_timing(raw_tdata) if raw_tdata else {}
                lines.append(
                    f"| {fam} | `{mname}` | {tdata.get('gpu_name', '-')} | {rlabel} ({tdata.get('width')}x{tdata.get('height')}) | "
                    f"{_fmt(tdata.get('total_ms_mean'), 3)} | {_fmt(tdata.get('total_ms_p50'), 3)} | "
                    f"{_fmt(tdata.get('total_ms_p95'), 3)} | {_fmt(tdata.get('core_kernel_ms_p50'), 3)} | "
                    f"{_fmt(tdata.get('vram_textures_mb'), 2)} |"
                )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _img_to_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _bi(zh: str, en: str, sep: str = " / ") -> str:
    """Render bilingual inline spans controllable by top-right 双语/中文/EN JS toggle."""
    return (
        f"<span class='zh'>{html.escape(zh)}</span>"
        f"<span class='bi-sep'>{html.escape(sep)}</span>"
        f"<span class='en'>{html.escape(en)}</span>"
    )


def build_html_report(
    scorecard: Dict[str, Any],
    pareto_path: Path,
    visual_paths: Dict[str, Path],
    out_path: Path,
    gpu_scaling_path: Optional[Path] = None,
) -> Path:
    """Build a self-contained bilingual interactive HTML report with 双语/中文/EN toggle & sortable tables."""
    methods = _sort_methods_by_family(list(scorecard["methods"].keys()), scorecard)
    suites = scorecard["suites"]
    epe_front, stress_front = _compute_report_pareto_sets(scorecard)
    s2_scd_flags = detect_s2_scd_zeroing_methods(scorecard)
    takeaways = _compute_executive_takeaways(scorecard)

    def _cell_class(vals: List[Optional[float]], cur: Optional[float], lower_better: bool = True) -> str:
        valid = [v for v in vals if v is not None and np.isfinite(v)]
        if cur is None or not np.isfinite(cur) or len(valid) < 2:
            return ""
        best = min(valid) if lower_better else max(valid)
        worst = max(valid) if lower_better else min(valid)
        if abs(best - worst) < 1e-9:
            return ""
        if abs(cur - best) <= 1e-6:
            return "best"
        if abs(cur - worst) <= 1e-6:
            return "worst"
        return ""

    has_v04_html = any(_method_family(m, scorecard["methods"].get(m)).startswith("Laminar v0.4") for m in methods)
    has_v03_html = any(_method_family(m, scorecard["methods"].get(m)).startswith("Laminar v0.3") for m in methods)
    focus_prefix_html = "Laminar v0.4" if has_v04_html else "Laminar v0.3"

    def _fam_badge(mname: str) -> str:
        fam = _method_family(mname, scorecard["methods"].get(mname))
        col, _, raw_tier = _family_style(fam)
        tier = _effective_visual_tier(raw_tier, has_v03_html, has_v04_html)
        if tier == "hollow":
            bg, dash, extra = "transparent", "dashed", "opacity:0.78;"
        elif tier == "semi":
            bg, dash, extra = "rgba(255,255,255,0.02)", "solid", "opacity:0.78;"
        elif tier == "focus":
            bg, dash, extra = "rgba(0,229,255,0.12)" if "DIS++" in fam else "rgba(232,121,249,0.13)", "solid", "font-weight:700;"
        else:
            bg, dash, extra = "rgba(255,255,255,0.03)", "solid", ""
        zh_fam = baselines.get_family_label_zh(fam)
        inner = html.escape(fam) if zh_fam == fam else _bi(zh_fam, fam)
        return f"<span class='fam-badge' style='border:1px {dash} {col};color:{col};background:{bg};{extra}'>{inner}</span>"

    # Executive KPI Cards
    kpi_cards: List[str] = []
    if takeaways["best_epe"]:
        m, v = takeaways["best_epe"]
        kpi_cards.append(
            f"<div class='kpi-card'><div class='kpi-lbl'>{_bi('最高综合精度 (Mean EPE)', 'Best Overall Accuracy')}</div>"
            f"<div class='kpi-val'>{v:.3f} px</div><div class='kpi-sub'>{html.escape(m)}</div></div>"
        )
    if takeaways["fastest_1080"]:
        m, v = takeaways["fastest_1080"]
        kpi_cards.append(
            f"<div class='kpi-card'><div class='kpi-lbl'>{_bi('最快 1080p GPU 端到端', 'Fastest 1080p GPU E2E')}</div>"
            f"<div class='kpi-val'>{v:.3f} ms</div><div class='kpi-sub'>{html.escape(m)}</div></div>"
        )
    if takeaways["best_stress"]:
        m, v = takeaways["best_stress"]
        kpi_cards.append(
            f"<div class='kpi-card'><div class='kpi-lbl'>{_bi('最佳游戏高难鲁棒性', 'Best Game-Hard Stress')}</div>"
            f"<div class='kpi-val'>{v:.3f}</div><div class='kpi-sub'>{html.escape(m)}</div></div>"
        )
    if takeaways["version_deltas"]:
        sl = takeaways["delta_src_label"] or "v0.2"
        dl = takeaways["delta_dst_label"] or "v0.3"
        epe_impr = [
            (d["epe_src"] - d["epe_dst"]) / max(d["epe_src"], 1e-6) * 100.0
            for d in takeaways["version_deltas"]
            if d["epe_src"] is not None and d["epe_dst"] is not None
        ]
        avg_gain = float(np.mean(epe_impr)) if epe_impr else 0.0
        n_pairs = len(takeaways["version_deltas"])
        kpi_cards.append(
            f"<div class='kpi-card kpi-accent'><div class='kpi-lbl'>{_bi(f'Laminar {sl} → {dl} 平均 EPE 降幅', f'Laminar {sl} → {dl} Avg EPE Gain')}</div>"
            f"<div class='kpi-val'>{avg_gain:+.1f}%</div>"
            f"<div class='kpi-sub'>{_bi(f'已配对 {n_pairs} 组变体', f'{n_pairs} paired variants')}</div></div>"
        )
    kpi_html = f"<div class='kpi-grid'>{''.join(kpi_cards)}</div>" if kpi_cards else ""

    # S2 SCD=1 honest warning banner
    scd_banner_html = ""
    if s2_scd_flags:
        items_str = ", ".join(
            f"<code>{html.escape(m)}</code> (scd_rate={info['scd_rate']*100:.0f}%, ZM-FPR={info['zm_fpr_025']:.2f}%)"
            for m, info in s2_scd_flags.items()
        )
        scd_banner_html = (
            "<div class='warn-banner'>"
            f"<div class='warn-title'>⚠️ {_bi('诚实指标警示：S2 静止闪烁切镜误触发清零 (scd=1)', 'Honest Metric Annotation: S2 False-Positive Scene-Cut Zeroing (scd=1)')}</div>"
            f"<div class='warn-body'><span class='zh'>检测到 {items_str} 在 S2 静止闪烁套件中误触发切镜 (<code>scd_rate &gt; 50%</code>) 导致整帧光流被强制清零 (<code>ZM-FPR = 0.00%</code>)。这并非真实抗闪烁能力，真实消费端会因此发生帧生成掉帧或历史重置。</span>"
            f"<span class='bi-sep'><br/></span>"
            f"<span class='en'>Detected {items_str} triggering false-positive scene cuts (<code>scd_rate &gt; 50%</code>) on static S2 shimmer frames, zeroing the entire MV field (<code>ZM-FPR = 0.00%</code>). This is not genuine shimmer suppression and causes frame-gen drops / temporal resets in production consumers.</span></div>"
            "</div>"
        )

    # Precompute unified row dicts
    unified_data: Dict[str, Dict[str, Optional[float]]] = {}
    for m in methods:
        mdata = scorecard["methods"][m]
        ov = mdata["overall"]
        sm = extract_method_stress_metrics(mdata)
        t1080 = _get_gpu_res_timing(scorecard, m, "1080p")
        t1440 = _get_gpu_res_timing(scorecard, m, "1440p")
        t4k = _get_gpu_res_timing(scorecard, m, "4K")
        unified_data[m] = {
            "mean_epe": ov.get("mean_epe"),
            "mean_fl_1px_pct": ov.get("mean_fl_1px_pct"),
            "game_hard_stress_score": ov.get("game_hard_stress_score") if ov.get("game_hard_stress_score") is not None else sm.get("game_hard_stress_score"),
            "s0_s40_plus": sm.get("s0_s40_plus"),
            "s1_hud_leak_pct": sm.get("s1_hud_leak_pct"),
            "s2_zm_fpr_025": sm.get("s2_zm_fpr_025"),
            "s3_boundary_epe_3px": sm.get("s3_boundary_epe_3px"),
            "s3_thin_recall_pct": sm.get("s3_thin_recall_pct"),
            "mean_warp_psnr": ov.get("mean_warp_psnr"),
            "gpu_1080_e2e": t1080.get("total_ms_p50"),
            "gpu_1080_core": t1080.get("core_kernel_ms_p50"),
            "gpu_1440_e2e": t1440.get("total_ms_p50"),
            "gpu_4k_e2e": t4k.get("total_ms_p50"),
            "vram_1440": t1440.get("vram_textures_mb", t1080.get("vram_textures_mb")),
        }

    ov_cols = [
        ("mean_epe", "平均误差", "Mean EPE", True, 3),
        ("mean_fl_1px_pct", "坏点率", "Fl-1px%", True, 2),
        ("game_hard_stress_score", "高难综合", "Game-Hard", True, 3),
        ("s0_s40_plus", "极速区", "S0 s40+", True, 2),
        ("s1_hud_leak_pct", "HUD泄漏", "S1 HUD%", True, 2),
        ("s2_zm_fpr_025", "闪烁误动", "S2 ZM-FPR%", True, 2),
        ("s3_boundary_epe_3px", "边界误差", "S3 B-EPE", True, 2),
        ("s3_thin_recall_pct", "细前景召回", "S3 Thin%", False, 1),
        ("mean_warp_psnr", "重投影", "Warp PSNR", False, 2),
        ("gpu_1080_e2e", "1080p E2E", "1080p ms", True, 3),
        ("gpu_1080_core", "1080p Core", "Core ms", True, 3),
        ("gpu_1440_e2e", "1440p E2E", "1440p ms", True, 3),
        ("gpu_4k_e2e", "4K E2E", "4K ms", True, 3),
        ("vram_1440", "1440p 显存", "VRAM MB", True, 1),
    ]
    ov_head = "".join(
        f"<th class='sortable' data-type='num'><span class='zh'>{html.escape(zh)}</span><span class='bi-sep'><br/></span><span class='en'>{html.escape(en)}</span></th>"
        for _, zh, en, _, _ in ov_cols
    )

    ov_rows: List[str] = []
    prev_fam = None
    for m in methods:
        fam = _method_family(m, scorecard["methods"].get(m))
        row_classes: List[str] = []
        if prev_fam is not None and fam != prev_fam:
            row_classes.append("fam-sep")
        if fam.startswith(focus_prefix_html):
            row_classes.append("row-v03")
        row_cls = " ".join(row_classes)
        prev_fam = fam
        p_badges = ""
        if m in epe_front:
            p_badges += " <span class='star-epe' title='Pareto-optimal: 1080p Mean EPE vs Latency'>★</span>"
        if m in stress_front:
            p_badges += " <span class='star-stress' title='Pareto-optimal: Game-Hard Stress vs Latency'>✦</span>"
        tds = [
            f"<td>{_fam_badge(m)}</td>",
            f"<td class='mname'>{html.escape(m)}{p_badges}</td>",
        ]
        for key, _, _, lb, dig in ov_cols:
            all_v = [
                unified_data[mm].get(key)
                for mm in methods
                if (mm != "zero" or key in ("mean_epe", "mean_fl_1px_pct", "game_hard_stress_score"))
                and not (key == "s2_zm_fpr_025" and mm in s2_scd_flags)
            ]
            cur = unified_data[m].get(key)
            if key == "s2_zm_fpr_025" and m in s2_scd_flags:
                cls = "warn-cell"
                val_html = (
                    f"{_fmt(cur, dig)} <span class='scd-pill' title='False-positive scene-cut zeroing (scd_rate="
                    f"{s2_scd_flags[m]['scd_rate']*100:.0f}%)'>⚠ SCD=1</span>"
                )
            else:
                cls = _cell_class(all_v, cur, lower_better=lb)
                val_html = _fmt(cur, dig)
            data_val = "" if (cur is None or not np.isfinite(cur)) else f" data-val='{float(cur):.6f}'"
            tds.append(f"<td class='{cls}'{data_val}>{val_html}</td>")
        ov_rows.append(f"<tr class='{row_cls}'>" + "".join(tds) + "</tr>")

    strip_methods = scorecard.get("strip_methods")
    strip_note_html = ""
    if isinstance(strip_methods, list) and len(strip_methods) < len(methods):
        sm_list = ", ".join(html.escape(_short_method_label(sm)) for sm in strip_methods)
        strip_note_html = (
            f"<p class='strip-note'>{_bi(f'视觉对比条展示 {len(strip_methods)} 个代表档位以保持清晰度（全部 {len(methods)} 项均在表格与 scorecard.json 完整收录）', f'Visual strips show {len(strip_methods)} representative tiers for clarity (all {len(methods)} methods are reported in full in every table & scorecard.json)')}: {sm_list}</p>"
        )

    suite_sections: List[str] = []
    for sname in suites:
        zh_st, en_st = _suite_bilingual(sname)
        if "S1" in sname:
            cols = [
                ("epe_mean", "EPE", True, 3),
                ("fl_1px_pct", "Fl-1px%", True, 2),
                ("boundary_epe_3px", "B-EPE@3px", True, 3),
                ("hud_leakage_pct", "HUD Leak>0.25%", True, 2),
                ("hud_mean_epe", "HUD EPE", True, 3),
                ("bg_drag_halo_epe", "BG Halo EPE", True, 3),
                ("ui_mask_iou", "UI IoU", False, 3),
                ("masked_warp_psnr", "Warp PSNR", False, 2),
            ]
        elif "S2" in sname:
            cols = [
                ("zm_fpr_01", "ZM-FPR>0.1%", True, 2),
                ("zm_fpr_025", "ZM-FPR>0.25%", True, 2),
                ("zm_fpr_05", "ZM-FPR>0.5%", True, 2),
                ("zm_fpr_10", "ZM-FPR>1.0%", True, 2),
                ("static_mean_drift", "Mean Drift", True, 4),
                ("tfj", "TFJ", True, 4),
                ("scd_rate", "SCD Rate", True, 2),
                ("masked_warp_psnr", "Warp PSNR", False, 2),
            ]
        elif "S3" in sname:
            cols = [
                ("epe_mean", "EPE", True, 3),
                ("fl_1px_pct", "Fl-1px%", True, 2),
                ("boundary_epe_3px", "B-EPE@3px", True, 3),
                ("thin_occluder_recall", "Thin Recall", False, 3),
                ("disocc_iou", "Disocc IoU", False, 3),
                ("occlusion_f1", "Occ F1", False, 3),
                ("confidence_calibration_corr", "Conf Corr", False, 3),
                ("masked_warp_psnr", "Warp PSNR", False, 2),
            ]
        elif "S4" in sname:
            cols = [
                ("epe_mean", "EPE", True, 3),
                ("flat_region_epe", "Flat EPE", True, 3),
                ("dup_zero_lock_pct", "Dup Zero-Lock%", False, 2),
                ("cadence_recovery_epe", "Cadence Rec EPE", True, 3),
                ("scenecut_reset_epe", "Post-Cut EPE", True, 3),
                ("scenecut_scd_accuracy", "SCD Acc", False, 3),
                ("masked_warp_psnr", "Warp PSNR", False, 2),
            ]
        else:
            cols = [
                ("epe_mean", "EPE", True, 3),
                ("fl_1px_pct", "Fl-1px%", True, 2),
                ("fl_3px_pct", "Fl-3px%", True, 2),
                ("boundary_epe_3px", "B-EPE@3px", True, 3),
                ("masked_warp_psnr", "Warp PSNR", False, 2),
                ("fb_consistency_epe", "FB EPE", True, 3),
            ]

        thead = "".join(f"<th class='sortable' data-type='num'>{html.escape(lbl)}</th>" for _, lbl, _, _ in cols)
        rows_html = []
        for m in methods:
            sdata = scorecard["methods"][m]["suites"].get(sname, {})
            tds = [f"<td>{_fam_badge(m)}</td>", f"<td class='mname'>{html.escape(m)}</td>"]
            for key, _, lb, dig in cols:
                all_v = [scorecard["methods"][mm]["suites"].get(sname, {}).get(key) for mm in methods]
                cur = sdata.get(key)
                if key == "scd_rate" and cur is None and m in s2_scd_flags:
                    cur = s2_scd_flags[m]["scd_rate"]
                if "S2" in sname and key == "zm_fpr_025" and m in s2_scd_flags:
                    cls = "warn-cell"
                    val_txt = f"{_fmt(cur, dig)} <span class='scd-pill'>⚠ SCD=1</span>"
                else:
                    cls = _cell_class(all_v, cur, lower_better=lb)
                    val_txt = _fmt(cur, dig)
                data_val = "" if (cur is None or not np.isfinite(cur)) else f" data-val='{float(cur):.6f}'"
                tds.append(f"<td class='{cls}'{data_val}>{val_txt}</td>")
            rows_html.append("<tr>" + "".join(tds) + "</tr>")

        vis_html = ""
        if sname in visual_paths and visual_paths[sname].exists():
            uri = _img_to_data_uri(visual_paths[sname])
            vis_html = f"<div class='strip-wrap'><img class='strip' src='{uri}' alt='{html.escape(sname)} visual diff'/></div>"

        suite_sections.append(
            f"<section class='card'>"
            f"<h3>{_bi(zh_st, en_st)} <span class='suite-code'>({html.escape(sname)})</span></h3>"
            f"<div class='tbl-wrap'><table class='data-table'><thead><tr>"
            f"<th class='sortable' data-type='str'>{_bi('家族', 'Family')}</th>"
            f"<th class='sortable' data-type='str'>{_bi('方案', 'Method')}</th>"
            f"{thead}</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
            f"{vis_html}"
            f"</section>"
        )

    sb_rows = []
    for m in methods:
        sb = scorecard["methods"][m]["overall"].get("speed_buckets", {})
        tds = [f"<td>{_fam_badge(m)}</td>", f"<td class='mname'>{html.escape(m)}</td>"]
        for bk in ("s0", "s0_2", "s2_10", "s10_40", "s40_plus"):
            all_v = [scorecard["methods"][mm]["overall"].get("speed_buckets", {}).get(bk) for mm in methods]
            cur = sb.get(bk)
            cls = _cell_class(all_v, cur, lower_better=True)
            data_val = "" if (cur is None or not np.isfinite(cur)) else f" data-val='{float(cur):.6f}'"
            tds.append(f"<td class='{cls}'{data_val}>{_fmt(cur, 3)}</td>")
        sb_rows.append("<tr>" + "".join(tds) + "</tr>")

    gpu_html = ""
    if scorecard.get("gpu_perf"):
        g_rows = []
        gpu_methods = _sort_methods_by_family(list(scorecard["gpu_perf"].keys()), scorecard)
        for mname in gpu_methods:
            rmap = scorecard["gpu_perf"][mname]
            for rlabel, raw_tdata in rmap.items():
                tdata = baselines.normalize_gpu_timing(raw_tdata) if raw_tdata else {}
                passes = ", ".join(
                    f"{p['name']}: {p.get('ms_p50', p.get('ms_mean', 0)):.2f}ms"
                    for p in tdata.get("passes", [])
                )
                g_rows.append(
                    f"<tr><td>{_fam_badge(mname)}</td>"
                    f"<td class='mname'>{html.escape(mname)}</td>"
                    f"<td>{html.escape(str(tdata.get('gpu_name', '-')))}</td>"
                    f"<td>{html.escape(rlabel)} ({tdata.get('width')}x{tdata.get('height')})</td>"
                    f"<td data-val='{tdata.get('total_ms_mean', '')}'>{_fmt(tdata.get('total_ms_mean'), 3)}</td>"
                    f"<td data-val='{tdata.get('total_ms_p50', '')}'>{_fmt(tdata.get('total_ms_p50'), 3)}</td>"
                    f"<td data-val='{tdata.get('total_ms_p95', '')}'>{_fmt(tdata.get('total_ms_p95'), 3)}</td>"
                    f"<td class='core-col' data-val='{tdata.get('core_kernel_ms_p50', '')}'>{_fmt(tdata.get('core_kernel_ms_p50'), 3)}</td>"
                    f"<td data-val='{tdata.get('vram_textures_mb', '')}'>{_fmt(tdata.get('vram_textures_mb'), 2)}</td>"
                    f"<td class='passes'>{html.escape(passes or '-')}</td></tr>"
                )
        scaling_img_html = ""
        if gpu_scaling_path is not None and gpu_scaling_path.exists():
            scaling_uri = _img_to_data_uri(gpu_scaling_path)
            scaling_img_html = (
                f"<div class='chart-wrap'><img class='chart' src='{scaling_uri}' "
                f"alt='GPU 1080p/1440p/4K Latency Scaling and VRAM'/></div>"
            )
        gpu_html = (
            f"<section class='card'><h2>{_bi('GPU 性能、核心耗时与显存扩展矩阵', 'GPU Performance, Core Kernel & VRAM Scaling Matrix')}</h2>"
            f"{scaling_img_html}"
            "<div class='tbl-wrap'><table class='data-table'><thead><tr>"
            f"<th class='sortable' data-type='str'>{_bi('家族', 'Family')}</th>"
            f"<th class='sortable' data-type='str'>{_bi('方案', 'Method')}</th>"
            "<th>GPU</th>"
            f"<th class='sortable' data-type='str'>{_bi('分辨率', 'Resolution')}</th>"
            "<th class='sortable' data-type='num'>E2E Mean ms</th>"
            "<th class='sortable' data-type='num'>E2E P50 ms</th>"
            "<th class='sortable' data-type='num'>E2E P95 ms</th>"
            "<th class='sortable' data-type='num'>Core Kernel ms</th>"
            "<th class='sortable' data-type='num'>VRAM MB</th>"
            f"<th>{_bi('子 Pass 拆分', 'Pass Breakdown')}</th></tr></thead>"
            f"<tbody>{''.join(g_rows)}</tbody></table></div></section>"
        )

    pareto_uri = _img_to_data_uri(pareto_path) if pareto_path.exists() else ""

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Project Laminar — 多家族光流基准测试报告 | Multi-Family Optical Flow Report</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:"Microsoft YaHei","PingFang SC",Inter,"Segoe UI",system-ui,sans-serif; line-height:1.48; }}
  body.lang-zh .en, body.lang-zh .bi-sep {{ display:none !important; }}
  body.lang-en .zh, body.lang-en .bi-sep {{ display:none !important; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; margin-bottom:14px; }}
  .lang-switch {{ display:inline-flex; background:#161b22; border:1px solid var(--border); border-radius:8px; overflow:hidden; flex-shrink:0; }}
  .lang-btn {{ background:transparent; color:#94a3b8; border:none; padding:7px 14px; font-size:13px; font-weight:600; cursor:pointer; transition:all 0.15s; }}
  .lang-btn:hover {{ color:#f8fafc; background:#1f2937; }}
  .lang-btn.active {{ background:#0284c7; color:#ffffff; }}
  h1 {{ margin:0 0 6px 0; font-size:23px; color:#f8fafc; }}
  h2 {{ margin:0 0 12px 0; font-size:18px; color:var(--accent); }}
  h3 {{ margin:0 0 10px 0; font-size:16px; color:#7dd3fc; }}
  .suite-code {{ font-family:Consolas,monospace; font-size:13px; color:#94a3b8; font-weight:400; }}
  .meta {{ color:var(--muted); font-size:13px; margin-bottom:16px; }}
  .legend-note {{ color:var(--muted); font-size:12.5px; margin:0 0 12px 0; }}
  .strip-note {{ color:#94a3b8; font-size:13px; margin:-4px 0 14px 0; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin-bottom:18px; }}
  .kpi-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi-card.kpi-accent {{ border-color:#0284c7; background:linear-gradient(135deg,#161b22 0%,#0f2336 100%); }}
  .kpi-lbl {{ color:#94a3b8; font-size:12px; font-weight:600; margin-bottom:4px; }}
  .kpi-val {{ font-size:24px; font-weight:700; color:#f8fafc; }}
  .kpi-sub {{ color:#7dd3fc; font-size:12px; font-family:Consolas,monospace; margin-top:3px; }}
  .warn-banner {{ background:rgba(245,158,11,0.12); border:1px solid #f59e0b; border-radius:10px; padding:14px 16px; margin-bottom:18px; }}
  .warn-title {{ color:#fbbf24; font-weight:700; font-size:14px; margin-bottom:6px; }}
  .warn-body {{ color:#fde68a; font-size:13px; }}
  .warn-cell {{ background:rgba(245,158,11,0.16); color:#fde68a; font-weight:600; }}
  .scd-pill {{ display:inline-block; padding:1px 5px; border-radius:4px; background:#92400e; color:#fef3c7; font-size:10px; font-weight:700; margin-left:4px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:18px; }}
  .tbl-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-bottom:10px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid #21262d; text-align:right; white-space:nowrap; }}
  th {{ background:#1c232d; color:#cbd5e1; font-weight:600; user-select:none; }}
  th.sortable {{ cursor:pointer; }}
  th.sortable:hover {{ background:#263242; color:#ffffff; }}
  th.sort-asc::after {{ content:" ▲"; color:#38bdf8; font-size:10px; }}
  th.sort-desc::after {{ content:" ▼"; color:#38bdf8; font-size:10px; }}
  th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2) {{ text-align:left; }}
  tr.fam-sep td {{ border-top:2px solid #334155; }}
  tr.row-v03 {{ background:rgba(0,229,255,0.045); }}
  .mname {{ font-family:Consolas,monospace; font-weight:600; color:#f1f5f9; }}
  .fam-badge {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:11px; font-weight:600; }}
  .star-epe {{ color:#facc15; font-size:14px; font-weight:700; }}
  .star-stress {{ color:#38bdf8; font-size:13px; font-weight:700; }}
  .best {{ background:rgba(16,185,129,0.20); color:#6ee7b7; font-weight:700; }}
  .worst {{ background:rgba(239,68,68,0.16); color:#fca5a5; }}
  .core-col {{ color:#fef08a; font-weight:600; }}
  .passes {{ font-size:11px; color:var(--muted); text-align:left; white-space:normal; max-width:340px; }}
  .chart-wrap {{ margin:6px 0 14px 0; }}
  .chart {{ max-width:1380px; width:100%; border-radius:8px; border:1px solid var(--border); display:block; cursor:zoom-in; }}
  .chart.zoomed {{ width:auto; max-width:none; cursor:zoom-out; }}
  .strip-wrap {{ overflow-x:auto; margin-top:10px; }}
  .strip {{ width:100%; height:auto; border-radius:6px; border:1px solid var(--border); cursor:zoom-in; }}
  .strip.zoomed {{ width:auto; max-width:none; cursor:zoom-out; }}
</style>
</head>
<body class="lang-bi">
  <div class="topbar">
    <div>
      <h1>{_bi('Project Laminar — 多家族光流 Tier 1 基准测试报告', 'Project Laminar — Multi-Family Optical Flow Tier 1 Report')}</h1>
      <div class="meta">
        UTC: {html.escape(scorecard['timestamp_utc'])} &nbsp;|&nbsp;
        {_bi('数据集', 'Dataset')}: <code>{html.escape(scorecard['dataset_root'])}</code> &nbsp;|&nbsp;
        {_bi('场景数', 'Suites')}: {len(suites)} &nbsp;|&nbsp;
        {_bi('参测方案', 'Methods')}: {len(methods)}
      </div>
    </div>
    <div class="lang-switch" role="group" aria-label="Language switcher">
      <button class="lang-btn active" data-lang="bi" onclick="setLang('bi')">双语</button>
      <button class="lang-btn" data-lang="zh" onclick="setLang('zh')">中文</button>
      <button class="lang-btn" data-lang="en" onclick="setLang('en')">EN</button>
    </div>
  </div>

  {kpi_html}
  {scd_banner_html}

  <section class="card">
    <h2>{_bi('画质精度 vs GPU 延迟与游戏高难压力帕累托前沿', 'Quality vs. GPU Latency & Gaming Stress Pareto Frontier')}</h2>
    <div class="chart-wrap">
      <img class="chart" src="{pareto_uri}" alt="Multi-Family Optical Flow Pareto Frontier"/>
    </div>
  </section>

  <section class="card">
    <h2>{_bi('多家族综合对比总表（点击列头排序）', 'Unified Multi-Family Comparison Table (Click Column Headers to Sort)')}</h2>
    <p class="legend-note">
      <span class="star-epe">★</span> {_bi('1080p Mean EPE vs 延迟帕累托最优', 'Pareto-optimal: 1080p Mean EPE vs. Latency')} &nbsp;|&nbsp;
      <span class="star-stress">✦</span> {_bi('游戏高难压力 vs 延迟帕累托最优', 'Pareto-optimal: Game-Hard Stress vs. Latency')} &nbsp;|&nbsp;
      <strong>Core ms</strong> = {_bi('纯 D3D12_OF_Core 核心耗时（单 API 原生方案 E2E = Core）', 'pure D3D12_OF_Core kernel timestamp (native single-API methods have E2E = Core)')}.
    </p>
    <div class="tbl-wrap">
      <table class="data-table">
        <thead><tr>
          <th class="sortable" data-type="str">{_bi('家族', 'Family')}</th>
          <th class="sortable" data-type="str">{_bi('方案', 'Method')}</th>
          {ov_head}
        </tr></thead>
        <tbody>{''.join(ov_rows)}</tbody>
      </table>
    </div>
  </section>

  {gpu_html}

  <section class="card">
    <h2>{_bi('分速度区间平均误差 Speed-Bucketed Mean EPE (px)', 'Speed-Bucketed Mean EPE (px)')}</h2>
    <div class="tbl-wrap">
      <table class="data-table">
        <thead><tr>
          <th class="sortable" data-type="str">{_bi('家族', 'Family')}</th>
          <th class="sortable" data-type="str">{_bi('方案', 'Method')}</th>
          <th class="sortable" data-type="num">s0 (&lt;0.05)</th>
          <th class="sortable" data-type="num">s0_2 (0.05-2)</th>
          <th class="sortable" data-type="num">s2_10 (2-10)</th>
          <th class="sortable" data-type="num">s10_40 (10-40)</th>
          <th class="sortable" data-type="num">s40+ (&gt;40)</th>
        </tr></thead>
        <tbody>{''.join(sb_rows)}</tbody>
      </table>
    </div>
  </section>

  <h2>{_bi('分场景详细指标与视觉对比条（点击图片切换 1:1 放大）', 'Per-Suite Metrics & Visual Diff Strips (Click Image to Toggle 1:1 Zoom)')}</h2>
  {strip_note_html}
  {''.join(suite_sections)}

  <script>
    function setLang(mode) {{
      document.body.classList.remove('lang-bi', 'lang-zh', 'lang-en');
      document.body.classList.add('lang-' + mode);
      document.querySelectorAll('.lang-btn').forEach(btn => {{
        btn.classList.toggle('active', btn.dataset.lang === mode);
      }});
    }}
    document.querySelectorAll('img.strip, img.chart').forEach(img => {{
      img.addEventListener('click', () => img.classList.toggle('zoomed'));
    }});
    document.querySelectorAll('table.data-table th.sortable').forEach(th => {{
      th.addEventListener('click', () => {{
        const table = th.closest('table');
        const tbody = table.querySelector('tbody');
        const idx = Array.from(th.parentNode.children).indexOf(th);
        const type = th.dataset.type || 'str';
        const asc = !th.classList.contains('sort-asc');
        table.querySelectorAll('th.sortable').forEach(h => h.classList.remove('sort-asc', 'sort-desc'));
        th.classList.add(asc ? 'sort-asc' : 'sort-desc');
        const rows = Array.from(tbody.querySelectorAll('tr'));
        rows.sort((a, b) => {{
          const ca = a.children[idx], cb = b.children[idx];
          if (type === 'num') {{
            const va = parseFloat(ca.dataset.val !== undefined && ca.dataset.val !== '' ? ca.dataset.val : ca.textContent);
            const vb = parseFloat(cb.dataset.val !== undefined && cb.dataset.val !== '' ? cb.dataset.val : cb.textContent);
            const na = Number.isNaN(va), nb = Number.isNaN(vb);
            if (na && nb) return 0;
            if (na) return 1;
            if (nb) return -1;
            return asc ? va - vb : vb - va;
          }}
          return asc ? ca.textContent.localeCompare(cb.textContent) : cb.textContent.localeCompare(ca.textContent);
        }});
        rows.forEach(r => tbody.appendChild(r));
      }});
    }});
  </script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Main Orchestrator (Multi-CLI + Versioned v0.1 / v0.2 / v0.3 Support)
# ---------------------------------------------------------------------------

def _flatten_tokens(tokens: Sequence[str]) -> List[str]:
    out: List[str] = []
    for item in tokens:
        for tok in item.split(","):
            tok = tok.strip()
            if tok and tok not in out:
                out.append(tok)
    return out


def run_benchmark(
    data_root: Path,
    methods: Sequence[str],
    out_dir: Path,
    cli_path: Path = baselines.DEFAULT_LAMINAR_CLI,
    v01_cli: Optional[Path] = None,
    v01_methods: Sequence[str] = (),
    v02_cli: Optional[Path] = None,
    v02_methods: Sequence[str] = (),
    external_cli: Optional[Path] = None,
    external_methods: Sequence[str] = (),
    external_groups: Sequence[str] = (),
    extra_datasets: Sequence[Path] = (),
    with_gpu_perf: bool = False,
    keep_raw_flows: bool = False,
    gpu_warmup: int = 20,
    gpu_iters: int = 100,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir = out_dir / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)

    flat_methods = _flatten_tokens(methods)
    flat_v01_methods = [baselines.normalize_v01_method_name(m) for m in _flatten_tokens(v01_methods)]
    flat_v02_methods = [baselines.normalize_v02_method_name(m) for m in _flatten_tokens(v02_methods)]
    flat_ext_methods = _flatten_tokens(external_methods)

    if flat_v01_methods and v01_cli is None:
        raise ValueError("--v01-methods requires --v01-cli <laminar_cli_v01.exe>")
    if flat_v02_methods and v02_cli is None:
        raise ValueError("--v02-methods requires --v02-cli <laminar_cli_v02.exe>")
    if flat_ext_methods and external_cli is None:
        raise ValueError("--external-methods requires --external-cli <exe_path>")

    parsed_groups: List[Tuple[Path, List[str]]] = [
        baselines.parse_external_group_spec(spec) for spec in external_groups
    ]

    all_methods: List[str] = []
    runners: Dict[str, baselines.BaseFlowRunner] = {}

    def _register(mname: str, runner: baselines.BaseFlowRunner) -> None:
        if mname in runners:
            raise ValueError(f"Duplicate benchmark method identifier '{mname}' across CLI groups.")
        all_methods.append(mname)
        runners[mname] = runner

    for m in flat_methods:
        _register(
            m,
            baselines.create_runner(
                m, cli_path=cli_path, external_cli=external_cli, v01_cli=v01_cli, v02_cli=v02_cli
            ),
        )

    for m_v02 in flat_v02_methods:
        if m_v02 not in runners:
            assert v02_cli is not None
            _register(m_v02, baselines.create_runner(m_v02, cli_path=cli_path, v02_cli=v02_cli))

    for m_v01 in flat_v01_methods:
        if m_v01 not in runners:
            assert v01_cli is not None
            _register(m_v01, baselines.create_runner(m_v01, cli_path=cli_path, v01_cli=v01_cli))

    for em in flat_ext_methods:
        if em not in runners:
            assert external_cli is not None
            _register(em, baselines.create_runner_for_group_method(em, external_cli))

    for grp_cli, grp_methods in parsed_groups:
        for gm in grp_methods:
            _register(gm, baselines.create_runner_for_group_method(gm, grp_cli))

    if not all_methods:
        raise ValueError(
            "No benchmark methods specified via --methods, --v02-methods, --v01-methods, "
            "--external-methods, or --external-group."
        )

    clips = discover_clips(data_root, extra_datasets=extra_datasets)

    strip_methods = select_representative_strip_methods(all_methods)
    strip_method_set = set(strip_methods)

    scorecard: Dict[str, Any] = {
        "schema_version": "1.3",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_root": str(data_root.resolve()),
        "suites": [c["name"] for c in clips],
        "strip_methods": strip_methods,
        "methods": {
            m: {"family": baselines.get_method_family(m), "suites": {}, "overall": {}}
            for m in all_methods
        },
        "gpu_perf": {},
    }

    visual_paths: Dict[str, Path] = {}

    for clip in clips:
        sname = clip["name"]
        cdir = clip["dir"]
        manifest = clip["manifest"]
        frame_paths = clip["frame_paths"]
        pairs_meta = manifest["pairs"]

        frames_rgb = [io_flow.read_rgb(p) for p in frame_paths]
        gt_cache: List[Dict[str, Any]] = []
        for pm in pairs_meta:
            entry: Dict[str, Any] = dict(pm)
            if pm.get("flow_bwd"):
                fl = io_flow.read_flow(cdir / pm["flow_bwd"])
                if manifest.get("mv_direction") == "previous_to_current":
                    fl = -fl
                entry["_gt_flow_bwd"] = fl
            else:
                entry["_gt_flow_bwd"] = None
            entry["_gt_flow_fwd"] = io_flow.read_flow(cdir / pm["flow_fwd"]) if pm.get("flow_fwd") else None
            entry["_gt_disocc"] = io_flow.read_mask(cdir / pm["disocc"]) if pm.get("disocc") else None
            entry["_gt_ui_mask"] = io_flow.read_mask(cdir / pm["ui_mask"]) if pm.get("ui_mask") else None
            entry["_gt_motion_edge"] = io_flow.read_mask(cdir / pm["motion_edge"]) if pm.get("motion_edge") else None
            entry["_gt_thin_mask"] = io_flow.read_mask(cdir / pm["thin_mask"]) if pm.get("thin_mask") else None
            gt_cache.append(entry)

        rep_idx = 0
        for i, pm in enumerate(pairs_meta):
            if not pm.get("is_scene_cut") and not pm.get("is_duplicate"):
                rep_idx = i
                if pm.get("is_cadence_recovery") or i == min(2, len(pairs_meta) - 1):
                    break

        strip_method_outputs: Dict[str, Dict[str, Any]] = {}

        for mname, runner in runners.items():
            work_dir = (out_dir / "raw" / sname / mname) if keep_raw_flows else None
            run_res = runner.run_sequence(frame_paths, work_dir=work_dir)

            eval_inputs: List[metrics.FrameEvalInput] = []
            for idx, pm in enumerate(gt_cache):
                eval_inputs.append(
                    metrics.FrameEvalInput(
                        pair_index=pm.get("index", idx + 1),
                        prev_img=frames_rgb[idx],
                        curr_img=frames_rgb[idx + 1],
                        pred_flow_bwd=run_res.flows_bwd[idx],
                        pred_flow_fwd=run_res.flows_fwd[idx] if idx < len(run_res.flows_fwd) else None,
                        pred_aux=run_res.aux_packets[idx] if idx < len(run_res.aux_packets) else None,
                        pred_scene_cut=run_res.scene_cuts[idx] if idx < len(run_res.scene_cuts) else None,
                        gt_flow_bwd=pm["_gt_flow_bwd"],
                        gt_flow_fwd=pm["_gt_flow_fwd"],
                        gt_disocc=pm["_gt_disocc"],
                        gt_ui_mask=pm["_gt_ui_mask"],
                        gt_motion_edge=pm["_gt_motion_edge"],
                        gt_thin_mask=pm["_gt_thin_mask"],
                        is_flicker=bool(manifest.get("is_flicker", False)),
                        is_duplicate=bool(pm.get("is_duplicate", False)),
                        is_cadence_recovery=bool(pm.get("is_cadence_recovery", False)),
                        is_scene_cut=bool(pm.get("is_scene_cut", False)),
                        is_post_scene_cut=bool(pm.get("is_post_scene_cut", False)),
                    )
                )

            seq_metrics = metrics.evaluate_sequence(eval_inputs, suite_name=sname)
            seq_metrics["timing"] = run_res.timing
            scorecard["methods"][mname]["suites"][sname] = seq_metrics

            if mname in strip_method_set:
                pf = seq_metrics["per_frame"][rep_idx]
                strip_method_outputs[mname] = {
                    "flow_bwd": run_res.flows_bwd[rep_idx],
                    "aux": run_res.aux_packets[rep_idx] if rep_idx < len(run_res.aux_packets) else None,
                    "epe_mean": pf.get("epe_mean"),
                    "fl_1px_pct": pf.get("fl_1px_pct"),
                }

            print(
                f"[bench] {sname:25s} | {mname:28s} | "
                f"EPE={_fmt(seq_metrics.get('epe_mean'))} | "
                f"Fl-1px={_fmt(seq_metrics.get('fl_1px_pct'), 2)}% | "
                f"WarpPSNR={_fmt(seq_metrics.get('masked_warp_psnr'), 2)}dB | "
                f"P50={_fmt(run_res.timing.get('total_ms_p50'), 2)}ms"
            )

        ordered_strip_outputs = {m: strip_method_outputs[m] for m in strip_methods if m in strip_method_outputs}
        strip_path = visuals_dir / f"{sname}_strip.png"
        build_suite_visual_strip(
            suite_name=sname,
            curr_rgb=frames_rgb[rep_idx + 1],
            gt_flow=gt_cache[rep_idx]["_gt_flow_bwd"],
            method_outputs=ordered_strip_outputs,
            out_path=strip_path,
        )
        visual_paths[sname] = strip_path

    # Aggregate overall metrics per method
    for mname in all_methods:
        sdict = scorecard["methods"][mname]["suites"]

        def _agg(key: str) -> Optional[float]:
            vals = [sd[key] for sd in sdict.values() if key in sd and sd[key] is not None and np.isfinite(sd[key])]
            return round(float(np.mean(vals)), 5) if vals else None

        p50s = [sd.get("timing", {}).get("total_ms_p50") for sd in sdict.values()]
        p50s = [v for v in p50s if v is not None and np.isfinite(v)]

        sb_overall: Dict[str, Optional[float]] = {}
        for bk in ("s0", "s0_2", "s2_10", "s10_40", "s40_plus"):
            bvals = [
                sd["speed_buckets"][bk]
                for sd in sdict.values()
                if "speed_buckets" in sd and sd["speed_buckets"].get(bk) is not None
            ]
            sb_overall[bk] = round(float(np.mean(bvals)), 5) if bvals else None

        overall_entry: Dict[str, Any] = {
            "mean_epe": _agg("epe_mean"),
            "mean_fl_1px_pct": _agg("fl_1px_pct"),
            "mean_fl_3px_pct": _agg("fl_3px_pct"),
            "mean_boundary_epe_3px": _agg("boundary_epe_3px"),
            "mean_warp_psnr": _agg("masked_warp_psnr"),
            "mean_warp_ssim": _agg("masked_warp_ssim"),
            "mean_fb_consistency_epe": _agg("fb_consistency_epe"),
            "runtime_ms_p50": round(float(np.mean(p50s)), 3) if p50s else None,
            "speed_buckets": sb_overall,
        }
        scorecard["methods"][mname]["overall"] = overall_entry
        stress = extract_method_stress_metrics(scorecard["methods"][mname])
        overall_entry["game_hard_stress_score"] = stress["game_hard_stress_score"]

    # Record honest S2 false-positive SCD zeroing flags
    scorecard["s2_scd_zeroing_flags"] = list(detect_s2_scd_zeroing_methods(scorecard).values())

    # Optional GPU perf matrix via `--bench` for all GPU CLI runners
    if with_gpu_perf:
        perf_dir = out_dir / "gpu_perf"
        for mname, runner in runners.items():
            if isinstance(runner, baselines.ExternalCliRunner) and runner.supports_gpu_bench:
                scorecard["gpu_perf"][mname] = {}
                for rlabel, rw, rh in GPU_BENCH_RESOLUTIONS:
                    tdata = runner.run_gpu_perf_bench(
                        width=rw,
                        height=rh,
                        warmup=gpu_warmup,
                        iters=gpu_iters,
                        out_json=perf_dir / f"{mname}_{rlabel}.json",
                    )
                    scorecard["gpu_perf"][mname][rlabel] = tdata
                    core_str = (
                        f" Core={tdata['core_kernel_ms_p50']:.3f}ms"
                        if tdata.get("core_kernel_ms_p50") is not None
                        else ""
                    )
                    print(
                        f"[gpu-perf] {mname:28s} | {rlabel:5s} ({rw}x{rh}) | "
                        f"P50={tdata.get('total_ms_p50', 0):.3f}ms{core_str} "
                        f"P95={tdata.get('total_ms_p95', 0):.3f}ms "
                        f"VRAM={tdata.get('vram_textures_mb', 0):.1f}MB"
                    )

    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8")
    pareto_path = build_pareto_chart(scorecard, out_dir / "pareto.png")
    gpu_scaling_path = build_gpu_scaling_chart(scorecard, out_dir / "gpu_scaling.png")
    build_summary_markdown(scorecard, out_dir / "summary.md")
    build_html_report(scorecard, pareto_path, visual_paths, out_dir / "report.html", gpu_scaling_path=gpu_scaling_path)
    print(f"[bench] Done! Bilingual artifacts written to: {out_dir.resolve()}")
    return scorecard


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project Laminar Tier 1 bilingual optical flow benchmark.")
    parser.add_argument("--data", type=str, required=True, help="Dataset root directory (e.g., bench/data/mvp_synth).")
    parser.add_argument(
        "--extra-dataset",
        action="append",
        default=[],
        help="Optional external dataset dir (.flo/.flo5/.pfm/.npy). May be passed multiple times.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["zero", "opencv_dis_fast", "opencv_dis_medium"],
        help="Built-in & Laminar v0.3 methods to run (e.g. zero opencv_dis_fast laminar_v03_cpm_lk_balanced).",
    )
    parser.add_argument(
        "--cli-path",
        type=str,
        default=str(baselines.DEFAULT_LAMINAR_CLI),
        help="Path to primary Laminar v0.3 CLI (laminar_cli.exe).",
    )
    parser.add_argument(
        "--v02-cli",
        type=str,
        default=None,
        help="Optional path to frozen Laminar v0.2 CLI (e.g., build_v02/bin/laminar_cli_v02.exe).",
    )
    parser.add_argument(
        "--v02-methods",
        nargs="+",
        default=[],
        help="Laminar v0.2 methods to invoke via --v02-cli (e.g., laminar_v02_dis_pp_balanced laminar_v02_cpm_lk_balanced).",
    )
    parser.add_argument(
        "--v01-cli",
        type=str,
        default=None,
        help="Optional path to historical Laminar v0.1 CLI (e.g., build_v01/bin/laminar_cli_v01.exe).",
    )
    parser.add_argument(
        "--v01-methods",
        nargs="+",
        default=[],
        help="Laminar v0.1 methods to invoke via --v01-cli (e.g., laminar_v01_dis_pp_balanced laminar_v01_cpm_lk_balanced).",
    )
    parser.add_argument(
        "--external-cli",
        type=str,
        default=None,
        help="Optional path to an external optical-flow CLI speaking the standard sequence + --bench protocol.",
    )
    parser.add_argument(
        "--external-methods",
        nargs="+",
        default=[],
        help="Backend names to invoke via --external-cli (e.g., nvof_performance amdof_quality).",
    )
    parser.add_argument(
        "--external-group",
        action="append",
        default=[],
        help="Repeatable multi-CLI spec '<cli_path>::<method1>,<method2>,...' (supports Laminar v0.1/v0.2/v0.3 & external CLIs).",
    )
    parser.add_argument("--out", type=str, required=True, help="Output directory for scorecard, visuals, and bilingual HTML report.")
    parser.add_argument(
        "--with-gpu-perf",
        action="store_true",
        help="Also run GPU perf matrix (1080p/1440p/4K) via --bench for all GPU CLI methods.",
    )
    parser.add_argument("--gpu-warmup", type=int, default=20, help="Warmup iterations for --bench GPU timing.")
    parser.add_argument("--gpu-iters", type=int, default=100, help="Measured iterations for --bench GPU timing.")
    parser.add_argument("--keep-raw-flows", action="store_true", help="Persist raw CLI flow dumps under <out>/raw.")
    args = parser.parse_args()

    run_benchmark(
        data_root=Path(args.data),
        methods=args.methods,
        out_dir=Path(args.out),
        cli_path=Path(args.cli_path),
        v01_cli=Path(args.v01_cli) if args.v01_cli else None,
        v01_methods=args.v01_methods,
        v02_cli=Path(args.v02_cli) if args.v02_cli else None,
        v02_methods=args.v02_methods,
        external_cli=Path(args.external_cli) if args.external_cli else None,
        external_methods=args.external_methods,
        external_groups=args.external_group,
        extra_datasets=[Path(p) for p in args.extra_dataset],
        with_gpu_perf=args.with_gpu_perf,
        keep_raw_flows=args.keep_raw_flows,
        gpu_warmup=args.gpu_warmup,
        gpu_iters=args.gpu_iters,
    )


if __name__ == "__main__":
    main()
