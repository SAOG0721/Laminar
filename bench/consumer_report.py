"""Clean-room Chinese + English bilingual Tier 2 5-Consumer Production Report Generator.

100% MPL-2.0 clean-room: zero proprietary SDKs, binaries, or GPL-3.0 code. Consumes a generic
`consumer_scorecard.json` produced by any external consumer evaluation harness across all 5
real production consumers:
  1. `dlss_fg` — NVIDIA DLSS Frame Generation
  2. `xess_fg` — Intel XeSS Frame Generation
  3. `fsr3_fg` — AMD FidelityFX FSR3 Frame Interpolation
  4. `dlss_nr` — DLSS NR 抗闪烁 (Temporal Anti-Flicker / Ray Reconstruction NR)
  5. `dlss_sr` — DLSS Super Resolution (Temporal Upscaling)

Input JSON Contract (`consumer_scorecard.json`):
{
  "gpu_name": "NVIDIA GeForce RTX 5070 Ti",
  "generated_at": "2026-12-24T12:00:00Z",
  "providers": [
    {
      "id": "laminar_v02_cpm_lk_bal",
      "family": "Laminar v0.2 (CPM-LK)",
      "label_zh": "Laminar v0.2 CPM-LK 均衡",
      "label_en": "Laminar v0.2 CPM-LK Bal",
      "gpu_1080p_ms": 1.0,
      "gpu_1440p_ms": 1.6,
      "gpu_4k_ms": 3.2,
      "vram_1440p_mb": 72.0
    }
  ],
  "consumers": {
    "dlss_fg": {
      "status": "ok",
      "clips": [...],
      "summary_by_provider": {
        "<id>": {"psnr_db": ..., "ssim": ..., "hud_psnr_db": ..., "boundary_l1": ..., "thin_l1": ..., "consumer_ms": ...}
      },
      "strip_paths": ["strips/dlss_fg_hud_pan.png"]
    },
    "xess_fg": { ... },
    "fsr3_fg": { ... },
    "dlss_nr": {
      "status": "ok",
      "clips": [...],
      "summary_by_provider": {
        "<id>": {"thfa_db": ..., "detail_ssim": ..., "ghost_l1": ..., "hud_psnr_db": ..., "consumer_ms": ...}
      },
      "strip_paths": [...]
    },
    "dlss_sr": {
      "status": "ok",
      "clips": [...],
      "summary_by_provider": {
        "<id>": {"static_psnr_db": ..., "static_ssim": ..., "moving_psnr_db": ..., "ghost_l1": ..., "shimmer_tfj": ..., "hud_psnr_db": ..., "consumer_ms": ...}
      },
      "strip_paths": [...]
    }
  }
}

CLI Usage:
  python bench/consumer_report.py --input <consumer_scorecard.json> --out <out_dir>

Outputs:
  - <out_dir>/consumer_pareto.png   (bilingual 2x2 Pareto & 5-consumer heatmap ranking chart)
  - <out_dir>/consumer_summary.md   (complete Chinese + English bilingual Markdown report)
  - <out_dir>/consumer_report.html  (self-contained bilingual HTML with 双语/中文/EN toggle)
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import baselines  # type: ignore
    import run_bench  # type: ignore
else:
    from . import baselines, run_bench


run_bench.configure_bilingual_matplotlib()


CONSUMER_ORDER: Tuple[str, ...] = ("dlss_fg", "xess_fg", "fsr3_fg", "dlss_nr", "dlss_sr")

CONSUMER_META: Dict[str, Dict[str, Any]] = {
    "dlss_fg": {
        "zh": "DLSS 帧生成 (DLSS FG)",
        "en": "DLSS Frame Generation",
        "short_zh": "DLSS FG",
        "short_en": "DLSS FG",
        "kind": "fg",
        "metrics": [
            ("psnr_db", "插帧 PSNR (dB)", "PSNR (dB)", False, 2, 0.35),
            ("ssim", "插帧 SSIM", "SSIM", False, 4, 0.20),
            ("hud_psnr_db", "HUD PSNR (dB)", "HUD PSNR", False, 2, 0.20),
            ("boundary_l1", "边界 L1 误差", "Boundary L1", True, 4, 0.15),
            ("thin_l1", "细前景 L1 误差", "Thin L1", True, 4, 0.10),
            ("consumer_ms", "消费端耗时 (ms)", "Consumer ms", True, 2, 0.0),
        ],
    },
    "xess_fg": {
        "zh": "XeSS 帧生成 (XeSS FG)",
        "en": "XeSS Frame Generation",
        "short_zh": "XeSS FG",
        "short_en": "XeSS FG",
        "kind": "fg",
        "metrics": [
            ("psnr_db", "插帧 PSNR (dB)", "PSNR (dB)", False, 2, 0.35),
            ("ssim", "插帧 SSIM", "SSIM", False, 4, 0.20),
            ("hud_psnr_db", "HUD PSNR (dB)", "HUD PSNR", False, 2, 0.20),
            ("boundary_l1", "边界 L1 误差", "Boundary L1", True, 4, 0.15),
            ("thin_l1", "细前景 L1 误差", "Thin L1", True, 4, 0.10),
            ("consumer_ms", "消费端耗时 (ms)", "Consumer ms", True, 2, 0.0),
        ],
    },
    "fsr3_fg": {
        "zh": "FSR3 帧插值 (FSR3 FG)",
        "en": "FSR3 Frame Interpolation",
        "short_zh": "FSR3 FG",
        "short_en": "FSR3 FG",
        "kind": "fg",
        "metrics": [
            ("psnr_db", "插帧 PSNR (dB)", "PSNR (dB)", False, 2, 0.35),
            ("ssim", "插帧 SSIM", "SSIM", False, 4, 0.20),
            ("hud_psnr_db", "HUD PSNR (dB)", "HUD PSNR", False, 2, 0.20),
            ("boundary_l1", "边界 L1 误差", "Boundary L1", True, 4, 0.15),
            ("thin_l1", "细前景 L1 误差", "Thin L1", True, 4, 0.10),
            ("consumer_ms", "消费端耗时 (ms)", "Consumer ms", True, 2, 0.0),
        ],
    },
    "dlss_nr": {
        "zh": "DLSS NR 抗闪烁 (DLSS NR)",
        "en": "DLSS NR Anti-Flicker",
        "short_zh": "DLSS NR",
        "short_en": "DLSS NR",
        "kind": "nr",
        "metrics": [
            ("thfa_db", "闪烁衰减 THFA (dB)", "THFA (dB)", False, 2, 0.35),
            ("detail_ssim", "细节保真 SSIM", "Detail SSIM", False, 4, 0.25),
            ("ghost_l1", "运动鬼影 L1", "Ghost L1", True, 4, 0.25),
            ("hud_psnr_db", "HUD PSNR (dB)", "HUD PSNR", False, 2, 0.15),
            ("consumer_ms", "消费端耗时 (ms)", "Consumer ms", True, 2, 0.0),
        ],
    },
    "dlss_sr": {
        "zh": "DLSS 时域超分 (DLSS SR)",
        "en": "DLSS Super Resolution",
        "short_zh": "DLSS SR",
        "short_en": "DLSS SR",
        "kind": "sr",
        "metrics": [
            ("static_psnr_db", "静态收敛 PSNR", "Static PSNR", False, 2, 0.22),
            ("static_ssim", "静态 SSIM", "Static SSIM", False, 4, 0.13),
            ("moving_psnr_db", "运动清晰 PSNR", "Moving PSNR", False, 2, 0.25),
            ("ghost_l1", "去遮挡鬼影 L1", "Ghost L1", True, 4, 0.18),
            ("shimmer_tfj", "细线抖动 TFJ", "Shimmer TFJ", True, 4, 0.12),
            ("hud_psnr_db", "HUD PSNR (dB)", "HUD PSNR", False, 2, 0.10),
            ("consumer_ms", "消费端耗时 (ms)", "Consumer ms", True, 2, 0.0),
        ],
    },
}

PROVIDER_EXTRA_STYLES: Dict[str, Tuple[str, str, str]] = {
    "Oracle GT": ("#facc15", "*", "ref"),
    "Oracle GT MV": ("#facc15", "*", "ref"),
    "Zero MV": ("#94a3b8", "X", "ref"),
    "Zero Baseline": ("#94a3b8", "X", "ref"),
}

# Canonical 6 proposed Magpie Laminar presets (side-by-side DIS++ vs CPM-LK)
MAGPIE_PRESET_SLOTS: Tuple[Tuple[str, str, str, str, str, str, str], ...] = (
    (
        "dis_pp_fast", "DIS++", "极速", "Fast",
        "极速低延迟 / 高刷或核显帧生成首选",
        "Ultra-low latency / high-FPS & iGPU Frame Gen",
        "fg",
    ),
    (
        "dis_pp_balanced", "DIS++", "均衡", "Balanced",
        "Magpie 默认帧生成推荐 (DLSS/XeSS/FSR3 FG 综合甜点)",
        "Default Magpie FG sweet spot (DLSS/XeSS/FSR3 FG)",
        "fg",
    ),
    (
        "dis_pp_quality", "DIS++", "高质量", "Quality",
        "高画质帧生成与大位移/动画拍率场景",
        "High-quality FG & large-motion / anime cadence",
        "fg",
    ),
    (
        "cpm_lk_fast", "CPM-LK", "极速", "Fast",
        "轻量级锐利边缘光流与低开销时域超分",
        "Lightweight sharp-edge flow & low-cost temporal SR",
        "sr",
    ),
    (
        "cpm_lk_balanced", "CPM-LK", "均衡", "Balanced",
        "均衡锐利边界 / DLSS NR 抗闪烁与 SR 推荐",
        "Balanced sharp boundaries / DLSS NR & SR workhorse",
        "sr",
    ),
    (
        "cpm_lk_quality", "CPM-LK", "高质量", "Quality",
        "旗舰高精度 / 最高细前景、DLSS SR 与抗闪烁画质",
        "Flagship precision / max thin-FG, DLSS SR & NR quality",
        "sr",
    ),
)


def _finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _fmt(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    f = _finite_float(val)
    if f is None:
        return "-"
    return f"{f:.{digits}f}{suffix}"


def _is_reference_provider(pid: str) -> bool:
    low = pid.strip().lower()
    return low in ("zero", "zero_mv", "oracle", "oracle_gt", "gt")


def _is_oracle_provider(pid: str) -> bool:
    low = pid.strip().lower()
    return low in ("oracle", "oracle_gt", "gt")


def _is_zero_provider(pid: str) -> bool:
    low = pid.strip().lower()
    return low in ("zero", "zero_mv")


def _provider_family(provider: Dict[str, Any]) -> str:
    fam = provider.get("family")
    if fam:
        return str(fam)
    pid = str(provider.get("id", ""))
    if _is_oracle_provider(pid):
        return "Oracle GT"
    return baselines.get_method_family(pid)


def _has_v03_providers(providers: Sequence[Dict[str, Any]]) -> bool:
    return any(_provider_family(p).startswith("Laminar v0.3") for p in providers)


def _has_v04_providers(providers: Sequence[Dict[str, Any]]) -> bool:
    return any(_provider_family(p).startswith("Laminar v0.4 (") for p in providers)


def _has_v041_providers(providers: Sequence[Dict[str, Any]]) -> bool:
    return any(_provider_family(p).startswith("Laminar v0.4.1") for p in providers)


def _has_v050_providers(providers: Sequence[Dict[str, Any]]) -> bool:
    return any(_provider_family(p).startswith("Laminar v0.5.0") for p in providers)


def _provider_style(
    provider: Dict[str, Any], has_v03: bool = True, has_v04: bool = False, has_v041: bool = False, has_v050: bool = False
) -> Tuple[str, str, str]:
    """Return `(color_hex, marker, effective_visual_tier)` for a Tier 2 provider."""
    fam = _provider_family(provider)
    if fam in PROVIDER_EXTRA_STYLES:
        return PROVIDER_EXTRA_STYLES[fam]
    pid = str(provider.get("id", ""))
    if _is_oracle_provider(pid):
        return ("#facc15", "*", "ref")
    if _is_zero_provider(pid):
        return ("#94a3b8", "X", "ref")
    if fam in run_bench.FAMILY_STYLES:
        col, mk, raw_tier = run_bench.FAMILY_STYLES[fam]
        return (col, mk, run_bench._effective_visual_tier(raw_tier, has_v03, has_v04, has_v041, has_v050))
    inferred = baselines.get_method_family(pid)
    col, mk, raw_tier = run_bench.FAMILY_STYLES.get(inferred, ("#38bdf8", "h", "vendor"))
    return (col, mk, run_bench._effective_visual_tier(raw_tier, has_v03, has_v04, has_v041, has_v050))


def _provider_short_label(provider: Dict[str, Any], prefer_zh: bool = False) -> str:
    pid = str(provider.get("id", ""))
    if prefer_zh and provider.get("label_zh"):
        return str(provider["label_zh"])
    if provider.get("label_en"):
        return str(provider["label_en"])
    if _is_oracle_provider(pid):
        return "Oracle GT"
    if _is_zero_provider(pid):
        return "Zero MV"
    return run_bench._short_method_label(pid)


def _provider_chart_label(provider: Dict[str, Any]) -> str:
    """Compact, clean scatter/heatmap label that stays legible across 22 providers."""
    pid = str(provider.get("id", ""))
    if _is_oracle_provider(pid):
        return "Oracle GT"
    if _is_zero_provider(pid):
        return "Zero MV"
    short = run_bench._short_method_label(pid)
    if short != pid.replace("laminar_", "").replace("_", " "):
        return short
    raw = str(provider.get("label_en") or short)
    raw = raw.replace("Laminar ", "").replace("Balanced", "Bal").replace("Quality", "Qual")
    raw = raw.replace("Performance", "Perf").replace("Highest Qual", "Highest").replace("High Qual", "HighQ").replace("Higher Qual", "HigherQ")
    return raw


def validate_consumer_scorecard(scorecard: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and gently normalize `consumer_scorecard.json` structure."""
    if not isinstance(scorecard, dict):
        raise ValueError("consumer_scorecard.json root must be a JSON object.")
    providers = scorecard.get("providers")
    consumers = scorecard.get("consumers")
    if not isinstance(providers, list) or not providers:
        raise ValueError("consumer_scorecard.json must include a non-empty 'providers' list.")
    if not isinstance(consumers, dict) or not consumers:
        raise ValueError("consumer_scorecard.json must include a non-empty 'consumers' object.")

    norm_providers: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for p in providers:
        if not isinstance(p, dict) or not p.get("id"):
            raise ValueError("Every provider entry must be an object with a non-empty 'id'.")
        pid = str(p["id"])
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        entry = dict(p)
        entry["id"] = pid
        entry.setdefault("family", _provider_family(entry))
        entry.setdefault("label_en", _provider_short_label(entry, prefer_zh=False))
        entry.setdefault("label_zh", entry["label_en"])
        norm_providers.append(entry)

    out = dict(scorecard)
    out.setdefault("gpu_name", "Unknown GPU")
    out.setdefault("generated_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    out["providers"] = norm_providers
    return out


def compute_consumer_normalized_scores(scorecard: Dict[str, Any]) -> Dict[str, Any]:
    """Compute transparent 0-100 normalized per-consumer scores and overall 5-consumer ranking.

    For every metric in a consumer, the observed range `[worst, best]` across participating providers
    is linearly mapped to `[0, 100]` (clamped to `[0, 100]`), then combined using consumer metric weights.
    """
    providers = scorecard["providers"]
    provider_ids = [p["id"] for p in providers]
    consumers = scorecard.get("consumers", {})

    per_consumer_scores: Dict[str, Dict[str, Optional[float]]] = {}
    active_consumers: List[str] = []

    for ck in CONSUMER_ORDER:
        cdata = consumers.get(ck)
        if not isinstance(cdata, dict):
            continue
        status = str(cdata.get("status", "ok")).lower()
        sbp = cdata.get("summary_by_provider", {})
        if not isinstance(sbp, dict) or not sbp or status in ("skipped", "unavailable", "error"):
            per_consumer_scores[ck] = {pid: None for pid in provider_ids}
            continue

        active_consumers.append(ck)
        metric_specs = CONSUMER_META[ck]["metrics"]

        # Compute min/max bounds per weighted metric across all providers present in this consumer
        bounds: Dict[str, Tuple[float, float]] = {}
        for mkey, _, _, lower_better, _, weight in metric_specs:
            if weight <= 0.0:
                continue
            vals = [_finite_float(sbp.get(pid, {}).get(mkey)) for pid in provider_ids if pid in sbp]
            vals_clean = [v for v in vals if v is not None]
            if len(vals_clean) >= 2:
                lo, hi = min(vals_clean), max(vals_clean)
                bounds[mkey] = (lo, hi)

        c_scores: Dict[str, Optional[float]] = {}
        for pid in provider_ids:
            pdata = sbp.get(pid)
            if not isinstance(pdata, dict):
                c_scores[pid] = None
                continue
            w_sum = 0.0
            s_sum = 0.0
            for mkey, _, _, lower_better, _, weight in metric_specs:
                if weight <= 0.0 or mkey not in bounds:
                    continue
                val = _finite_float(pdata.get(mkey))
                if val is None:
                    continue
                lo, hi = bounds[mkey]
                span = hi - lo
                if span < 1e-12:
                    norm = 100.0
                elif lower_better:
                    norm = (hi - val) / span * 100.0
                else:
                    norm = (val - lo) / span * 100.0
                norm = float(np.clip(norm, 0.0, 100.0))
                s_sum += weight * norm
                w_sum += weight
            c_scores[pid] = round(s_sum / w_sum, 2) if w_sum > 0.0 else None

        per_consumer_scores[ck] = c_scores

    overall_scores: Dict[str, Optional[float]] = {}
    for pid in provider_ids:
        vals = [
            per_consumer_scores[ck][pid]
            for ck in active_consumers
            if per_consumer_scores.get(ck, {}).get(pid) is not None
        ]
        overall_scores[pid] = round(float(np.mean(vals)), 2) if vals else None

    ranked_ids = sorted(
        provider_ids,
        key=lambda pid: (
            0 if overall_scores[pid] is not None else 1,
            -(overall_scores[pid] if overall_scores[pid] is not None else -1.0),
        ),
    )

    return {
        "active_consumers": active_consumers,
        "per_consumer": per_consumer_scores,
        "overall": overall_scores,
        "ranked_ids": ranked_ids,
    }


def _find_provider_version_trajectories(
    providers: Sequence[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str], List[Tuple[str, str, str]]]:
    """Pair matching Laminar version provider IDs (`v0.2 -> v0.3` preferred, fallback `v0.1 -> v0.2`)."""
    ids = [p["id"] for p in providers]
    return run_bench.find_version_trajectory_pairs(ids)


def build_magpie_recommendation_matrix(
    scorecard: Dict[str, Any],
    norm_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the side-by-side 6-preset Magpie Integration Recommendation Matrix (DIS++ vs CPM-LK).

    Selects `v0.3` when any `v0.3` provider is present (falling back cleanly to `v0.2`).
    All scores, timings, VRAM, and winner badges are derived directly from `scorecard`.
    """
    providers = scorecard["providers"]
    prov_by_id = {p["id"]: p for p in providers}
    active = set(norm_res["active_consumers"])
    fg_active = [ck for ck in ("dlss_fg", "xess_fg", "fsr3_fg") if ck in active]

    # Map (ver, variant) -> provider_id
    by_ver_variant: Dict[Tuple[str, str], str] = {}
    for p in providers:
        parsed = baselines.get_laminar_version_and_variant(p["id"])
        if parsed is not None:
            by_ver_variant[parsed] = p["id"]

    has_v050 = any(ver == "v050" for ver, _ in by_ver_variant)
    has_v041 = any(ver == "v041" for ver, _ in by_ver_variant)
    has_v04 = any(ver == "v04" for ver, _ in by_ver_variant)
    has_v03 = any(ver == "v03" for ver, _ in by_ver_variant)
    if has_v050:
        target_ver, target_ver_label = "v050", "v0.5.0"
    elif has_v041:
        target_ver, target_ver_label = "v041", "v0.4.1"
    elif has_v04:
        target_ver, target_ver_label = "v04", "v0.4"
    elif has_v03:
        target_ver, target_ver_label = "v03", "v0.3"
    else:
        target_ver, target_ver_label = "v02", "v0.2"

    rows: List[Dict[str, Any]] = []
    for slot_key, backend_lbl, preset_zh, preset_en, role_zh, role_en, _ in MAGPIE_PRESET_SLOTS:
        pid = by_ver_variant.get((target_ver, slot_key))
        if pid is None:
            continue
        p = prov_by_id[pid]
        c_scores = {ck: norm_res["per_consumer"].get(ck, {}).get(pid) for ck in CONSUMER_ORDER}
        fg_vals = [c_scores[ck] for ck in fg_active if c_scores.get(ck) is not None]
        fg_avg = round(float(np.mean(fg_vals)), 1) if fg_vals else None
        rows.append({
            "slot_key": slot_key,
            "backend": backend_lbl,
            "preset_zh": preset_zh,
            "preset_en": preset_en,
            "provider_id": pid,
            "family": _provider_family(p),
            "role_zh": role_zh,
            "role_en": role_en,
            "dlss_fg": c_scores["dlss_fg"],
            "xess_fg": c_scores["xess_fg"],
            "fsr3_fg": c_scores["fsr3_fg"],
            "fg_avg": fg_avg,
            "dlss_nr": c_scores["dlss_nr"],
            "dlss_sr": c_scores["dlss_sr"],
            "overall": norm_res["overall"].get(pid),
            "gpu_1080p_ms": _finite_float(p.get("gpu_1080p_ms")),
            "gpu_1440p_ms": _finite_float(p.get("gpu_1440p_ms")),
            "gpu_4k_ms": _finite_float(p.get("gpu_4k_ms")),
            "vram_1440p_mb": _finite_float(p.get("vram_1440p_mb")),
            "badges_zh": [],
            "badges_en": [],
        })

    if rows:
        def _tag_winner(key: str, lower_better: bool, b_zh: str, b_en: str) -> None:
            cands = [(r, r[key]) for r in rows if r.get(key) is not None]
            if not cands:
                return
            best_v = min(v for _, v in cands) if lower_better else max(v for _, v in cands)
            for r, v in cands:
                if abs(v - best_v) <= 1e-6:
                    r["badges_zh"].append(b_zh)
                    r["badges_en"].append(b_en)

        _tag_winner("overall", False, "★ 综合第一", "★ Best Overall")
        _tag_winner("fg_avg", False, "帧生成最佳", "Best FG")
        _tag_winner("dlss_nr", False, "NR 最佳", "Best NR")
        _tag_winner("dlss_sr", False, "SR 最佳", "Best SR")
        _tag_winner("gpu_1080p_ms", True, "最速 1080p", "Fastest 1080p")

    # Also capture best NVOF & AMDOF references for honest Magpie context
    vendor_refs: List[Dict[str, Any]] = []
    for fam_prefix, ref_label in (("NVIDIA OF", "Best NVOF"), ("AMD OF", "Best AMDOF")):
        cands = [
            p for p in providers
            if _provider_family(p).startswith(fam_prefix) and norm_res["overall"].get(p["id"]) is not None
        ]
        if cands:
            best_p = max(cands, key=lambda p: float(norm_res["overall"][p["id"]]))
            pid = best_p["id"]
            c_scores = {ck: norm_res["per_consumer"].get(ck, {}).get(pid) for ck in CONSUMER_ORDER}
            fg_vals = [c_scores[ck] for ck in fg_active if c_scores.get(ck) is not None]
            vendor_refs.append({
                "ref_label": ref_label,
                "provider_id": pid,
                "family": _provider_family(best_p),
                "dlss_fg": c_scores["dlss_fg"],
                "xess_fg": c_scores["xess_fg"],
                "fsr3_fg": c_scores["fsr3_fg"],
                "fg_avg": round(float(np.mean(fg_vals)), 1) if fg_vals else None,
                "dlss_nr": c_scores["dlss_nr"],
                "dlss_sr": c_scores["dlss_sr"],
                "overall": norm_res["overall"].get(pid),
                "gpu_1080p_ms": _finite_float(best_p.get("gpu_1080p_ms")),
                "gpu_1440p_ms": _finite_float(best_p.get("gpu_1440p_ms")),
                "gpu_4k_ms": _finite_float(best_p.get("gpu_4k_ms")),
                "vram_1440p_mb": _finite_float(best_p.get("vram_1440p_mb")),
            })

    return {
        "version_label": target_ver_label,
        "rows": rows,
        "vendor_refs": vendor_refs,
    }


# ---------------------------------------------------------------------------
# Bilingual 2x2 Consumer Pareto & 5-Consumer Heatmap Chart (`consumer_pareto.png`)
# ---------------------------------------------------------------------------

def build_consumer_pareto_chart(scorecard: Dict[str, Any], out_path: Path) -> Path:
    """Build bilingual 2x2 Tier 2 production consumer Pareto & 5-consumer heatmap chart."""
    run_bench.configure_bilingual_matplotlib()
    sc = validate_consumer_scorecard(scorecard)
    providers = sc["providers"]
    prov_by_id = {p["id"]: p for p in providers}
    consumers = sc["consumers"]
    norm_res = compute_consumer_normalized_scores(sc)
    has_v050 = _has_v050_providers(providers)
    has_v041 = _has_v041_providers(providers)
    has_v04 = _has_v04_providers(providers)
    has_v03 = _has_v03_providers(providers)
    focus_fam_prefix = "Laminar v0.5.0" if has_v050 else ("Laminar v0.4.1" if has_v041 else ("Laminar v0.4 (" if has_v04 else "Laminar v0.3"))
    traj_src_lbl, traj_dst_lbl, traj_pairs = _find_provider_version_trajectories(providers)

    fig_h = 14.4 if len(providers) >= 24 else (13.8 if len(providers) >= 20 else 13.0)
    fig, axes = plt.subplots(2, 2, figsize=(19.0, fig_h), dpi=160)
    fig.patch.set_facecolor("#0f141b")
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    present_families: List[Tuple[str, str, str, str]] = []
    seen_fams: set[str] = set()
    has_traj_arrow = False

    def _record_fam(p: Dict[str, Any]) -> None:
        fam = _provider_family(p)
        if fam not in seen_fams:
            seen_fams.add(fam)
            col, mk, tier = _provider_style(p, has_v03=has_v03, has_v04=has_v04, has_v041=has_v041, has_v050=has_v050)
            present_families.append((fam, col, mk, tier))

    def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor("#161d27")
        ax.set_title(title, color="#f8fafc", fontsize=10.8, fontweight="bold", pad=9)
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=9.2)
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=9.2)
        ax.grid(True, which="both", linestyle=":", color="#334155", alpha=0.80)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    def _draw_scatter_panel(
        ax: plt.Axes,
        pts: List[Dict[str, Any]],
        minimize_x: bool,
        minimize_y: bool,
        title: str,
        xlabel: str,
        ylabel: str,
        oracle_y: Optional[float] = None,
        zero_y: Optional[float] = None,
        ideal_note: Optional[str] = None,
    ) -> None:
        nonlocal has_traj_arrow
        _style_ax(ax, title, xlabel, ylabel)
        if not pts:
            ax.text(
                0.5, 0.5, "该消费者暂无有效评测数据\nNo active consumer data available",
                transform=ax.transAxes, ha="center", va="center", color="#94a3b8", fontsize=10.5,
            )
            return

        frontier = run_bench.compute_pareto_frontier(
            [(p["id"], p["x"], p["y"]) for p in pts if not _is_reference_provider(p["id"])],
            minimize_x=minimize_x,
            minimize_y=minimize_y,
        )
        front_ids = {f[0] for f in frontier}
        pts_by_id = {p["id"]: p for p in pts}

        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        for p in pts:
            if p.get("y_lo") is not None:
                ys.append(float(p["y_lo"]))
            if p.get("y_hi") is not None:
                ys.append(float(p["y_hi"]))
        if oracle_y is not None and np.isfinite(oracle_y):
            ys.append(float(oracle_y))
        if zero_y is not None and np.isfinite(zero_y):
            ys.append(float(zero_y))

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        x_span = max(x_max - x_min, 0.20)
        y_span = max(y_max - y_min, 0.50)

        xlim_lo = max(0.0, x_min - 0.12 * x_span)
        xlim_hi = x_max + 0.22 * x_span
        top_pad = 0.30 * y_span if ideal_note else 0.18 * y_span
        ylim_lo = y_min - 0.16 * y_span
        ylim_hi = y_max + top_pad
        ax.set_xlim(xlim_lo, xlim_hi)
        ax.set_ylim(ylim_lo, ylim_hi)

        data_to_axes = ax.transData + ax.transAxes.inverted()
        reserved_boxes: List[Tuple[float, float, float, float]] = []

        # Reference horizontal lines (Oracle GT ceiling & Zero MV baseline)
        if oracle_y is not None and np.isfinite(oracle_y):
            ax.axhline(oracle_y, color="#facc15", linestyle=":", linewidth=1.45, alpha=0.88, zorder=2)
            ax.text(
                0.985, oracle_y, f" Oracle GT 上限: {oracle_y:.2f} ",
                transform=ax.get_yaxis_transform(), color="#fde047", fontsize=7.4,
                va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.14", fc="#0f141b", ec="#facc15", alpha=0.88, lw=0.6),
                zorder=5,
            )
            _, ony = data_to_axes.transform((xlim_hi, oracle_y))
            reserved_boxes.append((0.72, float(ony) - 0.01, 0.995, float(ony) + 0.06))
        if zero_y is not None and np.isfinite(zero_y):
            ax.axhline(zero_y, color="#94a3b8", linestyle="--", linewidth=1.2, alpha=0.78, zorder=2)
            ax.text(
                0.985, zero_y, f" Zero MV 基线: {zero_y:.2f} ",
                transform=ax.get_yaxis_transform(), color="#cbd5e1", fontsize=7.2,
                va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.14", fc="#0f141b", ec="#64748b", alpha=0.85, lw=0.6),
                zorder=5,
            )
            _, zny = data_to_axes.transform((xlim_hi, zero_y))
            reserved_boxes.append((0.74, float(zny) - 0.06, 0.995, float(zny) + 0.01))

        if ideal_note:
            ax.text(
                0.02, 0.965, ideal_note,
                transform=ax.transAxes, color="#6ee7b7", fontsize=7.3, fontweight="bold",
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", fc="#064e3b", ec="#10b981", alpha=0.40, lw=0.7),
                zorder=2,
            )
            reserved_boxes.append((0.01, 0.90, 0.68, 0.99))

        # Range whiskers (e.g. min-max across DLSS/XeSS/FSR3 FG)
        for p in pts:
            if p.get("y_lo") is not None and p.get("y_hi") is not None and abs(p["y_hi"] - p["y_lo"]) > 1e-4:
                w_alpha = 0.52 if p["tier"] == "focus" else (0.30 if p["tier"] in ("semi", "hollow") else 0.42)
                ax.plot(
                    [p["x"], p["x"]], [p["y_lo"], p["y_hi"]],
                    color=p["color"], linewidth=1.35, alpha=w_alpha, zorder=3,
                )

        # Version trajectory arrows (v0.2 -> v0.3 when v0.3 present, else v0.1 -> v0.2)
        for v_src, v_dst, _ in traj_pairs:
            if v_src in pts_by_id and v_dst in pts_by_id:
                p1, p2 = pts_by_id[v_src], pts_by_id[v_dst]
                if abs(p2["x"] - p1["x"]) + abs(p2["y"] - p1["y"]) > 1e-6:
                    has_traj_arrow = True
                    ax.annotate(
                        "",
                        xy=(p2["x"], p2["y"]),
                        xytext=(p1["x"], p1["y"]),
                        arrowprops=dict(
                            arrowstyle="-|>,head_length=0.45,head_width=0.25",
                            color=p2["color"], lw=1.40, alpha=0.72,
                            connectionstyle="arc3,rad=0.10", shrinkA=6, shrinkB=8,
                        ),
                        zorder=4.5,
                    )

        # Pareto polyline
        if len(frontier) >= 2:
            ax.plot(
                [f[1] for f in frontier], [f[2] for f in frontier],
                linestyle="--", color="#facc15", linewidth=1.9, alpha=0.92, zorder=3,
            )

        # Scatter points with 3-tier hierarchy (v0.3 bold solid, v0.2 semi-transparent, v0.1 small hollow)
        for p in pts:
            is_p = p["id"] in front_ids
            tier = p["tier"]
            _record_fam(prov_by_id[p["id"]])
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
                    facecolors="#0f141b", edgecolors=p["color"], marker=p["marker"],
                    linewidths=1.55, alpha=0.72, zorder=4.8,
                )
            elif tier == "semi":
                ax.scatter(
                    [p["x"]], [p["y"]],
                    s=82, c=[p["color"]], marker=p["marker"],
                    edgecolors="#cbd5e1", linewidths=0.85, alpha=0.56, zorder=5.2,
                )
            elif tier == "focus":
                ax.scatter(
                    [p["x"]], [p["y"]],
                    s=132 if is_p else 116, c=[p["color"]], marker=p["marker"],
                    edgecolors="#ffffff", linewidths=1.35, alpha=1.0, zorder=6.0,
                )
            else:
                ax.scatter(
                    [p["x"]], [p["y"]],
                    s=102 if is_p else 88, c=[p["color"]], marker=p["marker"],
                    edgecolors="#ffffff", linewidths=1.0, alpha=0.95, zorder=5.5,
                )

        run_bench._place_non_overlapping_labels(
            ax,
            [
                {
                    "x": p["x"],
                    "y": p["y"],
                    "label": p["label"],
                    "is_pareto": p["id"] in front_ids,
                    "is_v01": p["tier"] == "hollow",
                    "tier": p["tier"],
                    "color": p["color"],
                }
                for p in pts
            ],
            reserved_boxes=reserved_boxes,
        )

    # --- Panel A: FG Quality (Mean PSNR across DLSS/XeSS/FSR3 FG) vs OF 1080p GPU ms ---
    fg_keys = [ck for ck in ("dlss_fg", "xess_fg", "fsr3_fg") if ck in norm_res["active_consumers"]]
    pts_a: List[Dict[str, Any]] = []
    oracle_fg_y: Optional[float] = None
    zero_fg_y: Optional[float] = None
    for p in providers:
        pid = p["id"]
        psnrs = []
        for ck in fg_keys:
            v = _finite_float(consumers[ck].get("summary_by_provider", {}).get(pid, {}).get("psnr_db"))
            if v is not None:
                psnrs.append(v)
        if not psnrs:
            continue
        mean_psnr = float(np.mean(psnrs))
        if _is_oracle_provider(pid):
            oracle_fg_y = mean_psnr
            continue
        if _is_zero_provider(pid):
            zero_fg_y = mean_psnr
            continue
        lat = _finite_float(p.get("gpu_1080p_ms"))
        if lat is None:
            continue
        col, mk, tier = _provider_style(p, has_v03=has_v03, has_v04=has_v04, has_v041=has_v041, has_v050=has_v050)
        pts_a.append({
            "id": pid, "x": lat, "y": mean_psnr,
            "y_lo": min(psnrs), "y_hi": max(psnrs),
            "color": col, "marker": mk, "tier": tier,
            "label": _provider_chart_label(p),
        })
    _draw_scatter_panel(
        ax_a, pts_a, minimize_x=True, minimize_y=False,
        title="A. 三大帧生成综合画质 vs 光流 GPU 耗时 | FG Mean PSNR (DLSS/XeSS/FSR3) vs. OF Latency",
        xlabel="光流 1080p GPU P50 耗时 (ms, 越低越好) | OF 1080p GPU Latency (ms)",
        ylabel="帧生成平均 PSNR (dB, 越高越好, 竖线=三端极差)",
        oracle_y=oracle_fg_y, zero_y=zero_fg_y,
        ideal_note="← ↑ 左上角更优 (低延迟 + 高插帧画质) | Upper-Left Ideal",
    )

    # --- Panel B: DLSS NR Flicker Suppression (THFA dB) vs Moving-Edge Ghosting L1 ---
    pts_b: List[Dict[str, Any]] = []
    nr_data = consumers.get("dlss_nr", {})
    if "dlss_nr" in norm_res["active_consumers"]:
        sbp = nr_data.get("summary_by_provider", {})
        show_ssim_tag = len(providers) <= 14
        for p in providers:
            pid = p["id"]
            m = sbp.get(pid, {})
            thfa = _finite_float(m.get("thfa_db"))
            ghost = _finite_float(m.get("ghost_l1"))
            if thfa is None or ghost is None:
                continue
            dssim = _finite_float(m.get("detail_ssim"))
            col, mk, tier = _provider_style(p, has_v03=has_v03, has_v04=has_v04, has_v041=has_v041, has_v050=has_v050)
            lbl = _provider_chart_label(p)
            if show_ssim_tag and dssim is not None:
                lbl += f" (S:{dssim:.3f})"
            pts_b.append({
                "id": pid, "x": ghost, "y": thfa,
                "color": col, "marker": mk, "tier": tier, "label": lbl,
            })
    _draw_scatter_panel(
        ax_b, pts_b, minimize_x=True, minimize_y=False,
        title="B. DLSS NR 抗闪烁权衡：闪烁抑制 vs 运动鬼影 | DLSS NR THFA (dB) vs. Ghosting L1",
        xlabel="运动边缘鬼影误差 Moving-Edge Ghost L1 (越低越好)",
        ylabel="时域高频闪烁衰减 THFA (dB, 越高越好)",
        ideal_note="← ↑ 左上角更优 (强抗闪烁 + 零鬼影) | Upper-Left Ideal",
    )

    # --- Panel C: DLSS SR Quality (Balanced Static+Moving PSNR) vs OF 1080p GPU ms ---
    pts_c: List[Dict[str, Any]] = []
    oracle_sr_y: Optional[float] = None
    zero_sr_y: Optional[float] = None
    sr_data = consumers.get("dlss_sr", {})
    if "dlss_sr" in norm_res["active_consumers"]:
        sbp = sr_data.get("summary_by_provider", {})
        for p in providers:
            pid = p["id"]
            m = sbp.get(pid, {})
            sp = _finite_float(m.get("static_psnr_db"))
            mp = _finite_float(m.get("moving_psnr_db"))
            vals = [v for v in (sp, mp) if v is not None]
            if not vals:
                continue
            avg_sr = float(np.mean(vals))
            if _is_oracle_provider(pid):
                oracle_sr_y = avg_sr
                continue
            if _is_zero_provider(pid):
                zero_sr_y = avg_sr
                continue
            lat = _finite_float(p.get("gpu_1080p_ms"))
            if lat is None:
                continue
            col, mk, tier = _provider_style(p, has_v03=has_v03, has_v04=has_v04, has_v041=has_v041, has_v050=has_v050)
            pts_c.append({
                "id": pid, "x": lat, "y": avg_sr,
                "y_lo": min(vals), "y_hi": max(vals),
                "color": col, "marker": mk, "tier": tier,
                "label": _provider_chart_label(p),
            })
    _draw_scatter_panel(
        ax_c, pts_c, minimize_x=True, minimize_y=False,
        title="C. DLSS SR 时域超分综合画质 vs 光流 GPU 耗时 | DLSS SR (Static/Moving PSNR) vs. OF Latency",
        xlabel="光流 1080p GPU P50 耗时 (ms, 越低越好) | OF 1080p GPU Latency (ms)",
        ylabel="DLSS SR 静/动均值 PSNR (dB, 越高越好)",
        oracle_y=oracle_sr_y, zero_y=zero_sr_y,
        ideal_note="← ↑ 左上角更优 (低延迟 + 高静态/运动超分画质) | Upper-Left Ideal",
    )

    # --- Panel D: 5-Consumer Normalized Score Heatmap Ranking (0-100) ---
    ax_d.set_facecolor("#161d27")
    ax_d.set_title(
        f"D. 五大生产消费者归一化评分总榜 ({len(providers)} 项, 0-100) | 5-Consumer Normalized Ranking",
        color="#f8fafc", fontsize=10.8, fontweight="bold", pad=9,
    )
    ranked_ids = norm_res["ranked_ids"]
    col_keys = list(CONSUMER_ORDER) + ["overall"]
    col_labels = [
        "DLSS FG", "XeSS FG", "FSR3 FG", "DLSS NR\n抗闪烁", "DLSS SR\n超分", "综合均分\nOverall"
    ]
    mat = np.full((len(ranked_ids), len(col_keys)), np.nan, dtype=np.float64)
    for r_idx, pid in enumerate(ranked_ids):
        for c_idx, ck in enumerate(CONSUMER_ORDER):
            val = norm_res["per_consumer"].get(ck, {}).get(pid)
            if val is not None:
                mat[r_idx, c_idx] = float(val)
        ov = norm_res["overall"].get(pid)
        if ov is not None:
            mat[r_idx, -1] = float(ov)

    cmap = plt.get_cmap("RdYlGn").with_extremes(bad="#1e293b")
    masked = np.ma.masked_invalid(mat)
    ax_d.imshow(masked, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    ax_d.set_xticks(np.arange(len(col_labels)))
    ax_d.set_xticklabels(col_labels, color="#e2e8f0", fontsize=8.3, fontweight="bold")
    y_lbls = [_provider_chart_label(prov_by_id[pid]) for pid in ranked_ids]
    y_fs = 6.7 if len(ranked_ids) >= 26 else (7.2 if len(ranked_ids) >= 20 else (7.6 if len(ranked_ids) >= 14 else 8.0))
    ax_d.set_yticks(np.arange(len(ranked_ids)))
    ax_d.set_yticklabels(y_lbls, color="#f1f5f9", fontsize=y_fs, fontweight="bold")
    for tick_lbl, pid in zip(ax_d.get_yticklabels(), ranked_ids):
        fam = _provider_family(prov_by_id[pid])
        if _is_oracle_provider(pid):
            tick_lbl.set_color("#fde047")
        elif _is_zero_provider(pid) or fam.startswith("Laminar v0.1") or ((has_v04 or has_v041 or has_v050) and fam.startswith("Laminar v0.2")) or (((has_v041 and has_v04) or has_v050) and fam.startswith("Laminar v0.3")) or (has_v050 and has_v041 and fam.startswith("Laminar v0.4 (")):
            tick_lbl.set_color("#94a3b8")
        elif fam.startswith(focus_fam_prefix):
            tick_lbl.set_color("#67e8f9" if "DIS++" in fam else "#f0abfc")
        elif fam.startswith("NVIDIA OF"):
            tick_lbl.set_color("#bef264")
        elif fam.startswith("AMD OF"):
            tick_lbl.set_color("#fda4af")
    ax_d.tick_params(length=0)

    # Subtle separator before Overall column
    ax_d.axvline(len(CONSUMER_ORDER) - 0.5, color="#f8fafc", linewidth=1.8, alpha=0.85)
    cell_fs = 6.6 if len(ranked_ids) >= 26 else (7.0 if len(ranked_ids) >= 20 else (7.5 if len(ranked_ids) > 10 else 8.4))
    for r_idx in range(len(ranked_ids)):
        for c_idx in range(len(col_keys)):
            v = mat[r_idx, c_idx]
            if np.isfinite(v):
                txt_col = "#0f172a" if (28.0 <= v <= 85.0) else "#ffffff"
                ax_d.text(
                    c_idx, r_idx, f"{v:.1f}",
                    ha="center", va="center", color=txt_col,
                    fontsize=cell_fs,
                    fontweight="bold" if c_idx == len(col_keys) - 1 else "normal",
                )
            else:
                ax_d.text(c_idx, r_idx, "N/A", ha="center", va="center", color="#64748b", fontsize=7.0)
    for spine in ax_d.spines.values():
        spine.set_color("#334155")

    # Unified Top Legend (ordered canonically by FAMILY_ORDER)
    fam_order_map = {f: i for i, f in enumerate(baselines.FAMILY_ORDER)}
    present_families.sort(key=lambda tup: (fam_order_map.get(tup[0], len(fam_order_map)), tup[0]))

    legend_handles: List[Line2D] = []
    for fam, col, mk, tier in present_families:
        if tier == "hollow":
            legend_handles.append(
                Line2D([0], [0], marker=mk, color="none", markerfacecolor="#0f141b",
                       markeredgecolor=col, markeredgewidth=1.55, markersize=6.8, alpha=0.80, label=fam)
            )
        elif tier == "semi":
            legend_handles.append(
                Line2D([0], [0], marker=mk, color="none", markerfacecolor=col,
                       markeredgecolor="#cbd5e1", markeredgewidth=0.85, markersize=7.8, alpha=0.58, label=fam)
            )
        elif tier == "focus":
            legend_handles.append(
                Line2D([0], [0], marker=mk, color="none", markerfacecolor=col,
                       markeredgecolor="#ffffff", markeredgewidth=1.25, markersize=9.2, label=fam)
            )
        else:
            legend_handles.append(
                Line2D([0], [0], marker=mk, color="none", markerfacecolor=col,
                       markeredgecolor="#ffffff", markersize=8.2, label=fam)
            )
    legend_handles.append(
        Line2D([0], [0], linestyle="--", color="#facc15", linewidth=2.0, marker="o",
               markerfacecolor="none", markeredgecolor="#facc15", markersize=8.0,
               label="帕累托前沿 | Pareto Frontier (★)")
    )
    if has_traj_arrow and traj_src_lbl and traj_dst_lbl:
        arr_col = "#00e5ff" if traj_dst_lbl in ("v0.3", "v0.4", "v0.4.1", "v0.5.0") else "#38bdf8"
        legend_handles.append(
            Line2D([0], [0], linestyle="-", color=arr_col, linewidth=1.6, marker=">",
                   markerfacecolor=arr_col, markeredgecolor=arr_col, markersize=5.8,
                   label=f"{traj_src_lbl} → {traj_dst_lbl} 演进轨迹 | Trajectory")
        )

    gpu_tag = f"  |  GPU: {sc['gpu_name']}" if sc.get("gpu_name") else ""
    fig.suptitle(
        f"Tier 2 真实生产五大消费者联合评测 | 5-Consumer Real Production Evaluation{gpu_tag}",
        color="#f8fafc", fontsize=14.0, fontweight="bold", y=0.988,
    )
    leg_ncol = min(len(legend_handles), 6 if len(legend_handles) >= 11 else 5)
    leg_rows = (len(legend_handles) + leg_ncol - 1) // max(leg_ncol, 1)
    if legend_handles:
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
    top_margin = 0.832 if leg_rows >= 3 else (0.858 if leg_rows == 2 else 0.882)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.052, top=top_margin, wspace=0.18, hspace=0.25)
    fig.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Bilingual Tier 2 Markdown Summary (`consumer_summary.md`)
# ---------------------------------------------------------------------------

def build_consumer_summary_markdown(scorecard: Dict[str, Any], out_path: Path) -> Path:
    sc = validate_consumer_scorecard(scorecard)
    providers = sc["providers"]
    prov_by_id = {p["id"]: p for p in providers}
    consumers = sc["consumers"]
    norm_res = compute_consumer_normalized_scores(sc)
    ranked_ids = norm_res["ranked_ids"]

    real_ranked = [pid for pid in ranked_ids if not _is_reference_provider(pid) and norm_res["overall"].get(pid) is not None]

    lines: List[str] = [
        "# Tier 2 五大真实生产消费者联合评测报告 | 5-Consumer Real Production Evaluation Summary",
        "",
        f"- **测试显卡 | GPU**: `{sc.get('gpu_name', 'Unknown')}`",
        f"- **生成时间 | Generated (UTC)**: `{sc.get('generated_at', '-')}`",
        f"- **光流提供方数量 | Optical Flow Providers**: {len(providers)}",
        f"- **活跃生产消费者 | Active Consumers**: {', '.join(f'`{c}`' for c in norm_res['active_consumers'])}",
        "- **归一化评分说明 | Normalized Score (0-100)**: 每个消费端按多维画质/伪影指标线性归一化到 0–100（100 = 最佳/接近 Oracle GT，0 = 最差/接近 Zero MV），总分为全部活跃消费端均分。",
        "",
        "## 0. 核心结论速览 | Executive Takeaways",
        "",
    ]

    if real_ranked:
        top_pid = real_ranked[0]
        top_p = prov_by_id[top_pid]
        lines.append(
            f"- **综合第一实时光流提供方 | Top Real-Time Provider Overall**: `{top_pid}` ({top_p['label_zh']} / {top_p['label_en']}) — "
            f"**{norm_res['overall'][top_pid]:.1f} / 100**, 1080p OF `{_fmt(top_p.get('gpu_1080p_ms'), 2)} ms`"
        )
    for ck in CONSUMER_ORDER:
        if ck not in norm_res["active_consumers"]:
            continue
        c_scores = norm_res["per_consumer"][ck]
        real_c = [
            (pid, c_scores[pid])
            for pid in ranked_ids
            if not _is_reference_provider(pid) and c_scores.get(pid) is not None
        ]
        if real_c:
            best_pid, best_sc = max(real_c, key=lambda kv: kv[1])
            lines.append(
                f"- **{CONSUMER_META[ck]['zh']} | {CONSUMER_META[ck]['en']} 最佳实时方案**: `{best_pid}` (`{best_sc:.1f} / 100`)"
            )

    magpie_mtx = build_magpie_recommendation_matrix(sc, norm_res)
    traj_src_lbl, traj_dst_lbl, traj_pairs = _find_provider_version_trajectories(providers)

    if magpie_mtx["rows"]:
        ver_lbl = magpie_mtx["version_label"]
        lines.extend([
            "",
            f"## 1. Magpie 集成推荐矩阵（Laminar {ver_lbl} 六档预设并列对比）| Magpie Integration Recommendation Matrix",
            "",
            f"下表并列对比拟集成至 Magpie 的 **6 档 Laminar {ver_lbl} 预设**（`DIS++` 极速/均衡/高质量 vs `CPM-LK` 极速/均衡/高质量）在五大真实生产消费者上的归一化评分、1080p/1440p/4K GPU 延迟与 1440p 显存占用，并附最佳 NVOF / AMDOF 参考行：",
            "",
            "| 后端 Backend | 预设档位 Preset | 提供方 ID | DLSS FG | XeSS FG | FSR3 FG | FG 均分 | DLSS NR | DLSS SR | 综合均分 | 1080p ms | 1440p ms | 4K ms | 1440p VRAM | 推荐定位 / Magpie Role |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in magpie_mtx["rows"]:
            b_tag = (" **" + " · ".join(r["badges_zh"]) + "**") if r["badges_zh"] else ""
            lines.append(
                f"| **{r['backend']}** | {r['preset_zh']} / {r['preset_en']} | `{r['provider_id']}` | "
                f"{_fmt(r['dlss_fg'], 1)} | {_fmt(r['xess_fg'], 1)} | {_fmt(r['fsr3_fg'], 1)} | "
                f"**{_fmt(r['fg_avg'], 1)}** | {_fmt(r['dlss_nr'], 1)} | {_fmt(r['dlss_sr'], 1)} | "
                f"**{_fmt(r['overall'], 1)}** | {_fmt(r['gpu_1080p_ms'], 2)} | {_fmt(r['gpu_1440p_ms'], 2)} | "
                f"{_fmt(r['gpu_4k_ms'], 2)} | {_fmt(r['vram_1440p_mb'], 1)} MB | "
                f"{r['role_zh']} / {r['role_en']}{b_tag} |"
            )
        for ref in magpie_mtx["vendor_refs"]:
            lines.append(
                f"| _{ref['ref_label']}_ | _参考基线 Ref_ | `{ref['provider_id']}` | "
                f"{_fmt(ref['dlss_fg'], 1)} | {_fmt(ref['xess_fg'], 1)} | {_fmt(ref['fsr3_fg'], 1)} | "
                f"{_fmt(ref['fg_avg'], 1)} | {_fmt(ref['dlss_nr'], 1)} | {_fmt(ref['dlss_sr'], 1)} | "
                f"{_fmt(ref['overall'], 1)} | {_fmt(ref['gpu_1080p_ms'], 2)} | {_fmt(ref['gpu_1440p_ms'], 2)} | "
                f"{_fmt(ref['gpu_4k_ms'], 2)} | {_fmt(ref['vram_1440p_mb'], 1)} MB | "
                f"同平台最佳闭源参考 / Top Proprietary Baseline |"
            )

    if traj_pairs and traj_src_lbl and traj_dst_lbl:
        lines.extend([
            "",
            f"### Laminar {traj_src_lbl} → {traj_dst_lbl} 消费端演进对比 | Tier 2 Version Delta",
            "",
            f"| 变体 Variant | {traj_src_lbl} 综合 | {traj_dst_lbl} 综合 | Δ综合 | ΔDLSS FG | ΔXeSS FG | ΔFSR3 FG | ΔDLSS NR | ΔDLSS SR | {traj_src_lbl}→{traj_dst_lbl} 1080p ms | 1440p VRAM MB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for src_id, dst_id, variant in traj_pairs:
            o1, o2 = norm_res["overall"].get(src_id), norm_res["overall"].get(dst_id)
            do = f"{(o2 - o1):+.1f}" if (o1 is not None and o2 is not None) else "-"
            cdeltas = []
            for ck in CONSUMER_ORDER:
                v1 = norm_res["per_consumer"].get(ck, {}).get(src_id)
                v2 = norm_res["per_consumer"].get(ck, {}).get(dst_id)
                cdeltas.append(f"{(v2 - v1):+.1f}" if (v1 is not None and v2 is not None) else "-")
            p1, p2 = prov_by_id[src_id], prov_by_id[dst_id]
            lat_str = f"{_fmt(p1.get('gpu_1080p_ms'), 2)} → {_fmt(p2.get('gpu_1080p_ms'), 2)}"
            vram_str = f"{_fmt(p1.get('vram_1440p_mb'), 1)} → {_fmt(p2.get('vram_1440p_mb'), 1)}"
            lines.append(
                f"| `{variant}` | {_fmt(o1, 1)} | {_fmt(o2, 1)} | **{do}** | "
                f"{' | '.join(cdeltas)} | {lat_str} | {vram_str} |"
            )

    sec_rank_num = "2" if magpie_mtx["rows"] else "1"
    sec_detail_num = "3" if magpie_mtx["rows"] else "2"

    lines.extend([
        "",
        f"## {sec_rank_num}. 五大生产消费者归一化总榜 | 5-Consumer Normalized Ranking (0–100)",
        "",
        "| 排名 Rank | 家族 Family | 提供方 Provider | DLSS FG | XeSS FG | FSR3 FG | DLSS NR 抗闪烁 | DLSS SR 超分 | 综合均分 Overall | OF 1080p ms | OF 1440p ms | OF 4K ms | 1440p VRAM MB |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for rank, pid in enumerate(ranked_ids, start=1):
        p = prov_by_id[pid]
        c_vals = [
            _fmt(norm_res["per_consumer"].get(ck, {}).get(pid), 1)
            for ck in CONSUMER_ORDER
        ]
        lines.append(
            f"| {rank} | {p['family']} | `{pid}` ({p['label_zh']}) | "
            f"{' | '.join(c_vals)} | **{_fmt(norm_res['overall'].get(pid), 1)}** | "
            f"{_fmt(p.get('gpu_1080p_ms'), 2)} | {_fmt(p.get('gpu_1440p_ms'), 2)} | "
            f"{_fmt(p.get('gpu_4k_ms'), 2)} | {_fmt(p.get('vram_1440p_mb'), 1)} |"
        )

    lines.extend(["", f"## {sec_detail_num}. 五大消费端分项实测数据 | Detailed Per-Consumer Metrics", ""])
    for idx, ck in enumerate(CONSUMER_ORDER, start=1):
        meta = CONSUMER_META[ck]
        cdata = consumers.get(ck, {})
        status = str(cdata.get("status", "missing"))
        lines.append(f"### {sec_detail_num}.{idx} {meta['zh']} | {meta['en']} (`{ck}`, status=`{status}`)")
        lines.append("")
        if cdata.get("note") or cdata.get("error"):
            lines.append(f"> **说明 / Note**: {cdata.get('note') or cdata.get('error')}")
            lines.append("")
        sbp = cdata.get("summary_by_provider", {})
        if not isinstance(sbp, dict) or not sbp:
            lines.append("_暂无该消费端数据 / No results recorded for this consumer._")
            lines.append("")
            continue

        clips = cdata.get("clips", [])
        if clips:
            clip_names = [c["name"] if isinstance(c, dict) and "name" in c else str(c) for c in clips]
            lines.append(f"- **测试片段 | Clips ({len(clip_names)})**: {', '.join(f'`{cn}`' for cn in clip_names)}")
            lines.append("")

        mspecs = meta["metrics"]
        hdr = "| 家族 Family | 提供方 Provider | 评分 Score | " + " | ".join(f"{zh} / {en}" for _, zh, en, _, _, _ in mspecs) + " |"
        sep = "|---|---|---:|" + "|".join("---:" for _ in mspecs) + "|"
        lines.extend([hdr, sep])
        for pid in ranked_ids:
            if pid not in sbp:
                continue
            p = prov_by_id[pid]
            pm = sbp[pid]
            sc_val = _fmt(norm_res["per_consumer"].get(ck, {}).get(pid), 1)
            vals = [_fmt(pm.get(mkey), dig) for mkey, _, _, _, dig, _ in mspecs]
            lines.append(f"| {p['family']} | `{pid}` | {sc_val} | {' | '.join(vals)} |")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Self-Contained Bilingual HTML Report (`consumer_report.html`)
# ---------------------------------------------------------------------------

def _resolve_strip_path(raw_path: str, base_dir: Optional[Path]) -> Optional[Path]:
    p = Path(raw_path)
    if p.exists():
        return p
    if base_dir is not None:
        cand = base_dir / raw_path
        if cand.exists():
            return cand
    return None


def _img_to_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _bi(zh: str, en: str, sep: str = " / ") -> str:
    return (
        f"<span class='zh'>{html.escape(zh)}</span>"
        f"<span class='bi-sep'>{html.escape(sep)}</span>"
        f"<span class='en'>{html.escape(en)}</span>"
    )


def build_consumer_html_report(
    scorecard: Dict[str, Any],
    pareto_path: Path,
    out_path: Path,
    base_dir: Optional[Path] = None,
) -> Path:
    """Build self-contained bilingual Tier 2 HTML report with 双语/中文/EN toggle & embedded strips."""
    sc = validate_consumer_scorecard(scorecard)
    providers = sc["providers"]
    prov_by_id = {p["id"]: p for p in providers}
    consumers = sc["consumers"]
    norm_res = compute_consumer_normalized_scores(sc)
    ranked_ids = norm_res["ranked_ids"]

    def _cell_class(vals: List[Optional[float]], cur: Optional[float], lower_better: bool) -> str:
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

    has_v050 = _has_v050_providers(providers)
    has_v041 = _has_v041_providers(providers)
    has_v04 = _has_v04_providers(providers)
    has_v03 = _has_v03_providers(providers)
    focus_fam_html = "Laminar v0.5.0" if has_v050 else ("Laminar v0.4.1" if has_v041 else ("Laminar v0.4 (" if has_v04 else "Laminar v0.3"))
    magpie_mtx = build_magpie_recommendation_matrix(sc, norm_res)
    traj_src_lbl, traj_dst_lbl, traj_pairs = _find_provider_version_trajectories(providers)

    def _fam_badge(p: Dict[str, Any]) -> str:
        fam = _provider_family(p)
        col, _, tier = _provider_style(p, has_v03=has_v03, has_v04=has_v04, has_v041=has_v041, has_v050=has_v050)
        if tier == "hollow":
            bg, dash, extra = "transparent", "dashed", "opacity:0.78;"
        elif tier == "semi":
            bg, dash, extra = "rgba(255,255,255,0.02)", "solid", "opacity:0.80;"
        elif tier == "focus":
            bg = "rgba(0,229,255,0.12)" if "DIS++" in fam else "rgba(232,121,249,0.13)"
            dash, extra = "solid", "font-weight:700;"
        else:
            bg, dash, extra = "rgba(255,255,255,0.03)", "solid", ""
        return f"<span class='fam-badge' style='border:1px {dash} {col};color:{col};background:{bg};{extra}'>{html.escape(fam)}</span>"

    # Magpie Integration Recommendation Matrix HTML Card
    magpie_html = ""
    if magpie_mtx["rows"]:
        ver_lbl = magpie_mtx["version_label"]
        m_rows = magpie_mtx["rows"]
        m_trs: List[str] = []
        prev_backend = None
        for r in m_rows:
            sep_cls = "fam-sep" if (prev_backend is not None and r["backend"] != prev_backend) else ""
            prev_backend = r["backend"]
            b_col = "#00e5ff" if r["backend"] == "DIS++" else "#e879f9"
            b_bg = "rgba(0,229,255,0.13)" if r["backend"] == "DIS++" else "rgba(232,121,249,0.13)"
            badges_html = ""
            if r["badges_zh"]:
                pills = [
                    f"<span class='win-pill'>{_bi(bz, be)}</span>"
                    for bz, be in zip(r["badges_zh"], r["badges_en"])
                ]
                badges_html = " " + "".join(pills)

            def _m_td(key: str, lower_better: bool = False, digits: int = 1, extra_cls: str = "") -> str:
                all_v = [x.get(key) for x in m_rows]
                cur = r.get(key)
                c = _cell_class(all_v, cur, lower_better=lower_better)
                cls = f"{extra_cls} {c}".strip()
                dv = "" if cur is None else f" data-val='{float(cur):.4f}'"
                return f"<td class='{cls}'{dv}>{_fmt(cur, digits)}</td>"

            m_trs.append(
                f"<tr class='row-v03 {sep_cls}'>"
                f"<td><span class='fam-badge' style='border:1px solid {b_col};color:{b_col};background:{b_bg};font-weight:700'>{html.escape(r['backend'])}</span></td>"
                f"<td class='mname'>{_bi(r['preset_zh'], r['preset_en'])} <span class='sub-lbl'>{html.escape(r['provider_id'])}</span></td>"
                f"{_m_td('dlss_fg', False, 1)}"
                f"{_m_td('xess_fg', False, 1)}"
                f"{_m_td('fsr3_fg', False, 1)}"
                f"{_m_td('fg_avg', False, 1, 'ov-col')}"
                f"{_m_td('dlss_nr', False, 1)}"
                f"{_m_td('dlss_sr', False, 1)}"
                f"{_m_td('overall', False, 1, 'ov-col')}"
                f"{_m_td('gpu_1080p_ms', True, 2)}"
                f"{_m_td('gpu_1440p_ms', True, 2)}"
                f"{_m_td('gpu_4k_ms', True, 2)}"
                f"{_m_td('vram_1440p_mb', True, 1)}"
                f"<td class='role-cell'>{_bi(r['role_zh'], r['role_en'])}{badges_html}</td>"
                f"</tr>"
            )

        for idx_ref, ref in enumerate(magpie_mtx["vendor_refs"]):
            r_col = "#84cc16" if "NVOF" in ref["ref_label"] else "#fb7185"
            sep_cls = "fam-sep" if idx_ref == 0 else ""
            m_trs.append(
                f"<tr class='row-vendor-ref {sep_cls}'>"
                f"<td><span class='fam-badge' style='border:1px dashed {r_col};color:{r_col}'>{html.escape(ref['ref_label'])}</span></td>"
                f"<td class='mname'>{html.escape(ref['provider_id'])}</td>"
                f"<td data-val='{ref['dlss_fg'] or ''}'>{_fmt(ref['dlss_fg'], 1)}</td>"
                f"<td data-val='{ref['xess_fg'] or ''}'>{_fmt(ref['xess_fg'], 1)}</td>"
                f"<td data-val='{ref['fsr3_fg'] or ''}'>{_fmt(ref['fsr3_fg'], 1)}</td>"
                f"<td data-val='{ref['fg_avg'] or ''}'>{_fmt(ref['fg_avg'], 1)}</td>"
                f"<td data-val='{ref['dlss_nr'] or ''}'>{_fmt(ref['dlss_nr'], 1)}</td>"
                f"<td data-val='{ref['dlss_sr'] or ''}'>{_fmt(ref['dlss_sr'], 1)}</td>"
                f"<td class='ov-col' data-val='{ref['overall'] or ''}'>{_fmt(ref['overall'], 1)}</td>"
                f"<td data-val='{ref['gpu_1080p_ms'] or ''}'>{_fmt(ref['gpu_1080p_ms'], 2)}</td>"
                f"<td data-val='{ref['gpu_1440p_ms'] or ''}'>{_fmt(ref['gpu_1440p_ms'], 2)}</td>"
                f"<td data-val='{ref['gpu_4k_ms'] or ''}'>{_fmt(ref['gpu_4k_ms'], 2)}</td>"
                f"<td data-val='{ref['vram_1440p_mb'] or ''}'>{_fmt(ref['vram_1440p_mb'], 1)}</td>"
                f"<td class='role-cell muted'>{_bi('同平台最佳闭源基线参考', 'Top proprietary baseline on same GPU')}</td>"
                f"</tr>"
            )

        magpie_html = (
            f"<section class='card card-magpie'>"
            f"<div class='sec-head'>"
            f"<h2>{_bi(f'Magpie 集成推荐矩阵：Laminar {ver_lbl} 六档预设并列对比', f'Magpie Integration Recommendation Matrix: 6 Laminar {ver_lbl} Presets Side-by-Side')}</h2>"
            f"<span class='status-pill st-magpie'>{_bi('DIS++ vs CPM-LK · 6 档预设', 'DIS++ vs CPM-LK · 6 Presets')}</span>"
            f"</div>"
            f"<p class='muted' style='margin-top:0'>"
            f"{_bi('并列对比拟集成进 Magpie 的 6 档 Laminar 预设（DIS++ 极速/均衡/高质量 vs CPM-LK 极速/均衡/高质量）在 5 大真实生产消费者上的表现、多分辨率 GPU 耗时与 1440p 显存，底部附同平台最佳 NVOF / AMDOF 参考。', 'Side-by-side comparison of the 6 proposed Magpie Laminar presets (DIS++ Fast/Bal/Qual vs. CPM-LK Fast/Bal/Qual) across all 5 real production consumers, 1080p/1440p/4K GPU ms & 1440p VRAM, with top NVOF / AMDOF references below.')}"
            f"</p>"
            "<div class='tbl-wrap'><table class='data-table'><thead><tr>"
            f"<th class='sortable' data-type='str'>{_bi('后端', 'Backend')}</th>"
            f"<th class='sortable' data-type='str'>{_bi('预设档位', 'Preset')}</th>"
            "<th class='sortable' data-type='num'>DLSS FG</th>"
            "<th class='sortable' data-type='num'>XeSS FG</th>"
            "<th class='sortable' data-type='num'>FSR3 FG</th>"
            f"<th class='sortable' data-type='num'>{_bi('FG 均分', 'FG Avg')}</th>"
            "<th class='sortable' data-type='num'>DLSS NR</th>"
            "<th class='sortable' data-type='num'>DLSS SR</th>"
            f"<th class='sortable' data-type='num'>{_bi('综合均分', 'Overall')}</th>"
            "<th class='sortable' data-type='num'>1080p ms</th>"
            "<th class='sortable' data-type='num'>1440p ms</th>"
            "<th class='sortable' data-type='num'>4K ms</th>"
            "<th class='sortable' data-type='num'>1440p VRAM</th>"
            f"<th>{_bi('推荐定位', 'Magpie Role')}</th>"
            f"</tr></thead><tbody>{''.join(m_trs)}</tbody></table></div>"
            "</section>"
        )

    # Optional Version Delta HTML Card (v0.2 -> v0.3 or v0.1 -> v0.2)
    delta_html = ""
    if traj_pairs and traj_src_lbl and traj_dst_lbl:
        d_rows: List[str] = []
        for src_id, dst_id, variant in traj_pairs:
            o1, o2 = norm_res["overall"].get(src_id), norm_res["overall"].get(dst_id)
            do_val = (o2 - o1) if (o1 is not None and o2 is not None) else None
            do_cls = "best" if (do_val is not None and do_val > 0.05) else ("worst" if (do_val is not None and do_val < -0.05) else "")
            do_str = f"{do_val:+.1f}" if do_val is not None else "-"
            c_tds = []
            for ck in CONSUMER_ORDER:
                v1 = norm_res["per_consumer"].get(ck, {}).get(src_id)
                v2 = norm_res["per_consumer"].get(ck, {}).get(dst_id)
                dv = (v2 - v1) if (v1 is not None and v2 is not None) else None
                cc = "best" if (dv is not None and dv > 0.05) else ("worst" if (dv is not None and dv < -0.05) else "")
                c_tds.append(f"<td class='{cc}'>{f'{dv:+.1f}' if dv is not None else '-'}</td>")
            p1, p2 = prov_by_id[src_id], prov_by_id[dst_id]
            d_rows.append(
                f"<tr><td class='mname'>{html.escape(variant)}</td>"
                f"<td>{_fmt(o1, 1)}</td><td class='ov-col'>{_fmt(o2, 1)}</td>"
                f"<td class='{do_cls}'>{do_str}</td>{''.join(c_tds)}"
                f"<td>{_fmt(p1.get('gpu_1080p_ms'), 2)} → {_fmt(p2.get('gpu_1080p_ms'), 2)}</td>"
                f"<td>{_fmt(p1.get('vram_1440p_mb'), 1)} → {_fmt(p2.get('vram_1440p_mb'), 1)}</td></tr>"
            )
        delta_html = (
            f"<section class='card'>"
            f"<h2>{_bi(f'Laminar {traj_src_lbl} → {traj_dst_lbl} 消费端演进对比', f'Laminar {traj_src_lbl} → {traj_dst_lbl} Tier 2 Version Delta')}</h2>"
            "<div class='tbl-wrap'><table class='data-table'><thead><tr>"
            f"<th>{_bi('变体', 'Variant')}</th><th>{html.escape(traj_src_lbl)}</th><th>{html.escape(traj_dst_lbl)}</th>"
            f"<th>{_bi('Δ综合', 'ΔOverall')}</th><th>ΔDLSS FG</th><th>ΔXeSS FG</th><th>ΔFSR3 FG</th>"
            "<th>ΔDLSS NR</th><th>ΔDLSS SR</th><th>1080p ms</th><th>1440p VRAM MB</th>"
            f"</tr></thead><tbody>{''.join(d_rows)}</tbody></table></div></section>"
        )

    # Executive KPI Cards
    kpi_cards: List[str] = []
    real_ranked = [pid for pid in ranked_ids if not _is_reference_provider(pid) and norm_res["overall"].get(pid) is not None]
    if real_ranked:
        top_pid = real_ranked[0]
        top_p = prov_by_id[top_pid]
        kpi_cards.append(
            f"<div class='kpi-card kpi-accent'><div class='kpi-lbl'>{_bi('综合第一实时光流方案', 'Top Real-Time OF Provider')}</div>"
            f"<div class='kpi-val'>{norm_res['overall'][top_pid]:.1f} <span class='kpi-unit'>/ 100</span></div>"
            f"<div class='kpi-sub'>{html.escape(top_pid)} · {_fmt(top_p.get('gpu_1080p_ms'), 2)} ms @1080p</div></div>"
        )
    for ck, lbl_zh, lbl_en in (
        ("dlss_fg", "DLSS FG 最佳实时方案", "Best Real-Time DLSS FG"),
        ("dlss_nr", "DLSS NR 抗闪烁最佳方案", "Best Real-Time DLSS NR"),
        ("dlss_sr", "DLSS SR 超分最佳方案", "Best Real-Time DLSS SR"),
    ):
        if ck not in norm_res["active_consumers"]:
            continue
        c_sc = norm_res["per_consumer"][ck]
        real_c = [(pid, c_sc[pid]) for pid in ranked_ids if not _is_reference_provider(pid) and c_sc.get(pid) is not None]
        if real_c:
            bpid, bval = max(real_c, key=lambda kv: kv[1])
            kpi_cards.append(
                f"<div class='kpi-card'><div class='kpi-lbl'>{_bi(lbl_zh, lbl_en)}</div>"
                f"<div class='kpi-val'>{bval:.1f} <span class='kpi-unit'>/ 100</span></div>"
                f"<div class='kpi-sub'>{html.escape(bpid)}</div></div>"
            )
    kpi_html = f"<div class='kpi-grid'>{''.join(kpi_cards)}</div>" if kpi_cards else ""

    # Overall Ranking Table
    rank_rows: List[str] = []
    for rank, pid in enumerate(ranked_ids, start=1):
        p = prov_by_id[pid]
        tds = [
            f"<td data-val='{rank}'>{rank}</td>",
            f"<td>{_fam_badge(p)}</td>",
            f"<td class='mname'>{html.escape(pid)} <span class='sub-lbl'>{_bi(p['label_zh'], p['label_en'])}</span></td>",
        ]
        for ck in CONSUMER_ORDER:
            all_v = [norm_res["per_consumer"].get(ck, {}).get(x) for x in ranked_ids if not _is_reference_provider(x)]
            cur = norm_res["per_consumer"].get(ck, {}).get(pid)
            cls = "" if _is_reference_provider(pid) else _cell_class(all_v, cur, lower_better=False)
            dv = "" if cur is None else f" data-val='{cur:.4f}'"
            tds.append(f"<td class='{cls}'{dv}>{_fmt(cur, 1)}</td>")
        ov = norm_res["overall"].get(pid)
        all_ov = [norm_res["overall"].get(x) for x in ranked_ids if not _is_reference_provider(x)]
        ov_cls = "ov-col " + ("" if _is_reference_provider(pid) else _cell_class(all_ov, ov, lower_better=False))
        dv_ov = "" if ov is None else f" data-val='{ov:.4f}'"
        tds.append(f"<td class='{ov_cls}'{dv_ov}>{_fmt(ov, 1)}</td>")
        for gk, dig in (("gpu_1080p_ms", 2), ("gpu_1440p_ms", 2), ("gpu_4k_ms", 2), ("vram_1440p_mb", 1)):
            gv = _finite_float(p.get(gk))
            dv = "" if gv is None else f" data-val='{gv:.4f}'"
            tds.append(f"<td{dv}>{_fmt(gv, dig)}</td>")
        row_cls = "row-v03" if _provider_family(p).startswith(focus_fam_html) else ""
        rank_rows.append(f"<tr class='{row_cls}'>" + "".join(tds) + "</tr>")

    # Per-Consumer Sections
    consumer_sections: List[str] = []
    for ck in CONSUMER_ORDER:
        meta = CONSUMER_META[ck]
        cdata = consumers.get(ck, {})
        status = str(cdata.get("status", "missing"))
        st_cls = "st-ok" if status.lower() == "ok" else "st-warn"
        sbp = cdata.get("summary_by_provider", {}) if isinstance(cdata, dict) else {}

        note_html = ""
        if cdata.get("note") or cdata.get("error"):
            note_html = f"<div class='note-box'>{html.escape(str(cdata.get('note') or cdata.get('error')))}</div>"

        table_html = ""
        if isinstance(sbp, dict) and sbp:
            mspecs = meta["metrics"]
            thead = "".join(
                f"<th class='sortable' data-type='num'><span class='zh'>{html.escape(zh)}</span><span class='bi-sep'><br/></span><span class='en'>{html.escape(en)}</span></th>"
                for _, zh, en, _, _, _ in mspecs
            )
            c_rows: List[str] = []
            for pid in ranked_ids:
                if pid not in sbp:
                    continue
                p = prov_by_id[pid]
                pm = sbp[pid]
                sc_val = norm_res["per_consumer"].get(ck, {}).get(pid)
                tds = [
                    f"<td>{_fam_badge(p)}</td>",
                    f"<td class='mname'>{html.escape(pid)}</td>",
                    f"<td class='ov-col' data-val='{'' if sc_val is None else sc_val}'>{_fmt(sc_val, 1)}</td>",
                ]
                for mkey, _, _, lb, dig, _ in mspecs:
                    all_v = [_finite_float(sbp.get(x, {}).get(mkey)) for x in ranked_ids if x in sbp and not _is_reference_provider(x)]
                    cur = _finite_float(pm.get(mkey))
                    cls = "" if _is_reference_provider(pid) else _cell_class(all_v, cur, lower_better=lb)
                    dv = "" if cur is None else f" data-val='{cur:.6f}'"
                    tds.append(f"<td class='{cls}'{dv}>{_fmt(cur, dig)}</td>")
                row_cls = "row-v03" if _provider_family(p).startswith(focus_fam_html) else ""
                c_rows.append(f"<tr class='{row_cls}'>" + "".join(tds) + "</tr>")
            table_html = (
                "<div class='tbl-wrap'><table class='data-table'><thead><tr>"
                f"<th class='sortable' data-type='str'>{_bi('家族', 'Family')}</th>"
                f"<th class='sortable' data-type='str'>{_bi('提供方', 'Provider')}</th>"
                f"<th class='sortable' data-type='num'>{_bi('归一化分', 'Score')}</th>"
                f"{thead}</tr></thead><tbody>{''.join(c_rows)}</tbody></table></div>"
            )
        else:
            table_html = f"<p class='muted'>{_bi('该消费端暂无实测数据。', 'No data recorded for this consumer.')}</p>"

        # Embedded visual comparison strips & error heatmaps
        strips_html_parts: List[str] = []
        for item in cdata.get("strip_paths", []) or []:
            if isinstance(item, dict):
                raw_p = str(item.get("path", ""))
                cap_zh = str(item.get("title_zh", Path(raw_p).stem))
                cap_en = str(item.get("title_en", Path(raw_p).stem))
            else:
                raw_p = str(item)
                cap_zh = Path(raw_p).stem
                cap_en = Path(raw_p).stem
            resolved = _resolve_strip_path(raw_p, base_dir)
            if resolved is not None and resolved.exists():
                uri = _img_to_data_uri(resolved)
                strips_html_parts.append(
                    f"<figure class='strip-fig'>"
                    f"<figcaption>{_bi(cap_zh, cap_en)}</figcaption>"
                    f"<img class='strip' src='{uri}' alt='{html.escape(cap_en)}'/>"
                    f"</figure>"
                )
        strips_html = f"<div class='strips-grid'>{''.join(strips_html_parts)}</div>" if strips_html_parts else ""

        consumer_sections.append(
            f"<section class='card'>"
            f"<div class='sec-head'><h3>{_bi(meta['zh'], meta['en'])} <span class='code-tag'>{html.escape(ck)}</span></h3>"
            f"<span class='status-pill {st_cls}'>{html.escape(status.upper())}</span></div>"
            f"{note_html}{table_html}{strips_html}"
            f"</section>"
        )

    pareto_uri = _img_to_data_uri(pareto_path) if pareto_path.exists() else ""

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Project Laminar — Tier 2 五大生产消费者评测报告 | 5-Consumer Production Evaluation</title>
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
  h3 {{ margin:0; font-size:16px; color:#7dd3fc; }}
  .meta {{ color:var(--muted); font-size:13px; margin-bottom:14px; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin-bottom:18px; }}
  .kpi-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi-card.kpi-accent {{ border-color:#0284c7; background:linear-gradient(135deg,#161b22 0%,#0f2336 100%); }}
  .kpi-lbl {{ color:#94a3b8; font-size:12px; font-weight:600; margin-bottom:4px; }}
  .kpi-val {{ font-size:24px; font-weight:700; color:#f8fafc; }}
  .kpi-unit {{ font-size:13px; color:#94a3b8; font-weight:500; }}
  .kpi-sub {{ color:#7dd3fc; font-size:12px; font-family:Consolas,monospace; margin-top:3px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:18px; }}
  .card-magpie {{ border:1px solid #0284c7; background:linear-gradient(180deg,#16202e 0%,#161b22 100%); }}
  .sec-head {{ display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:12px; flex-wrap:wrap; }}
  .code-tag {{ font-family:Consolas,monospace; font-size:12px; color:#94a3b8; font-weight:400; margin-left:6px; }}
  .status-pill {{ padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; }}
  .st-ok {{ background:rgba(16,185,129,0.2); color:#6ee7b7; border:1px solid #10b981; }}
  .st-warn {{ background:rgba(245,158,11,0.2); color:#fde68a; border:1px solid #f59e0b; }}
  .st-magpie {{ background:rgba(0,229,255,0.14); color:#67e8f9; border:1px solid #00e5ff; }}
  .win-pill {{ display:inline-block; padding:1px 6px; border-radius:4px; background:rgba(250,204,21,0.18); color:#fde047; border:1px solid rgba(250,204,21,0.55); font-size:10.5px; font-weight:700; margin-left:4px; }}
  .role-cell {{ text-align:left !important; white-space:normal !important; min-width:220px; }}
  tr.fam-sep td {{ border-top:2px solid #334155; }}
  tr.row-v03 {{ background:rgba(0,229,255,0.045); }}
  tr.row-vendor-ref {{ background:rgba(148,163,184,0.04); font-style:italic; }}
  .note-box {{ background:rgba(56,189,248,0.09); border:1px solid #0284c7; border-radius:8px; padding:10px 12px; margin-bottom:12px; font-size:13px; color:#bae6fd; }}
  .tbl-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-bottom:8px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid #21262d; text-align:right; white-space:nowrap; }}
  th {{ background:#1c232d; color:#cbd5e1; font-weight:600; user-select:none; }}
  th.sortable {{ cursor:pointer; }}
  th.sortable:hover {{ background:#263242; color:#ffffff; }}
  th.sort-asc::after {{ content:" ▲"; color:#38bdf8; font-size:10px; }}
  th.sort-desc::after {{ content:" ▼"; color:#38bdf8; font-size:10px; }}
  th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2) {{ text-align:left; }}
  table.rank-table th:nth-child(3), table.rank-table td:nth-child(3) {{ text-align:left; }}
  .mname {{ font-family:Consolas,monospace; font-weight:600; color:#f1f5f9; }}
  .sub-lbl {{ font-family:"Microsoft YaHei",sans-serif; font-weight:400; color:#94a3b8; font-size:11.5px; margin-left:4px; }}
  .fam-badge {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:11px; font-weight:600; }}
  .ov-col {{ font-weight:700; color:#f8fafc; }}
  .best {{ background:rgba(16,185,129,0.20); color:#6ee7b7; font-weight:700; }}
  .worst {{ background:rgba(239,68,68,0.16); color:#fca5a5; }}
  .chart-wrap {{ margin:6px 0 8px 0; }}
  .chart {{ max-width:1380px; width:100%; border-radius:8px; border:1px solid var(--border); display:block; cursor:zoom-in; }}
  .chart.zoomed {{ width:auto; max-width:none; cursor:zoom-out; }}
  .strips-grid {{ display:flex; flex-direction:column; gap:12px; margin-top:12px; }}
  .strip-fig {{ margin:0; background:#0f141b; border:1px solid var(--border); border-radius:8px; padding:10px; }}
  .strip-fig figcaption {{ font-size:12.5px; color:#cbd5e1; margin-bottom:8px; font-weight:600; }}
  .strip {{ width:100%; height:auto; border-radius:6px; cursor:zoom-in; display:block; }}
  .strip.zoomed {{ width:auto; max-width:none; cursor:zoom-out; }}
</style>
</head>
<body class="lang-bi">
  <div class="topbar">
    <div>
      <h1>{_bi('Project Laminar — Tier 2 五大真实生产消费者评测报告', 'Project Laminar — Tier 2 5-Consumer Real Production Evaluation')}</h1>
      <div class="meta">
        GPU: <code>{html.escape(str(sc.get('gpu_name', '-')))}</code> &nbsp;|&nbsp;
        UTC: {html.escape(str(sc.get('generated_at', '-')))} &nbsp;|&nbsp;
        {_bi('光流提供方', 'Providers')}: {len(providers)} &nbsp;|&nbsp;
        {_bi('活跃消费端', 'Active Consumers')}: {len(norm_res['active_consumers'])} / 5
      </div>
    </div>
    <div class="lang-switch" role="group" aria-label="Language switcher">
      <button class="lang-btn active" data-lang="bi" onclick="setLang('bi')">双语</button>
      <button class="lang-btn" data-lang="zh" onclick="setLang('zh')">中文</button>
      <button class="lang-btn" data-lang="en" onclick="setLang('en')">EN</button>
    </div>
  </div>

  {kpi_html}
  {magpie_html}
  {delta_html}

  <section class="card">
    <h2>{_bi('五大消费端画质-延迟帕累托前沿与综合排名热力图', '5-Consumer Pareto Frontier & Normalized Ranking Heatmap')}</h2>
    <div class="chart-wrap">
      <img class="chart" src="{pareto_uri}" alt="5-Consumer Production Evaluation Pareto and Heatmap"/>
    </div>
  </section>

  <section class="card">
    <h2>{_bi('五大生产消费者归一化综合排名表 (0-100，点击列头排序)', '5-Consumer Normalized Overall Ranking (0-100, Click Headers to Sort)')}</h2>
    <div class="tbl-wrap">
      <table class="data-table rank-table">
        <thead><tr>
          <th class="sortable" data-type="num">#</th>
          <th class="sortable" data-type="str">{_bi('家族', 'Family')}</th>
          <th class="sortable" data-type="str">{_bi('光流提供方', 'Provider')}</th>
          <th class="sortable" data-type="num">DLSS FG</th>
          <th class="sortable" data-type="num">XeSS FG</th>
          <th class="sortable" data-type="num">FSR3 FG</th>
          <th class="sortable" data-type="num">DLSS NR</th>
          <th class="sortable" data-type="num">DLSS SR</th>
          <th class="sortable" data-type="num">{_bi('综合均分', 'Overall')}</th>
          <th class="sortable" data-type="num">1080p ms</th>
          <th class="sortable" data-type="num">1440p ms</th>
          <th class="sortable" data-type="num">4K ms</th>
          <th class="sortable" data-type="num">1440p VRAM</th>
        </tr></thead>
        <tbody>{''.join(rank_rows)}</tbody>
      </table>
    </div>
  </section>

  <h2>{_bi('分消费端详细指标与视觉对比条（点击图片切换 1:1 放大）', 'Per-Consumer Detailed Metrics & Visual Comparison Strips (Click Image to Zoom)')}</h2>
  {''.join(consumer_sections)}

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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def generate_consumer_reports(input_json: Path, out_dir: Path) -> Dict[str, Path]:
    """End-to-end Tier 2 report generation from `consumer_scorecard.json`."""
    raw = json.loads(input_json.read_text(encoding="utf-8"))
    sc = validate_consumer_scorecard(raw)
    out_dir.mkdir(parents=True, exist_ok=True)

    pareto_path = build_consumer_pareto_chart(sc, out_dir / "consumer_pareto.png")
    summary_path = build_consumer_summary_markdown(sc, out_dir / "consumer_summary.md")
    html_path = build_consumer_html_report(sc, pareto_path, out_dir / "consumer_report.html", base_dir=input_json.parent)
    return {
        "pareto": pareto_path,
        "summary": summary_path,
        "html": html_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate clean-room Chinese + English bilingual Tier 2 5-consumer reports from consumer_scorecard.json."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to consumer_scorecard.json.")
    parser.add_argument("--out", type=str, required=True, help="Output directory for consumer_pareto.png, consumer_summary.md, and consumer_report.html.")
    args = parser.parse_args()

    out = generate_consumer_reports(Path(args.input), Path(args.out))
    print(f"[consumer-report] Done! Artifacts written to: {Path(args.out).resolve()} ({', '.join(p.name for p in out.values())})")


if __name__ == "__main__":
    main()
