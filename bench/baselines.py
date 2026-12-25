"""Reference optical flow runners for Project Laminar Tier 1 evaluation.

Supported runners:
  - zero                         : Zero MV oracle baseline (mv = 0 everywhere)
  - opencv_dis_fast              : OpenCV DISOpticalFlow (PRESET_FAST)
  - opencv_dis_medium            : OpenCV DISOpticalFlow (PRESET_MEDIUM)
  - opencv_farneback             : OpenCV Farneback dense optical flow (optional CPU ref)
  - laminar_<backend>_<preset>   : Project Laminar CLI (dis_pp | cpm | cpm_lk) x (fast | balanced | quality)
  - ExternalCliRunner            : Generic clean-room runner for any external CLI implementing the
                                   standard sequence + --bench protocol (.flo / aux / meta.json / timing.json)

All runners strictly return FlowBackward in CurrentToPrevious SourcePixels:
  Curr(x, y) ~= Prev(x + mv.x, y + mv.y).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

if __package__ is None or __package__ == "":
    import io_flow  # type: ignore
else:
    from . import io_flow


DEFAULT_LAMINAR_CLI = Path(__file__).resolve().parent.parent / "build" / "bin" / "laminar_cli.exe"


# Canonical display order for method families in reports and charts
FAMILY_ORDER: Tuple[str, ...] = (
    "Laminar v0.5.0 (DIS++)",
    "Laminar v0.5.0 (CPM)",
    "Laminar v0.5.0 (CPM-LK)",
    "Laminar v0.4.1 (DIS++)",
    "Laminar v0.4.1 (CPM)",
    "Laminar v0.4.1 (CPM-LK)",
    "Laminar v0.4 (DIS++)",
    "Laminar v0.4 (CPM)",
    "Laminar v0.4 (CPM-LK)",
    "Laminar v0.3 (DIS++)",
    "Laminar v0.3 (CPM)",
    "Laminar v0.3 (CPM-LK)",
    "Laminar v0.2 (DIS++)",
    "Laminar v0.2 (CPM)",
    "Laminar v0.2 (CPM-LK)",
    "Laminar v0.1 (DIS++)",
    "Laminar v0.1 (CPM)",
    "Laminar v0.1 (CPM-LK)",
    "NVIDIA OF (Magpie 0.7.2)",
    "AMD OF (Magpie 0.7.2)",
    "External CLI",
    "OpenCV DIS (CPU)",
    "Zero Baseline",
)

FAMILY_LABELS_ZH: Dict[str, str] = {
    "Laminar v0.5.0 (DIS++)": "Laminar v0.5.0 (DIS++)",
    "Laminar v0.5.0 (CPM)": "Laminar v0.5.0 (CPM)",
    "Laminar v0.5.0 (CPM-LK)": "Laminar v0.5.0 (CPM-LK)",
    "Laminar v0.4.1 (DIS++)": "Laminar v0.4.1 (DIS++)",
    "Laminar v0.4.1 (CPM)": "Laminar v0.4.1 (CPM)",
    "Laminar v0.4.1 (CPM-LK)": "Laminar v0.4.1 (CPM-LK)",
    "Laminar v0.4 (DIS++)": "Laminar v0.4 (DIS++)",
    "Laminar v0.4 (CPM)": "Laminar v0.4 (CPM)",
    "Laminar v0.4 (CPM-LK)": "Laminar v0.4 (CPM-LK)",
    "Laminar v0.3 (DIS++)": "Laminar v0.3 (DIS++)",
    "Laminar v0.3 (CPM)": "Laminar v0.3 (CPM)",
    "Laminar v0.3 (CPM-LK)": "Laminar v0.3 (CPM-LK)",
    "Laminar v0.2 (DIS++)": "Laminar v0.2 (DIS++)",
    "Laminar v0.2 (CPM)": "Laminar v0.2 (CPM)",
    "Laminar v0.2 (CPM-LK)": "Laminar v0.2 (CPM-LK)",
    "Laminar v0.1 (DIS++)": "Laminar v0.1 (DIS++)",
    "Laminar v0.1 (CPM)": "Laminar v0.1 (CPM)",
    "Laminar v0.1 (CPM-LK)": "Laminar v0.1 (CPM-LK)",
    "NVIDIA OF (Magpie 0.7.2)": "NVIDIA 光流 (Magpie 0.7.2)",
    "AMD OF (Magpie 0.7.2)": "AMD 光流 (Magpie 0.7.2)",
    "External CLI": "外部光流 CLI",
    "OpenCV DIS (CPU)": "OpenCV DIS (CPU)",
    "Zero Baseline": "零光流基线 (Zero)",
}


def get_method_family(method_name: str) -> str:
    """Classify a benchmark method identifier into a clean versioned display family."""
    name = method_name.strip().lower()
    if name.startswith("laminar_v01_dis_pp_"):
        return "Laminar v0.1 (DIS++)"
    if name.startswith("laminar_v01_cpm_lk_"):
        return "Laminar v0.1 (CPM-LK)"
    if name.startswith("laminar_v01_cpm_"):
        return "Laminar v0.1 (CPM)"
    if name.startswith("laminar_v02_dis_pp_"):
        return "Laminar v0.2 (DIS++)"
    if name.startswith("laminar_v02_cpm_lk_"):
        return "Laminar v0.2 (CPM-LK)"
    if name.startswith("laminar_v02_cpm_"):
        return "Laminar v0.2 (CPM)"
    if name.startswith("laminar_v050_dis_pp_"):
        return "Laminar v0.5.0 (DIS++)"
    if name.startswith("laminar_v050_cpm_lk_"):
        return "Laminar v0.5.0 (CPM-LK)"
    if name.startswith("laminar_v050_cpm_"):
        return "Laminar v0.5.0 (CPM)"
    if name.startswith("laminar_v041_dis_pp_"):
        return "Laminar v0.4.1 (DIS++)"
    if name.startswith("laminar_v041_cpm_lk_"):
        return "Laminar v0.4.1 (CPM-LK)"
    if name.startswith("laminar_v041_cpm_"):
        return "Laminar v0.4.1 (CPM)"
    if name.startswith("laminar_v04_dis_pp_"):
        return "Laminar v0.4 (DIS++)"
    if name.startswith("laminar_v04_cpm_lk_"):
        return "Laminar v0.4 (CPM-LK)"
    if name.startswith("laminar_v04_cpm_"):
        return "Laminar v0.4 (CPM)"
    if name.startswith("laminar_v03_dis_pp_") or name.startswith("laminar_dis_pp_"):
        return "Laminar v0.3 (DIS++)"
    if name.startswith("laminar_v03_cpm_lk_") or name.startswith("laminar_cpm_lk_"):
        return "Laminar v0.3 (CPM-LK)"
    if name.startswith("laminar_v03_cpm_") or name.startswith("laminar_cpm_"):
        return "Laminar v0.3 (CPM)"
    if name.startswith("nvof_"):
        return "NVIDIA OF (Magpie 0.7.2)"
    if name.startswith("amdof_"):
        return "AMD OF (Magpie 0.7.2)"
    if name.startswith("opencv_"):
        return "OpenCV DIS (CPU)"
    if name == "zero":
        return "Zero Baseline"
    return "External CLI"


def get_family_label_zh(family: str) -> str:
    """Return concise Chinese display label for a canonical method family."""
    return FAMILY_LABELS_ZH.get(family, family)


def get_laminar_version(method_name: str) -> Optional[str]:
    """Return 'v01', 'v02', 'v03', 'v04', 'v041', or 'v050' for Laminar method identifiers, else None."""
    name = method_name.strip().lower()
    if not name.startswith("laminar_"):
        return None
    if name.startswith("laminar_v01_"):
        return "v01"
    if name.startswith("laminar_v02_"):
        return "v02"
    if name.startswith("laminar_v050_"):
        return "v050"
    if name.startswith("laminar_v041_"):
        return "v041"
    if name.startswith("laminar_v04_"):
        return "v04"
    if name.startswith("laminar_v03_"):
        return "v03"
    return "v03"


def is_laminar_v01(method_name: str) -> bool:
    """Return True if method_name represents a Laminar v0.1 historical baseline."""
    return method_name.strip().lower().startswith("laminar_v01_")


def is_laminar_v02(method_name: str) -> bool:
    """Return True if method_name represents a Laminar v0.2 baseline."""
    return method_name.strip().lower().startswith("laminar_v02_")


def is_laminar_v03(method_name: str) -> bool:
    """Return True if method_name represents a Laminar v0.3 (or unversioned legacy) method."""
    name = method_name.strip().lower()
    if not name.startswith("laminar_"):
        return False
    return (
        not name.startswith("laminar_v01_")
        and not name.startswith("laminar_v02_")
        and not name.startswith("laminar_v04_")
        and not name.startswith("laminar_v041_")
        and not name.startswith("laminar_v050_")
    )


def is_laminar_v04(method_name: str) -> bool:
    """Return True if method_name represents a Laminar v0.4.0 method."""
    return method_name.strip().lower().startswith("laminar_v04_")


def is_laminar_v041(method_name: str) -> bool:
    """Return True if method_name represents a Laminar v0.4.1 method."""
    return method_name.strip().lower().startswith("laminar_v041_")


def is_laminar_v050(method_name: str) -> bool:
    """Return True if method_name represents a Laminar v0.5.0 method."""
    return method_name.strip().lower().startswith("laminar_v050_")


def get_laminar_version_and_variant(method_name: str) -> Optional[Tuple[str, str]]:
    """Return (version, '<backend>_<preset>') for Laminar methods to pair version trajectories.

    Supports explicit `laminar_v01_*`, `laminar_v02_*`, `laminar_v03_*`, `laminar_v04_*`, `laminar_v041_*`, `laminar_v050_*`.
    Unversioned `laminar_<backend>_<preset>` is normalized to `'v03'`.
    """
    name = method_name.strip().lower()
    if not name.startswith("laminar_"):
        return None
    if name.startswith("laminar_v01_"):
        ver = "v01"
        rest = name[len("laminar_v01_") :]
    elif name.startswith("laminar_v02_"):
        ver = "v02"
        rest = name[len("laminar_v02_") :]
    elif name.startswith("laminar_v050_"):
        ver = "v050"
        rest = name[len("laminar_v050_") :]
    elif name.startswith("laminar_v041_"):
        ver = "v041"
        rest = name[len("laminar_v041_") :]
    elif name.startswith("laminar_v04_"):
        ver = "v04"
        rest = name[len("laminar_v04_") :]
    elif name.startswith("laminar_v03_"):
        ver = "v03"
        rest = name[len("laminar_v03_") :]
    else:
        ver = "v03"
        rest = name[len("laminar_") :]

    for backend in sorted(LaminarRunner.VALID_BACKENDS, key=len, reverse=True):
        prefix = backend + "_"
        if rest.startswith(prefix):
            preset = rest[len(prefix) :]
            if preset in LaminarRunner.VALID_PRESETS or preset in ("bal", "qual", "fast"):
                preset_norm = {"bal": "balanced", "qual": "quality"}.get(preset, preset)
                return ver, f"{backend}_{preset_norm}"
    return None


def extract_core_kernel_timing(timing: Dict[str, Any]) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """Extract optional core-kernel sub-pass timing (e.g., D3D12_OF_Core) from timing.json passes.

    Returns (pass_name, ms_p50, ms_mean). Returns (None, None, None) if no core pass is present.
    """
    passes = timing.get("passes")
    if not isinstance(passes, list):
        return None, None, None

    preferred_names = ("d3d12_of_core", "of_core", "core_kernel")
    matched: Optional[Dict[str, Any]] = None
    for target in preferred_names:
        for p in passes:
            if isinstance(p, dict) and str(p.get("name", "")).strip().lower() == target:
                matched = p
                break
        if matched is not None:
            break

    if matched is None:
        return None, None, None

    def _finite_float(v: Any) -> Optional[float]:
        if v is None:
            return None
        try:
            f = float(v)
            return f if np.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    ms_p50 = _finite_float(matched.get("ms_p50"))
    ms_mean = _finite_float(matched.get("ms_mean"))
    if ms_p50 is None:
        ms_p50 = ms_mean
    if ms_mean is None:
        ms_mean = ms_p50
    return str(matched.get("name")), ms_p50, ms_mean


def normalize_gpu_timing(timing: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a timing.json dictionary and attach core_kernel_ms fields when present."""
    if not isinstance(timing, dict):
        return {}
    out = dict(timing)
    if out:
        out.setdefault("source", "gpu_timestamp")
    pass_name, core_p50, core_mean = extract_core_kernel_timing(out)
    if core_p50 is not None:
        out["core_kernel_pass"] = pass_name
        out["core_kernel_ms_p50"] = round(core_p50, 5)
        out["core_kernel_ms_mean"] = round(core_mean if core_mean is not None else core_p50, 5)
    return out


@dataclass
class SequenceRunResult:
    """Outputs of running a method on a frame sequence (N frames -> N-1 pairs)."""

    method: str
    flows_bwd: List[np.ndarray]
    flows_fwd: List[Optional[np.ndarray]] = field(default_factory=list)
    aux_packets: List[Optional[io_flow.AuxMaskPacket]] = field(default_factory=list)
    scene_cuts: List[Optional[bool]] = field(default_factory=list)
    timing: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


class BaseFlowRunner:
    name: str = "base"
    supports_gpu_bench: bool = False

    def run_pair(self, prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        raise NotImplementedError

    def run_sequence(
        self,
        frame_paths: Sequence[Path],
        work_dir: Optional[Path] = None,
    ) -> SequenceRunResult:
        frames = [io_flow.read_rgb(p) for p in frame_paths]
        n = len(frames)
        if n < 2:
            raise ValueError(f"Sequence requires at least 2 frames, got {n}")

        flows_bwd: List[np.ndarray] = []
        flows_fwd: List[Optional[np.ndarray]] = []
        times_ms: List[float] = []

        for t in range(1, n):
            t0 = time.perf_counter()
            bwd, fwd = self.run_pair(frames[t - 1], frames[t])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            flows_bwd.append(bwd.astype(np.float32, copy=False))
            flows_fwd.append(fwd.astype(np.float32, copy=False) if fwd is not None else None)
            times_ms.append(dt_ms)

        h, w = frames[0].shape[:2]
        timing = {
            "source": "cpu_wall_clock",
            "width": w,
            "height": h,
            "frames_processed": n - 1,
            "total_ms_mean": round(float(np.mean(times_ms)), 3),
            "total_ms_p50": round(float(np.percentile(times_ms, 50.0)), 3),
            "total_ms_p95": round(float(np.percentile(times_ms, 95.0)), 3),
        }
        return SequenceRunResult(
            method=self.name,
            flows_bwd=flows_bwd,
            flows_fwd=flows_fwd,
            aux_packets=[None] * (n - 1),
            scene_cuts=[None] * (n - 1),
            timing=timing,
        )


class ZeroFlowRunner(BaseFlowRunner):
    name = "zero"

    def run_pair(self, prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        h, w = curr_rgb.shape[:2]
        z = np.zeros((h, w, 2), dtype=np.float32)
        return z, z.copy()


class OpenCVDISRunner(BaseFlowRunner):
    """OpenCV DIS Optical Flow aligned to CurrentToPrevious SourcePixels.

    In OpenCV, dis.calc(I0, I1, None) yields flow indexed on I0 pointing to I1:
      I1(x + flow.x, y + flow.y) ~= I0(x, y).
    Therefore:
      flow_bwd (Curr -> Prev) = dis.calc(Curr_gray, Prev_gray, None)
      flow_fwd (Prev -> Curr) = dis.calc(Prev_gray, Curr_gray, None)
    """

    def __init__(self, preset_name: str = "fast", compute_forward: bool = True):
        if preset_name == "fast":
            self._preset = cv2.DISOPTICAL_FLOW_PRESET_FAST
            self.name = "opencv_dis_fast"
        elif preset_name == "medium":
            self._preset = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
            self.name = "opencv_dis_medium"
        elif preset_name == "ultrafast":
            self._preset = cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST
            self.name = "opencv_dis_ultrafast"
        else:
            raise ValueError(f"Unknown OpenCV DIS preset: {preset_name}")
        self._compute_forward = compute_forward
        self._dis = cv2.DISOpticalFlow_create(self._preset)

    def run_pair(self, prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        prev_g = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
        curr_g = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY)
        flow_bwd = self._dis.calc(curr_g, prev_g, None).astype(np.float32)
        flow_fwd = self._dis.calc(prev_g, curr_g, None).astype(np.float32) if self._compute_forward else None
        return flow_bwd, flow_fwd


class OpenCVFarnebackRunner(BaseFlowRunner):
    """OpenCV Farneback optical flow aligned to CurrentToPrevious SourcePixels."""

    name = "opencv_farneback"

    def __init__(self, compute_forward: bool = True):
        self._compute_forward = compute_forward

    def run_pair(self, prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        prev_g = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
        curr_g = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY)
        kwargs = dict(pyr_scale=0.5, levels=4, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        flow_bwd = cv2.calcOpticalFlowFarneback(curr_g, prev_g, None, **kwargs).astype(np.float32)
        flow_fwd = cv2.calcOpticalFlowFarneback(prev_g, curr_g, None, **kwargs).astype(np.float32) if self._compute_forward else None
        return flow_bwd, flow_fwd


class ExternalCliRunner(BaseFlowRunner):
    """Generic clean-room runner for any external optical-flow CLI speaking the standard protocol.

    Protocol:
      1. Sequence mode:
         <exe> --backend <name> [--preset <preset>] --input <dir> --output <out> [--dump-aux] [--dump-forward]
         Outputs:
           - flow_bwd_XXXX.flo (required, CurrentToPrevious SourcePixels, PIEH float32)
           - flow_fwd_XXXX.flo (optional; absent flow_fwd is handled gracefully)
           - aux_XXXX.png      (optional RGBA8 AuxMaskPacket)
           - meta.json         (optional per-frame metadata list or {"frames": [...]})
           - timing.json       (optional GPU/wall-clock timing & pass breakdown)
      2. Pure GPU benchmark mode:
         <exe> --bench --backend <name> [--preset <preset>] --width <W> --height <H>
               --warmup <N> --iters <M> --output <timing.json>
    """

    supports_gpu_bench: bool = True
    _DUMP_AUX_SUPPORT_CACHE: Dict[str, bool] = {}

    def __init__(
        self,
        backend: str,
        cli_path: str | Path,
        preset: Optional[str] = None,
        method_name: Optional[str] = None,
        dump_aux: Optional[bool] = None,
        dump_forward: bool = False,
    ):
        self.backend = backend
        self.preset = preset
        self.cli_path = Path(cli_path)
        self.dump_aux = dump_aux
        self.dump_forward = dump_forward
        self.name = method_name if method_name is not None else backend

    def _base_command(self) -> List[str]:
        if not self.cli_path.exists():
            raise FileNotFoundError(f"CLI executable not found at {self.cli_path}")
        if self.cli_path.suffix.lower() == ".py":
            return [sys.executable, str(self.cli_path)]
        return [str(self.cli_path)]

    def _cli_supports_dump_aux(self) -> bool:
        """Probe CLI --help once (cached by resolved path + mtime) so v0.3.1+ lean CLIs never receive --dump-aux."""
        resolved = self.cli_path.resolve()
        try:
            st = resolved.stat()
            cache_key = f"{resolved}|{st.st_mtime_ns}|{st.st_size}"
        except OSError:
            cache_key = str(resolved)
        cached = self._DUMP_AUX_SUPPORT_CACHE.get(cache_key)
        if cached is not None:
            return cached
        try:
            proc = subprocess.run(
                self._base_command() + ["--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
            supported = "--dump-aux" in help_text
        except Exception:
            supported = False
        self._DUMP_AUX_SUPPORT_CACHE[cache_key] = supported
        return supported

    @staticmethod
    def _find_indexed_files(out_dir: Path, prefix: str, ext: str, expected_count: int) -> List[Optional[Path]]:
        """Support both 1-based (0001..N-1) and 0-based (0000..N-2) CLI output numbering."""
        one_based = [out_dir / f"{prefix}_{i:04d}{ext}" for i in range(1, expected_count + 1)]
        if all(p.exists() for p in one_based):
            return one_based
        zero_based = [out_dir / f"{prefix}_{i:04d}{ext}" for i in range(0, expected_count)]
        if all(p.exists() for p in zero_based):
            return zero_based
        matched = sorted(out_dir.glob(f"{prefix}_*{ext}"))
        if len(matched) == expected_count:
            return list(matched)
        out: List[Optional[Path]] = []
        for i in range(expected_count):
            p1 = out_dir / f"{prefix}_{i + 1:04d}{ext}"
            p0 = out_dir / f"{prefix}_{i:04d}{ext}"
            out.append(p1 if p1.exists() else (p0 if p0.exists() else None))
        return out

    def run_sequence(
        self,
        frame_paths: Sequence[Path],
        work_dir: Optional[Path] = None,
    ) -> SequenceRunResult:
        base_cmd = self._base_command()
        n = len(frame_paths)
        if n < 2:
            raise ValueError(f"Sequence requires at least 2 frames, got {n}")

        # Ensure input directory contains ONLY the input frames
        parent_dirs = {p.resolve().parent for p in frame_paths}
        temp_ctx = None
        if len(parent_dirs) == 1:
            only_dir = next(iter(parent_dirs))
            dir_pngs = sorted(only_dir.glob("*.png"))
            if len(dir_pngs) == n:
                input_dir = only_dir
            else:
                temp_ctx = tempfile.TemporaryDirectory(prefix="of_cli_in_")
                input_dir = Path(temp_ctx.name)
                for idx, fp in enumerate(frame_paths):
                    io_flow.write_rgb(input_dir / f"frame_{idx:04d}.png", io_flow.read_rgb(fp))
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="of_cli_in_")
            input_dir = Path(temp_ctx.name)
            for idx, fp in enumerate(frame_paths):
                io_flow.write_rgb(input_dir / f"frame_{idx:04d}.png", io_flow.read_rgb(fp))

        out_temp_ctx = None
        if work_dir is not None:
            out_dir = Path(work_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_temp_ctx = tempfile.TemporaryDirectory(prefix="of_cli_out_")
            out_dir = Path(out_temp_ctx.name)

        try:
            cmd = base_cmd + ["--backend", self.backend]
            if self.preset is not None:
                cmd += ["--preset", self.preset]
            cmd += ["--input", str(input_dir), "--output", str(out_dir)]
            use_dump_aux = self.dump_aux if self.dump_aux is not None else self._cli_supports_dump_aux()
            if use_dump_aux:
                cmd.append("--dump-aux")
            if self.dump_forward:
                cmd.append("--dump-forward")

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"CLI failed (rc={proc.returncode}): {' '.join(cmd)}\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            expected = n - 1
            bwd_files = self._find_indexed_files(out_dir, "flow_bwd", ".flo", expected)
            fwd_files = self._find_indexed_files(out_dir, "flow_fwd", ".flo", expected)
            aux_files = self._find_indexed_files(out_dir, "aux", ".png", expected)

            if any(p is None for p in bwd_files):
                missing = [i for i, p in enumerate(bwd_files) if p is None]
                raise FileNotFoundError(
                    f"{self.cli_path.name} did not produce flow_bwd .flo for pair indices {missing} in {out_dir}"
                )

            flows_bwd = [io_flow.read_flo(p) for p in bwd_files if p is not None]
            flows_fwd = [io_flow.read_flo(p) if p is not None else None for p in fwd_files]
            aux_packets = [io_flow.read_aux_packet(p) if p is not None else None for p in aux_files]

            timing_path = out_dir / "timing.json"
            raw_timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
            timing = normalize_gpu_timing(raw_timing)

            meta_path = out_dir / "meta.json"
            raw_meta: Any = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            meta: Dict[str, Any] = (
                {"frames": raw_meta} if isinstance(raw_meta, list) else (raw_meta if isinstance(raw_meta, dict) else {})
            )

            scene_cuts: List[Optional[bool]] = [None] * expected
            frame_list = raw_meta if isinstance(raw_meta, list) else meta.get("frames")
            if isinstance(frame_list, list):
                if len(frame_list) == expected + 1 and isinstance(frame_list[0], dict) and frame_list[0].get("frame") == 0:
                    frame_list = frame_list[1:]
                for idx, fmeta in enumerate(frame_list[:expected]):
                    if isinstance(fmeta, dict) and "scene_cut" in fmeta:
                        scene_cuts[idx] = bool(int(fmeta["scene_cut"]))
            elif isinstance(meta.get("scene_cuts"), list):
                for idx, val in enumerate(meta["scene_cuts"][:expected]):
                    scene_cuts[idx] = bool(int(val))

            return SequenceRunResult(
                method=self.name,
                flows_bwd=flows_bwd,
                flows_fwd=flows_fwd,
                aux_packets=aux_packets,
                scene_cuts=scene_cuts,
                timing=timing,
                meta=meta,
            )
        finally:
            if temp_ctx is not None:
                temp_ctx.cleanup()
            if out_temp_ctx is not None:
                out_temp_ctx.cleanup()

    def run_gpu_perf_bench(
        self,
        width: int,
        height: int,
        warmup: int = 20,
        iters: int = 100,
        out_json: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run `<exe> --bench` for pure GPU timestamp, sub-pass breakdown, and VRAM benchmarking."""
        base_cmd = self._base_command()

        temp_ctx = None
        if out_json is None:
            temp_ctx = tempfile.TemporaryDirectory(prefix="of_cli_perf_")
            target = Path(temp_ctx.name) / "timing.json"
        else:
            target = Path(out_json)
            target.parent.mkdir(parents=True, exist_ok=True)

        try:
            cmd = base_cmd + ["--bench", "--backend", self.backend]
            if self.preset is not None:
                cmd += ["--preset", self.preset]
            cmd += [
                "--width", str(width),
                "--height", str(height),
                "--warmup", str(warmup),
                "--iters", str(iters),
                "--output", str(target),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"CLI --bench failed (rc={proc.returncode}): {' '.join(cmd)}\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            raw_timing = json.loads(target.read_text(encoding="utf-8"))
            return normalize_gpu_timing(raw_timing)
        finally:
            if temp_ctx is not None:
                temp_ctx.cleanup()


class LaminarRunner(ExternalCliRunner):
    """Runner invoking laminar_cli.exe (v0.1, v0.2, v0.3.0, or v0.3.1+) for any (backend, preset) combination.

    v0.3.1 removed external AuxMaskPacket and `--dump-aux` (always emitting meta.json);
    when `dump_aux=None` (default), `--dump-aux` support is auto-detected from `--help` so
    historical v0.1/v0.2/v0.3.0 binaries and v0.3.1+ binaries both work seamlessly.
    """

    VALID_BACKENDS = ("dis_pp", "cpm", "cpm_lk")
    VALID_PRESETS = ("fast", "balanced", "quality")

    def __init__(
        self,
        backend: str = "dis_pp",
        preset: str = "balanced",
        cli_path: str | Path = DEFAULT_LAMINAR_CLI,
        method_name: Optional[str] = None,
        dump_aux: Optional[bool] = None,
        dump_forward: bool = True,
    ):
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unsupported Laminar backend '{backend}'; expected one of {self.VALID_BACKENDS}")
        if preset not in self.VALID_PRESETS:
            raise ValueError(f"Unsupported Laminar preset '{preset}'; expected one of {self.VALID_PRESETS}")
        super().__init__(
            backend=backend,
            cli_path=cli_path,
            preset=preset,
            method_name=method_name if method_name is not None else f"laminar_{backend}_{preset}",
            dump_aux=dump_aux,
            dump_forward=dump_forward,
        )


def parse_laminar_method_spec(method_name: str) -> Optional[Tuple[str, str]]:
    """Parse 'laminar_[v01_|v02_|v03_|v04_|v041_|v050_]<backend>_<preset>' -> (backend, preset) or None."""
    if not method_name.startswith("laminar_"):
        return None
    rest = method_name[len("laminar_") :]
    for vprefix in ("v01_", "v02_", "v03_", "v050_", "v041_", "v04_"):
        if rest.startswith(vprefix):
            rest = rest[len(vprefix) :]
            break
    for backend in sorted(LaminarRunner.VALID_BACKENDS, key=len, reverse=True):
        prefix = backend + "_"
        if rest.startswith(prefix):
            preset = rest[len(prefix) :]
            if preset in LaminarRunner.VALID_PRESETS:
                return backend, preset
    raise ValueError(
        f"Invalid Laminar method spec '{method_name}'. "
        f"Use laminar_[v01_|v02_|v03_|v04_|v041_|v050_]<{'|'.join(LaminarRunner.VALID_BACKENDS)}>_<{'|'.join(LaminarRunner.VALID_PRESETS)}>."
    )


def normalize_versioned_laminar_method_name(method_name: str, version: str) -> str:
    """Normalize a method name supplied under --v01-methods / --v02-methods into `laminar_<ver>_<backend>_<preset>`."""
    ver = version.strip().lower()
    if ver not in ("v01", "v02", "v03", "v04", "v041", "v050"):
        raise ValueError(f"Unsupported Laminar version tag '{version}'; expected v01, v02, v03, v04, v041, or v050.")
    name = method_name.strip()
    target_prefix = f"laminar_{ver}_"
    if name.startswith(target_prefix):
        parse_laminar_method_spec(name)
        return name
    for other in ("laminar_v01_", "laminar_v02_", "laminar_v03_", "laminar_v050_", "laminar_v041_", "laminar_v04_", "laminar_"):
        if name.startswith(other):
            candidate = target_prefix + name[len(other) :]
            parse_laminar_method_spec(candidate)
            return candidate
    candidate = f"{target_prefix}{name}"
    parse_laminar_method_spec(candidate)
    return candidate


def normalize_v01_method_name(method_name: str) -> str:
    """Normalize a method name supplied under --v01-methods into canonical `laminar_v01_<backend>_<preset>`."""
    return normalize_versioned_laminar_method_name(method_name, "v01")


def normalize_v02_method_name(method_name: str) -> str:
    """Normalize a method name supplied under --v02-methods into canonical `laminar_v02_<backend>_<preset>`."""
    return normalize_versioned_laminar_method_name(method_name, "v02")


def parse_external_group_spec(spec: str) -> Tuple[Path, List[str]]:
    """Parse repeatable `--external-group '<cli_path>::<method1>,<method2>,...'` spec.

    Uses `::` as delimiter so Windows drive-letter paths (e.g. `C:\\...\\cli.exe::m1,m2`) parse unambiguously.
    """
    if "::" not in spec:
        raise ValueError(
            f"Invalid --external-group '{spec}'. Expected '<cli_path>::<method1>,<method2>,...'."
        )
    cli_part, methods_part = spec.split("::", 1)
    cli_str = cli_part.strip()
    if not cli_str:
        raise ValueError(f"Empty CLI path in --external-group '{spec}'.")
    methods = [tok.strip() for tok in methods_part.split(",") if tok.strip()]
    if not methods:
        raise ValueError(f"No methods listed in --external-group '{spec}'.")
    return Path(cli_str), methods


def create_runner_for_group_method(method_name: str, group_cli: str | Path) -> BaseFlowRunner:
    """Create the appropriate runner for a method bound to an explicit CLI executable."""
    parsed = parse_laminar_method_spec(method_name)
    if parsed is not None:
        backend, preset = parsed
        return LaminarRunner(
            backend=backend,
            preset=preset,
            cli_path=group_cli,
            method_name=method_name,
        )
    return ExternalCliRunner(backend=method_name, cli_path=group_cli, method_name=method_name)


def create_runner(
    method_name: str,
    cli_path: str | Path = DEFAULT_LAMINAR_CLI,
    external_cli: Optional[str | Path] = None,
    v01_cli: Optional[str | Path] = None,
    v02_cli: Optional[str | Path] = None,
) -> BaseFlowRunner:
    """Factory creating a runner from its CLI method identifier."""
    if method_name == "zero":
        return ZeroFlowRunner()
    if method_name == "opencv_dis_fast":
        return OpenCVDISRunner("fast")
    if method_name == "opencv_dis_medium":
        return OpenCVDISRunner("medium")
    if method_name == "opencv_dis_ultrafast":
        return OpenCVDISRunner("ultrafast")
    if method_name == "opencv_farneback":
        return OpenCVFarnebackRunner()
    parsed = parse_laminar_method_spec(method_name)
    if parsed is not None:
        backend, preset = parsed
        if is_laminar_v01(method_name):
            if v01_cli is None:
                raise ValueError(
                    f"Method '{method_name}' requires --v01-cli <laminar_cli_v01.exe> "
                    f"or --external-group '<cli>::{method_name}'."
                )
            return LaminarRunner(
                backend=backend,
                preset=preset,
                cli_path=v01_cli,
                method_name=method_name,
            )
        if is_laminar_v02(method_name):
            chosen_cli = v02_cli if v02_cli is not None else cli_path
            return LaminarRunner(
                backend=backend,
                preset=preset,
                cli_path=chosen_cli,
                method_name=method_name,
            )
        return LaminarRunner(
            backend=backend,
            preset=preset,
            cli_path=cli_path,
            method_name=method_name,
        )
    if external_cli is not None:
        return ExternalCliRunner(backend=method_name, cli_path=external_cli)
    raise ValueError(
        f"Unknown method '{method_name}'. Supported: zero, opencv_dis_fast, opencv_dis_medium, "
        f"opencv_farneback, laminar_[v01_|v02_|v03_]<dis_pp|cpm|cpm_lk>_<fast|balanced|quality>, "
        f"or pass --v01-cli / --v02-cli / --external-cli / --external-group."
    )
