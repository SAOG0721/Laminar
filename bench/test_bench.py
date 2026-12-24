"""Unit tests for laminar-bench: .flo I/O, coordinate/sign contract, GT warp sanity, baselines, and metrics."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import baselines  # noqa: E402
import consumer_report  # noqa: E402
import generate_datasets  # noqa: E402
import io_flow  # noqa: E402
import metrics  # noqa: E402
import run_bench  # noqa: E402


def _make_textured_pair_right_shift(h: int = 160, w: int = 240, shift_x: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Create a richly textured (Prev, Curr) pair where content moves RIGHT by +shift_x px."""
    rng = np.random.default_rng(42)
    canvas = generate_datasets._make_game_background(h + 40, w + 80, rng, theme="courtyard")
    prev_img = np.clip(np.round(canvas[20 : 20 + h, 40 : 40 + w]), 0, 255).astype(np.uint8)
    # Moving content RIGHT by +shift_x means Curr(x + shift_x, y) = Prev(x, y)
    curr_img = np.clip(np.round(canvas[20 : 20 + h, 40 - shift_x : 40 - shift_x + w]), 0, 255).astype(np.uint8)
    return prev_img, curr_img


def test_flo_pfm_npy_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    flow = rng.uniform(-32.5, 32.5, size=(64, 96, 2)).astype(np.float32)

    flo_path = tmp_path / "test.flo"
    io_flow.write_flo(flo_path, flow)
    raw = flo_path.read_bytes()
    assert raw[:4] == b"PIEH"
    assert len(raw) == 12 + 64 * 96 * 2 * 4
    loaded_flo = io_flow.read_flow(flo_path)
    assert loaded_flo.dtype == np.float32
    assert np.array_equal(loaded_flo, flow)

    npy_path = tmp_path / "test.npy"
    io_flow.write_flow(npy_path, flow)
    assert np.array_equal(io_flow.read_flow(npy_path), flow)

    pfm_path = tmp_path / "test.pfm"
    io_flow.write_flow(pfm_path, flow)
    assert np.allclose(io_flow.read_flow(pfm_path), flow, atol=1e-6)


def test_aux_packet_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    pkt = io_flow.AuxMaskPacket(
        confidence=rng.random((32, 48), dtype=np.float32),
        disocclusion=(rng.random((32, 48)) > 0.7).astype(np.float32),
        static_ui=(rng.random((32, 48)) > 0.85).astype(np.float32),
        reactive_residual=rng.random((32, 48), dtype=np.float32),
    )
    p = tmp_path / "aux_0001.png"
    io_flow.write_aux_packet(p, pkt)
    loaded = io_flow.read_aux_packet(p)
    assert np.allclose(loaded.confidence, pkt.confidence, atol=1.0 / 255.0 + 1e-5)
    assert np.allclose(loaded.disocclusion, pkt.disocclusion, atol=1.0 / 255.0 + 1e-5)
    assert np.allclose(loaded.static_ui, pkt.static_ui, atol=1.0 / 255.0 + 1e-5)
    assert np.allclose(loaded.reactive_residual, pkt.reactive_residual, atol=1.0 / 255.0 + 1e-5)


def test_sign_convention_right_shift_5px() -> None:
    """Authoritative check: object moves RIGHT by +5 px -> at (x+5, y) in Curr, mv.x = -5.0."""
    prev_img, curr_img = _make_textured_pair_right_shift(160, 240, shift_x=5)
    h, w = curr_img.shape[:2]

    # Exact pixel check: Curr(x+5, y) == Prev(x, y)
    assert np.array_equal(curr_img[:, 5:], prev_img[:, :-5])

    # Correct CurrentToPrevious backward flow: mv.x = -5.0
    flow_correct = np.zeros((h, w, 2), dtype=np.float32)
    flow_correct[..., 0] = -5.0
    warped_ok, in_bounds = io_flow.warp_backward(prev_img, flow_correct)
    psnr_ok = io_flow.compute_psnr(curr_img, warped_ok, mask=in_bounds)
    assert psnr_ok > 60.0, f"Expected near-exact warp with mv.x=-5.0, got {psnr_ok:.2f} dB"

    # Opposite sign (+5.0) must fail severely
    flow_wrong = np.zeros((h, w, 2), dtype=np.float32)
    flow_wrong[..., 0] = +5.0
    warped_bad, in_bounds_bad = io_flow.warp_backward(prev_img, flow_wrong)
    psnr_bad = io_flow.compute_psnr(curr_img, warped_bad, mask=in_bounds_bad)
    assert psnr_bad < 22.0, f"Expected wrong sign to have low PSNR, got {psnr_bad:.2f} dB"


@pytest.mark.parametrize("method_name", ["opencv_dis_fast", "opencv_dis_medium", "opencv_farneback"])
def test_opencv_baselines_sign_alignment(method_name: str) -> None:
    """Verify OpenCV runners strictly output CurrentToPrevious: +5 px right shift -> mv.x ~= -5.0."""
    prev_img, curr_img = _make_textured_pair_right_shift(180, 260, shift_x=5)
    runner = baselines.create_runner(method_name)
    flow_bwd, flow_fwd = runner.run_pair(prev_img, curr_img)

    # Evaluate on safe interior away from image border
    interior_bwd = flow_bwd[24:-24, 24:-24]
    med_ux = float(np.median(interior_bwd[..., 0]))
    med_vy = float(np.median(interior_bwd[..., 1]))
    assert abs(med_ux - (-5.0)) < 0.25, f"{method_name}: expected mv.x~=-5.0, got {med_ux:.3f}"
    assert abs(med_vy) < 0.20, f"{method_name}: expected mv.y~=0.0, got {med_vy:.3f}"

    assert flow_fwd is not None
    interior_fwd = flow_fwd[24:-24, 24:-24]
    med_fx = float(np.median(interior_fwd[..., 0]))
    assert abs(med_fx - 5.0) < 0.25, f"{method_name}: expected fwd mv.x~=+5.0, got {med_fx:.3f}"

    e_fb, inlier, _ = metrics.compute_fb_consistency(flow_bwd, flow_fwd)
    assert float(np.mean(e_fb[24:-24, 24:-24])) < 0.35
    assert float(np.mean(inlier[24:-24, 24:-24])) > 0.95


def test_synthetic_generator_gt_warp_sanity_and_buckets(tmp_path: Path) -> None:
    """Generate all 5 suites S0-S4 at compact size and validate built-in GT warp PSNR >= 30 dB."""
    summary = generate_datasets.generate_all_suites(
        out_root=tmp_path,
        width=480,
        height=270,
        num_frames=7,
        seed=2026,
    )
    assert set(summary["suites"].keys()) == {
        "S0_subpixel_multispeed",
        "S1_static_hud",
        "S2_flicker_shimmer",
        "S3_thin_occluder_disocc",
        "S4_anime_cadence",
    }
    for sname, info in summary["suites"].items():
        sc = info["sanity_check"]
        assert sc["all_passed"] is True, f"{sname} failed GT warp sanity check"
        if sname != "S2_flicker_shimmer":
            assert sc["min_psnr_db"] >= 30.0, f"{sname} min PSNR {sc['min_psnr_db']} < 30 dB"

    # Verify S0 covers all 5 speed buckets
    s0_manifest = json.loads((tmp_path / "S0_subpixel_multispeed" / "clip_manifest.json").read_text(encoding="utf-8"))
    gt_flow = io_flow.read_flo(tmp_path / "S0_subpixel_multispeed" / s0_manifest["pairs"][0]["flow_bwd"])
    spd = np.sqrt(gt_flow[..., 0] ** 2 + gt_flow[..., 1] ** 2)
    assert np.any(spd < 0.05)
    assert np.any((spd >= 0.05) & (spd <= 2.0))
    assert np.any((spd > 2.0) & (spd <= 10.0))
    assert np.any((spd > 10.0) & (spd <= 40.0))
    assert np.any(spd > 40.0)


def test_metrics_exact_perturbation_and_aux_calibration() -> None:
    """Verify exact metric outputs for zero error, known +2px error, HUD, Thin, Disocc, and Aux calibration."""
    prev_img, curr_img = _make_textured_pair_right_shift(120, 160, shift_x=5)
    h, w = curr_img.shape[:2]

    gt_bwd = np.zeros((h, w, 2), dtype=np.float32)
    gt_bwd[..., 0] = -5.0
    ui_mask = np.zeros((h, w), dtype=bool)
    ui_mask[10:30, 10:40] = True
    gt_bwd[ui_mask] = 0.0

    thin_mask = np.zeros((h, w), dtype=bool)
    thin_mask[40:100, 80:90] = True
    gt_bwd[thin_mask] = (12.0, 0.0)

    disocc_mask = np.zeros((h, w), dtype=bool)
    disocc_mask[40:100, 90:102] = True

    # 1. Exact GT prediction
    aux_perfect = io_flow.AuxMaskPacket(
        confidence=np.ones((h, w), dtype=np.float32),
        disocclusion=disocc_mask.astype(np.float32),
        static_ui=ui_mask.astype(np.float32),
        reactive_residual=np.zeros((h, w), dtype=np.float32),
    )
    res_gt = metrics.evaluate_frame_pair(
        metrics.FrameEvalInput(
            pair_index=1,
            prev_img=prev_img,
            curr_img=curr_img,
            pred_flow_bwd=gt_bwd.copy(),
            pred_aux=aux_perfect,
            gt_flow_bwd=gt_bwd,
            gt_disocc=disocc_mask,
            gt_ui_mask=ui_mask,
            gt_thin_mask=thin_mask,
        )
    )
    assert res_gt["epe_mean"] == pytest.approx(0.0, abs=1e-6)
    assert res_gt["fl_1px_pct"] == pytest.approx(0.0, abs=1e-6)
    assert res_gt["hud_leakage_pct"] == pytest.approx(0.0, abs=1e-6)
    assert res_gt["thin_occluder_recall"] == pytest.approx(1.0, abs=1e-6)
    assert res_gt["disocc_iou"] == pytest.approx(1.0, abs=1e-6)
    assert res_gt["occlusion_f1"] == pytest.approx(1.0, abs=1e-6)
    assert res_gt["ui_mask_iou"] == pytest.approx(1.0, abs=1e-6)

    # 2. Constant +2.0 px error across entire image + spatially varying confidence calibration
    pred_err = gt_bwd.copy()
    pred_err[..., 0] += 2.0
    res_err = metrics.evaluate_frame_pair(
        metrics.FrameEvalInput(
            pair_index=1,
            prev_img=prev_img,
            curr_img=curr_img,
            pred_flow_bwd=pred_err,
            gt_flow_bwd=gt_bwd,
            gt_disocc=disocc_mask,
            gt_ui_mask=ui_mask,
            gt_thin_mask=thin_mask,
        )
    )
    assert res_err["epe_mean"] == pytest.approx(2.0, abs=1e-5)
    assert res_err["fl_1px_pct"] == pytest.approx(100.0, abs=1e-5)
    assert res_err["fl_3px_pct"] == pytest.approx(0.0, abs=1e-5)
    assert res_err["hud_leakage_pct"] == pytest.approx(100.0, abs=1e-5)
    assert res_err["bg_drag_halo_epe"] == pytest.approx(2.0, abs=1e-5)
    assert res_err["thin_occluder_recall"] == pytest.approx(0.0, abs=1e-5)

    # 3. Confidence calibration Spearman correlation check (spatially varying error)
    ramp = np.linspace(0.0, 5.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    pred_var = gt_bwd.copy()
    pred_var[..., 0] += ramp
    aux_good_conf = io_flow.AuxMaskPacket(
        confidence=1.0 / (1.0 + ramp),
        disocclusion=disocc_mask.astype(np.float32),
        static_ui=ui_mask.astype(np.float32),
        reactive_residual=np.zeros((h, w), dtype=np.float32),
    )
    res_cal = metrics.evaluate_frame_pair(
        metrics.FrameEvalInput(
            pair_index=1,
            prev_img=prev_img,
            curr_img=curr_img,
            pred_flow_bwd=pred_var,
            pred_aux=aux_good_conf,
            gt_flow_bwd=gt_bwd,
        )
    )
    assert res_cal["confidence_calibration_corr"] > 0.99


def test_visualizers_and_laminar_spec_parser() -> None:
    z = np.zeros((32, 48, 2), dtype=np.float32)
    rgb = io_flow.flow_to_rgb(z, max_flow=10.0)
    assert rgb.shape == (32, 48, 3) and rgb.dtype == np.uint8
    assert np.all(rgb == 255)  # Middlebury convention: zero flow = white

    epe = np.linspace(0.0, 12.0, 32 * 48, dtype=np.float32).reshape(32, 48)
    heat = io_flow.epe_to_heatmap(epe)
    assert heat.shape == (32, 48, 3) and heat.dtype == np.uint8

    assert baselines.parse_laminar_method_spec("laminar_dis_pp_balanced") == ("dis_pp", "balanced")
    assert baselines.parse_laminar_method_spec("laminar_cpm_lk_quality") == ("cpm_lk", "quality")
    assert baselines.parse_laminar_method_spec("zero") is None


def test_laminar_cli_meta_list_schema() -> None:
    """Ensure top-level JSON list meta.json emitted by laminar_cli.exe parses cleanly."""
    sample = [
        {"frame": 1, "scene_cut": 0, "scd_score": 0.22},
        {"frame": 2, "scene_cut": 1, "scd_score": 0.77},
    ]
    cuts = [bool(int(f["scene_cut"])) for f in sample]
    assert cuts == [False, True]


def _write_mock_external_cli(script_path: Path) -> Path:
    """Create a tiny clean-room Python CLI speaking the standard sequence + --bench protocol.

    Intentionally omits flow_fwd_*.flo in sequence mode and emits a D3D12_OF_Core pass
    inside timing.json to verify both behaviors end-to-end.
    """
    code = r'''
import argparse
import json
import struct
import sys
from pathlib import Path
import cv2
import numpy as np

def write_flo(path: Path, flow: np.ndarray) -> None:
    h, w, _ = flow.shape
    with path.open("wb") as f:
        f.write(b"PIEH")
        f.write(struct.pack("<ii", w, h))
        f.write(np.ascontiguousarray(flow, dtype=np.float32).tobytes())

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", action="store_true")
    p.add_argument("--backend", required=True)
    p.add_argument("--preset", default=None)
    p.add_argument("--input", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--dump-aux", action="store_true")
    p.add_argument("--dump-forward", action="store_true")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    args = p.parse_args()

    scale = (args.width * args.height) / float(1920 * 1080)
    is_nv = args.backend.startswith("nvof_")
    base_e2e = (0.72 if is_nv else 1.15) * max(scale, 0.25)
    base_core = (0.41 if is_nv else 0.88) * max(scale, 0.25)
    vram_mb = (48.0 if is_nv else 82.0) * max(scale, 0.25)

    if args.bench:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        timing = {
            "backend": args.backend,
            "preset": args.preset or "default",
            "gpu_name": "Mock Synthetic GPU",
            "width": args.width,
            "height": args.height,
            "frames_processed": args.iters,
            "vram_textures_mb": round(vram_mb, 3),
            "total_ms_mean": round(base_e2e + 0.02, 4),
            "total_ms_p50": round(base_e2e, 4),
            "total_ms_p95": round(base_e2e + 0.08, 4),
            "passes": [
                {"name": "D3D12_OF_Core", "ms_mean": round(base_core + 0.01, 4), "ms_p50": round(base_core, 4)},
                {"name": "D3D11_Prep_Densify_Refine", "ms_mean": 0.14, "ms_p50": 0.13},
                {"name": "CrossAPI_Sync_Overhead", "ms_mean": round(max(base_e2e - base_core - 0.13, 0.0), 4), "ms_p50": round(max(base_e2e - base_core - 0.13, 0.0), 4)},
            ],
        }
        out_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
        return

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(in_dir.glob("*.png"))
    if len(frames) < 2:
        sys.exit(2)

    meta = []
    img0 = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    h, w = img0.shape[:2]
    for idx in range(1, len(frames)):
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[..., 0] = -5.0 if is_nv else -4.75
        write_flo(out_dir / f"flow_bwd_{idx:04d}.flo", flow)
        # Deliberately do NOT write flow_fwd_*.flo
        if args.dump_aux:
            conf_u8 = 255 if is_nv else 166
            aux_bgra = np.zeros((h, w, 4), dtype=np.uint8)
            aux_bgra[..., 2] = conf_u8  # R channel in BGRA -> Confidence
            cv2.imwrite(str(out_dir / f"aux_{idx:04d}.png"), aux_bgra)
        meta.append({
            "frame": idx,
            "scene_cut": 1 if idx == len(frames) - 1 and len(frames) >= 4 else 0,
            "scd_score": 0.9 if idx == len(frames) - 1 and len(frames) >= 4 else 0.05,
            "global_mv_x": float(flow[0, 0, 0]),
            "global_mv_y": 0.0,
            "flicker_floor": 0.0,
        })

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    seq_timing = {
        "backend": args.backend,
        "preset": "default",
        "gpu_name": "Mock Synthetic GPU",
        "width": w,
        "height": h,
        "frames_processed": len(frames) - 1,
        "vram_textures_mb": round(vram_mb, 3),
        "total_ms_mean": round(base_e2e, 4),
        "total_ms_p50": round(base_e2e, 4),
        "total_ms_p95": round(base_e2e + 0.05, 4),
        "passes": [
            {"name": "D3D12_OF_Core", "ms_mean": round(base_core, 4), "ms_p50": round(base_core, 4)},
        ],
    }
    (out_dir / "timing.json").write_text(json.dumps(seq_timing, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
'''
    script_path.write_text(code.strip() + "\n", encoding="utf-8")
    return script_path


def test_method_family_tagging() -> None:
    """Verify canonical 3-version family classification & CLI routing helpers."""
    assert baselines.get_method_family("laminar_dis_pp_balanced") == "Laminar v0.3 (DIS++)"
    assert baselines.get_method_family("laminar_v03_dis_pp_fast") == "Laminar v0.3 (DIS++)"
    assert baselines.get_method_family("laminar_v03_cpm_balanced") == "Laminar v0.3 (CPM)"
    assert baselines.get_method_family("laminar_v03_cpm_lk_quality") == "Laminar v0.3 (CPM-LK)"
    assert baselines.get_method_family("laminar_v02_dis_pp_quality") == "Laminar v0.2 (DIS++)"
    assert baselines.get_method_family("laminar_v02_cpm_fast") == "Laminar v0.2 (CPM)"
    assert baselines.get_method_family("laminar_v02_cpm_lk_quality") == "Laminar v0.2 (CPM-LK)"
    assert baselines.get_method_family("laminar_v01_dis_pp_balanced") == "Laminar v0.1 (DIS++)"
    assert baselines.get_method_family("laminar_v01_cpm_fast") == "Laminar v0.1 (CPM)"
    assert baselines.get_method_family("laminar_v01_cpm_lk_quality") == "Laminar v0.1 (CPM-LK)"
    assert baselines.get_method_family("nvof_performance") == "NVIDIA OF (Magpie 0.7.2)"
    assert baselines.get_method_family("nvof_highest_quality") == "NVIDIA OF (Magpie 0.7.2)"
    assert baselines.get_method_family("amdof_higher_quality") == "AMD OF (Magpie 0.7.2)"
    assert baselines.get_method_family("opencv_dis_medium") == "OpenCV DIS (CPU)"
    assert baselines.get_method_family("zero") == "Zero Baseline"
    assert baselines.get_method_family("custom_vendor_flow") == "External CLI"

    assert baselines.is_laminar_v01("laminar_v01_dis_pp_balanced")
    assert baselines.is_laminar_v02("laminar_v02_dis_pp_quality")
    assert baselines.is_laminar_v03("laminar_v03_cpm_lk_balanced")
    assert baselines.is_laminar_v03("laminar_dis_pp_fast")
    assert not baselines.is_laminar_v03("laminar_v02_dis_pp_fast")

    assert baselines.parse_laminar_method_spec("laminar_v01_cpm_lk_balanced") == ("cpm_lk", "balanced")
    assert baselines.parse_laminar_method_spec("laminar_v02_dis_pp_quality") == ("dis_pp", "quality")
    assert baselines.parse_laminar_method_spec("laminar_v03_cpm_lk_fast") == ("cpm_lk", "fast")
    assert baselines.get_laminar_version_and_variant("laminar_v03_dis_pp_qual") == ("v03", "dis_pp_quality")
    assert baselines.get_laminar_version_and_variant("laminar_v02_cpm_lk_bal") == ("v02", "cpm_lk_balanced")
    assert baselines.get_laminar_version_and_variant("laminar_v01_dis_pp_balanced") == ("v01", "dis_pp_balanced")

    assert baselines.normalize_v01_method_name("laminar_cpm_lk_balanced") == "laminar_v01_cpm_lk_balanced"
    assert baselines.normalize_v01_method_name("laminar_v01_dis_pp_fast") == "laminar_v01_dis_pp_fast"
    assert baselines.normalize_v02_method_name("laminar_dis_pp_quality") == "laminar_v02_dis_pp_quality"
    assert baselines.normalize_v02_method_name("cpm_lk_balanced") == "laminar_v02_cpm_lk_balanced"

    # Verify create_runner routes v0.1 -> v01_cli, v0.2 -> v02_cli, v0.3 -> cli_path
    r_v01 = baselines.create_runner("laminar_v01_dis_pp_balanced", cli_path="v03.exe", v01_cli="v01.exe", v02_cli="v02.exe")
    r_v02 = baselines.create_runner("laminar_v02_dis_pp_balanced", cli_path="v03.exe", v01_cli="v01.exe", v02_cli="v02.exe")
    r_v03 = baselines.create_runner("laminar_v03_dis_pp_balanced", cli_path="v03.exe", v01_cli="v01.exe", v02_cli="v02.exe")
    assert isinstance(r_v01, baselines.LaminarRunner) and r_v01.cli_path == Path("v01.exe")
    assert isinstance(r_v02, baselines.LaminarRunner) and r_v02.cli_path == Path("v02.exe")
    assert isinstance(r_v03, baselines.LaminarRunner) and r_v03.cli_path == Path("v03.exe")

    cli_p, grp_m = baselines.parse_external_group_spec(r"C:\Tools\magpie_of_bench.exe::nvof_performance,amdof_quality")
    assert cli_p == Path(r"C:\Tools\magpie_of_bench.exe")
    assert grp_m == ["nvof_performance", "amdof_quality"]


def test_external_cli_runner_no_forward_flow_and_core_pass(tmp_path: Path) -> None:
    """Verify ExternalCliRunner handles absent flow_fwd_*.flo and extracts D3D12_OF_Core ms."""
    mock_cli = _write_mock_external_cli(tmp_path / "mock_of_cli.py")
    prev_img, curr_img = _make_textured_pair_right_shift(96, 128, shift_x=5)
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    p0 = frames_dir / "frame_0000.png"
    p1 = frames_dir / "frame_0001.png"
    io_flow.write_rgb(p0, prev_img)
    io_flow.write_rgb(p1, curr_img)

    runner = baselines.ExternalCliRunner(backend="amdof_quality", cli_path=mock_cli)
    res = runner.run_sequence([p0, p1])

    assert res.method == "amdof_quality"
    assert len(res.flows_bwd) == 1
    assert res.flows_bwd[0].shape == (96, 128, 2)
    assert res.flows_fwd == [None]  # Gracefully absent
    assert res.aux_packets[0] is not None
    assert float(res.aux_packets[0].confidence.mean()) == pytest.approx(166.0 / 255.0, abs=0.01)
    assert res.scene_cuts == [False]
    assert res.timing["core_kernel_pass"] == "D3D12_OF_Core"
    assert res.timing["core_kernel_ms_p50"] == pytest.approx(0.88, abs=1e-3)

    # Evaluate sequence metrics without flow_fwd -> FB metrics skipped, all GT/HUD/Thin/Warp/Aux computed
    h, w = curr_img.shape[:2]
    gt_bwd = np.zeros((h, w, 2), dtype=np.float32)
    gt_bwd[..., 0] = -5.0
    ui_mask = np.zeros((h, w), dtype=bool)
    ui_mask[5:20, 5:25] = True
    gt_bwd[ui_mask] = 0.0
    thin_mask = np.zeros((h, w), dtype=bool)
    thin_mask[30:70, 50:58] = True
    disocc_mask = np.zeros((h, w), dtype=bool)
    disocc_mask[30:70, 58:66] = True

    seq_m = metrics.evaluate_sequence(
        [
            metrics.FrameEvalInput(
                pair_index=1,
                prev_img=prev_img,
                curr_img=curr_img,
                pred_flow_bwd=res.flows_bwd[0],
                pred_flow_fwd=res.flows_fwd[0],
                pred_aux=res.aux_packets[0],
                pred_scene_cut=res.scene_cuts[0],
                gt_flow_bwd=gt_bwd,
                gt_disocc=disocc_mask,
                gt_ui_mask=ui_mask,
                gt_thin_mask=thin_mask,
            )
        ],
        suite_name="S1_static_hud",
    )
    assert "fb_consistency_epe" not in seq_m
    assert seq_m["epe_mean"] is not None and np.isfinite(seq_m["epe_mean"])
    assert seq_m["hud_leakage_pct"] is not None
    assert seq_m["boundary_epe_3px"] is not None
    assert seq_m["thin_occluder_recall"] is not None
    assert seq_m["masked_warp_psnr"] is not None
    assert seq_m["masked_warp_ssim"] is not None
    assert seq_m["confidence_calibration_corr"] == pytest.approx(0.0, abs=1e-6)  # Constant confidence -> 0.0

    # Verify --bench GPU perf mode & core pass extraction
    bench_out = runner.run_gpu_perf_bench(width=1920, height=1080, warmup=1, iters=3)
    assert bench_out["total_ms_p50"] == pytest.approx(1.15, abs=1e-4)
    assert bench_out["core_kernel_pass"] == "D3D12_OF_Core"
    assert bench_out["core_kernel_ms_p50"] == pytest.approx(0.88, abs=1e-4)
    assert bench_out["vram_textures_mb"] == pytest.approx(82.0, abs=1e-3)


def test_pareto_frontier_extraction() -> None:
    """Verify exact Pareto frontier extraction for min/min and min/max objectives with ties & NaNs."""
    pts = [
        ("fast_bad", 0.4, 2.5),
        ("fast_mid", 0.6, 1.5),
        ("dominated", 0.8, 1.8),
        ("best_acc", 1.1, 0.9),
        ("tied_best", 1.1, 0.9),
        ("slow_worse", 1.5, 1.0),
        ("nan_pt", float("nan"), 0.5),
    ]
    front_min_min = run_bench.compute_pareto_frontier(pts, minimize_x=True, minimize_y=True)
    assert [p[0] for p in front_min_min] == ["fast_bad", "fast_mid", "best_acc", "tied_best"]

    # Panel D style: lower boundary EPE (x) & higher thin recall (y)
    pts_d = [
        ("sharp_low_rec", 4.0, 40.0),
        ("sharp_high_rec", 4.5, 65.0),
        ("blurry_low_rec", 10.0, 20.0),
        ("mid_best_rec", 6.0, 80.0),
        ("worse_both", 7.0, 75.0),
    ]
    front_min_max = run_bench.compute_pareto_frontier(pts_d, minimize_x=True, minimize_y=False)
    assert [p[0] for p in front_min_max] == ["sharp_low_rec", "sharp_high_rec", "mid_best_rec"]


def test_representative_strip_and_multi_family_charts_and_reports(tmp_path: Path) -> None:
    """Verify 19-method strip selection, 2x2 pareto.png, gpu_scaling.png, summary.md, and report.html."""
    all_19 = [
        "zero", "opencv_dis_fast", "opencv_dis_medium",
        "laminar_dis_pp_fast", "laminar_dis_pp_balanced", "laminar_dis_pp_quality",
        "laminar_cpm_fast", "laminar_cpm_balanced", "laminar_cpm_quality",
        "laminar_cpm_lk_fast", "laminar_cpm_lk_balanced", "laminar_cpm_lk_quality",
        "nvof_performance", "nvof_balanced", "nvof_quality", "nvof_high_quality", "nvof_highest_quality",
        "amdof_performance", "amdof_quality", "amdof_higher_quality",
    ]
    selected = run_bench.select_representative_strip_methods(all_19)
    assert len(selected) <= 9
    assert "nvof_performance" in selected and "nvof_highest_quality" in selected
    assert "amdof_quality" in selected and "amdof_higher_quality" in selected
    assert "laminar_dis_pp_balanced" in selected and "laminar_cpm_lk_balanced" in selected
    assert "opencv_dis_medium" in selected

    # Build synthetic multi-family scorecard to render all artifacts
    scorecard = {
        "schema_version": "1.1",
        "timestamp_utc": "2026-12-24T08:00:00Z",
        "dataset_root": str(tmp_path),
        "suites": ["S0_subpixel_multispeed", "S1_static_hud", "S2_flicker_shimmer", "S3_thin_occluder_disocc"],
        "strip_methods": selected,
        "methods": {},
        "gpu_perf": {},
    }
    for idx, m in enumerate(all_19):
        epe = 8.0 if m == "zero" else round(0.85 + 0.08 * (idx % 7), 3)
        s40 = 45.0 if m == "zero" else round(1.2 + 2.0 * (idx % 5), 2)
        hud = 0.0 if m == "zero" else round(3.0 + 4.5 * (idx % 6), 2)
        zm = 0.0 if m == "zero" else round(1.5 + 3.5 * (idx % 5), 2)
        bepe = 14.0 if m == "zero" else round(4.2 + 1.1 * (idx % 6), 2)
        thin = 0.0 if m == "zero" else round(0.15 + 0.12 * (idx % 6), 3)
        entry = {
            "family": baselines.get_method_family(m),
            "suites": {
                "S0_subpixel_multispeed": {"epe_mean": epe, "fl_1px_pct": 12.0, "speed_buckets": {"s40_plus": s40}},
                "S1_static_hud": {"epe_mean": epe, "fl_1px_pct": 10.0, "hud_leakage_pct": hud, "boundary_epe_3px": bepe},
                "S2_flicker_shimmer": {"zm_fpr_025": zm, "static_mean_drift": 0.1, "tfj": 0.2},
                "S3_thin_occluder_disocc": {"epe_mean": epe, "boundary_epe_3px": bepe, "thin_occluder_recall": thin},
            },
            "overall": {
                "mean_epe": epe,
                "mean_fl_1px_pct": 12.5,
                "mean_fl_3px_pct": 6.0,
                "mean_boundary_epe_3px": bepe,
                "mean_warp_psnr": 36.5,
                "runtime_ms_p50": 15.0 if m.startswith("opencv_") else 0.7,
                "speed_buckets": {"s0": 0.05, "s0_2": 0.5, "s2_10": 0.8, "s10_40": 1.2, "s40_plus": s40},
            },
        }
        entry["overall"]["game_hard_stress_score"] = run_bench.extract_method_stress_metrics(entry)["game_hard_stress_score"]
        scorecard["methods"][m] = entry
        if not m.startswith("opencv_") and m != "zero":
            is_ext = m.startswith("nvof_") or m.startswith("amdof_")
            base_ms = 0.35 + 0.09 * (idx % 9)
            scorecard["gpu_perf"][m] = {}
            for rlabel, w, h, mult in (("1080p", 1920, 1080, 1.0), ("1440p", 2560, 1440, 1.65), ("4K", 3840, 2160, 3.4)):
                passes = []
                if is_ext:
                    passes.append({"name": "D3D12_OF_Core", "ms_mean": round(base_ms * mult * 0.62, 4), "ms_p50": round(base_ms * mult * 0.60, 4)})
                scorecard["gpu_perf"][m][rlabel] = baselines.normalize_gpu_timing({
                    "gpu_name": "RTX 5070 Ti (Mock)",
                    "width": w,
                    "height": h,
                    "total_ms_mean": round(base_ms * mult, 4),
                    "total_ms_p50": round(base_ms * mult, 4),
                    "total_ms_p95": round(base_ms * mult * 1.08, 4),
                    "vram_textures_mb": round((55.0 + 4.0 * (idx % 5)) * mult, 2),
                    "passes": passes,
                })

    pareto_png = run_bench.build_pareto_chart(scorecard, tmp_path / "pareto.png")
    scaling_png = run_bench.build_gpu_scaling_chart(scorecard, tmp_path / "gpu_scaling.png")
    summary_md = run_bench.build_summary_markdown(scorecard, tmp_path / "summary.md")
    report_html = run_bench.build_html_report(scorecard, pareto_png, {}, tmp_path / "report.html", gpu_scaling_path=scaling_png)

    assert pareto_png.exists() and pareto_png.stat().st_size > 20_000
    assert scaling_png is not None and scaling_png.exists() and scaling_png.stat().st_size > 15_000
    md_text = summary_md.read_text(encoding="utf-8")
    assert "1080p Core ms" in md_text and "★" in md_text
    assert "NVIDIA OF (Magpie 0.7.2)" in md_text and "AMD OF (Magpie 0.7.2)" in md_text
    assert "多家族综合总表" in md_text
    html_text = report_html.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") >= 2
    assert "Core Kernel ms" in html_text and "Unified Multi-Family Comparison Table" in html_text
    assert "setLang('bi')" in html_text and "setLang('zh')" in html_text and "setLang('en')" in html_text


def _write_mock_laminar_version_cli(script_path: Path, version_tag: str) -> Path:
    """Create a mock Laminar CLI (v0.1 or v0.2) that outputs distinct flow & latency profiles."""
    code = f'''
import argparse
import json
import struct
import sys
from pathlib import Path
import cv2
import numpy as np

VER = {version_tag!r}

def write_flo(path: Path, flow: np.ndarray) -> None:
    h, w, _ = flow.shape
    with path.open("wb") as f:
        f.write(b"PIEH")
        f.write(struct.pack("<ii", w, h))
        f.write(np.ascontiguousarray(flow, dtype=np.float32).tobytes())

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", action="store_true")
    p.add_argument("--backend", required=True)
    p.add_argument("--preset", default="balanced")
    p.add_argument("--input", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--dump-aux", action="store_true")
    p.add_argument("--dump-forward", action="store_true")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    args = p.parse_args()

    scale = (args.width * args.height) / float(1920 * 1080)
    if VER == "v03":
        base_ms = 0.64 * (1.18 if args.backend == "cpm_lk" else 0.82) * max(scale, 0.25)
        vram_mb = 62.0 * max(scale, 0.25)
    elif VER == "v02":
        base_ms = 0.78 * (1.20 if args.backend == "cpm_lk" else 0.85) * max(scale, 0.25)
        vram_mb = 68.0 * max(scale, 0.25)
    else:
        base_ms = 1.05 * (1.20 if args.backend == "cpm_lk" else 0.85) * max(scale, 0.25)
        vram_mb = 84.0 * max(scale, 0.25)

    if args.bench:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        timing = {{
            "backend": args.backend,
            "preset": args.preset,
            "gpu_name": "RTX 5070 Ti (Mock)",
            "width": args.width,
            "height": args.height,
            "frames_processed": args.iters,
            "vram_textures_mb": round(vram_mb, 2),
            "total_ms_mean": round(base_ms + 0.01, 4),
            "total_ms_p50": round(base_ms, 4),
            "total_ms_p95": round(base_ms + 0.06, 4),
            "passes": [{{"name": "Laminar_Total", "ms_mean": round(base_ms, 4), "ms_p50": round(base_ms, 4)}}],
        }}
        out_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
        return

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(in_dir.glob("*.png"))
    img0 = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    h, w = img0.shape[:2]
    meta = []
    for idx in range(1, len(frames)):
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[..., 0] = -4.98 if VER == "v03" else (-4.9 if VER == "v02" else -4.2)
        write_flo(out_dir / f"flow_bwd_{{idx:04d}}.flo", flow)
        if args.dump_forward:
            write_flo(out_dir / f"flow_fwd_{{idx:04d}}.flo", -flow)
        if args.dump_aux:
            aux = np.zeros((h, w, 4), dtype=np.uint8)
            aux[..., 2] = 248 if VER == "v03" else (240 if VER == "v02" else 200)
            cv2.imwrite(str(out_dir / f"aux_{{idx:04d}}.png"), aux)
        meta.append({{"frame": idx, "scene_cut": 0, "scd_score": 0.04}})
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "timing.json").write_text(json.dumps({{
        "backend": args.backend, "preset": args.preset, "gpu_name": "RTX 5070 Ti (Mock)",
        "width": w, "height": h, "frames_processed": len(frames) - 1,
        "vram_textures_mb": round(vram_mb, 2),
        "total_ms_mean": round(base_ms, 4), "total_ms_p50": round(base_ms, 4), "total_ms_p95": round(base_ms + 0.05, 4),
    }}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
'''
    script_path.write_text(code.strip() + "\n", encoding="utf-8")
    return script_path


def test_multi_cli_versioned_runner_and_s2_scd_zeroing_annotation(tmp_path: Path) -> None:
    """Verify v0.1 vs v0.2 multi-CLI groups, trajectory arrows, bilingual outputs, and AMDOF S2 scd=1 flagging."""
    data_dir = tmp_path / "data"
    generate_datasets.generate_all_suites(out_root=data_dir, width=320, height=180, num_frames=4, seed=2026)

    cli_v01 = _write_mock_laminar_version_cli(tmp_path / "mock_v01.py", "v01")
    cli_v02 = _write_mock_laminar_version_cli(tmp_path / "mock_v02.py", "v02")

    # Mock external CLI where amdof_quality triggers false-positive scd=1 + zero MV on static S2 frames
    mock_ext = tmp_path / "mock_vendor.py"
    mock_ext.write_text(r'''
import argparse, json, struct
from pathlib import Path
import cv2, numpy as np

def write_flo(path: Path, flow: np.ndarray) -> None:
    h, w, _ = flow.shape
    with path.open("wb") as f:
        f.write(b"PIEH")
        f.write(struct.pack("<ii", w, h))
        f.write(np.ascontiguousarray(flow, dtype=np.float32).tobytes())

p = argparse.ArgumentParser()
p.add_argument("--bench", action="store_true")
p.add_argument("--backend", required=True)
p.add_argument("--preset", default=None)
p.add_argument("--input", default=None)
p.add_argument("--output", required=True)
p.add_argument("--dump-aux", action="store_true")
p.add_argument("--dump-forward", action="store_true")
p.add_argument("--width", type=int, default=1920)
p.add_argument("--height", type=int, default=1080)
p.add_argument("--warmup", type=int, default=1)
p.add_argument("--iters", type=int, default=3)
args = p.parse_args()

scale = (args.width * args.height) / float(1920 * 1080)
is_amd = args.backend.startswith("amdof_")
e2e = (1.10 if is_amd else 0.70) * max(scale, 0.25)
core = (0.80 if is_amd else 0.42) * max(scale, 0.25)

if args.bench:
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "backend": args.backend, "gpu_name": "RTX 5070 Ti (Mock)",
        "width": args.width, "height": args.height, "frames_processed": args.iters,
        "vram_textures_mb": round(64.0 * max(scale, 0.25), 2),
        "total_ms_mean": round(e2e, 4), "total_ms_p50": round(e2e, 4), "total_ms_p95": round(e2e + 0.05, 4),
        "passes": [{"name": "D3D12_OF_Core", "ms_mean": round(core, 4), "ms_p50": round(core, 4)}],
    }), encoding="utf-8")
else:
    in_dir, out_dir = Path(args.input), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(in_dir.glob("*.png"))
    img0 = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    h, w = img0.shape[:2]
    is_s2 = "S2_" in str(in_dir)
    meta = []
    for idx in range(1, len(frames)):
        flow = np.zeros((h, w, 2), dtype=np.float32)
        if not (is_amd and is_s2):
            flow[..., 0] = -4.6 if is_amd else -5.0
        write_flo(out_dir / f"flow_bwd_{idx:04d}.flo", flow)
        meta.append({"frame": idx, "scene_cut": 1 if (is_amd and is_s2) else 0, "scd_score": 0.95 if (is_amd and is_s2) else 0.02})
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (out_dir / "timing.json").write_text(json.dumps({
        "backend": args.backend, "gpu_name": "RTX 5070 Ti (Mock)",
        "width": w, "height": h, "frames_processed": len(frames) - 1,
        "total_ms_mean": round(e2e, 4), "total_ms_p50": round(e2e, 4), "total_ms_p95": round(e2e + 0.05, 4),
        "passes": [{"name": "D3D12_OF_Core", "ms_mean": round(core, 4), "ms_p50": round(core, 4)}],
    }), encoding="utf-8")
'''.strip() + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_multi"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc = run_bench.run_benchmark(
            data_root=data_dir,
            methods=["zero", "opencv_dis_fast", "laminar_v02_cpm_lk_balanced"],
            cli_path=cli_v02,
            v01_cli=cli_v01,
            v01_methods=["laminar_cpm_lk_balanced"],  # auto-normalized to laminar_v01_cpm_lk_balanced
            external_groups=[
                f"{cli_v01}::laminar_v01_dis_pp_balanced",
                f"{cli_v02}::laminar_v02_dis_pp_balanced",
                f"{mock_ext}::nvof_performance,amdof_quality",
            ],
            out_dir=out_dir,
            with_gpu_perf=True,
            gpu_warmup=1,
            gpu_iters=3,
        )
    assert [str(w.message) for w in caught] == []

    expected_methods = {
        "zero",
        "opencv_dis_fast",
        "laminar_v02_cpm_lk_balanced",
        "laminar_v01_cpm_lk_balanced",
        "laminar_v01_dis_pp_balanced",
        "laminar_v02_dis_pp_balanced",
        "nvof_performance",
        "amdof_quality",
    }
    assert set(sc["methods"].keys()) == expected_methods
    assert sc["methods"]["laminar_v01_cpm_lk_balanced"]["family"] == "Laminar v0.1 (CPM-LK)"
    assert sc["methods"]["laminar_v02_cpm_lk_balanced"]["family"] == "Laminar v0.2 (CPM-LK)"

    # Verify AMDOF S2 scd=1 false-zeroing auto-flagged honestly
    flagged_names = [f["method"] for f in sc["s2_scd_zeroing_flags"]]
    assert flagged_names == ["amdof_quality"]

    md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Laminar v0.1 → v0.2 演进对比" in md_text
    assert "S2 切镜误触发清零" in md_text and "amdof_quality" in md_text
    assert "⚠️(SCD=1)" in md_text

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "双语" in html_text and "中文" in html_text and "EN" in html_text
    assert "warn-banner" in html_text and "⚠ SCD=1" in html_text
    assert "sortable" in html_text and "kpi-card" in html_text
    assert (out_dir / "pareto.png").exists() and (out_dir / "pareto.png").stat().st_size > 25_000
    assert (out_dir / "gpu_scaling.png").exists() and (out_dir / "gpu_scaling.png").stat().st_size > 20_000


def test_consumer_report_end_to_end_bilingual(tmp_path: Path) -> None:
    """End-to-end test of clean-room bilingual Tier 2 5-consumer report generator & CLI."""
    strips_dir = tmp_path / "strips"
    strips_dir.mkdir()
    dummy_strip = np.full((120, 480, 3), (32, 48, 72), dtype=np.uint8)
    cv2.rectangle(dummy_strip, (20, 20), (140, 100), (50, 200, 120), -1)
    cv2.rectangle(dummy_strip, (180, 20), (300, 100), (220, 120, 40), -1)
    strip_file = strips_dir / "dlss_fg_hud_pan.png"
    io_flow.write_rgb(strip_file, dummy_strip)

    providers = [
        {"id": "oracle_gt", "family": "Oracle GT", "label_zh": "真值光流上限", "label_en": "Oracle GT", "gpu_1080p_ms": None, "gpu_1440p_ms": None, "gpu_4k_ms": None, "vram_1440p_mb": None},
        {"id": "zero", "family": "Zero Baseline", "label_zh": "零光流基线", "label_en": "Zero MV", "gpu_1080p_ms": 0.0, "gpu_1440p_ms": 0.0, "gpu_4k_ms": 0.0, "vram_1440p_mb": 0.0},
        {"id": "laminar_v01_cpm_lk_balanced", "family": "Laminar v0.1 (CPM-LK)", "label_zh": "Laminar v0.1 CPM-LK 均衡", "label_en": "v0.1 CPM-LK Bal", "gpu_1080p_ms": 1.25, "gpu_1440p_ms": 2.05, "gpu_4k_ms": 4.20, "vram_1440p_mb": 84.0},
        {"id": "laminar_v02_cpm_lk_balanced", "family": "Laminar v0.2 (CPM-LK)", "label_zh": "Laminar v0.2 CPM-LK 均衡", "label_en": "v0.2 CPM-LK Bal", "gpu_1080p_ms": 0.92, "gpu_1440p_ms": 1.52, "gpu_4k_ms": 3.10, "vram_1440p_mb": 72.0},
        {"id": "laminar_v01_dis_pp_balanced", "family": "Laminar v0.1 (DIS++)", "label_zh": "Laminar v0.1 DIS++ 均衡", "label_en": "v0.1 DIS++ Bal", "gpu_1080p_ms": 0.72, "gpu_1440p_ms": 1.18, "gpu_4k_ms": 2.40, "vram_1440p_mb": 56.0},
        {"id": "laminar_v02_dis_pp_balanced", "family": "Laminar v0.2 (DIS++)", "label_zh": "Laminar v0.2 DIS++ 均衡", "label_en": "v0.2 DIS++ Bal", "gpu_1080p_ms": 0.58, "gpu_1440p_ms": 0.96, "gpu_4k_ms": 1.98, "vram_1440p_mb": 50.0},
        {"id": "nvof_highest_quality", "family": "NVIDIA OF (Magpie 0.7.2)", "label_zh": "NVOF 最高画质", "label_en": "NVOF Highest", "gpu_1080p_ms": 1.48, "gpu_1440p_ms": 2.40, "gpu_4k_ms": 5.10, "vram_1440p_mb": 96.0},
        {"id": "nvof_performance", "family": "NVIDIA OF (Magpie 0.7.2)", "label_zh": "NVOF 性能档", "label_en": "NVOF Perf", "gpu_1080p_ms": 0.65, "gpu_1440p_ms": 1.05, "gpu_4k_ms": 2.20, "vram_1440p_mb": 58.0},
        {"id": "amdof_quality", "family": "AMD OF (Magpie 0.7.2)", "label_zh": "AMDOF 质量档", "label_en": "AMDOF Qual", "gpu_1080p_ms": 1.12, "gpu_1440p_ms": 1.85, "gpu_4k_ms": 3.85, "vram_1440p_mb": 78.0},
    ]

    def _fg_summary(offset: float) -> dict:
        return {
            "oracle_gt": {"psnr_db": 36.8 + offset, "ssim": 0.968, "hud_psnr_db": 44.0, "boundary_l1": 0.012, "thin_l1": 0.015, "consumer_ms": 1.4},
            "zero": {"psnr_db": 23.2 + offset, "ssim": 0.780, "hud_psnr_db": 43.5, "boundary_l1": 0.088, "thin_l1": 0.110, "consumer_ms": 1.4},
            "laminar_v01_cpm_lk_balanced": {"psnr_db": 32.1 + offset, "ssim": 0.922, "hud_psnr_db": 39.2, "boundary_l1": 0.032, "thin_l1": 0.044, "consumer_ms": 1.4},
            "laminar_v02_cpm_lk_balanced": {"psnr_db": 34.4 + offset, "ssim": 0.948, "hud_psnr_db": 42.1, "boundary_l1": 0.021, "thin_l1": 0.028, "consumer_ms": 1.4},
            "laminar_v01_dis_pp_balanced": {"psnr_db": 30.8 + offset, "ssim": 0.905, "hud_psnr_db": 38.0, "boundary_l1": 0.040, "thin_l1": 0.056, "consumer_ms": 1.4},
            "laminar_v02_dis_pp_balanced": {"psnr_db": 33.0 + offset, "ssim": 0.935, "hud_psnr_db": 41.2, "boundary_l1": 0.027, "thin_l1": 0.036, "consumer_ms": 1.4},
            "nvof_highest_quality": {"psnr_db": 34.2 + offset, "ssim": 0.945, "hud_psnr_db": 40.8, "boundary_l1": 0.024, "thin_l1": 0.031, "consumer_ms": 1.4},
            "nvof_performance": {"psnr_db": 31.5 + offset, "ssim": 0.912, "hud_psnr_db": 37.8, "boundary_l1": 0.038, "thin_l1": 0.052, "consumer_ms": 1.4},
            "amdof_quality": {"psnr_db": 31.0 + offset, "ssim": 0.908, "hud_psnr_db": 36.5, "boundary_l1": 0.043, "thin_l1": 0.060, "consumer_ms": 1.4},
        }

    scorecard = {
        "gpu_name": "NVIDIA GeForce RTX 5070 Ti (Mock)",
        "generated_at": "2026-12-24T12:00:00Z",
        "providers": providers,
        "consumers": {
            "dlss_fg": {"status": "ok", "clips": ["fg_hud_pan", "fg_thin_disocc", "fg_anime_cadence"], "summary_by_provider": _fg_summary(0.0), "strip_paths": [str(strip_file.relative_to(tmp_path))]},
            "xess_fg": {"status": "ok", "clips": ["fg_hud_pan", "fg_thin_disocc", "fg_anime_cadence"], "summary_by_provider": _fg_summary(-0.4), "strip_paths": []},
            "fsr3_fg": {"status": "ok", "clips": ["fg_hud_pan", "fg_thin_disocc", "fg_anime_cadence"], "summary_by_provider": _fg_summary(-0.7), "strip_paths": []},
            "dlss_nr": {
                "status": "ok",
                "clips": ["nr_foliage_shimmer", "nr_pan_flicker"],
                "summary_by_provider": {
                    "oracle_gt": {"thfa_db": 12.4, "detail_ssim": 0.962, "ghost_l1": 0.010, "hud_psnr_db": 43.2, "consumer_ms": 1.1},
                    "zero": {"thfa_db": 9.8, "detail_ssim": 0.870, "ghost_l1": 0.072, "hud_psnr_db": 42.5, "consumer_ms": 1.1},
                    "laminar_v01_cpm_lk_balanced": {"thfa_db": 10.6, "detail_ssim": 0.932, "ghost_l1": 0.026, "hud_psnr_db": 40.5, "consumer_ms": 1.1},
                    "laminar_v02_cpm_lk_balanced": {"thfa_db": 11.9, "detail_ssim": 0.954, "ghost_l1": 0.015, "hud_psnr_db": 42.4, "consumer_ms": 1.1},
                    "laminar_v01_dis_pp_balanced": {"thfa_db": 10.1, "detail_ssim": 0.920, "ghost_l1": 0.032, "hud_psnr_db": 39.8, "consumer_ms": 1.1},
                    "laminar_v02_dis_pp_balanced": {"thfa_db": 11.3, "detail_ssim": 0.946, "ghost_l1": 0.020, "hud_psnr_db": 41.8, "consumer_ms": 1.1},
                    "nvof_highest_quality": {"thfa_db": 10.8, "detail_ssim": 0.936, "ghost_l1": 0.029, "hud_psnr_db": 40.2, "consumer_ms": 1.1},
                    "nvof_performance": {"thfa_db": 9.9, "detail_ssim": 0.918, "ghost_l1": 0.038, "hud_psnr_db": 38.9, "consumer_ms": 1.1},
                    "amdof_quality": {"thfa_db": 9.2, "detail_ssim": 0.910, "ghost_l1": 0.044, "hud_psnr_db": 37.5, "consumer_ms": 1.1},
                },
                "strip_paths": [],
            },
            "dlss_sr": {
                "status": "ok",
                "clips": ["sr_static_jitter_hud"],
                "summary_by_provider": {
                    "oracle_gt": {"static_psnr_db": 35.8, "static_ssim": 0.960, "moving_psnr_db": 34.6, "ghost_l1": 0.011, "shimmer_tfj": 0.008, "hud_psnr_db": 42.8, "consumer_ms": 0.9},
                    "zero": {"static_psnr_db": 34.5, "static_ssim": 0.940, "moving_psnr_db": 26.2, "ghost_l1": 0.068, "shimmer_tfj": 0.042, "hud_psnr_db": 42.2, "consumer_ms": 0.9},
                    "laminar_v01_cpm_lk_balanced": {"static_psnr_db": 34.2, "static_ssim": 0.938, "moving_psnr_db": 31.8, "ghost_l1": 0.028, "shimmer_tfj": 0.021, "hud_psnr_db": 40.1, "consumer_ms": 0.9},
                    "laminar_v02_cpm_lk_balanced": {"static_psnr_db": 35.3, "static_ssim": 0.953, "moving_psnr_db": 33.8, "ghost_l1": 0.016, "shimmer_tfj": 0.012, "hud_psnr_db": 42.0, "consumer_ms": 0.9},
                    "laminar_v01_dis_pp_balanced": {"static_psnr_db": 33.8, "static_ssim": 0.930, "moving_psnr_db": 30.6, "ghost_l1": 0.034, "shimmer_tfj": 0.025, "hud_psnr_db": 39.5, "consumer_ms": 0.9},
                    "laminar_v02_dis_pp_balanced": {"static_psnr_db": 34.9, "static_ssim": 0.948, "moving_psnr_db": 32.9, "ghost_l1": 0.021, "shimmer_tfj": 0.015, "hud_psnr_db": 41.3, "consumer_ms": 0.9},
                    "nvof_highest_quality": {"static_psnr_db": 35.0, "static_ssim": 0.949, "moving_psnr_db": 33.4, "ghost_l1": 0.020, "shimmer_tfj": 0.016, "hud_psnr_db": 41.0, "consumer_ms": 0.9},
                    "nvof_performance": {"static_psnr_db": 34.0, "static_ssim": 0.934, "moving_psnr_db": 31.2, "ghost_l1": 0.032, "shimmer_tfj": 0.024, "hud_psnr_db": 39.2, "consumer_ms": 0.9},
                    "amdof_quality": {"static_psnr_db": 33.5, "static_ssim": 0.928, "moving_psnr_db": 30.8, "ghost_l1": 0.036, "shimmer_tfj": 0.028, "hud_psnr_db": 38.4, "consumer_ms": 0.9},
                },
                "strip_paths": [],
            },
        },
    }

    in_json = tmp_path / "consumer_scorecard.json"
    in_json.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "consumer_out"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outputs = consumer_report.generate_consumer_reports(in_json, out_dir)
    assert [str(w.message) for w in caught] == []

    assert outputs["pareto"].exists() and outputs["pareto"].stat().st_size > 25_000
    assert outputs["summary"].exists()
    assert outputs["html"].exists()

    md_text = outputs["summary"].read_text(encoding="utf-8")
    assert "五大生产消费者归一化总榜" in md_text
    assert "DLSS NR 抗闪烁" in md_text and "DLSS SR" in md_text and "XeSS FG" in md_text and "FSR3 FG" in md_text

    html_text = outputs["html"].read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") >= 2  # consumer_pareto.png + embedded strip_file
    assert "setLang('bi')" in html_text and "setLang('zh')" in html_text and "setLang('en')" in html_text
    assert "DLSS NR 抗闪烁" in html_text and "sortable" in html_text

    # Also verify CLI entrypoint
    cli_out = tmp_path / "consumer_cli_out"
    proc = subprocess.run(
        [sys.executable, str(BENCH_DIR / "consumer_report.py"), "--input", str(in_json), "--out", str(cli_out)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert (cli_out / "consumer_pareto.png").exists()
    assert (cli_out / "consumer_summary.md").exists()
    assert (cli_out / "consumer_report.html").exists()


def test_run_benchmark_end_to_end_external_cli(tmp_path: Path) -> None:
    """End-to-end smoke test of run_benchmark with --external-cli + --external-methods + --with-gpu-perf."""
    data_dir = tmp_path / "data"
    generate_datasets.generate_all_suites(out_root=data_dir, width=480, height=270, num_frames=4, seed=2026)
    mock_cli = _write_mock_external_cli(tmp_path / "mock_ext.py")
    out_dir = tmp_path / "out"

    sc = run_bench.run_benchmark(
        data_root=data_dir,
        methods=["zero", "opencv_dis_fast"],
        external_cli=mock_cli,
        external_methods=["nvof_performance", "amdof_quality"],
        out_dir=out_dir,
        with_gpu_perf=True,
        gpu_warmup=1,
        gpu_iters=3,
    )

    assert set(sc["methods"].keys()) == {"zero", "opencv_dis_fast", "nvof_performance", "amdof_quality"}
    assert set(sc["gpu_perf"].keys()) == {"nvof_performance", "amdof_quality"}
    assert sc["gpu_perf"]["nvof_performance"]["1080p"]["core_kernel_ms_p50"] == pytest.approx(0.41, abs=1e-3)
    assert sc["gpu_perf"]["amdof_quality"]["1080p"]["core_kernel_ms_p50"] == pytest.approx(0.88, abs=1e-3)
    assert (out_dir / "scorecard.json").exists()
    assert (out_dir / "pareto.png").exists()
    assert (out_dir / "gpu_scaling.png").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "report.html").exists()
    assert (out_dir / "visuals" / "S0_subpixel_multispeed_strip.png").exists()


def test_three_version_v01_v02_v03_cli_and_26_method_pareto(tmp_path: Path) -> None:
    """Verify --v02-cli/--v02-methods + --v01-cli + v0.3 primary CLI + 26-method Pareto & GPU scaling."""
    data_dir = tmp_path / "data"
    generate_datasets.generate_all_suites(out_root=data_dir, width=320, height=180, num_frames=4, seed=2026)

    cli_v01 = _write_mock_laminar_version_cli(tmp_path / "mock_v01.py", "v01")
    cli_v02 = _write_mock_laminar_version_cli(tmp_path / "mock_v02.py", "v02")
    cli_v03 = _write_mock_laminar_version_cli(tmp_path / "mock_v03.py", "v03")
    mock_ext = _write_mock_external_cli(tmp_path / "mock_ext.py")

    out_dir = tmp_path / "out_3ver"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc = run_bench.run_benchmark(
            data_root=data_dir,
            methods=["zero", "opencv_dis_fast", "laminar_v03_dis_pp_balanced", "laminar_v03_cpm_lk_balanced"],
            cli_path=cli_v03,
            v02_cli=cli_v02,
            v02_methods=["dis_pp_balanced", "laminar_v02_cpm_lk_balanced"],
            v01_cli=cli_v01,
            v01_methods=["dis_pp_balanced", "cpm_lk_balanced"],
            external_groups=[f"{mock_ext}::nvof_performance,amdof_quality"],
            out_dir=out_dir,
            with_gpu_perf=True,
            gpu_warmup=1,
            gpu_iters=3,
        )
    assert [str(w.message) for w in caught] == []

    assert sc["methods"]["laminar_v03_dis_pp_balanced"]["family"] == "Laminar v0.3 (DIS++)"
    assert sc["methods"]["laminar_v02_dis_pp_balanced"]["family"] == "Laminar v0.2 (DIS++)"
    assert sc["methods"]["laminar_v01_dis_pp_balanced"]["family"] == "Laminar v0.1 (DIS++)"
    assert sc["methods"]["laminar_v03_cpm_lk_balanced"]["family"] == "Laminar v0.3 (CPM-LK)"

    src_l, dst_l, pairs = run_bench.find_version_trajectory_pairs(list(sc["methods"].keys()))
    assert (src_l, dst_l) == ("v0.2", "v0.3")
    assert len(pairs) == 2

    md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Laminar v0.2 → v0.3 演进对比" in md_text
    assert "Laminar v0.3 (DIS++)" in md_text and "Laminar v0.2 (DIS++)" in md_text and "Laminar v0.1 (DIS++)" in md_text
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "row-v03" in html_text
    assert "Laminar v0.2 → v0.3" in html_text
    assert (out_dir / "pareto.png").exists() and (out_dir / "pareto.png").stat().st_size > 25_000
    assert (out_dir / "gpu_scaling.png").exists() and (out_dir / "gpu_scaling.png").stat().st_size > 20_000

    # Stress-test 26-method chart rendering (including dense Panel D Ideal Sharp FG cluster)
    all_26 = [
        "laminar_v03_dis_pp_fast", "laminar_v03_dis_pp_balanced", "laminar_v03_dis_pp_quality",
        "laminar_v03_cpm_lk_fast", "laminar_v03_cpm_lk_balanced", "laminar_v03_cpm_lk_quality",
        "laminar_v02_dis_pp_fast", "laminar_v02_dis_pp_balanced", "laminar_v02_dis_pp_quality",
        "laminar_v02_cpm_lk_fast", "laminar_v02_cpm_lk_balanced", "laminar_v02_cpm_lk_quality",
        "laminar_v01_dis_pp_balanced", "laminar_v01_cpm_balanced", "laminar_v01_cpm_lk_balanced", "laminar_v01_cpm_lk_quality",
        "nvof_performance", "nvof_balanced", "nvof_quality", "nvof_high_quality", "nvof_highest_quality",
        "amdof_performance", "amdof_quality", "amdof_higher_quality",
        "opencv_dis_medium", "zero",
    ]
    sc26: dict = {
        "schema_version": "1.3",
        "timestamp_utc": "2026-12-24T12:00:00Z",
        "dataset_root": str(tmp_path),
        "suites": ["S0_subpixel_multispeed", "S1_static_hud", "S2_flicker_shimmer", "S3_thin_occluder_disocc"],
        "methods": {},
        "gpu_perf": {},
    }
    for idx, m in enumerate(all_26):
        is_v03 = m.startswith("laminar_v03_")
        is_v02 = m.startswith("laminar_v02_")
        is_amd = m.startswith("amdof_")
        epe = 8.0 if m == "zero" else round((0.72 if is_v03 else (0.95 if is_v02 else 1.35)) + 0.09 * (idx % 6), 3)
        hud = 0.0 if m == "zero" else round((2.2 if is_v03 else 5.5) + 2.8 * (idx % 5), 2)
        zm = 0.0 if (m == "zero" or is_amd) else round((0.8 if is_v03 else 2.0) + 1.5 * (idx % 5), 2)
        bepe = 14.5 if m == "zero" else round((4.2 if is_v03 else (4.8 if is_v02 else 6.0)) + 0.85 * (idx % 6), 2)
        thin = 0.0 if m == "zero" else round((0.64 if is_v03 else (0.58 if is_v02 else 0.35)) - 0.04 * (idx % 5), 3)
        entry = {
            "family": baselines.get_method_family(m),
            "suites": {
                "S0_subpixel_multispeed": {"epe_mean": epe, "fl_1px_pct": 10.0, "speed_buckets": {"s40_plus": 2.5 + idx % 5}},
                "S1_static_hud": {"epe_mean": epe, "fl_1px_pct": 9.0, "hud_leakage_pct": hud, "boundary_epe_3px": bepe},
                "S2_flicker_shimmer": {"zm_fpr_025": zm, "static_mean_drift": 0.05, "tfj": 0.1, "scd_rate": 1.0 if is_amd else 0.0},
                "S3_thin_occluder_disocc": {"epe_mean": epe, "boundary_epe_3px": bepe, "thin_occluder_recall": thin},
            },
            "overall": {
                "mean_epe": epe, "mean_fl_1px_pct": 11.0, "mean_fl_3px_pct": 5.0,
                "mean_boundary_epe_3px": bepe, "mean_warp_psnr": 37.5,
                "runtime_ms_p50": 14.0 if m.startswith("opencv_") else 0.8,
                "speed_buckets": {"s0": 0.04, "s0_2": 0.4, "s2_10": 0.7, "s10_40": 1.1, "s40_plus": 2.5 + idx % 5},
            },
        }
        entry["overall"]["game_hard_stress_score"] = run_bench.extract_method_stress_metrics(entry)["game_hard_stress_score"]
        sc26["methods"][m] = entry
        if m != "zero" and not m.startswith("opencv_"):
            bms = (0.45 if is_v03 else 0.65) + 0.14 * (idx % 7)
            sc26["gpu_perf"][m] = {
                rlabel: baselines.normalize_gpu_timing({
                    "gpu_name": "NVIDIA GeForce RTX 5070 Ti (Mock)",
                    "width": rw, "height": rh,
                    "total_ms_mean": round(bms * mult, 4), "total_ms_p50": round(bms * mult, 4),
                    "total_ms_p95": round(bms * mult * 1.08, 4),
                    "vram_textures_mb": round((66.0 if is_v03 else 78.0) * mult, 1),
                    "passes": [{"name": "D3D12_OF_Core", "ms_mean": round(bms * mult * 0.6, 4), "ms_p50": round(bms * mult * 0.6, 4)}] if (m.startswith("nvof_") or is_amd) else [],
                })
                for rlabel, rw, rh, mult in (("1080p", 1920, 1080, 1.0), ("1440p", 2560, 1440, 1.65), ("4K", 3840, 2160, 3.4))
            }

    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        p26 = run_bench.build_pareto_chart(sc26, tmp_path / "pareto_26.png")
        g26 = run_bench.build_gpu_scaling_chart(sc26, tmp_path / "gpu_scaling_26.png")
        m26 = run_bench.build_summary_markdown(sc26, tmp_path / "summary_26.md")
        h26 = run_bench.build_html_report(sc26, p26, {}, tmp_path / "report_26.html", gpu_scaling_path=g26)
    assert [str(w.message) for w in caught2] == []
    assert p26.exists() and p26.stat().st_size > 30_000
    assert g26 is not None and g26.exists() and g26.stat().st_size > 20_000
    assert "⚠️(SCD=1)" in m26.read_text(encoding="utf-8")
    assert "Laminar v0.3 (DIS++)" in h26.read_text(encoding="utf-8")


def test_consumer_report_22_providers_magpie_matrix(tmp_path: Path) -> None:
    """Verify full 22-provider Tier 2 report with all 6 v0.3 presets, v0.2 (incl. dis_pp_quality), v0.1, NVOF 5, AMDOF 3."""
    strips_dir = tmp_path / "strips"
    strips_dir.mkdir()
    strip_file = strips_dir / "dlss_fg_anime.png"
    io_flow.write_rgb(strip_file, np.full((96, 360, 3), (30, 50, 80), dtype=np.uint8))

    providers = [
        {"id": "oracle_gt", "family": "Oracle GT", "label_zh": "解析真值光流", "label_en": "Oracle GT", "gpu_1080p_ms": None, "gpu_1440p_ms": None, "gpu_4k_ms": None, "vram_1440p_mb": None},
        {"id": "zero", "family": "Zero Baseline", "label_zh": "零光流基线", "label_en": "Zero MV", "gpu_1080p_ms": 0.0, "gpu_1440p_ms": 0.0, "gpu_4k_ms": 0.0, "vram_1440p_mb": 0.0},
        # 6 x Laminar v0.3 (all 6 Magpie presets)
        {"id": "laminar_v03_dis_pp_fast", "family": "Laminar v0.3 (DIS++)", "label_zh": "Laminar v0.3 DIS++ 极速", "label_en": "Laminar v0.3 DIS++ Fast", "gpu_1080p_ms": 0.46, "gpu_1440p_ms": 0.74, "gpu_4k_ms": 1.62, "vram_1440p_mb": 72.0},
        {"id": "laminar_v03_dis_pp_balanced", "family": "Laminar v0.3 (DIS++)", "label_zh": "Laminar v0.3 DIS++ 均衡", "label_en": "Laminar v0.3 DIS++ Balanced", "gpu_1080p_ms": 0.62, "gpu_1440p_ms": 0.98, "gpu_4k_ms": 2.15, "vram_1440p_mb": 74.2},
        {"id": "laminar_v03_dis_pp_quality", "family": "Laminar v0.3 (DIS++)", "label_zh": "Laminar v0.3 DIS++ 高质量", "label_en": "Laminar v0.3 DIS++ Quality", "gpu_1080p_ms": 0.94, "gpu_1440p_ms": 1.52, "gpu_4k_ms": 3.35, "vram_1440p_mb": 86.5},
        {"id": "laminar_v03_cpm_lk_fast", "family": "Laminar v0.3 (CPM-LK)", "label_zh": "Laminar v0.3 CPM-LK 极速", "label_en": "Laminar v0.3 CPM-LK Fast", "gpu_1080p_ms": 0.78, "gpu_1440p_ms": 1.24, "gpu_4k_ms": 2.75, "vram_1440p_mb": 73.5},
        {"id": "laminar_v03_cpm_lk_balanced", "family": "Laminar v0.3 (CPM-LK)", "label_zh": "Laminar v0.3 CPM-LK 均衡", "label_en": "Laminar v0.3 CPM-LK Balanced", "gpu_1080p_ms": 0.98, "gpu_1440p_ms": 1.58, "gpu_4k_ms": 3.48, "vram_1440p_mb": 75.8},
        {"id": "laminar_v03_cpm_lk_quality", "family": "Laminar v0.3 (CPM-LK)", "label_zh": "Laminar v0.3 CPM-LK 高质量", "label_en": "Laminar v0.3 CPM-LK Quality", "gpu_1080p_ms": 1.32, "gpu_1440p_ms": 2.18, "gpu_4k_ms": 4.65, "vram_1440p_mb": 96.4},
        # 4 x Laminar v0.2 (incl. dis_pp_quality!)
        {"id": "laminar_v02_dis_pp_fast", "family": "Laminar v0.2 (DIS++)", "label_zh": "Laminar v0.2 DIS++ 极速", "label_en": "Laminar v0.2 DIS++ Fast", "gpu_1080p_ms": 0.52, "gpu_1440p_ms": 0.85, "gpu_4k_ms": 1.82, "vram_1440p_mb": 74.8},
        {"id": "laminar_v02_dis_pp_balanced", "family": "Laminar v0.2 (DIS++)", "label_zh": "Laminar v0.2 DIS++ 均衡", "label_en": "Laminar v0.2 DIS++ Balanced", "gpu_1080p_ms": 0.69, "gpu_1440p_ms": 1.11, "gpu_4k_ms": 2.45, "vram_1440p_mb": 74.8},
        {"id": "laminar_v02_dis_pp_quality", "family": "Laminar v0.2 (DIS++)", "label_zh": "Laminar v0.2 DIS++ 高质量", "label_en": "Laminar v0.2 DIS++ Quality", "gpu_1080p_ms": 1.08, "gpu_1440p_ms": 1.78, "gpu_4k_ms": 3.85, "vram_1440p_mb": 92.0},
        {"id": "laminar_v02_cpm_lk_balanced", "family": "Laminar v0.2 (CPM-LK)", "label_zh": "Laminar v0.2 CPM-LK 均衡", "label_en": "Laminar v0.2 CPM-LK Balanced", "gpu_1080p_ms": 1.12, "gpu_1440p_ms": 1.83, "gpu_4k_ms": 3.98, "vram_1440p_mb": 76.9},
        # 2 x Laminar v0.1
        {"id": "laminar_v01_dis_pp_balanced", "family": "Laminar v0.1 (DIS++)", "label_zh": "Laminar v0.1 DIS++ 均衡", "label_en": "Laminar v0.1 DIS++ Balanced", "gpu_1080p_ms": 0.56, "gpu_1440p_ms": 0.86, "gpu_4k_ms": 1.72, "vram_1440p_mb": 106.9},
        {"id": "laminar_v01_cpm_lk_balanced", "family": "Laminar v0.1 (CPM-LK)", "label_zh": "Laminar v0.1 CPM-LK 均衡", "label_en": "Laminar v0.1 CPM-LK Balanced", "gpu_1080p_ms": 1.01, "gpu_1440p_ms": 1.60, "gpu_4k_ms": 3.44, "vram_1440p_mb": 110.1},
        # 5 x NVOF
        {"id": "nvof_performance", "family": "NVIDIA OF (Magpie 0.7.2)", "label_zh": "NVOF 性能", "label_en": "NVOF Performance", "gpu_1080p_ms": 0.79, "gpu_1440p_ms": 1.17, "gpu_4k_ms": 2.46, "vram_1440p_mb": 77.3},
        {"id": "nvof_balanced", "family": "NVIDIA OF (Magpie 0.7.2)", "label_zh": "NVOF 均衡", "label_en": "NVOF Balanced", "gpu_1080p_ms": 1.01, "gpu_1440p_ms": 1.58, "gpu_4k_ms": 3.37, "vram_1440p_mb": 77.3},
        {"id": "nvof_quality", "family": "NVIDIA OF (Magpie 0.7.2)", "label_zh": "NVOF 质量", "label_en": "NVOF Quality", "gpu_1080p_ms": 1.73, "gpu_1440p_ms": 2.82, "gpu_4k_ms": 6.02, "vram_1440p_mb": 77.3},
        {"id": "nvof_high_quality", "family": "NVIDIA OF (Magpie 0.7.2)", "label_zh": "NVOF 高质量", "label_en": "NVOF High Quality", "gpu_1080p_ms": 2.65, "gpu_1440p_ms": 4.40, "gpu_4k_ms": 9.61, "vram_1440p_mb": 87.9},
        {"id": "nvof_highest_quality", "family": "NVIDIA OF (Magpie 0.7.2)", "label_zh": "NVOF 最高质量", "label_en": "NVOF Highest Quality", "gpu_1080p_ms": 4.15, "gpu_1440p_ms": 7.05, "gpu_4k_ms": 15.60, "vram_1440p_mb": 87.9},
        # 3 x AMDOF
        {"id": "amdof_performance", "family": "AMD OF (Magpie 0.7.2)", "label_zh": "AMDOF 性能", "label_en": "AMDOF Performance", "gpu_1080p_ms": 0.36, "gpu_1440p_ms": 0.44, "gpu_4k_ms": 0.60, "vram_1440p_mb": 34.4},
        {"id": "amdof_quality", "family": "AMD OF (Magpie 0.7.2)", "label_zh": "AMDOF 质量", "label_en": "AMDOF Quality", "gpu_1080p_ms": 0.54, "gpu_1440p_ms": 0.74, "gpu_4k_ms": 1.28, "vram_1440p_mb": 84.7},
        {"id": "amdof_higher_quality", "family": "AMD OF (Magpie 0.7.2)", "label_zh": "AMDOF 更高质量", "label_en": "AMDOF Higher Quality", "gpu_1080p_ms": 1.19, "gpu_1440p_ms": 1.71, "gpu_4k_ms": 2.50, "vram_1440p_mb": 94.7},
    ]
    assert len(providers) == 22

    def _mk_fg(offset: float) -> dict:
        out = {}
        for i, p in enumerate(providers):
            pid = p["id"]
            if pid == "oracle_gt":
                base = 31.2
            elif pid == "zero":
                base = 23.0
            elif pid.startswith("laminar_v03_dis_pp_"):
                base = 29.4 + 0.25 * (i % 3)
            elif pid.startswith("laminar_v03_cpm_lk_"):
                base = 28.9 + 0.30 * (i % 3)
            elif pid.startswith("laminar_v02_"):
                base = 27.8 + 0.25 * (i % 4)
            elif pid.startswith("laminar_v01_"):
                base = 27.2 + 0.2 * (i % 2)
            elif pid.startswith("nvof_"):
                base = 26.8 + 0.22 * (i % 5)
            else:
                base = 25.8 + 0.45 * (i % 3)
            out[pid] = {
                "psnr_db": round(base + offset, 2),
                "ssim": round(min(0.988, 0.88 + (base - 22.0) * 0.01), 4),
                "hud_psnr_db": round(43.0 + (i % 5) * 0.8, 2),
                "boundary_l1": round(max(15.0, 26.0 - (base - 23.0) * 0.8), 3),
                "thin_l1": round(max(16.0, 28.0 - (base - 23.0) * 0.9), 3),
                "consumer_ms": 1.2,
            }
        return out

    nr_map = {}
    sr_map = {}
    for i, p in enumerate(providers):
        pid = p["id"]
        is_v03 = pid.startswith("laminar_v03_")
        is_nv = pid.startswith("nvof_")
        thfa = 0.05 if pid == "oracle_gt" else (-2.1 if pid == "zero" else (-0.45 if is_v03 else (-0.30 if is_nv else -1.25)) - 0.08 * (i % 4))
        ghost = 5.05 if pid == "oracle_gt" else (5.92 if pid == "zero" else (5.08 if is_v03 else (5.24 if is_nv else 5.45)) + 0.04 * (i % 4))
        nr_map[pid] = {
            "thfa_db": round(thfa, 3),
            "detail_ssim": round(0.974 - 0.002 * (i % 5), 4),
            "ghost_l1": round(ghost, 3),
            "hud_psnr_db": round(48.0 + (0.6 if is_v03 else 0.0) - 0.3 * (i % 4), 2),
            "consumer_ms": 0.95,
        }
        sp = 24.4 if pid == "oracle_gt" else (19.6 if pid == "zero" else (23.2 if is_v03 else 21.6) + 0.25 * (i % 4))
        mp = 24.1 if pid == "oracle_gt" else (18.8 if pid == "zero" else (22.9 if is_v03 else 21.1) + 0.30 * (i % 4))
        sr_map[pid] = {
            "static_psnr_db": round(sp, 2),
            "static_ssim": round(0.94 + 0.004 * (i % 5), 4),
            "moving_psnr_db": round(mp, 2),
            "ghost_l1": round(max(18.0, 38.0 - (mp - 18.0) * 2.1), 2),
            "shimmer_tfj": round(max(11.0, 32.0 - (sp - 19.0) * 2.5), 2),
            "hud_psnr_db": round(21.0 + (0.5 if is_v03 else 0.0) - 0.2 * (i % 4), 2),
            "consumer_ms": 0.85,
        }

    scorecard = {
        "gpu_name": "NVIDIA GeForce RTX 5070 Ti (Mock 22-Provider)",
        "generated_at": "2026-12-24T18:00:00Z",
        "providers": providers,
        "consumers": {
            "dlss_fg": {"status": "ok", "clips": ["fg_hud_pan", "fg_thin_disocc", "fg_anime_cadence"], "summary_by_provider": _mk_fg(0.0), "strip_paths": [str(strip_file.relative_to(tmp_path))]},
            "xess_fg": {"status": "ok", "clips": ["fg_hud_pan", "fg_thin_disocc", "fg_anime_cadence"], "summary_by_provider": _mk_fg(-0.3), "strip_paths": []},
            "fsr3_fg": {"status": "ok", "clips": ["fg_hud_pan", "fg_thin_disocc", "fg_anime_cadence"], "summary_by_provider": _mk_fg(-0.5), "strip_paths": []},
            "dlss_nr": {"status": "ok", "clips": ["nr_foliage_shimmer", "nr_pan_flicker"], "summary_by_provider": nr_map, "strip_paths": []},
            "dlss_sr": {"status": "ok", "clips": ["sr_static_jitter_hud", "sr_pan_thin_detail"], "summary_by_provider": sr_map, "strip_paths": []},
        },
    }

    in_json = tmp_path / "consumer_scorecard_22.json"
    in_json.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "consumer_out_22"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outputs = consumer_report.generate_consumer_reports(in_json, out_dir)
    assert [str(w.message) for w in caught] == []

    assert outputs["pareto"].exists() and outputs["pareto"].stat().st_size > 30_000
    md_text = outputs["summary"].read_text(encoding="utf-8")
    html_text = outputs["html"].read_text(encoding="utf-8")

    # Verify Magpie 6-preset Integration Recommendation Matrix in both MD & HTML
    assert "Magpie 集成推荐矩阵" in md_text and "Magpie Integration Recommendation Matrix" in md_text
    assert "Laminar v0.2 → v0.3 消费端演进对比" in md_text
    for preset_id in (
        "laminar_v03_dis_pp_fast", "laminar_v03_dis_pp_balanced", "laminar_v03_dis_pp_quality",
        "laminar_v03_cpm_lk_fast", "laminar_v03_cpm_lk_balanced", "laminar_v03_cpm_lk_quality",
        "laminar_v02_dis_pp_quality",
    ):
        assert preset_id in md_text
        assert preset_id in html_text

    assert "card-magpie" in html_text
    assert "DIS++ vs CPM-LK · 6 Presets" in html_text
    assert "setLang('bi')" in html_text and "setLang('zh')" in html_text and "setLang('en')" in html_text
    assert html_text.count("data:image/png;base64,") >= 2
    import re
    html_body_no_b64 = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", html_text.split("<script>")[0])
    assert "NaN" not in html_body_no_b64 and "NaN" not in md_text


def test_laminar_v031_lean_cli_no_dump_aux_or_aux_files(tmp_path: Path) -> None:
    """Verify LaminarRunner & run_benchmark work cleanly with v0.3.1 CLI (no --dump-aux, no aux_*.png)."""
    mock_v031 = tmp_path / "mock_laminar_v031.py"
    mock_v031.write_text(r'''
import argparse, json, struct
from pathlib import Path
import cv2, numpy as np

def write_flo(path: Path, flow: np.ndarray) -> None:
    h, w, _ = flow.shape
    with path.open("wb") as f:
        f.write(b"PIEH")
        f.write(struct.pack("<ii", w, h))
        f.write(np.ascontiguousarray(flow, dtype=np.float32).tobytes())

p = argparse.ArgumentParser(description="Project Laminar v0.3.1 Lean CLI")
p.add_argument("--bench", action="store_true")
p.add_argument("--backend", required=True)
p.add_argument("--preset", default="balanced")
p.add_argument("--input", default=None)
p.add_argument("--output", required=True)
p.add_argument("--dump-forward", action="store_true")
p.add_argument("--width", type=int, default=1920)
p.add_argument("--height", type=int, default=1080)
p.add_argument("--warmup", type=int, default=2)
p.add_argument("--iters", type=int, default=5)
args = p.parse_args()

scale = (args.width * args.height) / float(1920 * 1080)
base_ms = 0.58 * max(scale, 0.25)
vram_mb = 40.0 * max(scale, 0.25)
if args.bench:
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "version": "0.3.1", "backend": args.backend, "preset": args.preset,
        "gpu_name": "RTX 5070 Ti (Mock)", "width": args.width, "height": args.height,
        "frames_processed": args.iters, "vram_textures_mb": round(vram_mb, 2),
        "total_ms_mean": round(base_ms, 4), "total_ms_p50": round(base_ms, 4), "total_ms_p95": round(base_ms + 0.04, 4),
    }), encoding="utf-8")
else:
    in_dir, out_dir = Path(args.input), Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(in_dir.glob("*.png"))
    img0 = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    h, w = img0.shape[:2]
    meta = []
    for idx in range(1, len(frames)):
        flow = np.zeros((h, w, 2), dtype=np.float32)
        flow[..., 0] = -5.0
        write_flo(out_dir / f"flow_bwd_{idx:04d}.flo", flow)
        if args.dump_forward:
            write_flo(out_dir / f"flow_fwd_{idx:04d}.flo", -flow)
        meta.append({"frame": idx, "scene_cut": 0, "scd_score": 0.03, "global_mv_x": -5.0, "global_mv_y": 0.0, "flicker_floor": 0.0015})
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (out_dir / "timing.json").write_text(json.dumps({
        "version": "0.3.1", "backend": args.backend, "preset": args.preset,
        "gpu_name": "RTX 5070 Ti (Mock)", "width": w, "height": h, "frames_processed": len(frames) - 1,
        "vram_textures_mb": round(vram_mb, 2),
        "total_ms_mean": round(base_ms, 4), "total_ms_p50": round(base_ms, 4), "total_ms_p95": round(base_ms + 0.04, 4),
    }), encoding="utf-8")
'''.strip() + "\n", encoding="utf-8")

    data_dir = tmp_path / "data_v031"
    generate_datasets.generate_all_suites(out_root=data_dir, width=320, height=180, num_frames=4, seed=2026)

    runner = baselines.LaminarRunner(backend="dis_pp", preset="balanced", cli_path=mock_v031)
    assert runner._cli_supports_dump_aux() is False

    out_dir = tmp_path / "out_v031"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc = run_bench.run_benchmark(
            data_root=data_dir,
            methods=["zero", "laminar_v03_dis_pp_balanced"],
            cli_path=mock_v031,
            out_dir=out_dir,
            with_gpu_perf=True,
            gpu_warmup=1,
            gpu_iters=3,
        )
    assert [str(w.message) for w in caught] == []
    m_v031 = sc["methods"]["laminar_v03_dis_pp_balanced"]
    assert m_v031["overall"]["mean_epe"] is not None
    assert "confidence_calibration_corr" not in m_v031["suites"]["S0_subpixel_multispeed"]
    assert m_v031["suites"]["S3_thin_occluder_disocc"]["disocc_source"] == "fb_consistency"
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "report.html").exists()



