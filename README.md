<div align="center">

# Project Laminar

### Cross-Vendor Pure D3D11 Compute Shader Real-Time Optical Flow Library

**Pure SM 5.0 (`cs_5_0`) · Zero Vendor Lock-In · Dual-Route 6-Tier (`DIS++` / `CPM-LK`) · Lean Motion Packet · MPL-2.0**

<br>

[![Latest Release](https://img.shields.io/github/v/release/SAOG0721/Laminar?style=for-the-badge&logo=github&label=Release&color=2ea44f)](https://github.com/SAOG0721/Laminar/releases/latest)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64%20%C2%B7%20D3D11%20SM5.0-0078D6?style=for-the-badge&logo=windows)](#quick-start)
[![GPU Support](https://img.shields.io/badge/GPU-NVIDIA%20%7C%20AMD%20%7C%20Intel-76B900?style=for-the-badge)](#architecture-overview)
[![License](https://img.shields.io/badge/License-MPL--2.0-blue?style=for-the-badge)](LICENSE)

<br>

[**🇨🇳 简体中文**](./README_ZH.md)
&nbsp;·&nbsp;
[**⬇ Releases**](https://github.com/SAOG0721/Laminar/releases)
&nbsp;·&nbsp;
[**⚙ Architecture**](#architecture-overview)
&nbsp;·&nbsp;
[**📊 Benchmarks**](#benchmarks-rtx-5070-ti)
&nbsp;·&nbsp;
[**🚀 Quick Start**](#quick-start)

</div>

---

**Project Laminar** (`v0.3.1`) is a standalone, clean-room **MPL-2.0**, vendor-agnostic real-time optical flow library built strictly on standard **Direct3D 11 Shader Model 5.0 Compute Shaders (`cs_5_0`)**. Designed for real-time frame generation, temporal super resolution, and neural anti-flicker filters (such as [Magpie Experimental](https://github.com/SAOG0721/Magpie)), Laminar runs on **NVIDIA, AMD, and Intel GPUs** with **zero D3D12 interop roundtrips**, **zero proprietary driver DLLs**, and **zero vendor extensions**.

In a single D3D11 pass sequence, Laminar `v0.3.1` outputs a streamlined **Lean Motion Packet**:
- **`FlowBackward`** (`R16G16_FLOAT`, full resolution, `CurrentToPrevious` in `SourcePixels`, `MVScale = (1, 1)`)
- **`FlowForward`** (`R16G16_FLOAT`, `PreviousToCurrent`, native `L2` or optional full resolution)
- **`FrameMetaBuffer`** (1-frame instantaneous scene-cut flag & score, global motion summary, and flicker floor)

> [!NOTE]
> **Lean `v0.3.1` Confidence Design**: Laminar `v0.3.1` removes the external `AuxMaskPacket` (`auxMaskTexture` / `auxMaskSrv`) and replaces it with an internal `histL0[2]` (`R8G8_UNORM`) ping-pong history buffer plus 1-slot `L1` scratch. Downstream consumers that require a confidence surface (such as `R8_UNORM` for DLSS NR) clear a constant render-target view (RTV) to `1.0` on valid frames and `0.0` on first/reset frames — eliminating VRAM/bandwidth overhead while boosting real-SDK DLSS NR quality (`DIS++ Quality`: **`98.56 / 100`**).

## Key Highlights

- **100% Pure D3D11 SM 5.0 & Zero External Dependencies**: Compiles with standard Windows SDK `fxc.exe` (`/T cs_5_0 /O3 /WX`) and links only `d3d11.lib` + `dxgi.lib`. Eliminates cross-API `D3D11 ↔ D3D12` fence/flush overhead when embedded inside D3D11 hosts.
- **Consumer-Calibrated Quality Leadership (`v0.3.1`)**: On **5 real production SDK consumers** (DLSS FG, XeSS FG, FSR3 FG, DLSS NR, DLSS SR), **every single Laminar `v0.3.1` preset (`70.2 – 82.1 / 100`) outperforms every tested NVOF (`50.9 – 62.0`) and AMDOF (`41.2 – 46.8`) tier** while running at **`0.49 – 1.37 ms` @ 1080p** (GPU Pass-Sum P50) and **`71.3 – 101.2 MB` VRAM @ 1440p**.
- **Lean `v0.3.1` Subtraction with Exact MV Parity**: Eliminating external `AuxMaskPacket` and `CS_SnapshotHistL0` cuts 1440p VRAM by **`-3.52 MB`** (Fast/Balanced) and **`-7.03 MB`** (Quality) — up to **`-15.82 MB` @ 4K** — with **`0.000000` max abs MV diff** vs `v0.3.0` across `S0–S4`, while fixed `1.0` caller confidence lifts `DIS++ Quality` DLSS NR from `92.52` to **`98.56`** and 5-Consumer Composite from `80.90` to **`82.11 / 100`**.
- **Built for Hard Real-Time Gaming & Media Edge Cases**:
  - **Static HUD & UI Protection**: Internal multi-frame `histL0` UI persistence locks opaque and semi-transparent HUDs (`2.90% – 4.62%` HUD leak vs `42.7% – 71.6%` on NVOF/AMDOF).
  - **Genuine Flicker & Shimmer Suppression**: Adaptive noise-floor lock achieves `0.82% – 1.55%` zero-motion false-positive rate with `0.0%` false scene cuts (vs `74.9% – 91.8%` on NVOF and `100%` false scene-cut zeroing on AMDOF).
  - **Thin Occluders, Anime Cadence & 1-Frame SCD**: Preserves thin moving foreground structures (`59.6%` recall on `CPM-LK`), locks duplicate frames at `100.0%`, and detects hard scene cuts within 1 frame (`SCD Acc = 1.000`).
  - **Native SDR & HDR Input**: Built-in perceptual compression for SDR Gamma, linear scRGB FP16 (`sdrWhiteNits`-normalized), and PQ HDR10.

## Architecture Overview

Laminar uses a shared GPU front-end and back-end paired with **two production solver routes** (6 presets total, plus the experimental `cpm` route):

```mermaid
flowchart LR
    A["Input Frame<br/>SDR / scRGB HDR / PQ"] --> B["Stage 1: Feature Prep<br/>YCoCg + Edge + 32-bit Ternary Census<br/>L0..L4(L5) Pyramid + 1-Frame SCD"]
    B --> C1["Route A: DIS++<br/>Coarse Census + LDS Inverse-Compositional GN<br/>+ Geodesic Flat Prop + FB Consistency"]
    B --> C2["Route B: CPM-LK<br/>CDDC Star Seed + Split-Window PatchMatch/JFA<br/>+ Geodesic Flat Prop + Inverse-Compositional LK"]
    C1 --> D["Stage 6: Self-Guided Convex Upsample & Pack<br/>L0 Sub-Pixel Polish + histL0 Ping-Pong UI Persistence"]
    C2 --> D
    D --> E["Lean Motion Packet<br/>FlowBackward · FlowForward<br/>FrameMetaBuffer"]
```

### Dual-Route 6-Tier Preset Selection Guide (`v0.3.1`)

| Route | Preset | CLI Flags | 1080p / 1440p / 4K Pass-Sum P50 (RTX 5070 Ti) | 1440p VRAM (vs v0.3.0) | Recommended Role |
| --- | --- | --- | :---: | :---: | --- |
| **DIS++** | **Fast** | `--backend dis_pp --preset fast` | `0.49 / 0.77 / 1.57 ms` | `71.3 MB` (`-3.5`) | Ultra-low latency, high-FPS & iGPU frame generation |
| **DIS++** | **Balanced** | `--backend dis_pp --preset balanced` | `0.68 / 1.05 / 2.11 ms` | `71.3 MB` (`-3.5`) | Default lightweight FG sweet spot (DLSS / XeSS / FSR3 FG) |
| **DIS++** | **Quality** | `--backend dis_pp --preset quality` | `1.08 / 1.73 / 3.64 ms` | `101.2 MB` (`-7.0`) | **#1 overall across all 5 real consumers (`82.1 / 100`)** — flagship FG, DLSS NR (`98.6`) & DLSS SR |
| **CPM-LK** | **Fast** | `--backend cpm_lk --preset fast` | `1.04 / 1.66 / 3.40 ms` | `73.3 MB` (`-3.5`) | Lightweight sharp-edge & fast large-motion (`40+ px`) tracking |
| **CPM-LK** | **Balanced** | `--backend cpm_lk --preset balanced` | `1.08 / 1.73 / 3.56 ms` | `73.3 MB` (`-3.5`) | Balanced sharp boundaries, thin foreground & anti-flicker workhorse |
| **CPM-LK** | **Quality** | `--backend cpm_lk --preset quality` | `1.37 / 2.21 / 4.61 ms` | `95.3 MB` (`-7.0`) | **#1 Tier 1 accuracy (`0.849 px` EPE) & Game-Hard Stress (`0.238`)** — max thin-object & extreme-speed precision |

> [!NOTE]
> GPU latencies report **Pass-Sum P50** (`sum(pass.ms_p50)` across all compute passes in `laminar_cli --bench --warmup 20 --iters 100`) to isolate pure compute time from desktop preemption jitter; on an idle GPU, Pass-Sum P50 matches end-to-end total P50 within `~0.01 ms`. The experimental `cpm` backend (`--backend cpm`) is also retained for ablation and research.

## Benchmarks (RTX 5070 Ti)

All measurements below were captured on an **NVIDIA GeForce RTX 5070 Ti (16 GB, Driver 621.40)** using identical datasets, GPU timestamp queries, and real production SDK consumers.

### Tier 2 — 5 Real Production Consumers (22 Providers)

Evaluated end-to-end across **DLSS FG**, **XeSS FG**, **FSR3 FG**, **DLSS NR (Anti-Flicker)**, and **DLSS SR** using normalized `0–100` consumer quality scores (`100` = Oracle GT upper bound, `0` = worst / Zero MV). In `v0.3.1`, `FlowBackward` has **`0.000000` MV diff** vs `v0.3.0` (FG & SR scores are bit-identical), while caller-side fixed `1.0` confidence (`0.0` on reset/cut) improves real-SDK DLSS NR (`nvngx_dlssnr.dll 310.9.16.0`) on both THFA and Ghost L1 across every verified tier:

| Family | Provider | DLSS FG | XeSS FG | FSR3 FG | FG Avg | DLSS NR | DLSS SR | **Overall** | 1080p ms | 1440p ms | 4K ms | 1440p VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle GT | `oracle_gt` *(reference)* | 58.2 | 81.6 | 85.0 | 74.9 | 97.7 | 99.0 | **84.3** | — | — | — | — |
| **Laminar v0.3.1 (DIS++)** | **`laminar_v031_dis_pp_quality`** ★ | **86.8** | **74.0** | **94.8** | **85.2** | **98.6** | **56.4** | **82.1** | **1.08** | **1.73** | **3.64** | 101.2 MB |
| **Laminar v0.3.1 (CPM-LK)** | **`laminar_v031_cpm_lk_quality`** | 76.9 | 66.2 | 92.5 | 78.6 | 95.5 | 50.7 | **76.4** | 1.37 | 2.21 | 4.61 | 95.3 MB |
| **Laminar v0.3.1 (CPM-LK)** | **`laminar_v031_cpm_lk_balanced`** | 67.5 | 68.9 | 88.9 | 75.1 | 93.6 | 40.3 | **71.8** | 1.08 | 1.73 | 3.56 | 73.3 MB |
| **Laminar v0.3.1 (DIS++)** | **`laminar_v031_dis_pp_balanced`** | 64.2 | 67.0 | 90.9 | 74.0 | 90.3 | 45.0 | **71.5** | 0.68 | 1.05 | 2.11 | 71.3 MB |
| **Laminar v0.3.1 (CPM-LK)** | `laminar_v031_cpm_lk_fast` † | 63.7 | 70.0 | 89.7 | 74.5 | 88.9† | 40.9 | **70.7**† | 1.04 | 1.66 | 3.40 | 73.3 MB |
| **Laminar v0.3.1 (DIS++)** | `laminar_v031_dis_pp_fast` † | 71.0 | 57.5 | 90.1 | 72.8 | 90.9† | 41.4 | **70.2**† | **0.49** | **0.77** | **1.57** | 71.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *(best NVOF)* | 56.3 | 53.9 | 72.7 | 61.0 | 92.0 | 34.9 | **62.0** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 55.1 | 63.7 | 62.0 | 60.3 | 84.1 | 37.0 | **60.4** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *(best AMDOF)* | 30.5 | 58.8 | 65.9 | 51.7 | 58.9 | 20.1 | **46.8** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 70.0 | 58.1 | 51.2 | 59.8 | 35.2 | 7.1 | **44.3** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| Zero Baseline | `zero` | 69.9 | 12.7 | 18.6 | 33.7 | 12.0 | 49.2 | **32.5** | — | — | — | — |

*Laminar `v0.3.1` latencies are GPU Pass-Sum P50; NVOF/AMDOF reference timings are idle end-to-end P50 from the same RTX 5070 Ti cohort. †`dis_pp_fast` and `cpm_lk_fast` retain their `v0.3.0` DLSS NR baseline scores (`90.9` / `88.9`) while the 4 Balanced/Quality presets reflect re-verified `v0.3.1` real-SDK DLSS NR A/B scores (`dis_pp_quality`: DLSS NR `92.52 → 98.56`, Ghost L1 `5.148 → 4.984`, Composite `80.90 → 82.11`).*

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.3.png" width="960" alt="Tier 2 Five Real Production Consumers Pareto Comparison (v0.3.0 baseline chart; v0.3.1 further raises DLSS NR and trims VRAM)">
</p>

### Tier 1 — Multi-Family Synthetic Stress Suite (26 Methods, S0–S4)

Evaluated across `S0` (sub-pixel & 40+ px multi-speed), `S1` (static HUD overlay), `S2` (stationary flicker/shimmer), `S3` (thin occluder & disocclusion), and `S4` (anime cadence, duplicates & scene cut). **`v0.3.1` maintains exact `0.000000` MV parity** against `v0.3.0` on all S0–S4 sequences (`dis_pp_balanced` `1.05359`, `dis_pp_quality` `1.04582`, `cpm_lk_quality` `0.84911` EPE, delta `+0.000000`) while reducing GPU pass time and VRAM. Lower is better for EPE, Game-Hard Stress, HUD Leak, ZM-FPR, and B-EPE; higher is better for Thin Recall and Warp PSNR.

| Family | Method | Mean EPE ↓ | Fl-1px% ↓ | Game-Hard ↓ | S0 s40+ ↓ | S1 HUD% ↓ | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.3.1 (DIS++)** | `laminar_v031_dis_pp_fast` ★ ✦ | 1.442 | 14.99 | 0.522 | 7.00 | 4.62 | **0.82** | 8.73 | 18.0 | 36.94 | **0.491** |
| **Laminar v0.3.1 (DIS++)** | `laminar_v031_dis_pp_balanced` ★ | 1.054 | 14.28 | 0.588 | 12.57 | **2.90** | 1.55 | 6.76 | 17.1 | 35.07 | 0.676 |
| **Laminar v0.3.1 (DIS++)** | `laminar_v031_dis_pp_quality` | 1.046 | **9.54** | 0.445 | 6.25 | 3.30 | 0.99 | 7.11 | 28.4 | 38.25 | 1.079 |
| **Laminar v0.3.1 (CPM-LK)** | `laminar_v031_cpm_lk_fast` ★ ✦ | 0.944 | 14.55 | 0.245 | 1.38 | 4.45 | 0.92 | **4.67** | 59.5 | 37.84 | 1.035 |
| **Laminar v0.3.1 (CPM-LK)** | `laminar_v031_cpm_lk_balanced` ★ | 0.928 | 14.49 | 0.249 | 1.30 | 4.58 | 1.49 | 4.69 | 59.5 | 37.98 | 1.076 |
| **Laminar v0.3.1 (CPM-LK)** | **`laminar_v031_cpm_lk_quality`** ★ ✦ | **0.849** | 10.81 | **0.238** | **0.86** | 4.48 | 1.25 | 4.73 | **59.6** | **40.55** | 1.371 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 1.371 | 13.73 | 1.668 | 1.82 | 61.13 | 90.59 | 13.03 | 21.3 | 29.22 | 1.005 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` | 1.251 | 11.70 | 1.361 | 1.46 | 42.70 | 74.85 | 11.85 | 22.6 | 31.12 | 2.638 |
| AMD OF (Magpie 0.7.2) | `amdof_performance` ★ ✦ | 2.212 | 23.49 | 1.574 | 25.86 | 66.35 | 0.00 ⚠️* | 16.30 | 0.0 | 27.93 | 0.359 |
| AMD OF (Magpie 0.7.2) | `amdof_quality` | 2.073 | 18.62 | 1.478 | 23.48 | 60.90 | 0.00 ⚠️* | 16.07 | 0.0 | 29.59 | 0.537 |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 1.429 | 12.81 | 1.809 | 35.78 | 71.56 | 0.00 ⚠️* | 16.04 | 0.0 | 25.65 | 1.141 |
| OpenCV DIS (CPU) | `opencv_dis_medium` | 1.548 | 13.27 | 2.338 | 42.44 | 47.87 | 70.88 | 16.95 | 0.0 | 32.98 | — |

*\*Honest annotation: all three AMDOF tiers trigger `100%` false-positive scene cuts (`scd=1`) on `S2_flicker_shimmer`, forcing zero MV output rather than genuinely suppressing shimmer; in real consumers, false scene cuts drop generated frames and reset temporal history.*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.3.png" width="960" alt="Tier 1 Multi-Family Pareto Frontier">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.3.png" width="960" alt="GPU Resolution Latency and VRAM Scaling">
</p>

## Authoritative Output Contract (`v0.3.1`)

| Resource | Format | Resolution | Semantics |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | Full (`W × H`) | **`CurrentToPrevious`** in **`SourcePixels`** (`+X` right, `+Y` down), `MVScale = (1, 1)`. `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`. Guaranteed finite (`SanitizeFlow`). |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2` (or full if `outputFullResForward = true`) | **`PreviousToCurrent`** in `SourcePixels`: `Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`. |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 elements (`[0]` public) | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`. |

*Caller-side confidence contract*: Laminar `v0.3.1` intentionally does not emit an external per-pixel `auxMaskTexture` / `auxMaskSrv`. Consumers requiring a confidence surface (e.g. `R8_UNORM` for DLSS NR) should clear an RTV to `1.0` on valid frames and `0.0` on first/reset frames.

## Quick Start

### 1. Build (Windows x64)

Requirements: Visual Studio 2022 (MSVC C++20), CMake `>= 3.20`, Ninja (or MSBuild), Windows 10/11 SDK (`fxc.exe`), and any Direct3D 11 GPU.

```powershell
# From a VS 2022 x64 Developer Command Prompt (or after calling VsDevCmd.bat -arch=x64)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Deterministic outputs under `build/bin/` and `build/lib/`:
- `build/lib/laminar.lib` — static library
- `build/bin/laminar_cli.exe` — sequence evaluator & pure GPU profiler
- `build/bin/laminar_tests.exe` — 40 real-GPU verification unit tests

```powershell
# Run the full 40-test real-GPU verification suite
.\build\bin\laminar_tests.exe
```

### 2. CLI Usage (`laminar_cli.exe`)

```powershell
# Mode 1: Evaluate a PNG image sequence and dump FlowBackward (.flo) and optional FlowForward
.\build\bin\laminar_cli.exe `
    --backend dis_pp --preset quality `
    --input path\to\png_frames --output path\to\out_dir `
    --dump-forward

# Mode 2: Pure GPU latency & VRAM benchmark (zero CPU readback in loop)
.\build\bin\laminar_cli.exe --bench `
    --backend cpm_lk --preset balanced `
    --width 1920 --height 1080 --warmup 20 --iters 100 `
    --output timing.json

# Print engine version
.\build\bin\laminar_cli.exe --version
```

### 3. Minimal C++ Embedding (`laminar::Engine`)

See [include/laminar/laminar_engine.h](include/laminar/laminar_engine.h) and [include/laminar/laminar_types.h](include/laminar/laminar_types.h):

```cpp
#include "laminar/laminar_engine.h"

// Compile-time / runtime version constants: laminar::kVersionMajor/Minor/Patch & kVersionString ("0.3.1")
laminar::Config cfg{};
cfg.width                = srcWidth;
cfg.height               = srcHeight;
cfg.backend              = laminar::Backend::DisPP;    // DisPP | CpmLk | Cpm
cfg.preset               = laminar::Preset::Quality;   // Fast | Balanced | Quality
cfg.sharedOutputTextures = true;                       // NT-Handle for zero-copy D3D12 interop
cfg.outputFullResForward = false;                      // Set true for full-res reverse motion
cfg.enableProfiling      = false;

laminar::Engine engine;
if (!engine.Initialize(d3d11Device, d3d11Context, cfg)) {
    // Inspect engine.GetLastError()
}

// Per captured frame (strictly on caller's D3D11 immediate context):
laminar::FrameInput in{};
in.colorSrv     = currentFrameSrv;
in.transfer     = laminar::ColorTransfer::SdrGamma;    // SdrGamma | LinearHdr | PqHdr10
in.sdrWhiteNits = 203.0f;
in.forceReset   = isCaptureInterrupted;

if (engine.Execute(in)) {
    laminar::MotionPacketView pkt = engine.GetOutputView();
    // pkt.flowBackwardTexture / flowBackwardSrv (R16G16_FLOAT, CurrentToPrevious, SourcePixels)
    // pkt.flowForwardTexture  / flowForwardSrv  (R16G16_FLOAT, PreviousToCurrent, L2 or full-res)
    // pkt.frameMetaBuffer     / frameMetaSrv    (1-frame SCD & global motion metadata)
    // Fixed confidence (if needed downstream): clear caller R8_UNORM RTV to 1.0 (0.0 on first/reset)
}
```

### 4. Benchmark Suite (`laminar-bench`)

```powershell
# Generate synthetic S0-S4 suites & run multi-family Tier 1 benchmark + bilingual HTML report
python bench/generate_datasets.py --output bench/data/mvp_synth
python bench/run_bench.py `
    --dataset bench/data/mvp_synth `
    --laminar-cli build/bin/laminar_cli.exe `
    --out-dir bench/results/local_run `
    --gpu-bench
```

## Roadmap & Milestones

| Milestone | Status | Highlights |
| --- | :---: | --- |
| **[v0.1.0](docs/releases/v0.1.0.md)** | Released | Initial clean-room D3D11 SM 5.0 prototype (`DIS++`, `CPM`, `CPM-LK`), 1-frame SCD, and Tier 1 benchmark baseline against NVOF/AMDOF |
| **[v0.2.0](docs/releases/v0.2.0.md)** | Released | Multi-scale geodesic flat-region propagation (`S4` anime EPE `-44%` to `-65%`), Quality `auxL1` sync, transient texture aliasing (`< 78 MB` @ 1440p Balanced), and first Tier 2 5-consumer benchmark |
| **[v0.3.0](docs/releases/v0.3.0.md)** | Released | Opaque + semi-transparent HUD lock (`2.90%–4.62%` leak), `CPM-LK` FG uplift (`DLSS FG +22 pts`), and 6/6 presets beating all NVOF & AMDOF tiers across 5 real production consumers |
| **[v0.3.1](docs/releases/v0.3.1.md)** | **Current (PASS)** | Lean Motion Packet subtraction: removed external `auxMaskTexture`/`auxMaskSrv` & `CS_SnapshotHistL0` in favor of internal `histL0[2]` ping-pong + 1-slot `L1` scratch (`-3.52/-7.03 MB` @ 1440p, `-7.91/-15.82 MB` @ 4K, strictly faster Pass-Sum P50 across all 18 cells, `0.000000` MV parity); caller fixed `1.0` confidence lifts `DIS++ Quality` DLSS NR to **`98.56`** & Composite to **`82.11 / 100`**; 40/40 GPU tests passing |
| **Magpie `0.7.2-beta3`** | Next | Native integration as **Laminar OF** (6-tier selector) in [Magpie Experimental](https://github.com/SAOG0721/Magpie) |

## Clean-Room & License

- **License**: [Mozilla Public License Version 2.0 (MPL-2.0)](LICENSE).
- **100% Clean-Room**: All C++ and HLSL sources in this repository are original implementations authored from published optical flow principles. This repository contains **zero** NVIDIA SDK, AMD FidelityFX SDK, proprietary binaries, or GPL-3.0 code.
- **GPLv3 Compatibility**: MPL-2.0 is explicitly compatible with **GPLv3** (including [Magpie Experimental](https://github.com/SAOG0721/Magpie)) under MPL-2.0 Section 3.3, allowing clean source or static-library integration while keeping Laminar itself reusable under MPL-2.0.
