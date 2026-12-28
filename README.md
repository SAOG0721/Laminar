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

**Project Laminar** (`v0.5.0`) is a standalone, clean-room **MPL-2.0**, vendor-agnostic real-time optical flow library built strictly on standard **Direct3D 11 Shader Model 5.0 Compute Shaders (`cs_5_0`)**. Designed for real-time frame generation, temporal super resolution, and neural anti-flicker filters (such as [Magpie Experimental](https://github.com/SAOG0721/Magpie)), Laminar runs on **NVIDIA, AMD, and Intel GPUs** with **zero D3D12 interop roundtrips**, **zero proprietary driver DLLs**, and **zero vendor extensions**.

In a single D3D11 pass sequence, Laminar `v0.5.0` outputs a streamlined **Lean Motion Packet** (100% drop-in API-compatible with `v0.3.1`, `v0.4.0`, and `v0.4.1`):
- **`FlowBackward`** (`R16G16_FLOAT`, full resolution, `CurrentToPrevious` in `SourcePixels`, `MVScale = (1, 1)`)
- **`FlowForward`** (`R16G16_FLOAT`, `PreviousToCurrent`, native `L2` or optional full resolution)
- **`FrameMetaBuffer`** (1-frame instantaneous scene-cut flag & score, global motion summary, and flicker floor)

> [!NOTE]
> **Lean Confidence Contract**: Laminar keeps an internal `histL0[2]` (`R8G8_UNORM`) ping-pong history buffer and emits no external `AuxMaskPacket`. Downstream consumers requiring a confidence surface (such as `R8_UNORM` for DLSS NR) clear a caller-owned RTV to `1.0` on valid frames and `0.0` on first/reset frames — eliminating VRAM/bandwidth overhead while pushing `v0.5.0 DIS++ Quality` real-SDK DLSS NR to **`98.7 / 100`** (beating `Oracle GT 96.0`) and 5-Consumer Composite to **`81.0 / 100`**.

## Key Highlights (`v0.5.0`)

- **100% Pure D3D11 SM 5.0 & Compact VRAM**: Compiles with standard Windows SDK `fxc.exe` (`/T cs_5_0 /O3 /WX`, **19/19 compute shader entry points with `Idx=0` zero register spills**, max `dcl_temps=31`) and links only `d3d11.lib` + `dxgi.lib`. Working-set VRAM stays at **`71.3 – 95.3 MB`** @ 1440p across all 6 presets.
- **5-Pillar High-Contrast 1D Periodic Structure Anti-Shattering**:
  - Combines Stage 1 separable `[1,3,3,1]/8` Binomial AA downsampling, continuous symmetric half-fractional Census + 2-stage coarse fractional polish, zero-extra-VRAM top-level 1D-stripe geodesic propagation, bounded smoothness tie-breaking + corner-weighted hole filling, and phase-verified `V ≈ P` upsample protection.
  - **24-Case Periodic Benchmark (16 Clean + 8 TAA)**: Achieves **`1.98 – 3.23 px`** clean ROI EPE across all 6 presets (`DIS++ Fast 1.98 px`, `DIS++ Quality 2.18 px`, `CPM-LK Quality 2.43 px`) — **5 of 6 `v0.5.0` presets beat `NVOF High Quality` (`3.13 px`)** on clean periodic EPE.
  - **Real 5-SDK Periodic Architecture (`stone_stairs__full_P`)**: `DIS++ Quality` reaches **`29.9 / 30.1 / 30.4 dB`** across DLSS/XeSS/FSR3 FG, and `CPM-LK Quality` (`30.3/32.1/34.0 dB` FG, `33.0 dB` NR, `2.48` SR TWL1) **beats `AMDOF Higher Quality` on 5/5 real production SDKs** (and beats `NVOF HQ` on `DLSS SR TWL1`).
- **Dominant Tier 1 Pareto Frontier & Clean 6/6 Sweep in Tier 2**:
  - **Tier 1 (`S0–S4`, 16-Method Cohort)**: **`CPM-LK Quality`** achieves **`0.744 px`** Mean EPE and `0.276` Game-Hard Stress (`4.9×` lower stress than `NVOF HQ 1.361`), while `S4` anime cadence holds `100.0%` duplicate zero-lock and `1.000` 1-frame SCD accuracy.
  - **Tier 2 (5 Real Production SDKs, 16-Provider Cohort)**: **All 6 `v0.5.0` tiers (`67.3 – 81.0 / 100`) take ranks #1–#6 among all real solvers**, outperforming every tested NVOF (`49.5 – 61.7`) and AMDOF (`40.3 – 46.1`) tier, with `DIS++ Quality` hitting **`98.7 / 100`** on `DLSS NR` and `CPM-LK Quality` hitting **`94.4 / 100`** on `FSR3 FG`.
- **Real-Game `2560×1360` 2D UI & 3D Captures + 51/51 GPU Tests**: Holds 3D moving-region zero-holes at **`2.47%`** (`DIS++ Quality`) / **`1.59%`** (`CPM-LK Quality`), cuts 3D HUD drift to **`1.40 px`** (**`8.2×` lower** than `NVOF HQ 11.47 px`) at **`2.3×` faster** GPU frame time, beats `NVOF HQ` on 3D `DLSS NR` (`+0.88 dB`) and Warp PSNR (`36.14 vs 35.13 dB`), and passes **51/51 real-GPU unit tests**.

## Architecture Overview

Laminar uses a shared GPU front-end and back-end paired with **two production solver routes** (6 presets total, plus the experimental `cpm` route):

```mermaid
flowchart LR
    A["Input Frame<br/>SDR / scRGB HDR / PQ"] --> B["Stage 1: Feature Prep<br/>YCoCg + Edge + 32-bit Ternary Census<br/>Binomial AA Pyramid L0..L4(L5) + LDS 1-Frame SCD"]
    B --> C1["Route A: DIS++<br/>Sub-Pixel Census + Fractional Polish + Top-L 1D Stripe Prop<br/>+ LDS Inverse-Compositional GN + Geodesic Flat Prop"]
    B --> C2["Route B: CPM-LK<br/>Sub-Pixel CDDC Seed + Top-L 1D Stripe Prop<br/>+ Consensus JFA + Geodesic Flat Prop + IC-LK"]
    C1 --> D["Stage 6: 3x3 LDS Self-Guided Convex Upsample & Pack<br/>L0 Sub-Pixel Polish + Phase-Verified V~=P & Static HUD Lock"]
    C2 --> D
    D --> E["Lean Motion Packet<br/>FlowBackward · FlowForward<br/>FrameMetaBuffer"]
```

### Dual-Route 6-Tier Preset Selection Guide (`v0.5.0`)

| Route | Preset | CLI Flags | 1080p / 1440p / 4K Pass-Sum P50 (RTX 5070 Ti) | 1080p / 1440p / 4K VRAM | Periodic Clean EPE | Tier 1 EPE | Tier 2 Overall | Recommended Role |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **DIS++** | **Fast** | `--backend dis_pp --preset fast` | `0.55 / 0.87 / 1.66 ms` | `40.1 / 71.3 / 160.4 MB` | **`1.98 px`** | `1.303` | **`67.3`** | Ultra-low latency & best clean periodic EPE (`1.98 px`) |
| **DIS++** | **Balanced** | `--backend dis_pp --preset balanced` | `0.81 / 1.22 / 2.27 ms` | `40.1 / 71.3 / 160.4 MB` | `3.23 px` | `0.868` | **`69.7`** | Lightweight FG & HUD-safe workhorse (`S1 HUD 6.55%`) |
| **DIS++** | **Quality** | `--backend dis_pp --preset quality` | `1.13 / 1.79 / 3.56 ms` | **`52.9 / 94.2 / 211.9 MB`** | **`2.18 px`** | `0.851` | **`81.0`** ★ | **★ #1 real solver overall (`81.0 / 100`)** — top DLSS FG (`83.1`), DLSS NR (`98.7`) & SR (`55.8`) |
| **CPM-LK** | **Fast** | `--backend cpm_lk --preset fast` | `0.90 / 1.39 / 2.63 ms` | `41.2 / 73.3 / 165.0 MB` | **`2.65 px`** | `0.764` | **`71.0`** | Fast sharp-edge & large-motion (`40+ px`), `3.6×` faster than NVOF HQ @ 4K |
| **CPM-LK** | **Balanced** | `--backend cpm_lk --preset balanced` | `0.95 / 1.46 / 2.72 ms` | `41.2 / 73.3 / 165.0 MB` | **`2.54 px`** | `0.756` | **`72.5`** | Balanced sharp boundaries (`4.33 px` B-EPE, `58.9%` thin recall) & periodic tracking |
| **CPM-LK** | **Quality** | `--backend cpm_lk --preset quality` | `1.20 / 1.91 / 3.77 ms` | `53.6 / 95.3 / 214.5 MB` | **`2.43 px`** | **`0.744`** ★ | **`76.2`** | **★ #1 Tier 1 accuracy (`0.744 px`), #1 FSR3 FG (`94.4`), & 5/5 SDK periodic win over AMDOF HQ** |

> [!NOTE]
> GPU latencies report **Pass-Sum P50** (`sum(pass.ms_p50)` across all compute passes in `laminar_cli --bench --warmup 20 --iters 100`) to isolate pure compute time from desktop preemption jitter. The experimental `cpm` backend (`--backend cpm`) is also retained for ablation and research.

## Benchmarks (RTX 5070 Ti — Laminar `v0.5.0` vs Competitors)

All measurements below compare **Laminar `v0.5.0`** directly against **NVIDIA OF**, **AMD OF**, and **OpenCV DIS** on an **NVIDIA GeForce RTX 5070 Ti (16 GB, Driver 621.40)** using identical datasets, GPU timestamp queries, and real production SDK consumers.

### High-Contrast 1D Periodic Structure Suite (24 Cases + Real 5-SDK Architecture)

Evaluated across 4 real periodic architectural scenes (`stone_stairs`, `teal_louvers`, `striped_stairs`, `dam`) × 4 motion regimes (`slow`, `half_P`, `full_P`, `diag_large`, 16 Clean + 8 TAA-jittered cases) and real 5-SDK consumers on `stone_stairs__full_P` (`V = 25 px ≈ P`):

| Provider | Clean ROI EPE ↓ | Clean Skip% ↓ | TAA EPE ↓ | `stone_stairs` DLSS FG ↑ | `stone_stairs` XeSS FG ↑ | `stone_stairs` FSR3 FG ↑ | `stone_stairs` DLSS NR ↑ | `stone_stairs` SR TWL1 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.5.0 DIS++ Fast** | **1.98** | **9.5%** | **3.40** | — | — | — | — | — |
| **Laminar v0.5.0 DIS++ Balanced** | 3.23 | 15.0% | 4.14 | 27.4 dB | 29.3 dB | 28.6 dB | 31.7 dB | 2.71 |
| **Laminar v0.5.0 DIS++ Quality** | **2.18** | **8.3%** | 3.56 | 29.9 dB | 30.1 dB | 30.4 dB | 31.9 dB | **2.56** |
| **Laminar v0.5.0 CPM-LK Fast** | **2.65** | 12.7% | 3.59 | — | — | — | — | — |
| **Laminar v0.5.0 CPM-LK Balanced** | **2.54** | 12.2% | **3.41** | — | — | — | — | — |
| **Laminar v0.5.0 CPM-LK Quality** ★ | **2.43** | 11.4% | 3.42 | **30.3 dB** | **32.1 dB** | **34.0 dB** | **33.0 dB** | **2.48** |
| NVIDIA OF (`nvof_high_quality`) | 3.13 | 5.5% | 1.79 | 31.6 dB | 35.1 dB | 36.5 dB | 34.0 dB | 2.49 |
| AMD OF (`amdof_higher_quality`) | 0.73 | 5.7% | 1.56 | 28.7 dB | 31.4 dB | 33.0 dB | 31.5 dB | 3.37 |

### Tier 2 — 5 Real Production Consumers (16-Provider Cohort: `v0.5.0` vs NVOF / AMDOF)

Evaluated end-to-end across **DLSS FG**, **XeSS FG**, **FSR3 FG**, **DLSS NR (Anti-Flicker)**, and **DLSS SR** using normalized `0–100` consumer quality scores (`100` = Oracle GT upper bound, `0` = worst / Zero MV). **All 6 `v0.5.0` presets (`67.3 – 81.0`) sweep ranks #1–#6 among real solvers**, outperforming every tested NVOF & AMDOF tier:

| Family | Provider | DLSS FG | XeSS FG | FSR3 FG | FG Avg | DLSS NR | DLSS SR | **Overall** | 1080p ms | 1440p ms | 4K ms | 1440p VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle GT | `oracle_gt` *(reference)* | 57.0 | 81.6 | 88.0 | 75.5 | 96.0 | 99.0 | **84.3** | — | — | — | — |
| **Laminar v0.5.0 (DIS++)** | **`laminar_v050_dis_pp_quality`** ★ | **83.1** | **74.7** | **93.0** | **83.6** | **98.7** | **55.8** | **81.0** | **1.13** | **1.79** | **3.56** | **94.2 MB** |
| **Laminar v0.5.0 (CPM-LK)** | **`laminar_v050_cpm_lk_quality`** | **74.6** | 69.2 | **94.4** | **79.4** | 92.8 | **49.9** | **76.2** | 1.20 | 1.91 | 3.77 | 95.3 MB |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_balanced` | 64.3 | **75.7** | 92.6 | 77.5 | 91.0 | 39.1 | **72.5** | 0.95 | 1.46 | 2.72 | 73.3 MB |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_fast` | 57.4 | **75.2** | 92.0 | 74.9 | 91.5 | 39.0 | **71.0** | 0.90 | 1.39 | 2.63 | 73.3 MB |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_balanced` | 54.5 | 71.6 | 92.3 | 72.8 | 86.5 | 43.5 | **69.7** | 0.81 | 1.22 | 2.27 | 71.3 MB |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_fast` | 51.7 | 58.2 | 88.3 | 66.1 | **94.7** | 43.5 | **67.3** | **0.55** | **0.87** | **1.66** | 71.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *(best NVOF)* | 56.1 | 53.9 | 75.0 | 61.7 | 88.8 | 34.9 | **61.7** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_highest_quality` | 55.8 | 50.8 | 77.0 | 61.2 | 83.8 | 36.9 | **60.9** | 4.21 | 7.04 | 15.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 54.6 | 63.7 | 63.7 | 60.7 | 78.0 | 37.0 | **59.4** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_quality` | 54.5 | 56.3 | 65.5 | 58.7 | 74.8 | 40.3 | **58.3** | 1.72 | 2.91 | 6.02 | 77.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_performance` | 32.1 | 48.3 | 68.2 | 49.5 | 64.5 | 34.8 | **49.5** | 0.79 | 1.18 | 2.43 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *(best AMDOF)* | 29.1 | 58.8 | 68.1 | 52.0 | 54.7 | 20.1 | **46.1** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 69.3 | 58.1 | 52.7 | 60.0 | 28.6 | 7.1 | **43.1** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_performance` | 29.0 | 52.1 | 55.7 | 45.6 | 41.6 | 23.1 | **40.3** | 0.36 | 0.43 | 0.60 | 34.4 MB |
| Zero Baseline | `zero` | 69.3 | 12.7 | 20.0 | 34.0 | 8.6 | 49.2 | **32.0** | — | — | — | — |

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.5.0.png" width="960" alt="Tier 2 Five Real Production Consumers Pareto Comparison (Laminar v0.5.0 vs NVOF / AMDOF)">
</p>

### Real-Game Validation Summary (`2560×1360` Lossless Real-Game 2D UI & 3D Captures)

Evaluated across lossless `2560×1360` real-game 2D UI & 3D captures comparing **Laminar `v0.5.0`** directly against **`NVOF High Quality`** under a **strict shared `nvof_high_quality` reference flow** for both `DLSS NR THFA` and `DLSS SR Flicker`:

| Scenario (`DIS++ Quality` unless noted) | **Laminar `v0.5.0`** | `NVOF HQ` | Key Outcome |
| --- | ---: | ---: | --- |
| **3D Orbit (`clip2b`) Zero-Holes / Warp PSNR** | **2.47% / 36.14 dB** | 0.21% / 35.13 dB | Higher Warp PSNR than NVOF HQ (`+1.01 dB`); `CPM-LK Qual` lowers holes to `1.59%` |
| **3D Orbit (`clip2b`) DLSS / XeSS / FSR3 FG** | **34.21 / 34.44 / 34.45 dB** | 34.43 / 34.60 / 34.47 dB | Parity on `clip2b`; on `clip2`, `v0.5.0 DIS++ Qual` beats NVOF HQ on XeSS (`32.91 vs 32.76`) & FSR3 (`32.79 vs 32.73`) |
| **3D Orbit (`clip2b`) DLSS NR THFA / SR Flicker*** | **+0.02 dB / 6.45** | -0.86 dB / 4.99 | Beats NVOF HQ on DLSS NR (`+0.88 dB` margin) with sharper SR (`0.417 vs 0.359`) |
| **3D Orbit (`clip2b`) HUD Drift / GPU P50** | **1.40 px / 2.07 ms** | 11.47 px / 4.70 ms | **`8.2×` lower HUD drift** & **`2.3×` faster** than NVOF HQ |
| **2D UI Drag (`clip1b`) DLSS / XeSS / FSR3 FG** | **24.74 / 26.60 / 26.99 dB** | 25.33 / 28.45 / 28.69 dB | `CPM-LK Qual` reaches `27.45 dB` FSR3 FG with `0.00–0.02%` top-bar bleed |
| **2D UI Drag (`clip1b`) HUD Drift / SR Sharpness*** | **3.61 px / 0.542** | 6.05 px / 0.460 | **`1.7×` lower HUD drift** & sharper SR (`0.542 vs 0.460`) |

*\*All real-game `DLSS NR THFA` and `DLSS SR` temporal flicker RMS values are evaluated under the identical shared `nvof_high_quality` reference flow for strict apples-to-apples comparability.*

### Tier 1 — Multi-Family Synthetic Stress Suite (16 Methods: `v0.5.0` vs NVOF / AMDOF / OpenCV, S0–S4)

Evaluated across `S0` (sub-pixel & 40+ px multi-speed), `S1` (static HUD overlay), `S2` (stationary flicker/shimmer), `S3` (thin occluder & disocclusion), and `S4` (anime cadence, duplicates & scene cut). Lower is better for EPE, Game-Hard Stress, HUD Leak, ZM-FPR, and B-EPE; higher is better for Thin Recall and Warp PSNR.

| Family | Method | Mean EPE ↓ | Fl-1px% ↓ | Game-Hard ↓ | S0 s40+ ↓ | S1 HUD% ↓ | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_fast` ★ ✦ | 1.303 | 14.36 | 0.511 | 3.93 | 11.22 | **0.98** | 8.87 | 21.2 | 37.37 | **0.547** |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_balanced` ★ ✦ | 0.868 | 13.74 | 0.406 | 2.29 | **6.55** | 1.03 | 7.19 | 21.9 | 36.20 | 0.807 |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_quality` | 0.851 | 9.07 | 0.383 | 1.48 | 8.30 | 1.30 | 6.69 | 28.8 | 39.99 | 1.128 |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_fast` ★ ✦ | 0.764 | 11.00 | 0.293 | 1.15 | 11.13 | 1.13 | 4.41 | 58.3 | 38.37 | 0.902 |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_balanced` ★ ✦ | 0.756 | 10.95 | 0.285 | 1.17 | 10.43 | 1.17 | **4.33** | **58.9** | 38.52 | 0.949 |
| **Laminar v0.5.0 (CPM-LK)** | **`laminar_v050_cpm_lk_quality`** ★ ✦ | **0.744** | **8.67** | **0.276** | **0.76** | 9.51 | 1.26 | 4.52 | 58.2 | **40.41** | 1.203 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 1.371 | 13.73 | 1.668 | 1.82 | 61.13 | 90.59 | 13.03 | 21.3 | 29.22 | 1.005 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` | 1.251 | 11.70 | 1.361 | 1.46 | 42.70 | 74.85 | 11.85 | 22.6 | 31.12 | 2.638 |
| AMD OF (Magpie 0.7.2) | `amdof_performance` ★ ✦ | 2.212 | 23.49 | 1.574 | 25.86 | 66.35 | 0.00 ⚠️* | 16.30 | 0.0 | 27.93 | 0.359 |
| AMD OF (Magpie 0.7.2) | `amdof_quality` ★ ✦ | 2.073 | 18.62 | 1.478 | 23.48 | 60.90 | 0.00 ⚠️* | 16.07 | 0.0 | 29.59 | 0.537 |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 1.429 | 12.81 | 1.809 | 35.78 | 71.56 | 0.00 ⚠️* | 16.04 | 0.0 | 25.65 | 1.141 |
| OpenCV DIS (CPU) | `opencv_dis_medium` | 1.548 | 13.27 | 2.338 | 42.44 | 47.87 | 70.88 | 16.95 | 0.0 | 32.98 | — |

*\*Honest annotation: All three AMDOF tiers trigger `100%` false-positive scene cuts (`scd=1`) on `S2_flicker_shimmer`, forcing zero MV output rather than genuinely suppressing shimmer. On `S1_static_hud`, Laminar `v0.5.0` achieves `6.55–11.22%` semi-transparent HUD leak (`3.8–6.5×` lower than NVOF `42.70%`), while opaque HUDs remain `0.00%` leak.*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.5.0.png" width="960" alt="Tier 1 Multi-Family Pareto Frontier (Laminar v0.5.0 vs NVOF / AMDOF / OpenCV)">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.5.0.png" width="960" alt="GPU Resolution Latency and VRAM Scaling (Laminar v0.5.0 vs NVOF / AMDOF)">
</p>

## Authoritative Output Contract (`v0.5.0`)

| Resource | Format | Resolution | Semantics |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | Full (`W × H`) | **`CurrentToPrevious`** in **`SourcePixels`** (`+X` right, `+Y` down), `MVScale = (1, 1)`. `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`. Guaranteed finite (`SanitizeFlow`). |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2` (or full if `outputFullResForward = true`) | **`PreviousToCurrent`** in `SourcePixels`: `Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`. |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 elements (`[0]` public) | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`. |

*Caller-side confidence contract*: Laminar `v0.5.0` preserves the exact lean `v0.3.1` – `v0.4.1` contract (zero breaking API changes; no external per-pixel `auxMaskTexture` / `auxMaskSrv`). Consumers requiring a confidence surface (e.g. `R8_UNORM` for DLSS NR) clear an RTV to `1.0` on valid frames and `0.0` on first/reset frames.

## Quick Start

### 0. Prebuilt C-ABI SDK (Recommended — Zero FXC / Zero CRT Dependency)

Download **[`laminar-sdk-v0.5.0-win64.zip`](https://github.com/SAOG0721/Laminar/releases/download/v0.5.0/laminar-sdk-v0.5.0-win64.zip)** (~181 KB, checksums in [`SHA256SUMS.txt`](https://github.com/SAOG0721/Laminar/releases/download/v0.5.0/SHA256SUMS.txt)) from the [`v0.5.0` Release](https://github.com/SAOG0721/Laminar/releases/tag/v0.5.0):
- **`bin/laminar.dll`** + **`lib/laminar.lib`** — pure x64 C-ABI library embedding all **19 compiled SM 5.0 (`cs_5_0`) compute shaders** with static `/MT` CRT (imports only `KERNEL32.dll`; usable from C, C++, Rust, C#, Zig with no FXC, no `.cso` files, and no MSVC runtime DLL mismatch).
- **`include/laminar/laminar_c.h`** — self-contained pure C/C++ ABI header (`LAMINAR_ABI_VERSION = 1`).
- **`lib/cmake/Laminar/`** — relocatable CMake package exporting `Laminar::laminar`.
- **`examples/minimal_d3d11/`** — standalone D3D11 example verifying optical flow output and D3D11 Debug Layer cleanliness using only the extracted SDK folder.

```cmake
# Configure with: cmake -B build -DCMAKE_PREFIX_PATH="<path-to-laminar-sdk-v0.5.0-win64>"
find_package(Laminar 0.5.0 REQUIRED)
target_link_libraries(your_app PRIVATE Laminar::laminar)

add_custom_command(TARGET your_app POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:Laminar::laminar>"
        "$<TARGET_FILE_DIR:your_app>")
```

```c
#include <laminar/laminar_c.h>

laminar_engine* engine = NULL;
laminar_create(&engine);

laminar_config cfg;
laminar_default_config(&cfg);
cfg.width   = srcWidth;
cfg.height  = srcHeight;
cfg.backend = LAMINAR_BACKEND_CPM_LK;   /* DIS_PP | CPM | CPM_LK */
cfg.preset  = LAMINAR_PRESET_BALANCED;  /* FAST | BALANCED | QUALITY */
laminar_initialize(engine, d3d11Device, d3d11Context, &cfg);

laminar_frame_input in = { sizeof(in), LAMINAR_TRANSFER_SDR_GAMMA, 203.0f, 0u, colorSrv };
if (laminar_execute(engine, &in) == LAMINAR_OK) {
    laminar_motion_packet pkt;
    laminar_get_output_view(engine, &pkt);
    /* Borrowed pointers owned by engine — do NOT call Release(). */
}
laminar_destroy(engine);
```

To reproduce the SDK archive locally: `.\scripts\package_sdk.ps1` (outputs `dist/laminar-sdk-v0.5.0-win64.zip` and `dist/SHA256SUMS.txt`).

### 1. Build from Source (Windows x64)

Requirements: Visual Studio 2022 (MSVC C++20), CMake `>= 3.20`, Ninja (or MSBuild), Windows 10/11 SDK (`fxc.exe`), and any Direct3D 11 GPU.

```powershell
# From a VS 2022 x64 Developer Command Prompt (or after calling VsDevCmd.bat -arch=x64)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Deterministic outputs under `build/bin/` and `build/lib/`:
- `build/lib/laminar.lib` — static library
- `build/bin/laminar_cli.exe` — sequence evaluator & pure GPU profiler
- `build/bin/laminar_tests.exe` — 51 real-GPU verification unit tests

```powershell
# Run the full 51-test real-GPU verification suite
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

// Compile-time / runtime version constants: laminar::kVersionMajor/Minor/Patch & kVersionString ("0.5.0")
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
    --data bench/data/mvp_synth `
    --cli-path build/bin/laminar_cli.exe `
    --out bench/results/local_run `
    --with-gpu-perf
```

## Roadmap & Milestones

| Milestone | Status | Highlights |
| --- | :---: | --- |
| **[v0.5.0](docs/releases/v0.5.0.md)** | **Current (PASS)** | 5-pillar high-contrast 1D periodic structure anti-shattering (`ΔVRAM = +0.00 MB`, 19/19 FXC `Idx=0`): 24-case periodic EPE `1.98–3.23 px` (5/6 presets beat `NVOF HQ`), `CPM-LK Qual` beats `AMDOF HQ` on 5/5 real periodic SDKs; Tier 1 EPE **`0.744 px`**; Tier 2 6/6 sweep #1–#6 over NVOF/AMDOF (`DIS++ Qual` **`81.0 / 100`**, DLSS NR **`98.7 / 100`**); **51/51 GPU tests passing** |
| **[v0.4.1](docs/releases/v0.4.1.md)** | Released | Closed `v0.4.0` synthetic HUD-border & Balanced SR trade-offs at zero speed/VRAM penalty (`S1` HUD leak halved to `6.5–9.8%`, `S2 <= 1.25%`, Tier 2 all 6 tiers `70.0–83.8`, 49/49 GPU tests) |
| **[v0.4.0](docs/releases/v0.4.0.md)** | Released | Real-game dense zero-hole elimination (`3.1×–15.4×`↓) & 2D top-bar isolation (`0%` bleed), LDS-accelerated SM 5.0 kernels (`-4.3%..-24.2%` Pass-Sum P50, `idx=0`, `DIS++ Quality` `-7.03/-15.82 MB` VRAM) |
| **[v0.3.1](docs/releases/v0.3.1.md)** | Released | Lean Motion Packet subtraction: removed external `auxMaskTexture` & `CS_SnapshotHistL0` in favor of internal `histL0[2]` ping-pong + caller fixed `1.0` RTV confidence (`-3.52/-7.03 MB` @ 1440p, `0.000000` MV parity) |
| **[v0.3.0](docs/releases/v0.3.0.md)** | Released | Opaque + semi-transparent HUD lock, `CPM-LK` FG uplift (`DLSS FG +22 pts`), and 6/6 presets beating all NVOF & AMDOF tiers across 5 real production consumers |
| **[v0.2.0](docs/releases/v0.2.0.md)** | Released | Multi-scale geodesic flat-region propagation (`S4` anime EPE `-44%` to `-65%`), Quality `auxL1` sync, transient texture aliasing (`< 78 MB` @ 1440p Balanced), and first Tier 2 5-consumer benchmark |
| **[v0.1.0](docs/releases/v0.1.0.md)** | Released | Initial clean-room D3D11 SM 5.0 prototype (`DIS++`, `CPM`, `CPM-LK`), 1-frame SCD, and Tier 1 benchmark baseline against NVOF/AMDOF |
| **[Magpie Experimental v0.7.2](https://github.com/SAOG0721/Magpie/releases/tag/v0.7.2-experimental)** | **Shipped** | Native integration across all 11 optical-flow consumers as **Laminar OF** — 2 solvers (`DIS++` & `CPM-LK`) × 3 quality tiers (`Performance / Balanced / Quality`) |

## Clean-Room & License

- **License**: [Mozilla Public License Version 2.0 (MPL-2.0)](LICENSE).
- **100% Clean-Room**: All C++ and HLSL sources in this repository are original implementations authored from published optical flow principles. This repository contains **zero** NVIDIA SDK, AMD FidelityFX SDK, proprietary binaries, or GPL-3.0 code.
- **GPLv3 Compatibility**: MPL-2.0 is explicitly compatible with **GPLv3** (including [Magpie Experimental](https://github.com/SAOG0721/Magpie)) under MPL-2.0 Section 3.3, allowing clean source or static-library integration while keeping Laminar itself reusable under MPL-2.0.
