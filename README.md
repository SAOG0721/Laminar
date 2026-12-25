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

**Project Laminar** (`v0.4.1`) is a standalone, clean-room **MPL-2.0**, vendor-agnostic real-time optical flow library built strictly on standard **Direct3D 11 Shader Model 5.0 Compute Shaders (`cs_5_0`)**. Designed for real-time frame generation, temporal super resolution, and neural anti-flicker filters (such as [Magpie Experimental](https://github.com/SAOG0721/Magpie)), Laminar runs on **NVIDIA, AMD, and Intel GPUs** with **zero D3D12 interop roundtrips**, **zero proprietary driver DLLs**, and **zero vendor extensions**.

In a single D3D11 pass sequence, Laminar `v0.4.1` outputs a streamlined **Lean Motion Packet** (100% drop-in API-compatible with `v0.3.1` and `v0.4.0`):
- **`FlowBackward`** (`R16G16_FLOAT`, full resolution, `CurrentToPrevious` in `SourcePixels`, `MVScale = (1, 1)`)
- **`FlowForward`** (`R16G16_FLOAT`, `PreviousToCurrent`, native `L2` or optional full resolution)
- **`FrameMetaBuffer`** (1-frame instantaneous scene-cut flag & score, global motion summary, and flicker floor)

> [!NOTE]
> **Lean Confidence Contract (`v0.3.1` – `v0.4.1`)**: Laminar keeps an internal `histL0[2]` (`R8G8_UNORM`) ping-pong history buffer and emits no external `AuxMaskPacket`. Downstream consumers requiring a confidence surface (such as `R8_UNORM` for DLSS NR) clear a caller-owned RTV to `1.0` on valid frames and `0.0` on first/reset frames — eliminating VRAM/bandwidth overhead while pushing real-SDK `DIS++ Quality` DLSS NR to **`97.9 / 100`** and 5-Consumer Composite to **`83.8 / 100`** (`0.6` pts from Oracle GT `84.4`).

## Key Highlights (`v0.4.1`)

- **100% Pure D3D11 SM 5.0 & Zero External Dependencies**: Compiles with standard Windows SDK `fxc.exe` (`/T cs_5_0 /O3 /WX`, **0 register spills `idx=0`** across all compute shaders; `CS_UpsamplePack` holds `dcl_temps=29`) and links only `d3d11.lib` + `dxgi.lib`. Eliminates cross-API `D3D11 ↔ D3D12` fence/flush overhead when embedded inside D3D11 hosts.
- **Full `v0.4.1` HUD-Border & Temporal-SR Recovery with Zero Speed/VRAM Regression**:
  - **Tier 2 (5 Real Production SDKs, 22-Provider Cohort)**: **All 6 `v0.4.1` presets now score `>= 70.0` (`70.0 – 83.8 / 100`)**, beating `v0.4.0` on **6/6 presets** and outperforming every tested NVOF (`51.0 – 62.0`) and AMDOF (`41.3 – 46.9`) tier. `DIS++ Quality` reaches a new record **`83.8 / 100`** (`#1` real-time, `Oracle GT = 84.4`; `DLSS SR = 57.2`), `CPM-LK Quality` reaches **`78.3 / 100`** (`#2`), and `DIS++ Balanced` recovers **`DLSS SR` `28.8 → 44.2` (`+15.4` pts)** to **`72.4 / 100`** overall.
  - **Tier 1 (`S0–S4`)**: Cuts semi-transparent `S1` HUD leak roughly in half across all 6 tiers (**`13.4–20.7% → 6.5–9.8%`**, steady-state `f2..f7`: **`4.0–7.0%`**) and eliminates `Balanced` L2-aliasing shimmer (`S2 ZM-FPR`: **`2.79–2.96% → 1.00–1.03%`**, all 6 tiers `<= 1.25%`), driving `Game-Hard Stress` down `-0.05 .. -0.11` across all 6 presets (`CPM-LK Quality = 0.259`) while preserving `v0.4.0` GPU latency (`-0.7% .. +1.6%`) and exact **0 MB VRAM delta**.
- **Real-Game Dense Zero-Hole Elimination & 2D Top-Bar Isolation**: Across lossless `2560×1360` real-game 2D UI & 3D captures, `v0.4.1` retains `v0.4.0`'s **6.1× – 9.5×** moving-region zero-hole reduction (`16.48% → 2.71%` on 3D `DIS++ Quality`, `18.03% → 1.89%` on `CPM-LK Quality`), **`0.000%`** 2D dark top-bar bleed (`CPM-LK Quality` `0.340% → 0.004%`), and lowers 2D HUD drift (`3.82 → 3.30 px`). On 3D captures (`clip2b`), `v0.4.1 DIS++ Quality` beats `NVOF High Quality` on **4 of 5 real production consumers** (`DLSS / XeSS / FSR3 FG` + `DLSS NR THFA`) with sharper SR (`0.416 vs 0.359`), **`6.7×` lower HUD drift** (`1.70 vs 11.47 px`), and **`2.6×` faster GPU time** (`1.88 vs 4.85 ms`).
- **Built for Real-Time Gaming & Media**: Native SDR Gamma, linear scRGB FP16 (`sdrWhiteNits`-normalized), and PQ HDR10 input; `100.0%` duplicate-frame zero-lock; `1.000` 1-frame SCD accuracy; **49/49 real-GPU unit tests passing** (+2 new `v0.4.1` 1D HUD border & L2-aliased checkerboard shimmer regression tests).

## Architecture Overview

Laminar uses a shared GPU front-end and back-end paired with **two production solver routes** (6 presets total, plus the experimental `cpm` route):

```mermaid
flowchart LR
    A["Input Frame<br/>SDR / scRGB HDR / PQ"] --> B["Stage 1: Feature Prep<br/>YCoCg + Edge + 32-bit Ternary Census<br/>L0..L4(L5) Pyramid + LDS 1-Frame SCD"]
    B --> C1["Route A: DIS++<br/>Coarse Census + LDS Inverse-Compositional GN<br/>+ Geodesic Flat Prop + FB Consistency"]
    B --> C2["Route B: CPM-LK<br/>CDDC Star Seed + Deduplicated PatchMatch/JFA<br/>+ Geodesic Flat Prop + Inverse-Compositional LK"]
    C1 --> D["Stage 6: 3x3 LDS Self-Guided Convex Upsample & Pack<br/>L0 Sub-Pixel Polish + 1D Static Border & Alias-Safe histL0 Lock"]
    C2 --> D
    D --> E["Lean Motion Packet<br/>FlowBackward · FlowForward<br/>FrameMetaBuffer"]
```

### Dual-Route 6-Tier Preset Selection Guide (`v0.4.1`)

| Route | Preset | CLI Flags | 1080p / 1440p / 4K Pass-Sum P50 (RTX 5070 Ti) | 1080p / 1440p / 4K VRAM | Tier 2 Overall | Recommended Role |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **DIS++** | **Fast** | `--backend dis_pp --preset fast` | `0.45 / 0.76 / 1.57 ms` | `40.1 / 71.3 / 160.4 MB` | **`70.0`** | Ultra-low latency, high-FPS & iGPU frame generation |
| **DIS++** | **Balanced** | `--backend dis_pp --preset balanced` | `0.61 / 1.02 / 2.06 ms` | `40.1 / 71.3 / 160.4 MB` | **`72.4`** | Lightweight FG & temporal SR sweet spot (`DLSS SR 44.2`, `S1 HUD 6.5%`) |
| **DIS++** | **Quality** | `--backend dis_pp --preset quality` | `0.92 / 1.54 / 3.35 ms` | **`52.9 / 94.2 / 211.9 MB`** | **`83.8`** ★ | **★ #1 overall across all 5 real consumers (`83.8 / 100`)** — flagship FG, DLSS NR (`97.9`) & DLSS SR (`57.2`) |
| **CPM-LK** | **Fast** | `--backend cpm_lk --preset fast` | `0.84 / 1.36 / 2.71 ms` | `41.2 / 73.4 / 165.0 MB` | **`71.4`** | Fast sharp-edge & extreme large-motion (`40+ px`) tracking |
| **CPM-LK** | **Balanced** | `--backend cpm_lk --preset balanced` | `0.87 / 1.41 / 2.85 ms` | `41.2 / 73.4 / 165.0 MB` | **`71.2`** | Balanced sharp boundaries, thin foreground & anti-flicker workhorse |
| **CPM-LK** | **Quality** | `--backend cpm_lk --preset quality` | `1.10 / 1.81 / 3.90 ms` | `53.6 / 95.3 / 214.5 MB` | **`78.3`** | **★ #1 Tier 1 accuracy (`0.831 px` EPE, `0.259` stress) & #2 Tier 2 (`78.3 / 100`)** — max thin-object precision |

> [!NOTE]
> GPU latencies report **Pass-Sum P50** (`sum(pass.ms_p50)` across all compute passes in `laminar_cli --bench --warmup 20 --iters 100`, 3× interleaved against frozen `v0.4.0`) to isolate pure compute time from desktop preemption jitter. The experimental `cpm` backend (`--backend cpm`) is also retained for ablation and research.

## Benchmarks (RTX 5070 Ti)

All measurements below were captured on an **NVIDIA GeForce RTX 5070 Ti (16 GB, Driver 621.40)** using identical datasets, GPU timestamp queries, and real production SDK consumers.

### Tier 2 — 5 Real Production Consumers (Exact 22-Provider Cohort)

Evaluated end-to-end across **DLSS FG**, **XeSS FG**, **FSR3 FG**, **DLSS NR (Anti-Flicker)**, and **DLSS SR** using normalized `0–100` consumer quality scores (`100` = Oracle GT upper bound, `0` = worst / Zero MV). **All 6 `v0.4.1` presets score `>= 70.0` (`70.0 – 83.8`)**, beating `v0.4.0` on 6/6 presets and outperforming every NVOF & AMDOF tier:

| Family | Provider | DLSS FG | XeSS FG | FSR3 FG | FG Avg | DLSS NR | DLSS SR | **Overall** | 1080p ms | 1440p ms | 4K ms | 1440p VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle GT | `oracle_gt` *(reference)* | 58.2 | 81.6 | 85.0 | 74.9 | 98.1 | 99.0 | **84.4** | — | — | — | — |
| **Laminar v0.4.1 (DIS++)** | **`laminar_v041_dis_pp_quality`** ★ | **91.5** | **79.2** | **93.4** | **88.1** | **97.9** | **57.2** | **83.8** | **0.92** | **1.54** | **3.35** | **94.2 MB** |
| **Laminar v0.4.1 (CPM-LK)** | **`laminar_v041_cpm_lk_quality`** | **78.5** | **76.7** | 92.9 | **82.7** | 94.3 | 49.0 | **78.3** | 1.10 | 1.81 | 3.90 | 95.3 MB |
| **Laminar v0.4.1 (DIS++)** | `laminar_v041_dis_pp_balanced` | 69.8 | 69.8 | 90.8 | 76.8 | 87.2 | **44.2** | **72.4** | 0.61 | 1.02 | 2.06 | 71.3 MB |
| **Laminar v0.4.1 (CPM-LK)** | `laminar_v041_cpm_lk_fast` | 63.8 | 70.5 | 89.7 | 74.7 | 90.3 | 42.8 | **71.4** | 0.84 | 1.36 | 2.71 | 73.4 MB |
| **Laminar v0.4.1 (CPM-LK)** | `laminar_v041_cpm_lk_balanced` | 62.0 | 70.4 | 90.7 | 74.4 | 90.2 | 42.5 | **71.2** | 0.87 | 1.41 | 2.85 | 73.4 MB |
| **Laminar v0.4.1 (DIS++)** | `laminar_v041_dis_pp_fast` | 66.7 | 59.5 | 86.0 | 70.7 | 94.7 | 42.9 | **70.0** | **0.45** | **0.76** | **1.57** | 71.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *(best NVOF)* | 56.3 | 53.9 | 72.7 | 61.0 | 92.3 | 34.9 | **62.0** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 55.1 | 63.7 | 62.0 | 60.3 | 84.5 | 37.0 | **60.5** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *(best AMDOF)* | 30.5 | 58.8 | 65.9 | 51.7 | 59.1 | 20.1 | **46.9** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 70.0 | 58.1 | 51.2 | 59.8 | 35.5 | 7.1 | **44.4** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| Zero Baseline | `zero` | 69.9 | 12.7 | 18.6 | 33.7 | 12.0 | 49.2 | **32.5** | — | — | — | — |

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.4.1.png" width="960" alt="Tier 2 Five Real Production Consumers Pareto Comparison (v0.1 to v0.4.1)">
</p>

### Real-Game Validation Summary (`2560×1360` Lossless Real-Game 2D UI & 3D Captures)

Evaluated across lossless `2560×1360` real-game 2D UI & 3D captures against `v0.3.1`, `v0.4.0`, and `NVOF High Quality` under a **strict shared `nvof_high_quality` reference flow** for both `DLSS NR THFA` and `DLSS SR Flicker`:

| Scenario (`DIS++ Quality` unless noted) | `v0.3.1` | **`v0.4.1`** | `NVOF HQ` | Key Outcome |
| --- | ---: | ---: | ---: | --- |
| **3D Orbit (`clip2b`) Zero-Holes / `CC≤16`** | 16.48% / 35,384 | **2.71% / 11,697** | 0.21% / 498 | **6.1×** fewer holes (`CPM-LK Qual`: `18.03% → 1.89%`, **9.5×**↓) |
| **3D Orbit (`clip2b`) DLSS / XeSS / FSR3 FG** | 33.94 / 34.86 / 34.85 dB | **34.48 / 34.83 / 34.84 dB** | 34.43 / 34.60 / 34.47 dB | **Beats NVOF HQ on all 3 FG SDKs** |
| **3D Orbit (`clip2b`) DLSS NR THFA / SR Flicker*** | -0.01 dB / 6.54 | **+0.01 dB / 6.51** | -0.86 dB / 4.99 | **Beats NVOF HQ on 4 of 5 consumers**; SR flicker improved (`6.54 → 6.51`) & sharper (`0.416 vs 0.359`) |
| **3D Orbit (`clip2b`) HUD Drift / GPU P50** | 0.80 px / 2.10 ms | **1.70 px / 1.88 ms** | 11.47 px / 4.85 ms | **`6.7×` lower HUD drift** & **`2.6×` faster** than NVOF HQ |
| **2D UI Drag (`clip1b`) Top-Bar Bleed / HUD Drift** | Cyan bleed / 2.33 px | **0.000% / 3.30 px** | 0.000% / 6.05 px | Dark top bar 100% zero-locked (`CPM-LK Qual`: `0.340% → 0.004%`); HUD drift improved vs `v0.4.0` (`3.82 → 3.30 px`) |
| **2D UI Drag (`clip1b`) DLSS FG / NR THFA / SR*** | 23.08 dB / -1.03 dB / 7.66 | **24.47 dB / -1.07 dB / 7.83** | 25.33 dB / +3.24 dB / 4.60 | `DLSS FG +1.39 dB`; SR preserves higher sharpness (`0.546 vs 0.460`) |

*\*All real-game `DLSS NR THFA` and `DLSS SR` temporal flicker RMS values are evaluated under the identical shared `nvof_high_quality` reference flow for strict apples-to-apples comparability (`v0.4.1` maintains `0.00–0.05 dB` / `<= 0.004 RMS` consumer parity with `v0.4.0` while cutting HUD drift).*

### Tier 1 — Multi-Family Synthetic Stress Suite (29 Methods, S0–S4)

Evaluated across `S0` (sub-pixel & 40+ px multi-speed), `S1` (static HUD overlay), `S2` (stationary flicker/shimmer), `S3` (thin occluder & disocclusion), and `S4` (anime cadence, duplicates & scene cut). Lower is better for EPE, Game-Hard Stress, HUD Leak, ZM-FPR, and B-EPE; higher is better for Thin Recall and Warp PSNR.

| Family | Method | Mean EPE ↓ | Fl-1px% ↓ | Game-Hard ↓ | S0 s40+ ↓ | S1 HUD% ↓ *(f2..7)* | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.4.1 (DIS++)** | `laminar_v041_dis_pp_fast` ✦ | 1.585 | 17.08 | 0.556 | 5.88 | 9.76 *(7.01)* | **0.91** | 9.84 | 21.9 | 36.64 | **0.448** |
| **Laminar v0.4.1 (DIS++)** | `laminar_v041_dis_pp_balanced` ✦ | 0.978 | 15.65 | 0.446 | 3.48 | **6.54 *(4.00)*** | 1.00 | 7.49 | 16.9 | 35.26 | 0.614 |
| **Laminar v0.4.1 (DIS++)** | `laminar_v041_dis_pp_quality` | 0.935 | **9.91** | 0.419 | 2.05 | 7.02 *(4.84)* | 1.25 | 7.83 | 22.5 | 38.91 | 0.915 |
| **Laminar v0.4.1 (CPM-LK)** | `laminar_v041_cpm_lk_fast` ✦ | 0.868 | 14.30 | 0.263 | 0.93 | 8.77 *(6.37)* | 0.93 | **4.32** | 59.8 | 37.41 | 0.838 |
| **Laminar v0.4.1 (CPM-LK)** | `laminar_v041_cpm_lk_balanced` ★ | 0.850 | 14.09 | 0.265 | 0.94 | 8.74 *(6.61)* | 1.03 | 4.39 | **59.9** | 37.53 | 0.867 |
| **Laminar v0.4.1 (CPM-LK)** | **`laminar_v041_cpm_lk_quality`** ✦ | **0.831** | 11.43 | **0.259** | **0.66** | 8.28 *(6.32)* | 1.24 | 4.45 | 59.5 | **40.01** | 1.096 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 1.371 | 13.73 | 1.668 | 1.82 | 61.13 | 90.59 | 13.03 | 21.3 | 29.22 | 1.005 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` | 1.251 | 11.70 | 1.361 | 1.46 | 42.70 | 74.85 | 11.85 | 22.6 | 31.12 | 2.638 |
| AMD OF (Magpie 0.7.2) | `amdof_performance` ★ ✦ | 2.212 | 23.49 | 1.574 | 25.86 | 66.35 | 0.00 ⚠️* | 16.30 | 0.0 | 27.93 | 0.359 |
| AMD OF (Magpie 0.7.2) | `amdof_quality` | 2.073 | 18.62 | 1.478 | 23.48 | 60.90 | 0.00 ⚠️* | 16.07 | 0.0 | 29.59 | 0.537 |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 1.429 | 12.81 | 1.809 | 35.78 | 71.56 | 0.00 ⚠️* | 16.04 | 0.0 | 25.65 | 1.141 |
| OpenCV DIS (CPU) | `opencv_dis_medium` | 1.548 | 13.27 | 2.338 | 42.44 | 47.87 | 70.88 | 16.95 | 0.0 | 32.98 | — |

*\*Honest annotation: All three AMDOF tiers trigger `100%` false-positive scene cuts (`scd=1`) on `S2_flicker_shimmer`, forcing zero MV output rather than genuinely suppressing shimmer. On `S1_static_hud`, Laminar `v0.4.1` achieves `6.54–9.76%` all-frame (`4.00–7.01%` steady-state `f2..f7`) semi-transparent HUD leak (`4–7×` lower than NVOF `42.70%`), while opaque HUDs remain `0.00%` leak.*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.4.1.png" width="960" alt="Tier 1 Multi-Family Pareto Frontier (v0.1 to v0.4.1)">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.4.1.png" width="960" alt="GPU Resolution Latency and VRAM Scaling (v0.1 to v0.4.1)">
</p>

## Authoritative Output Contract (`v0.4.1`)

| Resource | Format | Resolution | Semantics |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | Full (`W × H`) | **`CurrentToPrevious`** in **`SourcePixels`** (`+X` right, `+Y` down), `MVScale = (1, 1)`. `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`. Guaranteed finite (`SanitizeFlow`). |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2` (or full if `outputFullResForward = true`) | **`PreviousToCurrent`** in `SourcePixels`: `Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`. |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 elements (`[0]` public) | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`. |

*Caller-side confidence contract*: Laminar `v0.4.1` preserves the exact lean `v0.3.1` / `v0.4.0` contract (zero breaking API changes; no external per-pixel `auxMaskTexture` / `auxMaskSrv`). Consumers requiring a confidence surface (e.g. `R8_UNORM` for DLSS NR) clear an RTV to `1.0` on valid frames and `0.0` on first/reset frames.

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
- `build/bin/laminar_tests.exe` — 49 real-GPU verification unit tests

```powershell
# Run the full 49-test real-GPU verification suite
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

// Compile-time / runtime version constants: laminar::kVersionMajor/Minor/Patch & kVersionString ("0.4.1")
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
| **[v0.1.0](docs/releases/v0.1.0.md)** | Released | Initial clean-room D3D11 SM 5.0 prototype (`DIS++`, `CPM`, `CPM-LK`), 1-frame SCD, and Tier 1 benchmark baseline against NVOF/AMDOF |
| **[v0.2.0](docs/releases/v0.2.0.md)** | Released | Multi-scale geodesic flat-region propagation (`S4` anime EPE `-44%` to `-65%`), Quality `auxL1` sync, transient texture aliasing (`< 78 MB` @ 1440p Balanced), and first Tier 2 5-consumer benchmark |
| **[v0.3.0](docs/releases/v0.3.0.md)** | Released | Opaque + semi-transparent HUD lock, `CPM-LK` FG uplift (`DLSS FG +22 pts`), and 6/6 presets beating all NVOF & AMDOF tiers across 5 real production consumers |
| **[v0.3.1](docs/releases/v0.3.1.md)** | Released | Lean Motion Packet subtraction: removed external `auxMaskTexture` & `CS_SnapshotHistL0` in favor of internal `histL0[2]` ping-pong + caller fixed `1.0` RTV confidence (`-3.52/-7.03 MB` @ 1440p, `0.000000` MV parity) |
| **[v0.4.0](docs/releases/v0.4.0.md)** | Released | Real-game dense zero-hole elimination (`3.1×–15.4×`↓) & 2D top-bar isolation (`0%` bleed), LDS-accelerated SM 5.0 kernels (`-4.3%..-24.2%` Pass-Sum P50, `idx=0`, `DIS++ Quality` `-7.03/-15.82 MB` VRAM) |
| **[v0.4.1](docs/releases/v0.4.1.md)** | **Current (PASS)** | Closed every `v0.4.0` trade-off with zero speed/VRAM penalty (`dcl_temps=29`, `idx=0`): `S1` semi-transparent HUD leak halved (`6.5–9.8%`, `f2..7 4.0–7.0%`), `S2` shimmer `<= 1.25%` across all 6 tiers, **all 6 presets `>= 70.0` in Tier 2 (`70.0–83.8`)** with `DIS++ Quality 83.8` (`0.6` pts from Oracle) & `DIS++ Balanced 72.4` (`DLSS SR +15.4`), real-game 3D 4/5 consumer wins & `0.000%` 2D top-bar bleed; **49/49 GPU tests passing** |
| **Magpie `0.7.2-beta3`** | Next | Drop-in native integration as **Laminar OF** (6-tier selector) in [Magpie Experimental](https://github.com/SAOG0721/Magpie) |

## Clean-Room & License

- **License**: [Mozilla Public License Version 2.0 (MPL-2.0)](LICENSE).
- **100% Clean-Room**: All C++ and HLSL sources in this repository are original implementations authored from published optical flow principles. This repository contains **zero** NVIDIA SDK, AMD FidelityFX SDK, proprietary binaries, or GPL-3.0 code.
- **GPLv3 Compatibility**: MPL-2.0 is explicitly compatible with **GPLv3** (including [Magpie Experimental](https://github.com/SAOG0721/Magpie)) under MPL-2.0 Section 3.3, allowing clean source or static-library integration while keeping Laminar itself reusable under MPL-2.0.
