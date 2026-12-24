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

**Project Laminar** (`v0.4.0`) is a standalone, clean-room **MPL-2.0**, vendor-agnostic real-time optical flow library built strictly on standard **Direct3D 11 Shader Model 5.0 Compute Shaders (`cs_5_0`)**. Designed for real-time frame generation, temporal super resolution, and neural anti-flicker filters (such as [Magpie Experimental](https://github.com/SAOG0721/Magpie)), Laminar runs on **NVIDIA, AMD, and Intel GPUs** with **zero D3D12 interop roundtrips**, **zero proprietary driver DLLs**, and **zero vendor extensions**.

In a single D3D11 pass sequence, Laminar `v0.4.0` outputs a streamlined **Lean Motion Packet** (100% drop-in API-compatible with `v0.3.1`):
- **`FlowBackward`** (`R16G16_FLOAT`, full resolution, `CurrentToPrevious` in `SourcePixels`, `MVScale = (1, 1)`)
- **`FlowForward`** (`R16G16_FLOAT`, `PreviousToCurrent`, native `L2` or optional full resolution)
- **`FrameMetaBuffer`** (1-frame instantaneous scene-cut flag & score, global motion summary, and flicker floor)

> [!NOTE]
> **Lean Confidence Contract (`v0.3.1` / `v0.4.0`)**: Laminar keeps an internal `histL0[2]` (`R8G8_UNORM`) ping-pong history buffer and emits no external `AuxMaskPacket`. Downstream consumers requiring a confidence surface (such as `R8_UNORM` for DLSS NR) clear a caller-owned RTV to `1.0` on valid frames and `0.0` on first/reset frames — eliminating VRAM/bandwidth overhead while pushing real-SDK `DIS++ Quality` DLSS NR to **`98.0 / 100`** and 5-Consumer Composite to **`83.3 / 100`**.

## Key Highlights (`v0.4.0`)

- **100% Pure D3D11 SM 5.0 & Zero External Dependencies**: Compiles with standard Windows SDK `fxc.exe` (`/T cs_5_0 /O3 /WX`, **0 register spills `idx=0`** across all compute shaders) and links only `d3d11.lib` + `dxgi.lib`. Eliminates cross-API `D3D11 ↔ D3D12` fence/flush overhead when embedded inside D3D11 hosts.
- **Real-Game Dense Hole Elimination & 2D Header-Bleed Fix**: Eliminates upsample zero-cloning and sticky `histL0` zero-lock feedback via a `7×7` LDS-preloaded `3×3` self-guided convex upsampler and dark static-bar boundary gating. On lossless `2560×1360` real-game captures (2D UI scroll/drag & 3D vehicle orbits), moving-region zero-holes drop **3.1× – 15.4×** (`16.48% → 2.71%` on 3D `DIS++ Quality`; `18.03% → 1.82%` on `CPM-LK Quality`), 2D dark top-header bleed drops to **0%**, and `v0.4.0 DIS++ Quality` beats `NVOF High Quality` on **4 of 5 real production consumers** on 3D captures while running **`2.6×` faster** (`1.88 vs 4.85 ms`) with **`6.7×` lower HUD drift** (`1.70 vs 11.47 px`).
- **4.3% – 24.2% Faster GPU Pass-Sum P50 & Lower Quality VRAM**: LDS patch-feature preloading (`CS_DisRefine` temps `50→23`, instruction slots `2014→1075`), `CS_CpmJfaPropagate` loop deduplication (`2994→989` slots), LDS SCD histogramming, and dropping unused `DIS++` L1 Census cut latency across all 18 preset × resolution cells (**`0.43 – 1.08 ms` @ 1080p**, **`0.74 – 1.79 ms` @ 1440p**, **`1.53 – 3.65 ms` @ 4K**) and trim `DIS++ Quality` VRAM by **`-7.03 MB` @ 1440p (`94.2 MB`) / `-15.82 MB` @ 4K (`211.9 MB`)**.
- **New Tier 1 & Tier 2 Quality Records**:
  - **Tier 2 (5 Real Production SDKs)**: `DIS++ Quality` reaches **`83.3 / 100`** (`#1` real-time, `Oracle GT = 84.3`) and `CPM-LK Quality` reaches **`78.1 / 100`** (`#2` real-time); all 6 `v0.4.0` presets (`67.3 – 83.3`) outperform every tested NVOF (`50.9 – 62.0`) and AMDOF (`41.2 – 46.9`) tier.
  - **Tier 1 (`S0–S4`)**: `CPM-LK Quality` sets a new best Mean EPE of **`0.828 px`** (`S0 s40+ = 0.66 px`, `S3 B-EPE = 4.43 px`, `Thin Recall = 59.5%`); `DIS++ Quality` drops `-12.2%` to **`0.918 px`** (`S4` anime EPE `2.33 → 1.86 px`).
- **Built for Real-Time Gaming & Media**: Native SDR Gamma, linear scRGB FP16 (`sdrWhiteNits`-normalized), and PQ HDR10 input; `100.0%` duplicate-frame zero-lock; `1.000` 1-frame SCD accuracy; **47/47 real-GPU unit tests passing**.

## Architecture Overview

Laminar uses a shared GPU front-end and back-end paired with **two production solver routes** (6 presets total, plus the experimental `cpm` route):

```mermaid
flowchart LR
    A["Input Frame<br/>SDR / scRGB HDR / PQ"] --> B["Stage 1: Feature Prep<br/>YCoCg + Edge + 32-bit Ternary Census<br/>L0..L4(L5) Pyramid + LDS 1-Frame SCD"]
    B --> C1["Route A: DIS++<br/>Coarse Census + LDS Inverse-Compositional GN<br/>+ Geodesic Flat Prop + FB Consistency"]
    B --> C2["Route B: CPM-LK<br/>CDDC Star Seed + Deduplicated PatchMatch/JFA<br/>+ Geodesic Flat Prop + Inverse-Compositional LK"]
    C1 --> D["Stage 6: 3x3 LDS Self-Guided Convex Upsample & Pack<br/>L0 Sub-Pixel Polish + Non-Sticky histL0 UI Persistence"]
    C2 --> D
    D --> E["Lean Motion Packet<br/>FlowBackward · FlowForward<br/>FrameMetaBuffer"]
```

### Dual-Route 6-Tier Preset Selection Guide (`v0.4.0`)

| Route | Preset | CLI Flags | 1080p / 1440p / 4K Pass-Sum P50 (RTX 5070 Ti) | vs `v0.3.1` | 1440p VRAM | Recommended Role |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **DIS++** | **Fast** | `--backend dis_pp --preset fast` | `0.43 / 0.74 / 1.53 ms` | `-4.3% .. -13.6%` | `71.3 MB` | Ultra-low latency, high-FPS & iGPU frame generation |
| **DIS++** | **Balanced** | `--backend dis_pp --preset balanced` | `0.61 / 1.01 / 1.99 ms` | `-4.9% .. -10.0%` | `71.3 MB` | Lightweight FG sweet spot (DLSS / XeSS / FSR3 FG) |
| **DIS++** | **Quality** | `--backend dis_pp --preset quality` | `0.90 / 1.52 / 3.08 ms` | `-12.6% .. -18.8%` | **`94.2 MB`** (`-7.0`) | **★ #1 overall across all 5 real consumers (`83.3 / 100`)** — flagship FG, DLSS NR (`98.0`) & DLSS SR |
| **CPM-LK** | **Fast** | `--backend cpm_lk --preset fast` | `0.83 / 1.33 / 2.63 ms` | `-19.8% .. -22.8%` | `73.3 MB` | Fast sharp-edge & extreme large-motion (`40+ px`) tracking |
| **CPM-LK** | **Balanced** | `--backend cpm_lk --preset balanced` | `0.85 / 1.39 / 2.71 ms` | `-19.7% .. -24.0%` | `73.3 MB` | Balanced sharp boundaries, thin foreground & anti-flicker workhorse |
| **CPM-LK** | **Quality** | `--backend cpm_lk --preset quality` | `1.08 / 1.79 / 3.65 ms` | `-19.1% .. -24.2%` | `95.3 MB` | **★ #1 Tier 1 accuracy (`0.828 px` EPE) & #2 Tier 2 (`78.1 / 100`)** — max thin-object & high-speed precision |

> [!NOTE]
> GPU latencies report **Pass-Sum P50** (`sum(pass.ms_p50)` across all compute passes in `laminar_cli --bench --warmup 20 --iters 100`) to isolate pure compute time from desktop preemption jitter; on an idle GPU, Pass-Sum P50 matches end-to-end total P50 within `~0.01 ms`. The experimental `cpm` backend (`--backend cpm`) is also retained for ablation and research.

## Benchmarks (RTX 5070 Ti)

All measurements below were captured on an **NVIDIA GeForce RTX 5070 Ti (16 GB, Driver 621.40)** using identical datasets, GPU timestamp queries, and real production SDK consumers.

### Tier 2 — 5 Real Production Consumers (22-Provider Cohort & Full `v0.1 → v0.4` Evolution)

Evaluated end-to-end across **DLSS FG**, **XeSS FG**, **FSR3 FG**, **DLSS NR (Anti-Flicker)**, and **DLSS SR** using normalized `0–100` consumer quality scores (`100` = Oracle GT upper bound, `0` = worst / Zero MV). The table reports exact apples-to-apples scores on the 22-provider cohort (in the 28-provider multi-version evolution chart below, `v0.4 DIS++ Quality` is `83.2` and `Oracle GT` is `84.2`):

| Family | Provider | DLSS FG | XeSS FG | FSR3 FG | FG Avg | DLSS NR | DLSS SR | **Overall** | 1080p ms | 1440p ms | 4K ms | 1440p VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle GT | `oracle_gt` *(reference)* | 58.2 | 81.6 | 85.0 | 74.9 | 97.9 | 99.0 | **84.3** | — | — | — | — |
| **Laminar v0.4.0 (DIS++)** | **`laminar_v04_dis_pp_quality`** ★ | **93.8** | **76.3** | **93.8** | **87.9** | **98.0** | **54.7** | **83.3** | **0.90** | **1.52** | **3.08** | **94.2 MB** |
| **Laminar v0.4.0 (CPM-LK)** | **`laminar_v04_cpm_lk_quality`** | **80.5** | **75.8** | 91.8 | **82.7** | 92.6 | 49.8 | **78.1** | 1.08 | 1.79 | 3.65 | 95.3 MB |
| **Laminar v0.4.0 (CPM-LK)** | `laminar_v04_cpm_lk_fast` | 66.7 | 70.8 | 90.1 | 75.9 | 92.0 | 34.3 | **70.8** | 0.83 | 1.33 | 2.63 | 73.3 MB |
| **Laminar v0.4.0 (DIS++)** | `laminar_v04_dis_pp_balanced` | 70.8 | 69.7 | 90.1 | 76.9 | 88.1 | 28.8* | **69.5** | 0.61 | 1.01 | 1.99 | 71.3 MB |
| **Laminar v0.4.0 (CPM-LK)** | `laminar_v04_cpm_lk_balanced` | 64.9 | 66.8 | 89.4 | 73.7 | 90.3 | 34.0 | **69.1** | 0.85 | 1.39 | 2.71 | 73.3 MB |
| **Laminar v0.4.0 (DIS++)** | `laminar_v04_dis_pp_fast` | 65.6 | 57.2 | 85.4 | 69.4 | 93.7 | 34.7 | **67.3** | **0.43** | **0.74** | **1.53** | 71.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *(best NVOF)* | 56.3 | 53.9 | 72.7 | 61.0 | 92.2 | 34.9 | **62.0** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 55.1 | 63.7 | 62.0 | 60.3 | 84.3 | 37.0 | **60.4** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *(best AMDOF)* | 30.5 | 58.8 | 65.9 | 51.7 | 59.0 | 20.1 | **46.9** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 70.0 | 58.1 | 51.2 | 59.8 | 35.3 | 7.1 | **44.3** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| Zero Baseline | `zero` | 69.9 | 12.7 | 18.6 | 33.7 | 12.0 | 49.2 | **32.5** | — | — | — | — |

*\*Honest trade-off note: `dis_pp_balanced` Tier 2 `dlss_sr` moved `45.0 → 28.8` solely due to periodic diagonal-grid aliasing accumulation on `sr_pan_thin_detail` after removing zero-cloning (`sr_static_jitter_hud` stays flat at `20.06 dB`, while DLSS FG gained `+6.6` and DLSS NR gained `+5.0`).*

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.4.png" width="960" alt="Tier 2 Five Real Production Consumers Pareto Comparison (v0.1 to v0.4.0 Evolution)">
</p>

### Real-Game Validation Summary (`2560×1360` Lossless Captures, 5 Clips)

Evaluated across 5 lossless `2560×1360` real-game captures (2D UI garage scroll/drag & 3D metallic vehicle orbits) against `v0.3.1`, `NVOF High Quality`, and `AMDOF Quality`:

| Scenario (`DIS++ Quality` unless noted) | `v0.3.1` | **`v0.4.0`** | `NVOF HQ` | Key Outcome |
| --- | ---: | ---: | ---: | --- |
| **3D Orbit (`clip2b`) Zero-Holes / `CC≤16`** | 16.48% / 35,384 | **2.71% / 11,695** | 0.21% / 498 | **6.1×** fewer holes (`CPM-LK Qual`: `18.03% → 1.82%`, **9.9×**↓) |
| **3D Orbit (`clip2b`) DLSS / XeSS / FSR3 FG** | 33.94 / 34.86 / 34.85 dB | **34.48 / 34.83 / 34.84 dB** | 34.43 / 34.60 / 34.47 dB | **Beats NVOF HQ on all 3 FG SDKs** |
| **3D Orbit (`clip2b`) DLSS NR THFA / SR Flicker*** | -0.01 dB / 6.37 | **+0.55 dB / 6.31** | -0.86 dB / 4.90 | **Beats NVOF HQ on 4 of 5 consumers**; SR flicker improved `6.37 → 6.31` |
| **3D Orbit (`clip2b`) HUD Drift / GPU P50** | 0.80 px / 2.10 ms | **1.70 px / 1.88 ms** | 11.47 px / 4.85 ms | **`6.7×` lower HUD drift** & **`2.6×` faster** than NVOF HQ |
| **2D UI Drag (`clip1b`) Zero-Holes / Header Bleed** | 2.92% / Cyan bleed | **0.63% / 0% bleed** | 0.05% / 0% | **4.6×** fewer holes; dark top bar 100% solid zero-locked |
| **2D UI Drag (`clip1b`) DLSS FG / NR THFA / SR*** | 23.08 dB / -1.03 dB / 7.38 | **24.54 dB / +4.22 dB / 7.54** | 25.33 dB / +3.24 dB / 4.62 | FG `+1.46 dB`, NR `+5.25 dB` (beats NVOF HQ); SR `+0.16` trade-off |

*\*All real-game `DLSS SR` temporal flicker RMS values are evaluated under the same shared `nvof_high_quality` reference flow (frames `2..11`) for strict apples-to-apples comparability.*

### Tier 1 — Multi-Family Synthetic Stress Suite (32 Methods, S0–S4)

Evaluated across `S0` (sub-pixel & 40+ px multi-speed), `S1` (static HUD overlay), `S2` (stationary flicker/shimmer), `S3` (thin occluder & disocclusion), and `S4` (anime cadence, duplicates & scene cut). Lower is better for EPE, Game-Hard Stress, HUD Leak, ZM-FPR, and B-EPE; higher is better for Thin Recall and Warp PSNR.

| Family | Method | Mean EPE ↓ | Fl-1px% ↓ | Game-Hard ↓ | S0 s40+ ↓ | S1 HUD% ↓ | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.4.0 (DIS++)** | `laminar_v04_dis_pp_fast` ★ ✦ | 1.581 | 17.11 | 0.625 | 5.88 | 18.39 | **0.92** | 9.83 | 21.9 | 36.64 | **0.431** |
| **Laminar v0.4.0 (DIS++)** | `laminar_v04_dis_pp_balanced` ★ ✦ | 0.967 | 15.96 | 0.514 | 3.48 | **13.35** | 2.79 | 7.48 | 16.9 | 35.10 | 0.606 |
| **Laminar v0.4.0 (DIS++)** | `laminar_v04_dis_pp_quality` | 0.918 | **9.89** | 0.473 | 2.05 | 13.84 | 1.25 | 7.82 | 22.5 | 38.93 | 0.903 |
| **Laminar v0.4.0 (CPM-LK)** | `laminar_v04_cpm_lk_fast` ★ ✦ | 0.866 | 14.34 | 0.359 | 0.93 | 20.70 | 1.02 | **4.31** | 59.8 | 37.40 | 0.825 |
| **Laminar v0.4.0 (CPM-LK)** | `laminar_v04_cpm_lk_balanced` ★ | 0.856 | 14.51 | 0.375 | 0.94 | 20.65 | 2.96 | 4.38 | **59.9** | 37.36 | 0.853 |
| **Laminar v0.4.0 (CPM-LK)** | **`laminar_v04_cpm_lk_quality`** ★ ✦ | **0.828** | 11.43 | **0.342** | **0.66** | 18.63 | 1.24 | 4.43 | 59.5 | **40.02** | 1.081 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 1.371 | 13.73 | 1.668 | 1.82 | 61.13 | 90.59 | 13.03 | 21.3 | 29.22 | 1.005 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` | 1.251 | 11.70 | 1.361 | 1.46 | 42.70 | 74.85 | 11.85 | 22.6 | 31.12 | 2.638 |
| AMD OF (Magpie 0.7.2) | `amdof_performance` ★ ✦ | 2.212 | 23.49 | 1.574 | 25.86 | 66.35 | 0.00 ⚠️* | 16.30 | 0.0 | 27.93 | 0.359 |
| AMD OF (Magpie 0.7.2) | `amdof_quality` | 2.073 | 18.62 | 1.478 | 23.48 | 60.90 | 0.00 ⚠️* | 16.07 | 0.0 | 29.59 | 0.537 |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 1.429 | 12.81 | 1.809 | 35.78 | 71.56 | 0.00 ⚠️* | 16.04 | 0.0 | 25.65 | 1.141 |
| OpenCV DIS (CPU) | `opencv_dis_medium` | 1.548 | 13.27 | 2.338 | 42.44 | 47.87 | 70.88 | 16.95 | 0.0 | 32.98 | — |

*\*Honest annotations: (1) All three AMDOF tiers trigger `100%` false-positive scene cuts (`scd=1`) on `S2_flicker_shimmer`, forcing zero MV output rather than genuinely suppressing shimmer. (2) Relaxing sticky `histL0` persistence to eliminate 3D real-game holes shifts `S1` semi-transparent minimap (`alpha=0.82`) leak from `2.9–4.6%` to `13.4–20.7%` (still `2–3×` better than NVOF `42.7%`; opaque HUDs remain `0.00%` leak and Tier 2 `fg_hud_pan` HUD PSNR rose `47.04 → 47.44 dB`).*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.4.png" width="960" alt="Tier 1 Multi-Family Pareto Frontier (v0.1 to v0.4.0)">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.4.png" width="960" alt="GPU Resolution Latency and VRAM Scaling (v0.1 to v0.4.0)">
</p>

## Authoritative Output Contract (`v0.4.0`)

| Resource | Format | Resolution | Semantics |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | Full (`W × H`) | **`CurrentToPrevious`** in **`SourcePixels`** (`+X` right, `+Y` down), `MVScale = (1, 1)`. `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`. Guaranteed finite (`SanitizeFlow`). |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2` (or full if `outputFullResForward = true`) | **`PreviousToCurrent`** in `SourcePixels`: `Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`. |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 elements (`[0]` public) | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`. |

*Caller-side confidence contract*: Laminar `v0.4.0` preserves the lean `v0.3.1` contract (no external per-pixel `auxMaskTexture` / `auxMaskSrv`). Consumers requiring a confidence surface (e.g. `R8_UNORM` for DLSS NR) clear an RTV to `1.0` on valid frames and `0.0` on first/reset frames.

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
- `build/bin/laminar_tests.exe` — 47 real-GPU verification unit tests

```powershell
# Run the full 47-test real-GPU verification suite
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

// Compile-time / runtime version constants: laminar::kVersionMajor/Minor/Patch & kVersionString ("0.4.0")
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
| **[v0.4.0](docs/releases/v0.4.0.md)** | **Current (PASS)** | Real-game dense zero-hole elimination (`3.1×–15.4×`↓) & 2D header-bleed fix (`0%`), LDS-accelerated SM 5.0 kernels (`-4.3%..-24.2%` Pass-Sum P50, `idx=0` zero spills, `DIS++ Quality` `-7.03 MB` @ 1440p / `-15.82 MB` @ 4K), new Tier 1 (`0.828 px`) & Tier 2 (`83.3 / 100`) records, beats NVOF HQ on 4/5 real consumers in 3D captures at `2.6×` faster runtime; **47/47 GPU tests passing** |
| **Magpie `0.7.2-beta3`** | Next | Drop-in native integration as **Laminar OF** (6-tier selector) in [Magpie Experimental](https://github.com/SAOG0721/Magpie) |

## Clean-Room & License

- **License**: [Mozilla Public License Version 2.0 (MPL-2.0)](LICENSE).
- **100% Clean-Room**: All C++ and HLSL sources in this repository are original implementations authored from published optical flow principles. This repository contains **zero** NVIDIA SDK, AMD FidelityFX SDK, proprietary binaries, or GPL-3.0 code.
- **GPLv3 Compatibility**: MPL-2.0 is explicitly compatible with **GPLv3** (including [Magpie Experimental](https://github.com/SAOG0721/Magpie)) under MPL-2.0 Section 3.3, allowing clean source or static-library integration while keeping Laminar itself reusable under MPL-2.0.
