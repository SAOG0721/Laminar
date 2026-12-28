<div align="center">

# Project Laminar（层流光流）

### 跨厂商纯 D3D11 计算着色器实时光流引擎

**纯 SM 5.0 (`cs_5_0`) · 零厂商锁定 · 双路线 6 档预设 (`DIS++` / `CPM-LK`) · 精简运动数据包 · MPL-2.0**

<br>

[![Latest Release](https://img.shields.io/github/v/release/SAOG0721/Laminar?style=for-the-badge&logo=github&label=Release&color=2ea44f)](https://github.com/SAOG0721/Laminar/releases/latest)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64%20%C2%B7%20D3D11%20SM5.0-0078D6?style=for-the-badge&logo=windows)](#快速上手)
[![GPU Support](https://img.shields.io/badge/GPU-NVIDIA%20%7C%20AMD%20%7C%20Intel-76B900?style=for-the-badge)](#架构概览)
[![License](https://img.shields.io/badge/License-MPL--2.0-blue?style=for-the-badge)](LICENSE)

<br>

[**🌍 English**](./README.md)
&nbsp;·&nbsp;
[**⬇ 下载 Release**](https://github.com/SAOG0721/Laminar/releases)
&nbsp;·&nbsp;
[**⚙ 架构概览**](#架构概览)
&nbsp;·&nbsp;
[**📊 实测基准**](#基准测试rtx-5070-ti)
&nbsp;·&nbsp;
[**🚀 快速上手**](#快速上手)

</div>

---

**Project Laminar（层流光流，`v0.5.0`）** 是一款独立、净室自研、采用 **MPL-2.0** 协议的跨厂商实时光流库，完全基于标准 **Direct3D 11 Shader Model 5.0 计算着色器（`cs_5_0`）** 实现。专为实时帧生成（Frame Generation）、时域超分辨率与神经抗闪烁滤镜（如 [Magpie Experimental（大力喜鹊）](https://github.com/SAOG0721/Magpie)）设计，可在 **NVIDIA、AMD、Intel** 全平台显卡上运行，**零 D3D12 跨 API 往返**、**零专有驱动 DLL 依赖**、**零厂商私有扩展**。

单次 D3D11 调度即可输出轻量化 **精简运动数据包（Lean Motion Packet，与 `v0.3.1` / `v0.4.0` / `v0.4.1` 100% 无缝接口兼容）**：
- **`FlowBackward`**（`R16G16_FLOAT`，全分辨率，`CurrentToPrevious`，`SourcePixels` 单位，`MVScale = (1, 1)`）
- **`FlowForward`**（`R16G16_FLOAT`，`PreviousToCurrent`，原生 `L2` 或可选全分辨率）
- **`FrameMetaBuffer`**（单帧瞬时切镜标志与评分、全局运动估计与闪烁基底）

> [!NOTE]
> **轻量化置信度契约**：Laminar 内部维护 `histL0[2]`（`R8G8_UNORM`）双缓冲乒乓历史，不输出外部 `AuxMaskPacket`。需要置信度纹理的下游消费者（如 DLSS NR 的 `R8_UNORM`）在调用方直接通过 RTV 清除为固定值（有效帧 `1.0`、首帧/重置帧 `0.0`），兼顾零额外显存/带宽开销与最佳实测画质（`v0.5.0 DIS++ 质量` DLSS NR 达 **`98.7 / 100`**，超越解析真值 `Oracle GT 96.0`，5 消费端综合均分 **`81.0 / 100`**）。

## 核心特性（`v0.5.0`）

- **100% 纯 D3D11 SM 5.0 与紧凑显存占用**：仅使用 Windows SDK 标准 `fxc.exe`（`/T cs_5_0 /O3 /WX`，全部 **19/19 计算着色器入口 `Idx=0` 零寄存器溢出**，最大 `dcl_temps=31`）编译，仅链接 `d3d11.lib` 与 `dxgi.lib`。全 6 档 1440p 工作集显存稳定控制在 **`71.3 – 95.3 MB`**。
- **五支柱高对比 1D 周期结构抗破碎**：
  - 集成 Stage 1 可分离 `[1,3,3,1]/8` 二项式抗混叠下采样、连续亚像素对称半偏移 Census + 2 阶段粗级分数抛光、零额外显存顶层 1D 条纹测地传播、有界平滑平局裁决 + 2D 角点度加权补洞，以及相位验证的 `V ≈ P` 升采样保护。
  - **24 用例周期结构基准（16 Clean + 8 TAA）**：全 6 档 Clean ROI EPE 压低至 **`1.98 – 3.23 px`**（`DIS++ 性能 1.98 px`、`DIS++ 质量 2.18 px`、`CPM-LK 质量 2.43 px`）—— **5/6 档 `v0.5.0` 预设在 Clean 周期 EPE 上胜过 `NVOF High Quality`（`3.13 px`）**。
  - **真实 5-SDK 周期建筑实测（`stone_stairs__full_P`）**：`DIS++ 质量` 三大帧生成达到 **`29.9 / 30.1 / 30.4 dB`**；`CPM-LK 质量`（FG `30.3/32.1/34.0 dB`、NR `33.0 dB`、SR TWL1 `2.48`）在 **5/5 真实生产 SDK** 上全面反超 `AMDOF Higher Quality`（且 `DLSS SR TWL1` 胜过 `NVOF HQ 2.49`）。
- **Tier 1 帕累托前沿统治力 & Tier 2 全 6 档包揽实测前六**：
  - **Tier 1（`S0–S4`，16 方案同口径）**：**`CPM-LK 质量`** 拿下 **`0.744 px`** Mean EPE 与 `0.276` 游戏高难综合压测分（比 `NVOF HQ 1.361` 低 **`4.9×`**），`S4` 动画保持 `100.0%` 重复帧锁零与 `1.000` 单帧切镜准确率。
  - **Tier 2（五大真实生产 SDK，16 方案同口径）**：**全部 6 档 `v0.5.0`（`67.3 – 81.0 / 100`）包揽所有真实光流求解器前 6 名**，全面领先全部 NVOF（`49.5 – 61.7`）与 AMDOF（`40.3 – 46.1`）档位；`DIS++ 质量` 拿下 `DLSS NR` 第一（**`98.7 / 100`**），`CPM-LK 质量` 拿下 `FSR3 FG` 第一（**`94.4 / 100`**）。
- **真实游戏 `2560×1360` 2D UI & 3D 实录与 51/51 GPU 单测全过**：3D 实录零值空洞低至 **`2.47%`**（`DIS++ 质量`）/ **`1.59%`**（`CPM-LK 质量`），3D HUD 漂移仅 **`1.40 px`**（比 `NVOF HQ 11.47 px` 低 **`8.2×`**）且 GPU 耗时快 **`2.3×`**，3D `DLSS NR` 领先 `NVOF HQ` `+0.88 dB`、Warp PSNR 更高（`36.14 vs 35.13 dB`），**51/51 真实 GPU 单测全过**。

## 架构概览

Laminar 采用共享前后端管线搭配**两条生产求解路线**（共 6 档预设，另保留实验性 `cpm` 路线）：

```mermaid
flowchart LR
    A["输入画面<br/>SDR / scRGB HDR / PQ"] --> B["Stage 1: 特征金字塔与切镜<br/>YCoCg + 边缘 + 32-bit 三元 Census<br/>二项式抗混叠金字塔 L0..L4(L5) + LDS 单帧 SCD"]
    B --> C1["路线 A: DIS++<br/>亚像素 Census + 分数抛光 + 顶层 1D 条纹传播<br/>+ LDS 逆组合 GN + 测地平坦传播"]
    B --> C2["路线 B: CPM-LK<br/>亚像素 CDDC 种子 + 顶层 1D 条纹传播<br/>+ 共识 JFA + 测地平坦传播 + 逆组合 LK"]
    C1 --> D["Stage 6: 3x3 LDS 自引导凸组合升采样与打包<br/>L0 亚像素抛光 + 相位验证 V~=P 与静态 HUD 锁定"]
    C2 --> D
    D --> E["精简运动数据包 (Lean Motion Packet)<br/>FlowBackward · FlowForward<br/>FrameMetaBuffer"]
```

### 双路线 6 档预设选型指南（`v0.5.0`）

| 路线 | 档位 | CLI 参数 | 1080p / 1440p / 4K Pass-Sum P50 (RTX 5070 Ti) | 1080p / 1440p / 4K 显存 | 周期 Clean EPE | Tier 1 EPE | Tier 2 综合 | 推荐定位 |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **DIS++** | **性能 (Fast)** | `--backend dis_pp --preset fast` | `0.55 / 0.87 / 1.66 ms` | `40.1 / 71.3 / 160.4 MB` | **`1.98 px`** | `1.303` | **`67.3`** | 极速低延迟 / 高刷或核显帧生成，Clean 周期 EPE 最佳（`1.98 px`） |
| **DIS++** | **平衡 (Balanced)** | `--backend dis_pp --preset balanced` | `0.81 / 1.22 / 2.27 ms` | `40.1 / 71.3 / 160.4 MB` | `3.23 px` | `0.868` | **`69.7`** | 轻量级帧生成与低 HUD 泄漏主力（`S1 HUD 6.55%`） |
| **DIS++** | **质量 (Quality)** | `--backend dis_pp --preset quality` | `1.13 / 1.79 / 3.56 ms` | **`52.9 / 94.2 / 211.9 MB`** | **`2.18 px`** | `0.851` | **`81.0`** ★ | **★ 实测综合第一（`81.0 / 100`）** — 旗舰补帧（DLSS FG `83.1`）、第一 DLSS NR（`98.7`）与 `55.8` SR |
| **CPM-LK** | **性能 (Fast)** | `--backend cpm_lk --preset fast` | `0.90 / 1.39 / 2.63 ms` | `41.2 / 73.3 / 165.0 MB` | **`2.65 px`** | `0.764` | **`71.0`** | 轻量锐利边界与大位移（`40+ px`），4K 比 NVOF HQ 快 `3.6×` |
| **CPM-LK** | **平衡 (Balanced)** | `--backend cpm_lk --preset balanced` | `0.95 / 1.46 / 2.72 ms` | `41.2 / 73.3 / 165.0 MB` | **`2.54 px`** | `0.756` | **`72.5`** | 均衡锐利边界（`4.33 px` B-EPE、`58.9%` 细前景召回）与周期抗破碎 |
| **CPM-LK** | **质量 (Quality)** | `--backend cpm_lk --preset quality` | `1.20 / 1.91 / 3.77 ms` | `53.6 / 95.3 / 214.5 MB` | **`2.43 px`** | **`0.744`** ★ | **`76.2`** | **★ Tier 1 最高精度（`0.744 px`）、FSR3 FG 第一（`94.4`）& 5/5 SDK 周期测试全胜 AMDOF HQ** |

> [!NOTE]
> GPU 耗时采用 **Pass-Sum P50**（`laminar_cli --bench --warmup 20 --iters 100` 下全部计算 Pass 的 `ms_p50` 之和），可屏蔽桌面后台抢占抖动并精准反映纯 GPU 计算开销。实验性 `cpm` 后端（`--backend cpm`）继续保留用于消融研究。

## 基准测试（RTX 5070 Ti — Laminar `v0.5.0` vs 竞品）

以下全部实测数据直接对比 **Laminar `v0.5.0`** 与 **NVIDIA OF**、**AMD OF**、**OpenCV DIS**，均在 **NVIDIA GeForce RTX 5070 Ti（16 GB，驱动 621.40）** 上基于同一数据集、真实 GPU 时间戳与五大真实生产 SDK 消费者测得。

### 高对比 1D 周期结构套件（24 用例 + 真实 5-SDK 建筑实测）

覆盖 4 类真实周期建筑结构（`stone_stairs`、`teal_louvers`、`striped_stairs`、`dam`）× 4 种运动模式（`slow`、`half_P`、`full_P`、`diag_large`，含 16 Clean + 8 TAA 抖动用例），并在 `stone_stairs__full_P`（`V = 25 px ≈ P`）上进行真实五大生产 SDK 端到端评估：

| 提供方 | Clean ROI EPE ↓ | Clean Skip% ↓ | TAA EPE ↓ | `stone_stairs` DLSS FG ↑ | `stone_stairs` XeSS FG ↑ | `stone_stairs` FSR3 FG ↑ | `stone_stairs` DLSS NR ↑ | `stone_stairs` SR TWL1 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.5.0 DIS++ 性能** | **1.98** | **9.5%** | **3.40** | — | — | — | — | — |
| **Laminar v0.5.0 DIS++ 平衡** | 3.23 | 15.0% | 4.14 | 27.4 dB | 29.3 dB | 28.6 dB | 31.7 dB | 2.71 |
| **Laminar v0.5.0 DIS++ 质量** | **2.18** | **8.3%** | 3.56 | 29.9 dB | 30.1 dB | 30.4 dB | 31.9 dB | **2.56** |
| **Laminar v0.5.0 CPM-LK 性能** | **2.65** | 12.7% | 3.59 | — | — | — | — | — |
| **Laminar v0.5.0 CPM-LK 平衡** | **2.54** | 12.2% | **3.41** | — | — | — | — | — |
| **Laminar v0.5.0 CPM-LK 质量** ★ | **2.43** | 11.4% | 3.42 | **30.3 dB** | **32.1 dB** | **34.0 dB** | **33.0 dB** | **2.48** |
| NVIDIA OF (`nvof_high_quality`) | 3.13 | 5.5% | 1.79 | 31.6 dB | 35.1 dB | 36.5 dB | 34.0 dB | 2.49 |
| AMD OF (`amdof_higher_quality`) | 0.73 | 5.7% | 1.56 | 28.7 dB | 31.4 dB | 33.0 dB | 31.5 dB | 3.37 |

### Tier 2 — 五大真实生产消费者联合评测（16 方案同口径：`v0.5.0` vs NVOF / AMDOF）

端到端评测 **DLSS FG、XeSS FG、FSR3 FG、DLSS NR（抗闪烁）与 DLSS SR**，采用 `0–100` 归一化画质分（`100` 接近解析真值 `Oracle GT`，`0` 接近最差 / 零运动基线）。**全部 6 档 `v0.5.0` 预设（`67.3 – 81.0`）包揽所有真实光流方案前 6 名**，全面领先全部 NVOF / AMDOF 档位：

| 家族 | 提供方 | DLSS FG | XeSS FG | FSR3 FG | FG 均分 | DLSS NR | DLSS SR | **综合均分** | 1080p ms | 1440p ms | 4K ms | 1440p 显存 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 解析真值 | `oracle_gt` *（理论上限参考）* | 57.0 | 81.6 | 88.0 | 75.5 | 96.0 | 99.0 | **84.3** | — | — | — | — |
| **Laminar v0.5.0 (DIS++)** | **`laminar_v050_dis_pp_quality`** ★ | **83.1** | **74.7** | **93.0** | **83.6** | **98.7** | **55.8** | **81.0** | **1.13** | **1.79** | **3.56** | **94.2 MB** |
| **Laminar v0.5.0 (CPM-LK)** | **`laminar_v050_cpm_lk_quality`** | **74.6** | 69.2 | **94.4** | **79.4** | 92.8 | **49.9** | **76.2** | 1.20 | 1.91 | 3.77 | 95.3 MB |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_balanced` | 64.3 | **75.7** | 92.6 | 77.5 | 91.0 | 39.1 | **72.5** | 0.95 | 1.46 | 2.72 | 73.3 MB |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_fast` | 57.4 | **75.2** | 92.0 | 74.9 | 91.5 | 39.0 | **71.0** | 0.90 | 1.39 | 2.63 | 73.3 MB |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_balanced` | 54.5 | 71.6 | 92.3 | 72.8 | 86.5 | 43.5 | **69.7** | 0.81 | 1.22 | 2.27 | 71.3 MB |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_fast` | 51.7 | 58.2 | 88.3 | 66.1 | **94.7** | 43.5 | **67.3** | **0.55** | **0.87** | **1.66** | 71.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *（最佳 NVOF）* | 56.1 | 53.9 | 75.0 | 61.7 | 88.8 | 34.9 | **61.7** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_highest_quality` | 55.8 | 50.8 | 77.0 | 61.2 | 83.8 | 36.9 | **60.9** | 4.21 | 7.04 | 15.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 54.6 | 63.7 | 63.7 | 60.7 | 78.0 | 37.0 | **59.4** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_quality` | 54.5 | 56.3 | 65.5 | 58.7 | 74.8 | 40.3 | **58.3** | 1.72 | 2.91 | 6.02 | 77.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_performance` | 32.1 | 48.3 | 68.2 | 49.5 | 64.5 | 34.8 | **49.5** | 0.79 | 1.18 | 2.43 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *（最佳 AMDOF）* | 29.1 | 58.8 | 68.1 | 52.0 | 54.7 | 20.1 | **46.1** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 69.3 | 58.1 | 52.7 | 60.0 | 28.6 | 7.1 | **43.1** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_performance` | 29.0 | 52.1 | 55.7 | 45.6 | 41.6 | 23.1 | **40.3** | 0.36 | 0.43 | 0.60 | 34.4 MB |
| 零运动基线 | `zero` | 69.3 | 12.7 | 20.0 | 34.0 | 8.6 | 49.2 | **32.0** | — | — | — | — |

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.5.0.png" width="960" alt="Tier 2 五大真实生产消费者帕累托对比（Laminar v0.5.0 vs NVOF / AMDOF）">
</p>

### 真实游戏 2D UI 与 3D 场景实录验证摘要（`2560×1360` 无损实录）

在 `2560×1360` 无损真实游戏 2D UI 与 3D 场景实录上直接对比 **Laminar `v0.5.0`** 与 **`NVOF High Quality`**（`DLSS NR THFA` 与 `DLSS SR` 闪烁均采用**统一共享 `nvof_high_quality` 参考流**）：

| 场景与指标（默认 `DIS++ 质量`） | **Laminar `v0.5.0`** | `NVOF HQ` | 关键表现 |
| --- | ---: | ---: | --- |
| **3D 环绕（`clip2b`）零值空洞 / Warp PSNR** | **2.47% / 36.14 dB** | 0.21% / 35.13 dB | Warp PSNR 高于 NVOF HQ（`+1.01 dB`）；`CPM-LK 质量` 空洞低至 `1.59%` |
| **3D 环绕（`clip2b`）DLSS / XeSS / FSR3 FG** | **34.21 / 34.44 / 34.45 dB** | 34.43 / 34.60 / 34.47 dB | `clip2b` 齐平；`clip2` 上 `v0.5.0 DIS++ 质量` XeSS (`32.91 vs 32.76`) 与 FSR3 (`32.79 vs 32.73`) 均胜 NVOF HQ |
| **3D 环绕（`clip2b`）DLSS NR THFA / SR 闪烁*** | **+0.02 dB / 6.45** | -0.86 dB / 4.99 | DLSS NR 领先 NVOF HQ `+0.88 dB`，且 SR 锐度更高（`0.417 vs 0.359`） |
| **3D 环绕（`clip2b`）HUD 漂移 / GPU P50** | **1.40 px / 2.07 ms** | 11.47 px / 4.70 ms | **HUD 漂移低 `8.2×`**，**GPU 速度快 `2.3×`** |
| **2D UI 拖拽（`clip1b`）DLSS / XeSS / FSR3 FG** | **24.74 / 26.60 / 26.99 dB** | 25.33 / 28.45 / 28.69 dB | `CPM-LK 质量` FSR3 FG 达 `27.45 dB`，顶栏串扰 `0.00–0.02%` |
| **2D UI 拖拽（`clip1b`）HUD 漂移 / SR 锐度*** | **3.61 px / 0.542** | 6.05 px / 0.460 | **HUD 漂移低 `1.7×`**，且 SR 锐度更高（`0.542 vs 0.460`） |

*\*全部真实游戏 `DLSS NR THFA` 与 `DLSS SR` 时域闪烁 RMS 均在统一共享 `nvof_high_quality` 参考流下同口径测得。*

### Tier 1 — 多家族游戏高难压力合成套件（16 方案：`v0.5.0` vs NVOF / AMDOF / OpenCV，S0–S4）

覆盖 `S0`（亚像素与 40+ px 多速度）、`S1`（静态 HUD 防泄漏）、`S2`（静止闪烁/微抖动）、`S3`（细小前景与去遮挡）、`S4`（动画拍率、重复帧与切镜）。EPE、高难综合分、HUD%、ZM-FPR%、B-EPE 越低越好；细前景召回与 Warp PSNR 越高越好。

| 家族 | 方案 | Mean EPE ↓ | Fl-1px% ↓ | 高难综合 ↓ | S0 s40+ ↓ | S1 HUD% ↓ | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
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

*\*诚实指标说明：AMD OF 三档在 `S2_flicker_shimmer` 中均以 `100%` 比例误触发切镜检测（`scd=1`）强行清零整帧光流，而非真实抑制闪烁。Laminar `v0.5.0` 在 `S1_static_hud` 上将半透明 HUD 泄漏压低至 `6.55–11.22%`（比 NVOF `42.70%` 低 `3.8–6.5×`），且不透明 HUD 保持 `0.00%` 泄漏。*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.5.0.png" width="960" alt="Tier 1 多家族帕累托前沿对比（Laminar v0.5.0 vs NVOF / AMDOF / OpenCV）">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.5.0.png" width="960" alt="GPU 分辨率延迟与显存扩展曲线（Laminar v0.5.0 vs NVOF / AMDOF）">
</p>

## 权威输出契约（`v0.5.0`）

| 资源 | 格式 | 分辨率 | 语义约定 |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | 全分辨率 (`W × H`) | **`CurrentToPrevious`**，单位 **`SourcePixels`**（`+X` 向右，`+Y` 向下），`MVScale = (1, 1)`。满足 `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`，保证无 `NaN/Inf`。 |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2`（或 `outputFullResForward = true` 时全分辨率） | **`PreviousToCurrent`**，`SourcePixels` 单位：`Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`。 |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 元素（`[0]` 公开） | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`。 |

*调用方置信度契约*：Laminar `v0.5.0` 完整沿用 `v0.3.1` – `v0.4.1` 精简数据包契约（零破坏性 API 变更，不输出外部 `auxMaskTexture` / `auxMaskSrv`）。若下游需要置信度纹理（如 DLSS NR 的 `R8_UNORM`），调用方只需通过 RTV 在有效帧清除为 `1.0`、在首帧/重置帧清除为 `0.0`。

## 快速上手

### 0. 预编译 C-ABI SDK（推荐，零 FXC / 零 CRT 依赖）

直接从 [`v0.5.0` Release](https://github.com/SAOG0721/Laminar/releases/tag/v0.5.0) 下载 **[`laminar-sdk-v0.5.0-win64.zip`](https://github.com/SAOG0721/Laminar/releases/download/v0.5.0/laminar-sdk-v0.5.0-win64.zip)**（约 181 KB，校验见 [`SHA256SUMS.txt`](https://github.com/SAOG0721/Laminar/releases/download/v0.5.0/SHA256SUMS.txt)）：
- **`bin/laminar.dll`** + **`lib/laminar.lib`** — Windows x64 纯 C-ABI 动态库与导入库，内嵌全部 **19 个已编译 SM 5.0（`cs_5_0`）计算着色器**并采用静态 `/MT` CRT（仅依赖 `KERNEL32.dll`，无需装 FXC、无需外部 `.cso` 文件、无需匹配 MSVC CRT/STL ABI 版本，支持 C / C++ / Rust / C# / Zig 直接接入）。
- **`include/laminar/laminar_c.h`** — 自包含纯 C/C++ ABI 公共头文件（`LAMINAR_ABI_VERSION = 1`）。
- **`lib/cmake/Laminar/`** — 可重定位 CMake 配置文件，导出 `Laminar::laminar` imported target。
- **`examples/minimal_d3d11/`** — 仅依赖解压后 SDK 目录即可独立编译运行的最小 D3D11 示例（含光流精度与 D3D11 Debug Layer 自检）。

```cmake
# 配置时传入：cmake -B build -DCMAKE_PREFIX_PATH="<解压后的 laminar-sdk-v0.5.0-win64 路径>"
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
    /* 返回的 D3D11 指针由引擎持有，请勿调用 Release()。 */
}
laminar_destroy(engine);
```

本地可复现打包命令：`.\scripts\package_sdk.ps1`（生成 `dist/laminar-sdk-v0.5.0-win64.zip` 与 `dist/SHA256SUMS.txt`）。

### 1. 从源码编译构建（Windows x64）

环境要求：Visual Studio 2022（MSVC C++20）、CMake `>= 3.20`、Ninja（或 MSBuild）、Windows 10/11 SDK（含 `fxc.exe`），以及任意支持 Direct3D 11 的显卡。

```powershell
# 在 VS 2022 x64 开发者命令行（或执行 VsDevCmd.bat -arch=x64 后）运行
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

构建产物固定输出至 `build/bin/` 与 `build/lib/`：
- `build/lib/laminar.lib` — 静态库
- `build/bin/laminar_cli.exe` — 图像序列评测与纯 GPU 性能分析命令行工具
- `build/bin/laminar_tests.exe` — 51 项真实 GPU 自检单元测试

```powershell
# 运行全部 51 项真实 GPU 单元测试
.\build\bin\laminar_tests.exe
```

### 2. CLI 使用方式（`laminar_cli.exe`）

```powershell
# 模式一：评测 PNG 图像序列并导出 FlowBackward (.flo) 与可选 FlowForward
.\build\bin\laminar_cli.exe `
    --backend dis_pp --preset quality `
    --input path\to\png_frames --output path\to\out_dir `
    --dump-forward

# 模式二：纯 GPU 延迟与显存基准测试（循环内零 CPU 回读）
.\build\bin\laminar_cli.exe --bench `
    --backend cpm_lk --preset balanced `
    --width 1920 --height 1080 --warmup 20 --iters 100 `
    --output timing.json

# 查看引擎版本号
.\build\bin\laminar_cli.exe --version
```

### 3. 最小 C++ 嵌入示例（`laminar::Engine`）

完整接口见 [include/laminar/laminar_engine.h](include/laminar/laminar_engine.h) 与 [include/laminar/laminar_types.h](include/laminar/laminar_types.h)：

```cpp
#include "laminar/laminar_engine.h"

// 编译期/运行期版本常量：laminar::kVersionMajor/Minor/Patch 与 kVersionString ("0.5.0")
laminar::Config cfg{};
cfg.width                = srcWidth;
cfg.height               = srcHeight;
cfg.backend              = laminar::Backend::DisPP;    // DisPP | CpmLk | Cpm
cfg.preset               = laminar::Preset::Quality;   // Fast | Balanced | Quality
cfg.sharedOutputTextures = true;                       // 开启 NT-Handle 供 D3D12 零拷贝共享
cfg.outputFullResForward = false;                      // 需要全分辨率反向流时置 true
cfg.enableProfiling      = false;

laminar::Engine engine;
if (!engine.Initialize(d3d11Device, d3d11Context, cfg)) {
    // 查看 engine.GetLastError()
}

// 每捕获帧在调用方 D3D11 Immediate Context 上直接执行：
laminar::FrameInput in{};
in.colorSrv     = currentFrameSrv;
in.transfer     = laminar::ColorTransfer::SdrGamma;    // SdrGamma | LinearHdr | PqHdr10
in.sdrWhiteNits = 203.0f;
in.forceReset   = isCaptureInterrupted;

if (engine.Execute(in)) {
    laminar::MotionPacketView pkt = engine.GetOutputView();
    // pkt.flowBackwardTexture / flowBackwardSrv (R16G16_FLOAT, CurrentToPrevious, SourcePixels)
    // pkt.flowForwardTexture  / flowForwardSrv  (R16G16_FLOAT, PreviousToCurrent, L2 或全分辨率)
    // pkt.frameMetaBuffer     / frameMetaSrv    (单帧切镜与全局运动元数据)
    // 固定置信度（若下游需要）：在调用方用 RTV 将 R8_UNORM 清除为 1.0（首帧/重置帧 0.0）
}
```

### 4. 基准测试套件（`laminar-bench`）

```powershell
# 生成 S0-S4 合成评测集并运行多家族 Tier 1 评测与中英双语 HTML 报告
python bench/generate_datasets.py --output bench/data/mvp_synth
python bench/run_bench.py `
    --data bench/data/mvp_synth `
    --cli-path build/bin/laminar_cli.exe `
    --out bench/results/local_run `
    --with-gpu-perf
```

## 演进路线图与里程碑

| 里程碑 | 状态 | 核心进展 |
| --- | :---: | --- |
| **[v0.5.0](docs/releases/v0.5.0.md)** | **当前版本 (PASS)** | 五支柱高对比 1D 周期结构抗破碎（`ΔVRAM = +0.00 MB`，19/19 FXC `Idx=0`）：24 用例周期 EPE `1.98–3.23 px`（5/6 档胜 `NVOF HQ`），`CPM-LK 质量` 5/5 真实周期 SDK 全胜 `AMDOF HQ`；Tier 1 EPE **`0.744 px`**；Tier 2 全 6 档包揽实测前六（`DIS++ 质量` **`81.0 / 100`**、DLSS NR **`98.7 / 100`**）；**51/51 GPU 单测全过** |
| **[v0.4.1](docs/releases/v0.4.1.md)** | 已发布 | 零耗时/零显存回退补齐 `v0.4.0` 合成短板：`S1` 半透明 HUD 泄漏腰斩（`6.5–9.8%`）、`S2 <= 1.25%`，Tier 2 全 6 档 `70.0–83.8`，49/49 GPU 单测全过 |
| **[v0.4.0](docs/releases/v0.4.0.md)** | 已发布 | 根治真实游戏密集零值空洞（`3.1×–15.4×`↓）与 2D 暗色顶栏串扰（`0%`），LDS 加速 SM 5.0 着色器（全 18 组 Pass-Sum P50 提速 `4.3%–24.2%`，`idx=0` 零溢出，`DIS++ 质量` 显存再降 `-7.03/-15.82 MB`） |
| **[v0.3.1](docs/releases/v0.3.1.md)** | 已发布 | 精简运动数据包减法优化：移除外部 `auxMaskTexture` 与 `CS_SnapshotHistL0`，改为内部 `histL0[2]` 乒乓与调用方固定 `1.0` 置信度（1440p 省 `3.52–7.03 MB`、`0.000000` MV 一致性） |
| **[v0.3.0](docs/releases/v0.3.0.md)** | 已发布 | 不透明与半透明 HUD 锁定、`CPM-LK` 补帧跃升（`DLSS FG +22 分`）、全部 6 档在五大真实生产消费端全面超越所有 NVOF 与 AMDOF 档位 |
| **[v0.2.0](docs/releases/v0.2.0.md)** | 已发布 | 多尺度测地平坦区传播（`S4` 动画 EPE 下降 `44%–65%`）、Quality 档 `auxL1` 同步、跨阶段瞬态纹理复用（1440p Balanced 显存 `< 78 MB`），以及首个 Tier 2 五大真实消费者评测 |
| **[v0.1.0](docs/releases/v0.1.0.md)** | 已发布 | 首个净室 D3D11 SM 5.0 原型（`DIS++`、`CPM`、`CPM-LK`）、单帧切镜检测与 NVOF/AMDOF Tier 1 基准基线 |
| **[Magpie Experimental v0.7.2](https://github.com/SAOG0721/Magpie/releases/tag/v0.7.2-experimental)** | **已发布** | 已原生集成至全量 11 个光流消费效果器，作为 **层流 OF（Laminar OF）** 提供 2 套求解器（`DIS++` 与 `CPM-LK`）× 3 档质量（`性能 / 均衡 / 质量`） |

## 净室声明与开源许可

- **开源协议**：[Mozilla Public License Version 2.0（MPL-2.0）](LICENSE)。
- **100% 净室自研**：本仓库全部 C++ 与 HLSL 源码均基于公开算法原理独立编写，**不包含任何** NVIDIA SDK、AMD FidelityFX SDK、专有二进制文件或 GPL-3.0 代码。
- **GPLv3 兼容性**：依据 MPL-2.0 第 3.3 条，本库可合法兼容并集成至 **GPLv3** 项目（包括 [Magpie Experimental](https://github.com/SAOG0721/Magpie)），同时保留 Laminar 本体在 MPL-2.0 下的独立复用能力。
