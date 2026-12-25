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
> **轻量化置信度契约（`v0.3.1` – `v0.5.0`）**：Laminar 内部维护 `histL0[2]`（`R8G8_UNORM`）双缓冲乒乓历史，不输出外部 `AuxMaskPacket`。需要置信度纹理的下游消费者（如 DLSS NR 的 `R8_UNORM`）在调用方直接通过 RTV 清除为固定值（有效帧 `1.0`、首帧/重置帧 `0.0`），兼顾零额外显存/带宽开销与最佳实测画质（`v0.5.0 DIS++ 质量` DLSS NR 刷新纪录至 **`98.8 / 100`**，超越解析真值 `Oracle GT 96.8`，5 消费端综合均分 **`80.5 / 100`**）。

## 核心特性（`v0.5.0`）

- **100% 纯 D3D11 SM 5.0 与零显存增量**：仅使用 Windows SDK 标准 `fxc.exe`（`/T cs_5_0 /O3 /WX`，全部 **19/19 计算着色器入口 `Idx=0` 零寄存器溢出**，最大 `dcl_temps=31`）编译，仅链接 `d3d11.lib` 与 `dxgi.lib`。全 18 组档位 × 分辨率配置较 `v0.4.1` 保持 **`ΔVRAM = +0.00 MB`**。
- **五支柱高对比 1D 周期结构抗破碎根治（EPE 暴降 `60.9% – 76.7%`）**：
  - 集成 Stage 1 可分离 `[1,3,3,1]/8` 二项式抗混叠下采样、连续亚像素对称半偏移 Census + 2 阶段粗级分数抛光、零额外显存顶层 1D 条纹测地传播、有界平滑平局裁决 + 2D 角点度加权补洞，以及相位验证的 `V ≈ P` 升采样保护。
  - **24 用例周期结构基准（16 Clean + 8 TAA）**：全 6 档 Clean ROI EPE 骤降 **`60.9% – 76.7%`**（`DIS++ 性能` `6.68 → 1.98 px`、`DIS++ 平衡` `11.21 → 3.23 px`、`DIS++ 质量` `9.37 → 2.18 px`、`CPM-LK 质量` `6.52 → 2.43 px`）—— **5/6 档 `v0.5.0` 预设在 Clean 周期 EPE 上反超 `NVOF High Quality`（`3.13 px`）**。
  - **真实 5-SDK 周期建筑实测（`stone_stairs__full_P`）**：`DIS++ 质量` 三大帧生成 PSNR 暴涨 **`+14.4 .. +16.1 dB`**（`15.6/14.5/14.3 → 29.9/30.1/30.4 dB`）；`CPM-LK 质量`（FG `30.3/32.1/34.0 dB`、NR `33.0 dB`、SR TWL1 `2.48`）在 **5/5 真实生产 SDK** 上全面反超 `AMDOF Higher Quality`（且 `DLSS SR TWL1` 胜过 `NVOF HQ 2.49`）。
- **Tier 1 全 6 档刷新精度纪录 & Tier 2 全 6 档领先 NVOF / AMDOF**：
  - **Tier 1（`S0–S4`）**：全 6 档 Mean EPE 较 `v0.4.1` 再降 **`-8.9% .. -17.8%`**（`CPM-LK 质量` 刷新历史纪录 **`0.744 px`**，`DIS++ 质量` **`0.851 px`**，`S4` 动画 EPE 下降 `16% – 32%`，保持 `100.0%` 重复帧锁零与 `1.000` 单帧切镜准确率）。
  - **Tier 2（五大真实生产 SDK，28 方案同口径）**：全 6 档 `v0.5.0`（`66.8 – 80.5 / 100`）继续全面领先全部 NVOF（`50.8 – 61.8`）与 AMDOF（`41.1 – 46.7`）档位，且 **6/6 档 `DLSS NR` 全线提升**（`DIS++ 质量 = 98.8 / 100`，`CPM-LK 平衡` 综合升 `+1.3` 至 `72.2`）。*（Option B 诚实权衡：二项式抗混叠与顶层 1D 传播带来 `CPM-LK` 4K `+2.1%..+4.6%` / `DIS++` 4K `+16.7%..+20.5%` 耗时与合成赛璐珞拍率 `-0.5..-3.1` 分权衡，换取真实 3D 严重 1D 周期破碎的彻底根治。）*
- **真实游戏 `2560×1360` 2D UI & 3D 实录与 51/51 GPU 单测全过**：3D 实录零值空洞再降至 **`2.47%`**（`DIS++ 质量`）/ **`1.59%`**（`CPM-LK 质量`），3D HUD 漂移压低至 **`1.40 px`**（比 `NVOF HQ 11.47 px` 低 **`8.2×`**），2D 拖拽三大帧生成全线提升至 **`24.74 / 26.60 / 26.99 dB`**；新增水平/斜向 1D 周期条纹回归测试，**51/51 真实 GPU 单测全过**。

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

| 路线 | 档位 | CLI 参数 | 1080p / 1440p / 4K Pass-Sum P50 (RTX 5070 Ti) | 1080p / 1440p / 4K 显存 *(Δ=0)* | 周期 Clean EPE | Tier 1 EPE | Tier 2 综合 | 推荐定位 |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **DIS++** | **性能 (Fast)** | `--backend dis_pp --preset fast` | `0.55 / 0.87 / 1.66 ms` | `40.1 / 71.3 / 160.4 MB` | **`1.98 px`** | `1.303` | **`66.8`** | 极速低延迟 / 高刷或核显帧生成，Clean 周期 EPE 最佳（`-70.4%`） |
| **DIS++** | **平衡 (Balanced)** | `--backend dis_pp --preset balanced` | `0.81 / 1.22 / 2.27 ms` | `40.1 / 71.3 / 160.4 MB` | `3.23 px` | `0.868` | **`69.4`** | 轻量级帧生成与低 HUD 泄漏主力（`S1 HUD 6.55%`） |
| **DIS++** | **质量 (Quality)** | `--backend dis_pp --preset quality` | `1.13 / 1.79 / 3.56 ms` | **`52.9 / 94.2 / 211.9 MB`** | **`2.18 px`** | `0.851` | **`80.5`** ★ | **★ `v0.5.0` 综合第一（`80.5 / 100`）** — 旗舰补帧、纪录级 DLSS NR（`98.8`）、`55.8` SR 与 `-76.7%` 周期 EPE |
| **CPM-LK** | **性能 (Fast)** | `--backend cpm_lk --preset fast` | `0.90 / 1.39 / 2.63 ms` | `41.2 / 73.3 / 165.0 MB` | **`2.65 px`** | `0.764` | **`70.7`** | 轻量锐利边界、大位移（`40+ px`）与 4K 极低增量（`+2.1%`） |
| **CPM-LK** | **平衡 (Balanced)** | `--backend cpm_lk --preset balanced` | `0.95 / 1.46 / 2.72 ms` | `41.2 / 73.3 / 165.0 MB` | **`2.54 px`** | `0.756` | **`72.2`** | 均衡锐利边缘与周期抗破碎（Tier 2 较 v0.4.1 `+1.3`） |
| **CPM-LK** | **质量 (Quality)** | `--backend cpm_lk --preset quality` | `1.20 / 1.91 / 3.77 ms` | `53.6 / 95.3 / 214.5 MB` | **`2.43 px`** | **`0.744`** ★ | **`75.8`** | **★ Tier 1 最高精度（`0.744 px`）& 5/5 SDK 周期测试全胜 AMDOF HQ** |

> [!NOTE]
> GPU 耗时采用 **Pass-Sum P50**（`laminar_cli --bench --warmup 20 --iters 100` 下全部计算 Pass 的 `ms_p50` 之和，与冻结 `v0.4.1` 三轮交替背靠背实测），可屏蔽桌面后台抢占抖动并精准反映纯 GPU 计算开销。实验性 `cpm` 后端（`--backend cpm`）继续保留用于消融研究。

## 基准测试（RTX 5070 Ti）

以下全部实测数据均在 **NVIDIA GeForce RTX 5070 Ti（16 GB，驱动 621.40）** 上基于同一数据集、真实 GPU 时间戳与五大真实生产 SDK 消费者测得。

### 高对比 1D 周期结构套件（24 用例 + 真实 5-SDK 建筑实测）

覆盖 4 类真实周期建筑结构（`stone_stairs`、`teal_louvers`、`striped_stairs`、`dam`）× 4 种运动模式（`slow`、`half_P`、`full_P`、`diag_large`，含 16 Clean + 8 TAA 抖动用例），并在 `stone_stairs__full_P`（`V = 25 px ≈ P`）上进行真实五大生产 SDK 端到端评估：

| 提供方（`v0.4.1 → v0.5.0`） | Clean ROI EPE ↓ | Clean Skip% ↓ | TAA EPE ↓ | `stone_stairs` DLSS FG ↑ | `stone_stairs` XeSS FG ↑ | `stone_stairs` FSR3 FG ↑ | `stone_stairs` DLSS NR ↑ | `stone_stairs` SR TWL1 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.5.0 DIS++ 性能** | `6.68 →` **1.98** | `23.0 →` **9.5%** | `8.26 →` **3.40** | — | — | — | — | — |
| **Laminar v0.5.0 DIS++ 平衡** | `11.21 →` **3.23** | `33.9 →` **15.0%** | `12.46 →` **4.14** | `14.1 →` **27.4 dB** | `14.0 →` **29.3 dB** | `13.5 →` **28.6 dB** | `30.7 →` **31.7 dB** | `3.40 →` **2.71** |
| **Laminar v0.5.0 DIS++ 质量** | `9.37 →` **2.18** | `25.6 →` **8.3%** | `11.20 →` **3.56** | `15.6 →` **29.9 dB** | `14.5 →` **30.1 dB** | `14.3 →` **30.4 dB** | `31.6 →` **31.9 dB** | `3.39 →` **2.56** |
| **Laminar v0.5.0 CPM-LK 性能** | `7.21 →` **2.65** | `27.3 →` **12.7%** | `8.07 →` **3.59** | — | — | — | — | — |
| **Laminar v0.5.0 CPM-LK 平衡** | `6.49 →` **2.54** | `25.2 →` **12.2%** | `7.67 →` **3.41** | — | — | — | — | — |
| **Laminar v0.5.0 CPM-LK 质量** ★ | `6.52 →` **2.43** | `25.5 →` **11.4%** | `7.82 →` **3.42** | `26.9 →` **30.3 dB** | `25.2 →` **32.1 dB** | `24.6 →` **34.0 dB** | `31.1 →` **33.0 dB** | `2.73 →` **2.48** |
| NVIDIA OF (`nvof_high_quality`) | 3.13 | 5.5% | 1.79 | 31.6 dB | 35.1 dB | 36.5 dB | 34.0 dB | 2.49 |
| AMD OF (`amdof_higher_quality`) | 0.73 | 5.7% | 1.56 | 28.7 dB | 31.4 dB | 33.0 dB | 31.5 dB | 3.37 |

### Tier 2 — 五大真实生产消费者联合评测（28 方案同口径总表）

端到端评测 **DLSS FG、XeSS FG、FSR3 FG、DLSS NR（抗闪烁）与 DLSS SR**，采用 `0–100` 归一化画质分（`100` 接近解析真值 `Oracle GT`，`0` 接近最差 / 零运动基线）。**全部 6 档 `v0.5.0` 预设（`66.8 – 80.5`）均全面超越所有 NVOF / AMDOF 档位**，且全 6 档 `DLSS NR` 提升（`DIS++ 质量 = 98.8 / 100` 登顶第一）：

| 家族 | 提供方 | DLSS FG | XeSS FG | FSR3 FG | FG 均分 | DLSS NR | DLSS SR | **综合均分** | 1080p ms | 1440p ms | 4K ms | 1440p 显存 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 解析真值 | `oracle_gt` *（理论上限参考）* | 58.2 | 81.6 | 85.0 | 74.9 | 96.8 | 99.0 | **84.1** | — | — | — | — |
| **Laminar v0.5.0 (DIS++)** | **`laminar_v050_dis_pp_quality`** ★ | **83.5** | **74.7** | **89.7** | **82.6** | **98.8** | **55.8** | **80.5** | **1.13** | **1.79** | **3.56** | **94.2 MB** |
| **Laminar v0.5.0 (CPM-LK)** | **`laminar_v050_cpm_lk_quality`** | **75.3** | 69.2 | **91.0** | **78.5** | 93.8 | **49.9** | **75.8** | 1.20 | 1.91 | 3.77 | 95.3 MB |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_balanced` | 65.3 | **75.7** | 89.2 | 76.7 | 92.0 | 39.1 | **72.2** | 0.95 | 1.46 | 2.72 | 73.3 MB |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_fast` | 58.5 | **75.2** | 88.7 | 74.1 | 92.2 | 39.0 | **70.7** | 0.90 | 1.39 | 2.63 | 73.3 MB |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_balanced` | 55.8 | 71.6 | 89.0 | 72.1 | 87.3 | 43.5 | **69.4** | 0.81 | 1.22 | 2.27 | 71.3 MB |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_fast` | 52.5 | 58.2 | 85.1 | 65.3 | **94.7** | 43.5 | **66.8** | **0.55** | **0.87** | **1.66** | 71.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *（最佳 NVOF）* | 56.3 | 53.9 | 72.7 | 61.0 | 91.1 | 34.9 | **61.8** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 55.1 | 63.7 | 62.0 | 60.3 | 83.4 | 37.0 | **60.2** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *（最佳 AMDOF）* | 30.5 | 58.8 | 65.9 | 51.7 | 58.2 | 20.1 | **46.7** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 70.0 | 58.1 | 51.2 | 59.8 | 35.0 | 7.1 | **44.3** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| 零运动基线 | `zero` | 69.9 | 12.7 | 18.6 | 33.7 | 11.6 | 49.2 | **32.4** | — | — | — | — |

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.5.0.png" width="960" alt="Tier 2 五大真实生产消费者帕累托对比（v0.1 至 v0.5.0）">
</p>

### 真实游戏 2D UI 与 3D 场景实录验证摘要（`2560×1360` 无损实录）

在 `2560×1360` 无损真实游戏 2D UI 与 3D 场景实录上与 `v0.4.1` 及 `NVOF High Quality` 同口径对比（`DLSS NR THFA` 与 `DLSS SR` 闪烁均采用**统一共享 `nvof_high_quality` 参考流**）：

| 场景与指标（默认 `DIS++ 质量`） | `v0.4.1` | **`v0.5.0`** | `NVOF HQ` | 关键收益 |
| --- | ---: | ---: | ---: | --- |
| **3D 环绕（`clip2b`）零值空洞 / Warp PSNR** | 2.71% / 36.13 dB | **2.47% / 36.14 dB** | 0.21% / 35.13 dB | 3D 空洞再降（`CPM-LK 质量` `1.89% → 1.59%`），Warp PSNR 高于 NVOF HQ |
| **3D 环绕（`clip2b`）DLSS / XeSS / FSR3 FG** | 34.48 / 34.83 / 34.84 dB | **34.21 / 34.44 / 34.45 dB** | 34.43 / 34.60 / 34.47 dB | `clip2` 上 `v0.5.0 DIS++ 质量` XeSS (`32.91 vs 32.76`) 与 FSR3 (`32.79 vs 32.73`) 均胜 NVOF HQ |
| **3D 环绕（`clip2b`）DLSS NR THFA / SR 闪烁*** | +0.01 dB / 6.51 | **+0.02 dB / 6.45** | -0.86 dB / 4.99 | DLSS NR 领先 NVOF HQ `+0.88 dB`；SR 闪烁再降（`6.51 → 6.45`）且锐度更高（`0.417 vs 0.359`） |
| **3D 环绕（`clip2b`）HUD 漂移 / GPU P50** | 1.70 px / 1.88 ms | **1.40 px / 2.07 ms** | 11.47 px / 4.70 ms | **HUD 漂移低 `8.2×`**，**GPU 速度快 `2.3×`** |
| **2D UI 拖拽（`clip1b`）DLSS / XeSS / FSR3 FG** | 24.47 / 26.12 / 26.27 dB | **24.74 / 26.60 / 26.99 dB** | 25.33 / 28.45 / 28.69 dB | **三大帧生成全面提升（`+0.27 .. +0.72 dB`）**；`CPM-LK 质量` FSR3 FG 达 `27.45 dB` |
| **2D UI 拖拽（`clip1b`）DLSS NR / SR / HUD*** | -1.07 dB / 7.83 / 3.30 px | **-0.72 dB / 7.55 / 3.61 px** | +3.24 dB / 4.60 / 6.05 px | NR 提升 `+0.35 dB`、SR 闪烁降 `-0.28 RMS`；HUD 漂移低 `1.7×` 且锐度更高（`0.542 vs 0.460`） |

*\*全部真实游戏 `DLSS NR THFA` 与 `DLSS SR` 时域闪烁 RMS 均在统一共享 `nvof_high_quality` 参考流下同口径测得。*

### Tier 1 — 多家族游戏高难压力合成套件（35 方案，S0–S4）

覆盖 `S0`（亚像素与 40+ px 多速度）、`S1`（静态 HUD 防泄漏）、`S2`（静止闪烁/微抖动）、`S3`（细小前景与去遮挡）、`S4`（动画拍率、重复帧与切镜）。EPE、高难综合分、HUD%、ZM-FPR%、B-EPE 越低越好；细前景召回与 Warp PSNR 越高越好。

| 家族 | 方案 | Mean EPE ↓ | Fl-1px% ↓ | 高难综合 ↓ | S0 s40+ ↓ | S1 HUD% ↓ | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_fast` ★ ✦ | 1.303 | 14.36 | 0.511 | 3.93 | 11.22 | **0.98** | 8.87 | 21.2 | 37.37 | **0.547** |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_balanced` ★ ✦ | 0.868 | 13.74 | 0.406 | 2.29 | **6.55** | 1.03 | 7.19 | 21.9 | 36.20 | 0.807 |
| **Laminar v0.5.0 (DIS++)** | `laminar_v050_dis_pp_quality` | 0.851 | 9.07 | 0.383 | 1.48 | 8.30 | 1.30 | 6.69 | 28.8 | 39.99 | 1.128 |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_fast` ★ | 0.764 | 11.00 | 0.293 | 1.15 | 11.13 | 1.13 | 4.41 | 58.3 | 38.37 | 0.902 |
| **Laminar v0.5.0 (CPM-LK)** | `laminar_v050_cpm_lk_balanced` ★ | 0.756 | 10.95 | 0.285 | 1.17 | 10.43 | 1.17 | **4.33** | **58.9** | 38.52 | 0.949 |
| **Laminar v0.5.0 (CPM-LK)** | **`laminar_v050_cpm_lk_quality`** ★ | **0.744** | **8.67** | **0.276** | **0.76** | 9.51 | 1.26 | 4.52 | 58.2 | **40.41** | 1.203 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 1.371 | 13.73 | 1.668 | 1.82 | 61.13 | 90.59 | 13.03 | 21.3 | 29.22 | 1.005 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` | 1.251 | 11.70 | 1.361 | 1.46 | 42.70 | 74.85 | 11.85 | 22.6 | 31.12 | 2.638 |
| AMD OF (Magpie 0.7.2) | `amdof_performance` ★ ✦ | 2.212 | 23.49 | 1.574 | 25.86 | 66.35 | 0.00 ⚠️* | 16.30 | 0.0 | 27.93 | 0.359 |
| AMD OF (Magpie 0.7.2) | `amdof_quality` | 2.073 | 18.62 | 1.478 | 23.48 | 60.90 | 0.00 ⚠️* | 16.07 | 0.0 | 29.59 | 0.537 |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 1.429 | 12.81 | 1.809 | 35.78 | 71.56 | 0.00 ⚠️* | 16.04 | 0.0 | 25.65 | 1.141 |
| OpenCV DIS (CPU) | `opencv_dis_medium` | 1.548 | 13.27 | 2.338 | 42.44 | 47.87 | 70.88 | 16.95 | 0.0 | 32.98 | — |

*\*诚实指标说明：AMD OF 三档在 `S2_flicker_shimmer` 中均以 `100%` 比例误触发切镜检测（`scd=1`）强行清零整帧光流，而非真实抑制闪烁。Laminar `v0.5.0` 在 `S1_static_hud` 上将半透明 HUD 泄漏压低至 `6.55–11.22%`（比 NVOF `42.70%` 低 `3.8–6.5×`），且不透明 HUD 保持 `0.00%` 泄漏。*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.5.0.png" width="960" alt="Tier 1 多家族帕累托前沿对比（v0.1 至 v0.5.0）">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.5.0.png" width="960" alt="GPU 分辨率延迟与显存扩展曲线（v0.1 至 v0.5.0）">
</p>

## 权威输出契约（`v0.5.0`）

| 资源 | 格式 | 分辨率 | 语义约定 |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | 全分辨率 (`W × H`) | **`CurrentToPrevious`**，单位 **`SourcePixels`**（`+X` 向右，`+Y` 向下），`MVScale = (1, 1)`。满足 `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`，保证无 `NaN/Inf`。 |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2`（或 `outputFullResForward = true` 时全分辨率） | **`PreviousToCurrent`**，`SourcePixels` 单位：`Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`。 |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 元素（`[0]` 公开） | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`。 |

*调用方置信度契约*：Laminar `v0.5.0` 完整沿用 `v0.3.1` – `v0.4.1` 精简数据包契约（零破坏性 API 变更，不输出外部 `auxMaskTexture` / `auxMaskSrv`）。若下游需要置信度纹理（如 DLSS NR 的 `R8_UNORM`），调用方只需通过 RTV 在有效帧清除为 `1.0`、在首帧/重置帧清除为 `0.0`。

## 快速上手

### 1. 编译构建（Windows x64）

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
| **[v0.5.0](docs/releases/v0.5.0.md)** | **当前版本 (PASS)** | 五支柱高对比 1D 周期结构抗破碎（Option B，`ΔVRAM = +0.00 MB`，19/19 FXC `Idx=0`）：24 用例周期 EPE 骤降 `60.9%–76.7%`（5/6 档反超 `NVOF HQ`），`stone_stairs` `DIS++ 质量` FG 暴涨 `+14.4..+16.1 dB`、`CPM-LK 质量` 5/5 真实 SDK 全胜 `AMDOF HQ`；Tier 1 全 6 档刷新精度纪录（`0.744 px`）；Tier 2 全 6 档超越 NVOF/AMDOF 且 `DIS++ 质量` DLSS NR 创纪录 **`98.8 / 100`**；**51/51 GPU 单测全过** |
| **[v0.4.1](docs/releases/v0.4.1.md)** | 已发布 | 零耗时/零显存回退补齐 `v0.4.0` 合成短板：`S1` 半透明 HUD 泄漏腰斩（`6.5–9.8%`）、`S2 <= 1.25%`，Tier 2 全 6 档 `70.0–83.8`，49/49 GPU 单测全过 |
| **[v0.4.0](docs/releases/v0.4.0.md)** | 已发布 | 根治真实游戏密集零值空洞（`3.1×–15.4×`↓）与 2D 暗色顶栏串扰（`0%`），LDS 加速 SM 5.0 着色器（全 18 组 Pass-Sum P50 提速 `4.3%–24.2%`，`idx=0` 零溢出，`DIS++ 质量` 显存再降 `-7.03/-15.82 MB`） |
| **[v0.3.1](docs/releases/v0.3.1.md)** | 已发布 | 精简运动数据包减法优化：移除外部 `auxMaskTexture` 与 `CS_SnapshotHistL0`，改为内部 `histL0[2]` 乒乓与调用方固定 `1.0` 置信度（1440p 省 `3.52–7.03 MB`、`0.000000` MV 一致性） |
| **[v0.3.0](docs/releases/v0.3.0.md)** | 已发布 | 不透明与半透明 HUD 锁定、`CPM-LK` 补帧跃升（`DLSS FG +22 分`）、全部 6 档在五大真实生产消费端全面超越所有 NVOF 与 AMDOF 档位 |
| **[v0.2.0](docs/releases/v0.2.0.md)** | 已发布 | 多尺度测地平坦区传播（`S4` 动画 EPE 下降 `44%–65%`）、Quality 档 `auxL1` 同步、跨阶段瞬态纹理复用（1440p Balanced 显存 `< 78 MB`），以及首个 Tier 2 五大真实消费者评测 |
| **[v0.1.0](docs/releases/v0.1.0.md)** | 已发布 | 首个净室 D3D11 SM 5.0 原型（`DIS++`、`CPM`、`CPM-LK`）、单帧切镜检测与 NVOF/AMDOF Tier 1 基准基线 |
| **Magpie `0.7.2-beta3`** | 下一阶段 | 零破坏性无缝集成至 [Magpie Experimental（大力喜鹊）](https://github.com/SAOG0721/Magpie) 作为 **层流 OF（Laminar）** 6 档选项 |

## 净室声明与开源许可

- **开源协议**：[Mozilla Public License Version 2.0（MPL-2.0）](LICENSE)。
- **100% 净室自研**：本仓库全部 C++ 与 HLSL 源码均基于公开算法原理独立编写，**不包含任何** NVIDIA SDK、AMD FidelityFX SDK、专有二进制文件或 GPL-3.0 代码。
- **GPLv3 兼容性**：依据 MPL-2.0 第 3.3 条，本库可合法兼容并集成至 **GPLv3** 项目（包括 [Magpie Experimental](https://github.com/SAOG0721/Magpie)），同时保留 Laminar 本体在 MPL-2.0 下的独立复用能力。
