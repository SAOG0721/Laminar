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

**Project Laminar（层流光流，`v0.4.1`）** 是一款独立、净室自研、采用 **MPL-2.0** 协议的跨厂商实时光流库，完全基于标准 **Direct3D 11 Shader Model 5.0 计算着色器（`cs_5_0`）** 实现。专为实时帧生成（Frame Generation）、时域超分辨率与神经抗闪烁滤镜（如 [Magpie Experimental（大力喜鹊）](https://github.com/SAOG0721/Magpie)）设计，可在 **NVIDIA、AMD、Intel** 全平台显卡上运行，**零 D3D12 跨 API 往返**、**零专有驱动 DLL 依赖**、**零厂商私有扩展**。

单次 D3D11 调度即可输出轻量化 **精简运动数据包（Lean Motion Packet，与 `v0.3.1` / `v0.4.0` 100% 无缝接口兼容）**：
- **`FlowBackward`**（`R16G16_FLOAT`，全分辨率，`CurrentToPrevious`，`SourcePixels` 单位，`MVScale = (1, 1)`）
- **`FlowForward`**（`R16G16_FLOAT`，`PreviousToCurrent`，原生 `L2` 或可选全分辨率）
- **`FrameMetaBuffer`**（单帧瞬时切镜标志与评分、全局运动估计与闪烁基底）

> [!NOTE]
> **轻量化置信度契约（`v0.3.1` – `v0.4.1`）**：Laminar 内部维护 `histL0[2]`（`R8G8_UNORM`）双缓冲乒乓历史，不输出外部 `AuxMaskPacket`。需要置信度纹理的下游消费者（如 DLSS NR 的 `R8_UNORM`）在调用方直接通过 RTV 清除为固定值（有效帧 `1.0`、首帧/重置帧 `0.0`），兼顾最低显存/带宽开销与最佳实测画质（`DIS++ 质量` DLSS NR 达 **`97.9 / 100`**，5 消费端综合均分再创新高 **`83.8 / 100`**，距解析真值 `Oracle GT = 84.4` 仅 0.6 分）。

## 核心特性（`v0.4.1`）

- **100% 纯 D3D11 SM 5.0 与零外部依赖**：仅使用 Windows SDK 标准 `fxc.exe`（`/T cs_5_0 /O3 /WX`，全部着色器 **`idx=0` 零寄存器溢出**，`CS_UpsamplePack` 稳定 `dcl_temps=29`）编译，仅链接 `d3d11.lib` 与 `dxgi.lib`。嵌入 D3D11 宿主时彻底消除 `D3D11 ↔ D3D12` 围栏与 `Flush()` 往返开销。
- **`v0.4.1` 补齐全部 `v0.4.0` 权衡短板且零耗时/零显存回退**：
  - **Tier 2（五大真实生产 SDK，22 方案同口径）**：**全部 6 档预设综合均分均跨过 `70.0`（`70.0 – 83.8 / 100`）**，全 6 档严格超越 `v0.4.0` 及全部参测 NVOF（`51.0 – 62.0`）与 AMDOF（`41.3 – 46.9`）档位。`DIS++ 质量` 刷新纪录至 **`83.8 / 100`**（实时 `#1`，`Oracle GT = 84.4`，`DLSS SR = 57.2`），`CPM-LK 质量` 达 **`78.3 / 100`**（`#2`），`DIS++ 平衡` `DLSS SR` 大幅回升 **`28.8 → 44.2`（`+15.4` 分）**、综合跃升至 **`72.4 / 100`**。
  - **Tier 1（`S0–S4`）**：半透明静态 HUD 泄漏全 6 档腰斩（**`13.4–20.7% → 6.5–9.8%`**，稳态 `f2..f7` 仅 **`4.0–7.0%`**）；消除平衡档 L2 周期混叠闪烁（`S2 ZM-FPR` **`2.79–2.96% → 1.00–1.03%`**，全 6 档 `<= 1.25%`）；全 6 档游戏高难压力综合分再降 `-0.05 .. -0.11`（`CPM-LK 质量 = 0.259`），同时保持 `v0.4.0` 级 GPU 耗时（`-0.7% .. +1.6%`）与 **`0 MB` 显存变化**。
- **真实游戏 2D UI 与 3D 场景实录根治成果完整保持**：在无损 `2560×1360` 真实游戏 2D UI 与 3D 场景实录上，完整保持 3D 运动区零值空洞 **6.1× – 9.5×** 降幅（3D `DIS++ 质量` `16.48% → 2.71%`，`CPM-LK 质量` `18.03% → 1.89%`）、2D 顶部暗色静态栏 **`0.000%`** 零串扰（`CPM-LK 质量` 自 `0.340%` 降至 `0.004%`），并进一步压低 2D HUD 漂移（`3.82 → 3.30 px`）。在 3D 实录（`clip2b`）上，`v0.4.1 DIS++ 质量` 于 **4/5 个真实消费端反超 `NVOF High Quality`**（三大帧生成 SDK + `DLSS NR THFA`），且 `DLSS SR` 清晰度更高（`0.416 vs 0.359`）、HUD 漂移低 **`6.7×`**（`1.70 vs 11.47 px`）、GPU 速度快 **`2.6×`**（`1.88 vs 4.85 ms`）。
- **专为真实游戏与影视打造**：原生支持 SDR Gamma、线性 scRGB FP16（按 `sdrWhiteNits` 归一化）与 PQ HDR10；动画重复帧 `100.0%` 锁零；单帧切镜准确率 `1.000`；**49/49 项真实 GPU 单元测试 100% 通过**（新增 1D 静态 HUD 边界防泄漏 & 平衡档 6px 棋盘格 Halton 闪烁 2 项回归单测）。

## 架构概览

Laminar 采用共享前后端管线搭配**两条生产求解路线**（共 6 档预设，另保留实验性 `cpm` 路线）：

```mermaid
flowchart LR
    A["输入画面<br/>SDR / scRGB HDR / PQ"] --> B["Stage 1: 特征金字塔与切镜<br/>YCoCg + 边缘 + 32-bit 三元 Census<br/>L0..L4(L5) 抗混叠金字塔 + LDS 单帧 SCD"]
    B --> C1["路线 A: DIS++<br/>粗级 Census 种子 + LDS 逆组合 Gauss-Newton<br/>+ 测地保边平坦传播 + 前反向一致性"]
    B --> C2["路线 B: CPM-LK<br/>CDDC 星形种子 + 去重分窗 PatchMatch/JFA<br/>+ 测地保边平坦传播 + 逆组合 LK 精修"]
    C1 --> D["Stage 6: 3x3 LDS 自引导凸组合升采样与打包<br/>L0 亚像素抛光 + 1D 静态边界与抗混叠 histL0 锁定"]
    C2 --> D
    D --> E["精简运动数据包 (Lean Motion Packet)<br/>FlowBackward · FlowForward<br/>FrameMetaBuffer"]
```

### 双路线 6 档预设选型指南（`v0.4.1`）

| 路线 | 档位 | CLI 参数 | 1080p / 1440p / 4K Pass-Sum P50 (RTX 5070 Ti) | 1080p / 1440p / 4K 显存 | Tier 2 综合 | 推荐定位 |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **DIS++** | **性能 (Fast)** | `--backend dis_pp --preset fast` | `0.45 / 0.76 / 1.57 ms` | `40.1 / 71.3 / 160.4 MB` | **`70.0`** | 极速低延迟 / 高刷或核显帧生成首选 |
| **DIS++** | **平衡 (Balanced)** | `--backend dis_pp --preset balanced` | `0.61 / 1.02 / 2.06 ms` | `40.1 / 71.3 / 160.4 MB` | **`72.4`** | 轻量级帧生成与时域超分甜点档（`DLSS SR 44.2`，`S1 HUD 6.5%`） |
| **DIS++** | **质量 (Quality)** | `--backend dis_pp --preset quality` | `0.92 / 1.54 / 3.35 ms` | **`52.9 / 94.2 / 211.9 MB`** | **`83.8`** ★ | **★ 五大真实消费端综合第一（`83.8 / 100`）** — 旗舰补帧、DLSS NR（`97.9`）与 DLSS SR（`57.2`）全能首选 |
| **CPM-LK** | **性能 (Fast)** | `--backend cpm_lk --preset fast` | `0.84 / 1.36 / 2.71 ms` | `41.2 / 73.4 / 165.0 MB` | **`71.4`** | 轻量级锐利边界与大位移（`40+ px`）高速追踪 |
| **CPM-LK** | **平衡 (Balanced)** | `--backend cpm_lk --preset balanced` | `0.87 / 1.41 / 2.85 ms` | `41.2 / 73.4 / 165.0 MB` | **`71.2`** | 均衡锐利边缘、细前景与抗闪烁主力档 |
| **CPM-LK** | **质量 (Quality)** | `--backend cpm_lk --preset quality` | `1.10 / 1.81 / 3.90 ms` | `53.6 / 95.3 / 214.5 MB` | **`78.3`** | **★ Tier 1 最高精度（`0.831 px` EPE，`0.259` 压力分）与 Tier 2 第二（`78.3 / 100`）** — 极致细前景场景 |

> [!NOTE]
> GPU 耗时采用 **Pass-Sum P50**（`laminar_cli --bench --warmup 20 --iters 100` 下全部计算 Pass 的 `ms_p50` 之和，与冻结 `v0.4.0` 三轮交替背靠背实测），可屏蔽桌面后台抢占抖动并精准反映纯 GPU 计算开销。实验性 `cpm` 后端（`--backend cpm`）继续保留用于消融研究。

## 基准测试（RTX 5070 Ti）

以下全部实测数据均在 **NVIDIA GeForce RTX 5070 Ti（16 GB，驱动 621.40）** 上基于同一数据集、真实 GPU 时间戳与五大真实生产 SDK 消费者测得。

### Tier 2 — 五大真实生产消费者联合评测（22 方案同口径总表）

端到端评测 **DLSS FG、XeSS FG、FSR3 FG、DLSS NR（抗闪烁）与 DLSS SR**，采用 `0–100` 归一化画质分（`100` 接近解析真值 `Oracle GT`，`0` 接近最差 / 零运动基线）。**全部 6 档 `v0.4.1` 预设均站上 `70.0+`（`70.0 – 83.8`）**，全 6 档超越 `v0.4.0` 及全部 NVOF / AMDOF 档位：

| 家族 | 提供方 | DLSS FG | XeSS FG | FSR3 FG | FG 均分 | DLSS NR | DLSS SR | **综合均分** | 1080p ms | 1440p ms | 4K ms | 1440p 显存 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 解析真值 | `oracle_gt` *（理论上限参考）* | 58.2 | 81.6 | 85.0 | 74.9 | 98.1 | 99.0 | **84.4** | — | — | — | — |
| **Laminar v0.4.1 (DIS++)** | **`laminar_v041_dis_pp_quality`** ★ | **91.5** | **79.2** | **93.4** | **88.1** | **97.9** | **57.2** | **83.8** | **0.92** | **1.54** | **3.35** | **94.2 MB** |
| **Laminar v0.4.1 (CPM-LK)** | **`laminar_v041_cpm_lk_quality`** | **78.5** | **76.7** | 92.9 | **82.7** | 94.3 | 49.0 | **78.3** | 1.10 | 1.81 | 3.90 | 95.3 MB |
| **Laminar v0.4.1 (DIS++)** | `laminar_v041_dis_pp_balanced` | 69.8 | 69.8 | 90.8 | 76.8 | 87.2 | **44.2** | **72.4** | 0.61 | 1.02 | 2.06 | 71.3 MB |
| **Laminar v0.4.1 (CPM-LK)** | `laminar_v041_cpm_lk_fast` | 63.8 | 70.5 | 89.7 | 74.7 | 90.3 | 42.8 | **71.4** | 0.84 | 1.36 | 2.71 | 73.4 MB |
| **Laminar v0.4.1 (CPM-LK)** | `laminar_v041_cpm_lk_balanced` | 62.0 | 70.4 | 90.7 | 74.4 | 90.2 | 42.5 | **71.2** | 0.87 | 1.41 | 2.85 | 73.4 MB |
| **Laminar v0.4.1 (DIS++)** | `laminar_v041_dis_pp_fast` | 66.7 | 59.5 | 86.0 | 70.7 | 94.7 | 42.9 | **70.0** | **0.45** | **0.76** | **1.57** | 71.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *（最佳 NVOF）* | 56.3 | 53.9 | 72.7 | 61.0 | 92.3 | 34.9 | **62.0** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 55.1 | 63.7 | 62.0 | 60.3 | 84.5 | 37.0 | **60.5** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *（最佳 AMDOF）* | 30.5 | 58.8 | 65.9 | 51.7 | 59.1 | 20.1 | **46.9** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 70.0 | 58.1 | 51.2 | 59.8 | 35.5 | 7.1 | **44.4** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| 零运动基线 | `zero` | 69.9 | 12.7 | 18.6 | 33.7 | 12.0 | 49.2 | **32.5** | — | — | — | — |

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.4.1.png" width="960" alt="Tier 2 五大真实生产消费者帕累托对比（v0.1 至 v0.4.1）">
</p>

### 真实游戏 2D UI 与 3D 场景实录验证摘要（`2560×1360` 无损实录）

在 `2560×1360` 无损真实游戏 2D UI 与 3D 场景实录上与 `v0.3.1`、`v0.4.0` 及 `NVOF High Quality` 同口径对比（`DLSS NR THFA` 与 `DLSS SR` 闪烁均采用**统一共享 `nvof_high_quality` 参考流**）：

| 场景与指标（默认 `DIS++ 质量`） | `v0.3.1` | **`v0.4.1`** | `NVOF HQ` | 关键收益 |
| --- | ---: | ---: | ---: | --- |
| **3D 环绕（`clip2b`）零值空洞 / `CC≤16`** | 16.48% / 35,384 | **2.71% / 11,697** | 0.21% / 498 | 零值空洞降 **6.1×**（`CPM-LK 质量` `18.03% → 1.89%`，**9.5×**↓） |
| **3D 环绕（`clip2b`）DLSS / XeSS / FSR3 FG** | 33.94 / 34.86 / 34.85 dB | **34.48 / 34.83 / 34.84 dB** | 34.43 / 34.60 / 34.47 dB | **三大帧生成 SDK 全面反超 NVOF HQ** |
| **3D 环绕（`clip2b`）DLSS NR THFA / SR 闪烁*** | -0.01 dB / 6.54 | **+0.01 dB / 6.51** | -0.86 dB / 4.99 | **5 消费端胜 4 端**；SR 闪烁同步改善（`6.54 → 6.51`）且清晰度更高（`0.416 vs 0.359`） |
| **3D 环绕（`clip2b`）HUD 漂移 / GPU P50** | 0.80 px / 2.10 ms | **1.70 px / 1.88 ms** | 11.47 px / 4.85 ms | **HUD 漂移低 `6.7×`**，**GPU 速度快 `2.6×`** |
| **2D UI 拖拽（`clip1b`）顶栏串扰 / HUD 漂移** | 青色串扰 / 2.33 px | **0.000% / 3.30 px** | 0.000% / 6.05 px | 暗色顶栏 100% 锁零（`CPM-LK 质量` `0.340% → 0.004%`）；HUD 漂移较 `v0.4.0` 再降（`3.82 → 3.30 px`） |
| **2D UI 拖拽（`clip1b`）DLSS FG / NR THFA / SR*** | 23.08 dB / -1.03 dB / 7.66 | **24.47 dB / -1.07 dB / 7.83** | 25.33 dB / +3.24 dB / 4.60 | `DLSS FG +1.39 dB`；SR 保留更高清晰度（`0.546 vs 0.460`） |

*\*全部真实游戏 `DLSS NR THFA` 与 `DLSS SR` 时域闪烁 RMS 均在统一共享 `nvof_high_quality` 参考流下同口径测得（`v0.4.1` 与 `v0.4.0` 五端消费画质偏差 `<= 0.05 dB / <= 0.004 RMS`，且 2D HUD 漂移进一步降低）。*

### Tier 1 — 多家族游戏高难压力合成套件（29 方案，S0–S4）

覆盖 `S0`（亚像素与 40+ px 多速度）、`S1`（静态 HUD 防泄漏）、`S2`（静止闪烁/微抖动）、`S3`（细小前景与去遮挡）、`S4`（动画拍率、重复帧与切镜）。EPE、高难综合分、HUD%、ZM-FPR%、B-EPE 越低越好；细前景召回与 Warp PSNR 越高越好。

| 家族 | 方案 | Mean EPE ↓ | Fl-1px% ↓ | 高难综合 ↓ | S0 s40+ ↓ | S1 HUD% ↓ *(f2..7)* | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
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

*\*诚实指标说明：AMD OF 三档在 `S2_flicker_shimmer` 中均以 `100%` 比例误触发切镜检测（`scd=1`）强行清零整帧光流，而非真实抑制闪烁。Laminar `v0.4.1` 在 `S1_static_hud` 上将半透明 HUD 泄漏压低至全帧 `6.54–9.76%`（稳态 `f2..f7` 仅 `4.00–7.01%`，比 NVOF `42.70%` 低 `4–7×`），且不透明 HUD 保持 `0.00%` 泄漏。*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.4.1.png" width="960" alt="Tier 1 多家族帕累托前沿对比（v0.1 至 v0.4.1）">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.4.1.png" width="960" alt="GPU 分辨率延迟与显存扩展曲线（v0.1 至 v0.4.1）">
</p>

## 权威输出契约（`v0.4.1`）

| 资源 | 格式 | 分辨率 | 语义约定 |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | 全分辨率 (`W × H`) | **`CurrentToPrevious`**，单位 **`SourcePixels`**（`+X` 向右，`+Y` 向下），`MVScale = (1, 1)`。满足 `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`，保证无 `NaN/Inf`。 |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2`（或 `outputFullResForward = true` 时全分辨率） | **`PreviousToCurrent`**，`SourcePixels` 单位：`Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`。 |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 元素（`[0]` 公开） | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`。 |

*调用方置信度契约*：Laminar `v0.4.1` 完整沿用 `v0.3.1` / `v0.4.0` 精简数据包契约（零破坏性 API 变更，不输出外部 `auxMaskTexture` / `auxMaskSrv`）。若下游需要置信度纹理（如 DLSS NR 的 `R8_UNORM`），调用方只需通过 RTV 在有效帧清除为 `1.0`、在首帧/重置帧清除为 `0.0`。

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
- `build/bin/laminar_tests.exe` — 49 项真实 GPU 自检单元测试

```powershell
# 运行全部 49 项真实 GPU 单元测试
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

// 编译期/运行期版本常量：laminar::kVersionMajor/Minor/Patch 与 kVersionString ("0.4.1")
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
| **[v0.1.0](docs/releases/v0.1.0.md)** | 已发布 | 首个净室 D3D11 SM 5.0 原型（`DIS++`、`CPM`、`CPM-LK`）、单帧切镜检测与 NVOF/AMDOF Tier 1 基准基线 |
| **[v0.2.0](docs/releases/v0.2.0.md)** | 已发布 | 多尺度测地平坦区传播（`S4` 动画 EPE 下降 `44%–65%`）、Quality 档 `auxL1` 同步、跨阶段瞬态纹理复用（1440p Balanced 显存 `< 78 MB`），以及首个 Tier 2 五大真实消费者评测 |
| **[v0.3.0](docs/releases/v0.3.0.md)** | 已发布 | 不透明与半透明 HUD 锁定、`CPM-LK` 补帧跃升（`DLSS FG +22 分`）、全部 6 档在五大真实生产消费端全面超越所有 NVOF 与 AMDOF 档位 |
| **[v0.3.1](docs/releases/v0.3.1.md)** | 已发布 | 精简运动数据包减法优化：移除外部 `auxMaskTexture` 与 `CS_SnapshotHistL0`，改为内部 `histL0[2]` 乒乓与调用方固定 `1.0` 置信度（1440p 省 `3.52–7.03 MB`、`0.000000` MV 一致性） |
| **[v0.4.0](docs/releases/v0.4.0.md)** | 已发布 | 根治真实游戏密集零值空洞（`3.1×–15.4×`↓）与 2D 暗色顶栏串扰（`0%`），LDS 加速 SM 5.0 着色器（全 18 组 Pass-Sum P50 提速 `4.3%–24.2%`，`idx=0` 零溢出，`DIS++ 质量` 显存再降 `-7.03/-15.82 MB`） |
| **[v0.4.1](docs/releases/v0.4.1.md)** | **当前版本 (PASS)** | 零耗时/零显存回退（`dcl_temps=29`，`idx=0`）补齐全部 `v0.4.0` 权衡短板：`S1` 半透明 HUD 泄漏腰斩（`6.5–9.8%`，稳态 `4.0–7.0%`），全 6 档 `S2` 闪烁 `<= 1.25%`，**Tier 2 全 6 档站上 `70.0+`（`70.0–83.8`）**，`DIS++ 质量 83.8`（距 Oracle 仅 `0.6` 分）、`DIS++ 平衡 72.4`（`DLSS SR +15.4`），真实游戏 3D 4/5 消费端反超 NVOF HQ 且 2D 顶栏 `0.000%` 串扰；**49/49 GPU 单测全过** |
| **Magpie `0.7.2-beta3`** | 下一阶段 | 零破坏性无缝集成至 [Magpie Experimental（大力喜鹊）](https://github.com/SAOG0721/Magpie) 作为 **层流 OF（Laminar）** 6 档选项 |

## 净室声明与开源许可

- **开源协议**：[Mozilla Public License Version 2.0（MPL-2.0）](LICENSE)。
- **100% 净室自研**：本仓库全部 C++ 与 HLSL 源码均基于公开算法原理独立编写，**不包含任何** NVIDIA SDK、AMD FidelityFX SDK、专有二进制文件或 GPL-3.0 代码。
- **GPLv3 兼容性**：依据 MPL-2.0 第 3.3 条，本库可合法兼容并集成至 **GPLv3** 项目（包括 [Magpie Experimental](https://github.com/SAOG0721/Magpie)），同时保留 Laminar 本体在 MPL-2.0 下的独立复用能力。
