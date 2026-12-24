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

**Project Laminar（层流光流，`v0.4.0`）** 是一款独立、净室自研、采用 **MPL-2.0** 协议的跨厂商实时光流库，完全基于标准 **Direct3D 11 Shader Model 5.0 计算着色器（`cs_5_0`）** 实现。专为实时帧生成（Frame Generation）、时域超分辨率与神经抗闪烁滤镜（如 [Magpie Experimental（大力喜鹊）](https://github.com/SAOG0721/Magpie)）设计，可在 **NVIDIA、AMD、Intel** 全平台显卡上运行，**零 D3D12 跨 API 往返**、**零专有驱动 DLL 依赖**、**零厂商私有扩展**。

单次 D3D11 调度即可输出轻量化 **精简运动数据包（Lean Motion Packet，与 `v0.3.1` 100% 无缝接口兼容）**：
- **`FlowBackward`**（`R16G16_FLOAT`，全分辨率，`CurrentToPrevious`，`SourcePixels` 单位，`MVScale = (1, 1)`）
- **`FlowForward`**（`R16G16_FLOAT`，`PreviousToCurrent`，原生 `L2` 或可选全分辨率）
- **`FrameMetaBuffer`**（单帧瞬时切镜标志与评分、全局运动估计与闪烁基底）

> [!NOTE]
> **轻量化置信度契约（`v0.3.1` / `v0.4.0`）**：Laminar 内部维护 `histL0[2]`（`R8G8_UNORM`）双缓冲乒乓历史，不输出外部 `AuxMaskPacket`。需要置信度纹理的下游消费者（如 DLSS NR 的 `R8_UNORM`）在调用方直接通过 RTV 清除为固定值（有效帧 `1.0`、首帧/重置帧 `0.0`），兼顾最低显存/带宽开销与最佳实测画质（`DIS++ 质量` DLSS NR 达 **`98.0 / 100`**，5 消费端综合均分跃升至 **`83.3 / 100`**）。

## 核心特性（`v0.4.0`）

- **100% 纯 D3D11 SM 5.0 与零外部依赖**：仅使用 Windows SDK 标准 `fxc.exe`（`/T cs_5_0 /O3 /WX`，全部着色器 **`idx=0` 零寄存器溢出**）编译，仅链接 `d3d11.lib` 与 `dxgi.lib`。嵌入 D3D11 宿主时彻底消除 `D3D11 ↔ D3D12` 围栏与 `Flush()` 往返开销。
- **真实游戏密集零值空洞根治与 2D 顶栏串扰清零**：通过 `7×7` LDS 预加载 `3×3` 自引导凸组合升采样、移除零值克隆及非粘滞 `histL0` 门控与暗色静态条带边界阻断，在无损 `2560×1360` 真实游戏实录（2D UI 列表拖拽与 3D 金属车体环绕）上将运动区零值空洞削减 **3.1× – 15.4×**（3D `DIS++ 质量` `16.48% → 2.71%`，`CPM-LK 质量` `18.03% → 1.82%`），2D 顶部暗色静态栏串扰降至 **0%**；在 3D 实录上，`v0.4.0 DIS++ 质量` 于 **4/5 个真实消费端反超 `NVOF High Quality`**，同时 GPU 耗时快 **`2.6×`**（`1.88 vs 4.85 ms`）、HUD 漂移低 **`6.7×`**（`1.70 vs 11.47 px`）。
- **GPU Pass-Sum P50 全线提速 4.3% – 24.2% 与质量档再降显存**：通过 `CS_DisRefine` LDS 特征预加载（临时寄存器 `50→23`、指令槽 `2014→1075`）、`CS_CpmJfaPropagate` 循环去重（`2994→989`）、`CS_ScdAccumulate` LDS 局部直方图与裁剪 `DIS++` 未使用的 L1 Census，全 18 组（6 档 × 3 分辨率）严格提速（1080p **`0.43 – 1.08 ms`**，1440p **`0.74 – 1.79 ms`**，4K **`1.53 – 3.65 ms`**），`DIS++ 质量` 1440p 显存再省 **`-7.03 MB`（`94.2 MB`）**、4K 再省 **`-15.82 MB`（`211.9 MB`）**。
- **Tier 1 与 Tier 2 双双刷新历史新高**：
  - **Tier 2（五大真实生产 SDK）**：`DIS++ 质量` 综合均分达 **`83.3 / 100`**（实时光流 `#1`，距解析真值 `Oracle GT = 84.3` 仅 1 分），`CPM-LK 质量` 达 **`78.1 / 100`**（`#2`）；全部 6 档（`67.3 – 83.3`）均超越所有参测 NVOF（`50.9 – 62.0`）与 AMDOF（`41.2 – 46.9`）档位。
  - **Tier 1（`S0–S4`）**：`CPM-LK 质量` Mean EPE 降至 **`0.828 px`**（`S0 s40+ = 0.66 px`、`S3 B-EPE = 4.43 px`、细前景召回 `59.5%`）；`DIS++ 质量` 降幅 `-12.2%` 至 **`0.918 px`**（`S4` 动画 EPE `2.33 → 1.86 px`）。
- **专为真实游戏与影视打造**：原生支持 SDR Gamma、线性 scRGB FP16（按 `sdrWhiteNits` 归一化）与 PQ HDR10；动画重复帧 `100.0%` 锁零；单帧切镜准确率 `1.000`；**47/47 项真实 GPU 单元测试 100% 通过**。

## 架构概览

Laminar 采用共享前后端管线搭配**两条生产求解路线**（共 6 档预设，另保留实验性 `cpm` 路线）：

```mermaid
flowchart LR
    A["输入画面<br/>SDR / scRGB HDR / PQ"] --> B["Stage 1: 特征金字塔与切镜<br/>YCoCg + 边缘 + 32-bit 三元 Census<br/>L0..L4(L5) 抗混叠金字塔 + LDS 单帧 SCD"]
    B --> C1["路线 A: DIS++<br/>粗级 Census 种子 + LDS 逆组合 Gauss-Newton<br/>+ 测地保边平坦传播 + 前反向一致性"]
    B --> C2["路线 B: CPM-LK<br/>CDDC 星形种子 + 去重分窗 PatchMatch/JFA<br/>+ 测地保边平坦传播 + 逆组合 LK 精修"]
    C1 --> D["Stage 6: 3x3 LDS 自引导凸组合升采样与打包<br/>L0 亚像素抛光 + 非粘滞 histL0 静态 UI 锁定"]
    C2 --> D
    D --> E["精简运动数据包 (Lean Motion Packet)<br/>FlowBackward · FlowForward<br/>FrameMetaBuffer"]
```

### 双路线 6 档预设选型指南（`v0.4.0`）

| 路线 | 档位 | CLI 参数 | 1080p / 1440p / 4K Pass-Sum P50 (RTX 5070 Ti) | 对比 `v0.3.1` | 1440p 显存 | 推荐定位 |
| --- | --- | --- | :---: | :---: | :---: | --- |
| **DIS++** | **性能 (Fast)** | `--backend dis_pp --preset fast` | `0.43 / 0.74 / 1.53 ms` | `-4.3% .. -13.6%` | `71.3 MB` | 极速低延迟 / 高刷或核显帧生成首选 |
| **DIS++** | **平衡 (Balanced)** | `--backend dis_pp --preset balanced` | `0.61 / 1.01 / 1.99 ms` | `-4.9% .. -10.0%` | `71.3 MB` | 轻量级帧生成甜点档（DLSS / XeSS / FSR3 FG 轻量均衡） |
| **DIS++** | **质量 (Quality)** | `--backend dis_pp --preset quality` | `0.90 / 1.52 / 3.08 ms` | `-12.6% .. -18.8%` | **`94.2 MB`** (`-7.0`) | **★ 五大真实消费端综合第一（`83.3 / 100`）** — 旗舰补帧、DLSS NR（`98.0`）与 DLSS SR 全能首选 |
| **CPM-LK** | **性能 (Fast)** | `--backend cpm_lk --preset fast` | `0.83 / 1.33 / 2.63 ms` | `-19.8% .. -22.8%` | `73.3 MB` | 轻量级锐利边界与大位移（`40+ px`）高速追踪 |
| **CPM-LK** | **平衡 (Balanced)** | `--backend cpm_lk --preset balanced` | `0.85 / 1.39 / 2.71 ms` | `-19.7% .. -24.0%` | `73.3 MB` | 均衡锐利边缘、细前景与抗闪烁主力档 |
| **CPM-LK** | **质量 (Quality)** | `--backend cpm_lk --preset quality` | `1.08 / 1.79 / 3.65 ms` | `-19.1% .. -24.2%` | `95.3 MB` | **★ Tier 1 最高精度（`0.828 px` EPE）与 Tier 2 第二（`78.1 / 100`）** — 极致细前景与高速位移场景 |

> [!NOTE]
> GPU 耗时采用 **Pass-Sum P50**（`laminar_cli --bench --warmup 20 --iters 100` 下全部计算 Pass 的 `ms_p50` 之和），可屏蔽桌面后台抢占抖动并精准反映纯 GPU 计算开销；在空闲 GPU 上 Pass-Sum P50 与端到端总 P50 偏差仅 `~0.01 ms`。实验性 `cpm` 后端（`--backend cpm`）继续保留用于消融研究。

## 基准测试（RTX 5070 Ti）

以下全部实测数据均在 **NVIDIA GeForce RTX 5070 Ti（16 GB，驱动 621.40）** 上基于同一数据集、真实 GPU 时间戳与五大真实生产 SDK 消费者测得。

### Tier 2 — 五大真实生产消费者联合评测（22 方案同口径总表 & `v0.1 → v0.4` 全演进）

端到端评测 **DLSS FG、XeSS FG、FSR3 FG、DLSS NR（抗闪烁）与 DLSS SR**，采用 `0–100` 归一化画质分（`100` 接近解析真值 `Oracle GT`，`0` 接近最差 / 零运动基线）。下表给出 22 方案同口径归一化得分（下方 28 方案多版本演进图中 `v0.4 DIS++ Quality` 为 `83.2`、`Oracle GT` 为 `84.2`）：

| 家族 | 提供方 | DLSS FG | XeSS FG | FSR3 FG | FG 均分 | DLSS NR | DLSS SR | **综合均分** | 1080p ms | 1440p ms | 4K ms | 1440p 显存 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 解析真值 | `oracle_gt` *（理论上限参考）* | 58.2 | 81.6 | 85.0 | 74.9 | 97.9 | 99.0 | **84.3** | — | — | — | — |
| **Laminar v0.4.0 (DIS++)** | **`laminar_v04_dis_pp_quality`** ★ | **93.8** | **76.3** | **93.8** | **87.9** | **98.0** | **54.7** | **83.3** | **0.90** | **1.52** | **3.08** | **94.2 MB** |
| **Laminar v0.4.0 (CPM-LK)** | **`laminar_v04_cpm_lk_quality`** | **80.5** | **75.8** | 91.8 | **82.7** | 92.6 | 49.8 | **78.1** | 1.08 | 1.79 | 3.65 | 95.3 MB |
| **Laminar v0.4.0 (CPM-LK)** | `laminar_v04_cpm_lk_fast` | 66.7 | 70.8 | 90.1 | 75.9 | 92.0 | 34.3 | **70.8** | 0.83 | 1.33 | 2.63 | 73.3 MB |
| **Laminar v0.4.0 (DIS++)** | `laminar_v04_dis_pp_balanced` | 70.8 | 69.7 | 90.1 | 76.9 | 88.1 | 28.8* | **69.5** | 0.61 | 1.01 | 1.99 | 71.3 MB |
| **Laminar v0.4.0 (CPM-LK)** | `laminar_v04_cpm_lk_balanced` | 64.9 | 66.8 | 89.4 | 73.7 | 90.3 | 34.0 | **69.1** | 0.85 | 1.39 | 2.71 | 73.3 MB |
| **Laminar v0.4.0 (DIS++)** | `laminar_v04_dis_pp_fast` | 65.6 | 57.2 | 85.4 | 69.4 | 93.7 | 34.7 | **67.3** | **0.43** | **0.74** | **1.53** | 71.3 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *（最佳 NVOF）* | 56.3 | 53.9 | 72.7 | 61.0 | 92.2 | 34.9 | **62.0** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 55.1 | 63.7 | 62.0 | 60.3 | 84.3 | 37.0 | **60.4** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *（最佳 AMDOF）* | 30.5 | 58.8 | 65.9 | 51.7 | 59.0 | 20.1 | **46.9** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 70.0 | 58.1 | 51.2 | 59.8 | 35.3 | 7.1 | **44.3** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| 零运动基线 | `zero` | 69.9 | 12.7 | 18.6 | 33.7 | 12.0 | 49.2 | **32.5** | — | — | — | — |

*\*诚实权衡说明：`dis_pp_balanced` 的 Tier 2 `dlss_sr` 分数自 `45.0` 降至 `28.8`，完全源于移除零值克隆后 `sr_pan_thin_detail` 周期斜纹网格的时域混叠累积（`sr_static_jitter_hud` 保持 `20.06 dB` 持平，同期 DLSS FG 提升 `+6.6`、DLSS NR 提升 `+5.0`）。*

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.4.png" width="960" alt="Tier 2 五大真实生产消费者帕累托对比（v0.1 至 v0.4.0 全演进）">
</p>

### 真实游戏无损实录验证摘要（`2560×1360`，5 段实录）

在 5 段 `2560×1360` 无损真实游戏实录（2D UI 滚动/拖拽 + 3D 金属车体环绕）上与 `v0.3.1`、`NVOF High Quality` 及 `AMDOF Quality` 对比：

| 场景与指标（默认 `DIS++ 质量`） | `v0.3.1` | **`v0.4.0`** | `NVOF HQ` | 关键收益 |
| --- | ---: | ---: | ---: | --- |
| **3D 环绕（`clip2b`）零值空洞 / `CC≤16`** | 16.48% / 35,384 | **2.71% / 11,695** | 0.21% / 498 | 零值空洞降 **6.1×**（`CPM-LK 质量` `18.03% → 1.82%`，**9.9×**↓） |
| **3D 环绕（`clip2b`）DLSS / XeSS / FSR3 FG** | 33.94 / 34.86 / 34.85 dB | **34.48 / 34.83 / 34.84 dB** | 34.43 / 34.60 / 34.47 dB | **三大帧生成 SDK 全面反超 NVOF HQ** |
| **3D 环绕（`clip2b`）DLSS NR THFA / SR 闪烁*** | -0.01 dB / 6.37 | **+0.55 dB / 6.31** | -0.86 dB / 4.90 | **5 消费端胜 4 端**；SR 闪烁同步下降 `6.37 → 6.31` |
| **3D 环绕（`clip2b`）HUD 漂移 / GPU P50** | 0.80 px / 2.10 ms | **1.70 px / 1.88 ms** | 11.47 px / 4.85 ms | **HUD 漂移低 `6.7×`**，**GPU 速度快 `2.6×`** |
| **2D UI 拖拽（`clip1b`）零值空洞 / 顶栏串扰** | 2.92% / 青色串扰 | **0.63% / 0% 串扰** | 0.05% / 0% | 零值空洞降 **4.6×**，顶部暗色静态栏 100% 纯黑锁零 |
| **2D UI 拖拽（`clip1b`）DLSS FG / NR THFA / SR*** | 23.08 dB / -1.03 dB / 7.38 | **24.54 dB / +4.22 dB / 7.54** | 25.33 dB / +3.24 dB / 4.62 | FG `+1.46 dB`、NR `+5.25 dB`（反超 NVOF HQ）；SR 微涨 `+0.16` |

*\*全部真实游戏 `DLSS SR` 时域闪烁 RMS 均在统一共享 `nvof_high_quality` 参考流（Frames `2..11`）下同口径测得。*

### Tier 1 — 多家族游戏高难压力合成套件（32 方案，S0–S4）

覆盖 `S0`（亚像素与 40+ px 多速度）、`S1`（静态 HUD 防泄漏）、`S2`（静止闪烁/微抖动）、`S3`（细小前景与去遮挡）、`S4`（动画拍率、重复帧与切镜）。EPE、高难综合分、HUD%、ZM-FPR%、B-EPE 越低越好；细前景召回与 Warp PSNR 越高越好。

| 家族 | 方案 | Mean EPE ↓ | Fl-1px% ↓ | 高难综合 ↓ | S0 s40+ ↓ | S1 HUD% ↓ | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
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

*\*诚实指标说明：（1）AMD OF 三档在 `S2_flicker_shimmer` 中均以 `100%` 比例误触发切镜检测（`scd=1`）强行清零整帧光流，而非真实抑制闪烁。（2）为消除 3D 实录 `18%` 蜂窝空洞而放宽 `histL0` 粘滞锁定后，合成 `S1` 半透明小地图（`alpha=0.82`）泄漏由 `2.9–4.6%` 移至 `13.4–20.7%`（仍比 NVOF `42.7%` 低 `2–3×`；不透明 HUD 保持 `0.00%` 泄漏，且 Tier 2 `fg_hud_pan` HUD PSNR 提升 `47.04 → 47.44 dB`）。*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.4.png" width="960" alt="Tier 1 多家族帕累托前沿对比（v0.1 至 v0.4.0）">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.4.png" width="960" alt="GPU 分辨率延迟与显存扩展曲线（v0.1 至 v0.4.0）">
</p>

## 权威输出契约（`v0.4.0`）

| 资源 | 格式 | 分辨率 | 语义约定 |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | 全分辨率 (`W × H`) | **`CurrentToPrevious`**，单位 **`SourcePixels`**（`+X` 向右，`+Y` 向下），`MVScale = (1, 1)`。满足 `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`，保证无 `NaN/Inf`。 |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2`（或 `outputFullResForward = true` 时全分辨率） | **`PreviousToCurrent`**，`SourcePixels` 单位：`Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`。 |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 元素（`[0]` 公开） | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`。 |

*调用方置信度契约*：Laminar `v0.4.0` 完整沿用 `v0.3.1` 精简数据包契约（零破坏性 API 变更，不输出外部 `auxMaskTexture` / `auxMaskSrv`）。若下游需要置信度纹理（如 DLSS NR 的 `R8_UNORM`），调用方只需通过 RTV 在有效帧清除为 `1.0`、在首帧/重置帧清除为 `0.0`。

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
- `build/bin/laminar_tests.exe` — 47 项真实 GPU 自检单元测试

```powershell
# 运行全部 47 项真实 GPU 单元测试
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

// 编译期/运行期版本常量：laminar::kVersionMajor/Minor/Patch 与 kVersionString ("0.4.0")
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
| **[v0.4.0](docs/releases/v0.4.0.md)** | **当前版本 (PASS)** | 根治真实游戏密集零值空洞（`3.1×–15.4×`↓）与 2D 暗色顶栏串扰（`0%`），LDS 加速 SM 5.0 着色器（全 18 组 Pass-Sum P50 提速 `4.3%–24.2%`，`idx=0` 零溢出，`DIS++ 质量` 显存再降 `-7.03/-15.82 MB`），Tier 1 (`0.828 px`) 与 Tier 2 (`83.3 / 100`) 双创新高，3D 实录 4/5 消费端反超 NVOF HQ 且快 `2.6×`；**47/47 GPU 单测全过** |
| **Magpie `0.7.2-beta3`** | 下一阶段 | 零破坏性无缝集成至 [Magpie Experimental（大力喜鹊）](https://github.com/SAOG0721/Magpie) 作为 **层流 OF（Laminar）** 6 档选项 |

## 净室声明与开源许可

- **开源协议**：[Mozilla Public License Version 2.0（MPL-2.0）](LICENSE)。
- **100% 净室自研**：本仓库全部 C++ 与 HLSL 源码均基于公开算法原理独立编写，**不包含任何** NVIDIA SDK、AMD FidelityFX SDK、专有二进制文件或 GPL-3.0 代码。
- **GPLv3 兼容性**：依据 MPL-2.0 第 3.3 条，本库可合法兼容并集成至 **GPLv3** 项目（包括 [Magpie Experimental](https://github.com/SAOG0721/Magpie)），同时保留 Laminar 本体在 MPL-2.0 下的独立复用能力。
