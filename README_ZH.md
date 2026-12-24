<div align="center">

# Project Laminar（层流光流）

### 跨厂商纯 D3D11 计算着色器实时光流引擎

**纯 SM 5.0 (`cs_5_0`) · 零厂商锁定 · 双路线 6 档预设 (`DIS++` / `CPM-LK`) · 富运动数据包 · MPL-2.0**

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

**Project Laminar（层流光流）** 是一款独立、净室自研、采用 **MPL-2.0** 协议的跨厂商实时光流库，完全基于标准 **Direct3D 11 Shader Model 5.0 计算着色器（`cs_5_0`）** 实现。专为实时帧生成（Frame Generation）、时域超分辨率与神经抗闪烁滤镜（如 [Magpie Experimental（大力喜鹊）](https://github.com/SAOG0721/Magpie)）设计，可在 **NVIDIA、AMD、Intel** 全平台显卡上运行，**零 D3D12 跨 API 往返**、**零专有驱动 DLL 依赖**、**零厂商私有扩展**。

单次 D3D11 调度即可输出完整的 **富运动数据包（Rich Motion Packet）**：
- **`FlowBackward`**（`R16G16_FLOAT`，全分辨率，`CurrentToPrevious`，`SourcePixels` 单位，`MVScale = (1, 1)`）
- **`FlowForward`**（`R16G16_FLOAT`，`PreviousToCurrent`，原生 `L2` 或可选全分辨率）
- **`AuxMaskPacket`**（`R8G8B8A8_UNORM`，全分辨率：`R = Confidence` 逐像素置信度、`G = DisocclusionMask` 去遮挡掩码、`B = StaticUIMask` 静态 HUD 掩码、`A = ReactiveResidual` 闪烁残差）
- **`FrameMetaBuffer`**（单帧瞬时切镜标志与评分、全局运动估计与闪烁基底）

## 核心特性

- **100% 纯 D3D11 SM 5.0 与零外部依赖**：仅使用 Windows SDK 标准 `fxc.exe`（`/T cs_5_0 /O3 /WX`）编译，仅链接 `d3d11.lib` 与 `dxgi.lib`。嵌入 D3D11 宿主时彻底消除 `D3D11 ↔ D3D12` 围栏与 `Flush()` 往返开销。
- **五大真实生产消费端全面领先（v0.3.0）**：在 **DLSS FG、XeSS FG、FSR3 FG、DLSS NR、DLSS SR** 五大真实生产 SDK 联合评测中，**Laminar v0.3 全部 6 档预设（`70.0 – 80.9 / 100`）均超越所有参测 NVOF（`50.9 – 62.0`）与 AMDOF（`41.2 – 46.8`）档位**，同时保持 1080p **`0.51 – 1.37 ms`** 端到端耗时与 1440p **`74.8 – 108.2 MB`** 显存占用。
- **专为真实游戏与影视高难场景打造**：
  - **静态 HUD / UI 防泄漏**：支持不透明与半透明 HUD 多帧持久锁定（`UI Mask IoU = 0.886 – 0.899`，HUD 泄漏仅 `2.9% – 4.6%`，对比 NVOF/AMDOF 的 `42.7% – 71.6%`）。
  - **真实闪烁与微抖动抑制**：自适应噪声基底锁零实现 `0.82% – 1.55%` 零运动误报率且 **`0.0%` 误切镜**（对比 NVOF `74.9% – 91.8%` 漂移与 AMDOF `100%` 误切镜清零）。
  - **细小前景、动画拍率与单帧切镜**：`CPM-LK` 保留 `59.6%` 细小前景遮挡物召回率，动画重复帧 `100.0%` 锁零，单帧切镜准确率 `1.000`。
  - **原生 SDR / HDR 输入**：首 Pass 内融合感知压缩，原生支持 SDR Gamma、线性 scRGB FP16（按 `sdrWhiteNits` 归一化）与 PQ HDR10。

## 架构概览

Laminar 采用共享前后端管线搭配**两条生产求解路线**（共 6 档预设，另保留实验性 `cpm` 路线）：

```mermaid
flowchart LR
    A["输入画面<br/>SDR / scRGB HDR / PQ"] --> B["Stage 1: 特征金字塔与切镜<br/>YCoCg + 边缘 + 32-bit 三元 Census<br/>L0..L4(L5) 抗混叠金字塔 + 单帧 SCD"]
    B --> C1["路线 A: DIS++<br/>粗级 Census 种子 + LDS 逆组合 Gauss-Newton<br/>+ 测地保边平坦传播 + 前反向一致性"]
    B --> C2["路线 B: CPM-LK<br/>CDDC 星形种子 + 四象限分窗 PatchMatch/JFA<br/>+ 测地保边平坦传播 + 逆组合 LK 精修"]
    C1 --> D["Stage 6: 自引导凸组合升采样与打包<br/>L0 亚像素抛光 + 静态 UI 锁定 + 消费端标定置信度"]
    C2 --> D
    D --> E["富运动数据包 (Rich Motion Packet)<br/>FlowBackward · FlowForward<br/>AuxMaskPacket (RGBA8) · FrameMetaBuffer"]
```

### 双路线 6 档预设选型指南

| 路线 | 档位 | CLI 参数 | 1080p / 1440p / 4K P50 (RTX 5070 Ti) | 1440p 显存 | 推荐定位 |
| --- | --- | --- | :---: | :---: | --- |
| **DIS++** | **性能 (Fast)** | `--backend dis_pp --preset fast` | `0.51 / 0.81 / 1.70 ms` | `74.8 MB` | 极速低延迟 / 高刷或核显帧生成首选 |
| **DIS++** | **平衡 (Balanced)** | `--backend dis_pp --preset balanced` | `0.69 / 1.08 / 2.21 ms` | `74.8 MB` | 轻量级帧生成甜点档（DLSS / XeSS / FSR3 FG 默认均衡推荐） |
| **DIS++** | **质量 (Quality)** | `--backend dis_pp --preset quality` | `1.08 / 1.75 / 3.73 ms` | `108.2 MB` | **★ 五大真实消费端综合第一（`80.9 / 100`）** — 旗舰补帧、DLSS NR 与 DLSS SR 全能首选 |
| **CPM-LK** | **性能 (Fast)** | `--backend cpm_lk --preset fast` | `1.05 / 1.70 / 3.45 ms` | `76.9 MB` | 轻量级锐利边界与大位移（`40+ px`）追踪 |
| **CPM-LK** | **平衡 (Balanced)** | `--backend cpm_lk --preset balanced` | `1.10 / 1.75 / 3.65 ms` | `76.9 MB` | 均衡锐利边缘、细前景与抗闪烁主力档 |
| **CPM-LK** | **质量 (Quality)** | `--backend cpm_lk --preset quality` | `1.37 / 2.23 / 4.71 ms` | `102.4 MB` | **★ Tier 1 最高精度（`0.849 px` EPE）与高难鲁棒性第一（`0.238`）** — 极致细前景与高速位移场景 |

> [!NOTE]
> 实验性 `cpm` 后端（`--backend cpm`）继续保留在库与 CLI 中，供消融实验与算法研究对照使用。

## 基准测试（RTX 5070 Ti）

以下全部实测数据均在 **NVIDIA GeForce RTX 5070 Ti（16 GB，驱动 621.40）** 上基于同一数据集、真实 GPU 时间戳与五大真实生产 SDK 消费者测得。

### Tier 2 — 五大真实生产消费者联合评测（22 个光流提供方）

端到端评测 **DLSS FG、XeSS FG、FSR3 FG、DLSS NR（抗闪烁）与 DLSS SR**，采用 `0–100` 归一化画质分（`100` 接近解析真值 `Oracle GT`，`0` 接近最差 / 零运动基线）：

| 家族 | 提供方 | DLSS FG | XeSS FG | FSR3 FG | FG 均分 | DLSS NR | DLSS SR | **综合均分** | 1080p ms | 1440p ms | 4K ms | 1440p 显存 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 解析真值 | `oracle_gt` *（理论上限参考）* | 58.2 | 81.6 | 85.0 | 74.9 | 97.7 | 99.0 | **84.3** | — | — | — | — |
| **Laminar v0.3 (DIS++)** | **`laminar_v03_dis_pp_quality`** ★ | **86.8** | **74.0** | **94.8** | **85.2** | **92.5** | **56.4** | **80.9** | **1.08** | **1.75** | **3.73** | 108.2 MB |
| **Laminar v0.3 (CPM-LK)** | **`laminar_v03_cpm_lk_quality`** | 76.9 | 66.2 | 92.5 | 78.6 | 91.4 | 50.7 | **75.6** | 1.37 | 2.23 | 4.71 | 102.4 MB |
| **Laminar v0.3 (CPM-LK)** | **`laminar_v03_cpm_lk_balanced`** | 67.5 | 68.9 | 88.9 | 75.1 | 89.9 | 40.3 | **71.1** | 1.10 | 1.75 | 3.65 | 76.9 MB |
| **Laminar v0.3 (CPM-LK)** | **`laminar_v03_cpm_lk_fast`** | 63.7 | 70.0 | 89.7 | 74.5 | 88.9 | 40.9 | **70.7** | 1.05 | 1.70 | 3.45 | 76.9 MB |
| **Laminar v0.3 (DIS++)** | **`laminar_v03_dis_pp_fast`** | 71.0 | 57.5 | 90.1 | 72.8 | 90.9 | 41.4 | **70.2** | **0.51** | **0.81** | **1.70** | 74.8 MB |
| **Laminar v0.3 (DIS++)** | **`laminar_v03_dis_pp_balanced`** | 64.2 | 67.0 | 90.9 | 74.0 | 83.1 | 45.0 | **70.0** | 0.69 | 1.08 | 2.21 | 74.8 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` *（最佳 NVOF）* | 56.3 | 53.9 | 72.7 | 61.0 | 92.0 | 34.9 | **62.0** | 2.64 | 4.37 | 9.59 | 87.9 MB |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 55.1 | 63.7 | 62.0 | 60.3 | 84.1 | 37.0 | **60.4** | 1.00 | 1.58 | 3.36 | 77.3 MB |
| AMD OF (Magpie 0.7.2) | `amdof_quality` *（最佳 AMDOF）* | 30.5 | 58.8 | 65.9 | 51.7 | 58.9 | 20.1 | **46.8** | 0.54 | 0.73 | 1.27 | 84.7 MB |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 70.0 | 58.1 | 51.2 | 59.8 | 35.2 | 7.1 | **44.3** | 1.14 | 1.51 | 2.25 | 94.7 MB |
| 零运动基线 | `zero` | 69.9 | 12.7 | 18.6 | 33.7 | 12.0 | 49.2 | **32.5** | — | — | — | — |

<p align="center">
  <img src="./docs/assets/tier2-consumers-v0.3.png" width="960" alt="Tier 2 五大真实生产消费者帕累托对比">
</p>

### Tier 1 — 多家族游戏高难压力合成套件（26 方案，S0–S4）

覆盖 `S0`（亚像素与 40+ px 多速度）、`S1`（静态 HUD 防泄漏）、`S2`（静止闪烁/微抖动）、`S3`（细小前景与去遮挡）、`S4`（动画拍率、重复帧与切镜）。EPE、高难综合分、HUD%、ZM-FPR%、B-EPE 越低越好；细前景召回与 Warp PSNR 越高越好。

| 家族 | 方案 | Mean EPE ↓ | Fl-1px% ↓ | 高难综合 ↓ | S0 s40+ ↓ | S1 HUD% ↓ | S2 ZM-FPR% ↓ | S3 B-EPE ↓ | S3 Thin% ↑ | Warp PSNR ↑ | 1080p ms ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Laminar v0.3 (DIS++)** | `laminar_v03_dis_pp_fast` ★ ✦ | 1.442 | 14.99 | 0.522 | 7.00 | 4.62 | **0.82** | 8.73 | 18.0 | 36.94 | **0.506** |
| **Laminar v0.3 (DIS++)** | `laminar_v03_dis_pp_balanced` ★ | 1.054 | 14.28 | 0.588 | 12.57 | **2.90** | 1.55 | 6.76 | 17.1 | 35.07 | 0.689 |
| **Laminar v0.3 (DIS++)** | `laminar_v03_dis_pp_quality` | 1.046 | **9.54** | 0.445 | 6.25 | 3.30 | 0.99 | 7.11 | 28.4 | 38.25 | 1.084 |
| **Laminar v0.3 (CPM-LK)** | `laminar_v03_cpm_lk_fast` ★ ✦ | 0.944 | 14.55 | 0.245 | 1.38 | 4.45 | 0.92 | **4.67** | 59.5 | 37.84 | 1.053 |
| **Laminar v0.3 (CPM-LK)** | `laminar_v03_cpm_lk_balanced` ★ | 0.928 | 14.49 | 0.249 | 1.30 | 4.58 | 1.49 | 4.69 | 59.5 | 37.98 | 1.102 |
| **Laminar v0.3 (CPM-LK)** | **`laminar_v03_cpm_lk_quality`** ★ ✦ | **0.849** | 10.81 | **0.238** | **0.86** | 4.48 | 1.25 | 4.73 | **59.6** | **40.55** | 1.374 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_balanced` | 1.371 | 13.73 | 1.668 | 1.82 | 61.13 | 90.59 | 13.03 | 21.3 | 29.22 | 1.005 |
| NVIDIA OF (Magpie 0.7.2) | `nvof_high_quality` | 1.251 | 11.70 | 1.361 | 1.46 | 42.70 | 74.85 | 11.85 | 22.6 | 31.12 | 2.638 |
| AMD OF (Magpie 0.7.2) | `amdof_performance` ★ ✦ | 2.212 | 23.49 | 1.574 | 25.86 | 66.35 | 0.00 ⚠️* | 16.30 | 0.0 | 27.93 | 0.359 |
| AMD OF (Magpie 0.7.2) | `amdof_quality` | 2.073 | 18.62 | 1.478 | 23.48 | 60.90 | 0.00 ⚠️* | 16.07 | 0.0 | 29.59 | 0.537 |
| AMD OF (Magpie 0.7.2) | `amdof_higher_quality` | 1.429 | 12.81 | 1.809 | 35.78 | 71.56 | 0.00 ⚠️* | 16.04 | 0.0 | 25.65 | 1.141 |
| OpenCV DIS (CPU) | `opencv_dis_medium` | 1.548 | 13.27 | 2.338 | 42.44 | 47.87 | 70.88 | 16.95 | 0.0 | 32.98 | — |

*\*诚实指标说明：AMD OF 三档在 `S2_flicker_shimmer` 中均以 `100%` 比例误触发切镜检测（`scd=1`）强行清零整帧光流，而非真实抑制闪烁；在真实生产消费端中，误切镜会导致补帧闪断与时域历史重置。*

<p align="center">
  <img src="./docs/assets/tier1-pareto-v0.3.png" width="960" alt="Tier 1 多家族帕累托前沿对比">
</p>

<p align="center">
  <img src="./docs/assets/tier1-gpu-scaling-v0.3.png" width="960" alt="GPU 分辨率延迟与显存扩展曲线">
</p>

## 权威输出契约

| 资源 | 格式 | 分辨率 | 语义约定 |
| --- | --- | --- | --- |
| `flowBackwardTexture` / `flowBackwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | 全分辨率 (`W × H`) | **`CurrentToPrevious`**，单位 **`SourcePixels`**（`+X` 向右，`+Y` 向下），`MVScale = (1, 1)`。满足 `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`，保证无 `NaN/Inf`。 |
| `flowForwardTexture` / `flowForwardSrv` | `DXGI_FORMAT_R16G16_FLOAT` | `L2`（或 `outputFullResForward = true` 时全分辨率） | **`PreviousToCurrent`**，`SourcePixels` 单位：`Prev(x, y) ≈ Curr(x + fwd.x, y + fwd.y)`。 |
| `auxMaskTexture` / `auxMaskSrv` | `DXGI_FORMAT_R8G8B8A8_UNORM` | 全分辨率 (`W × H`) | `R`：逐像素置信度（静止/闪烁锁定 `0.86–0.98`，去遮挡 `0.0–0.25`）；`G`：去遮挡掩码；`B`：静态 HUD 掩码；`A`：闪烁残差。 |
| `frameMetaBuffer` / `frameMetaSrv` | StructuredBuffer (`laminar::FrameMeta`) | 3 元素（`[0]` 公开） | `{ sceneCutFlag, scdScore, globalMvX, globalMvY, flickerFloor }`。 |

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
- `build/bin/laminar_tests.exe` — 39 项真实 GPU 自检单元测试

```powershell
# 运行全部 39 项真实 GPU 单元测试
.\build\bin\laminar_tests.exe
```

### 2. CLI 使用方式（`laminar_cli.exe`）

```powershell
# 模式一：评测 PNG 图像序列并导出 FlowBackward (.flo)、AuxMaskPacket 与 FlowForward
.\build\bin\laminar_cli.exe `
    --backend dis_pp --preset quality `
    --input path\to\png_frames --output path\to\out_dir `
    --dump-aux --dump-forward

# 模式二：纯 GPU 延迟与显存基准测试（循环内零 CPU 回读）
.\build\bin\laminar_cli.exe --bench `
    --backend cpm_lk --preset balanced `
    --width 1920 --height 1080 --warmup 20 --iters 100 `
    --output timing.json
```

### 3. 最小 C++ 嵌入示例（`laminar::Engine`）

完整接口见 [include/laminar/laminar_engine.h](include/laminar/laminar_engine.h) 与 [include/laminar/laminar_types.h](include/laminar/laminar_types.h)：

```cpp
#include "laminar/laminar_engine.h"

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
    // pkt.flowBackwardTexture (R16G16_FLOAT, CurrentToPrevious, SourcePixels)
    // pkt.auxMaskTexture      (R8G8B8A8_UNORM: R=Confidence, G=Disocc, B=StaticUI, A=Reactive)
    // pkt.frameMetaBuffer     (单帧切镜与全局运动元数据)
}
```

### 4. 基准测试套件（`laminar-bench`）

```powershell
# 生成 S0-S4 合成评测集并运行多家族 Tier 1 评测与中英双语 HTML 报告
python bench/generate_datasets.py --output bench/data/mvp_synth
python bench/run_bench.py `
    --dataset bench/data/mvp_synth `
    --laminar-cli build/bin/laminar_cli.exe `
    --out-dir bench/results/local_run `
    --gpu-bench
```

## 演进路线图与里程碑

| 里程碑 | 状态 | 核心进展 |
| --- | :---: | --- |
| **[v0.1.0](docs/releases/v0.1.0.md)** | 已发布 | 首个净室 D3D11 SM 5.0 原型（`DIS++`、`CPM`、`CPM-LK`）、单帧切镜检测与 NVOF/AMDOF Tier 1 基准基线 |
| **[v0.2.0](docs/releases/v0.2.0.md)** | 已发布 | 多尺度测地平坦区传播（`S4` 动画 EPE 下降 `44%–65%`）、Quality 档 `auxL1` 同步、跨阶段瞬态纹理复用（1440p Balanced 显存 `< 78 MB`），以及首个 Tier 2 五大真实消费者评测 |
| **[v0.3.0](docs/releases/v0.3.0.md)** | **当前版本 (PASS)** | 消费端标定置信度（`DLSS NR +16 ~ +37 分`）、不透明与半透明 HUD 锁定（`UI Mask IoU 0.89–0.90`）、`CPM-LK` 补帧跃升（`DLSS FG +22 分`）、全部 6 档在五大真实生产消费端全面超越所有 NVOF 与 AMDOF 档位、39/39 GPU 单测全过 |
| **Magpie `0.7.2-beta3`** | 下一阶段 | 正式集成至 [Magpie Experimental（大力喜鹊）](https://github.com/SAOG0721/Magpie) 作为 **层流 OF（Laminar）** 6 档选项 |

## 净室声明与开源许可

- **开源协议**：[Mozilla Public License Version 2.0（MPL-2.0）](LICENSE)。
- **100% 净室自研**：本仓库全部 C++ 与 HLSL 源码均基于公开算法原理独立编写，**不包含任何** NVIDIA SDK、AMD FidelityFX SDK、专有二进制文件或 GPL-3.0 代码。
- **GPLv3 兼容性**：依据 MPL-2.0 第 3.3 条，本库可合法兼容并集成至 **GPLv3** 项目（包括 [Magpie Experimental](https://github.com/SAOG0721/Magpie)），同时保留 Laminar 本体在 MPL-2.0 下的独立复用能力。
