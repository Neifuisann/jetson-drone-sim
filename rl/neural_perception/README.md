# Nano-Feasible Neural Visual Relocalization & Global VPR (`rl/neural_perception/`)

Lightweight learned perception stack targeting **NVIDIA Jetson Nano 4 GB** (Tegra X1, Maxwell GM20B `sm_53`, 128 CUDA cores @ 921.6 MHz, JetPack 4.6.1 / CUDA 10.2 / TensorRT 8.2.1 FP16, Python 3.6.9 host runtime).

Designed to solve Flight #11's VIO blackout beyond 6 m (`docs/journal/2026-12-19_flight-11-report.md`) and `docs/reloc-twin.md`'s two onboard limitations:
1. SuperPoint (`26.05 GMACs` @ `480x640`, `39.3 MB` peak FP16 activation, `150 MB` per 550-KF map) is heavy on Maxwell.
2. Dropping DINOv2 on the Nano left the onboard twin with **zero global kidnapped-robot search** once the pose prior is lost.

## Literature Basis
- **XFeat** (Potje et al., *XFeat: Accelerated Features for Lightweight Image Matching*, CVPR 2024): `0.66M` params (after stripping the unused semi-dense `fine_matcher` MLP), `64`-dim descriptors (`4x` smaller maps & faster MNN matching than SuperPoint's `256`-dim).
- **Zero-Cost Unified Global VPR (`XFeat-Unified GeM-192` & `XFeat-VLAD-512`)**: Generalized Mean pooling (Radenovic et al., TPAMI 2019) and intra-normalized VLAD (Arandjelovic et al., CVPR 2016; Keetha et al., *AnyLoc*, IEEE RA-L 2023) computed directly on XFeat's already-computed `block5` (`128`-ch, `H/32 x W/32`) and `block_fusion` (`64`-ch, `H/8 x W/8`) maps at **0 extra CNN MACs**.
- **Dedicated Lightweight VPR Baselines**: MobileNetV3-Small + GeM/ConvAP (Howard et al., ICCV 2019; Ali-bey et al., ICIP 2022) and ShuffleNetV2-x0.5 + GeM (Ma et al., ECCV 2018; MixVPR, WACV 2023).

## Surgical TensorRT 8.2.1 Graph Optimization (`xfeat_trt.py`)
1. Strips the unused `886K`-param `fine_matcher` MLP -> **`659,282` params (`2.65 MB` FP32 ONNX, `1.32 MB` FP16 weights)**.
2. Algebraically folds every `BasicLayer` (`Conv2d + BatchNorm2d(affine=False)`) into a single bias-folded `Conv2d`.
3. Replaces `_unfold2d(x, 8) + keypoint_head[0] (Conv1x1 64->64)` with ONE mathematically identical `Conv2d(1, 64, kernel_size=8, stride=8)` (eliminating `Unfold` / `SpaceToDepth` / `Reshape` / `Transpose`).
4. Runs `InstanceNorm2d(1)` in 1-line NumPy pre-processing -> exported ONNX uses ONLY **7 native TensorRT 8.2.1 FP16 CNN ops**: `{Add, AveragePool, Constant, Conv, Relu, Resize, Sigmoid}` (verified by both `onnx.checker` and `cv2.dnn.readNetFromONNX` with `max_err <= 1.65e-5` vs PyTorch!).

## Jetson Nano TensorRT 8.2.1 Engine Build Commands (Offline Reference)
Keep `--workspace=64` (per `@gpu-vision` 4 GB unified LPDDR4 co-residency budget, avoiding `cudaMallocManaged` page-fault storms on `sm_53`):
```bash
# Full-res D430 IR (480x640, 1.31 GMACs, ~24.9 ms analytical FP16 estimate -> 1-2 Hz visual reloc)
/usr/src/tensorrt/bin/trtexec \
  --onnx=xfeat_480x640_opset13.onnx --fp16 --workspace=64 \
  --saveEngine=xfeat_480x640_fp16.engine

# Fast IR / Belly-floor mode (256x320, 0.35 GMACs, ~7.9 ms analytical FP16 estimate -> 5-15 Hz)
/usr/src/tensorrt/bin/trtexec \
  --onnx=xfeat_256x320_opset13.onnx --fp16 --workspace=64 \
  --saveEngine=xfeat_256x320_fp16.engine
```

## Coordinated Jetson Nano 4 GB Unified RAM & GPU Budget (with `@gpu-vision`)
| Subsystem | Unified RAM (MB) | Maxwell GPU Duty (%) | Notes |
|---|---:|---:|---|
| L4T OS + Docker + OpenVINS + ROS 2 flight stack | `1,750` | `0.0%` | Baseline measured stack |
| `@gpu-vision` CUDA kernels (IR LUT+CLAHE, depth+vlidar, CSM, belly) | `85` | `~6–10%` | 1 CUDA ctx (~60 MB) + persistent CSM/buffers |
| `XFeat-TRT` FP16 engine + capped 64 MB workspace + CUDA ctx | `125` | `~2.5–4.1%` | 1 Hz `480x640` (`2.5%`) + optional 2 Hz `256x320` (`1.6%`) |
| `XFeatLiteMap` (`550` KFs x `512` kp x `64`-dim FP16 + `192`-d GeM) | `42` | `0.0%` | **`3.6x` smaller** than SuperPoint `256`-dim (`150 MB`) |
| `v6` Recurrent GRU-128 RL policy + CBF-QP `SafetyShield` (CPU NumPy) | `3` | `0.0%` | `0.58 MB` weights; `< 2.6%` of 1 A57 core @ 20 Hz |
| **Combined Total / 3,960 MB Usable** | **`2,005 MB`** | **`~10–14%`** | **`1,955 MB` free headroom (zero swap)** |

> **Note:** Jetson Nano FP16 millisecond numbers in `benchmark_results_20261219.json` are transparent **analytical `sm_53` roofline estimates** (`472 GFLOP/s` FP16 peak, `25.6 GB/s` LPDDR4, `24%` dense-CNN / `13%` depthwise utilization), NOT physical hardware measurements. Run `trtexec --loadEngine=... --iterations=50` on the Nano over USB cable to verify exact wall-clock timing before flight integration.

## Verified Real-Data Benchmark Results (`benchmark_results_20261219.json`)

### 1. Model Complexity & Roofline Comparison
| Model | Params | GMACs | ONNX Size | Peak FP16 Act | 550-KF Map RAM | Laptop CPU ms | Analytical Nano FP16 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `superpoint_480x640` (baseline) | `1,300,865` | `26.052` | `5.21 MB` | `39.32 MB` | `149.8 MB` | `238.8 ms` | `~461.2 ms` |
| `superpoint_240x320` | `1,300,865` | `6.513` | `5.21 MB` | `9.83 MB` | `149.8 MB` | `49.7 ms` | `~116.2 ms` |
| **`xfeat_480x640` (TRT-clean)** | **`659,282`** | **`1.311`** (`19.9x` less) | **`2.65 MB`** | **`2.46 MB`** (`16x` less) | **`42.1 MB`** (`3.6x` less) | **`22.0 ms`** (`10.9x` faster) | **`~24.9 ms`** (`~18.5x` faster) |
| **`xfeat_256x320` (TRT-clean)** | **`659,282`** | **`0.350`** (`74.5x` less) | **`2.65 MB`** | **`0.66 MB`** (`60x` less) | **`42.1 MB`** | **`6.5 ms`** (`7.6x` faster vs SP240) | **`~7.9 ms`** |
| `mobilenetv3_small_224x320` (VPR) | `927,008` | `0.078` | `3.72 MB` | `0.65 MB` | — | `7.8 ms` | `~5.2 ms` |
| `shufflenetv2_x05_224x320` (VPR) | `341,792` | `0.056` | `1.41 MB` | `0.86 MB` | — | `9.2 ms` | `~4.6 ms` |

- **FP16 Emulation Parity (`25` real D430 IR frames)**: `99.81%` identical keypoint positions, descriptor cosine `min = 0.999997 / med = 1.000000`, global GeM cosine `min = 0.999999`. `cv2.dnn` ONNX FP32: `100.0%` positions, cosine `1.000000`.

### 2. Real D430 Stereo IR Hall Flight (`data_bench/rec_20261204_131232`, `116` cross-time `>=10 s` revisits)
- **Kidnapped-Robot Global VPR (NO Pose Prior!)**:
  - **`XFeat-Unified GeM-192`** (0 extra CNN MACs, `0.08 ms`): **`R@1 = 94.8%`, `R@3 = 97.4%`, `R@5 = 97.4%`** (beats `XFeat-VLAD-512` `88.8/94.0%`, `ShuffleNetV2-x0.5` `86.2/93.1%`, `MobileNetV3-Small` `84.5/89.7%`, and classical `TinyImage` `87.9/90.5%`!).
- **6-DoF Stereo-PnP Relocalization**:
  - **`XFeat 480x640` (geo prior)**: **`100.0%` fix30** (`212.5` inliers, **`0.059 m` med / `0.171 m` p90**), `43.1 ms` total laptop (`10.9x` faster extraction than SuperPoint `480x640`'s `238.8 ms`!).
  - **`XFeat 480x640` + `GeM-192` (kidnapped, ZERO prior)**: **`97.4%` fix20 / `94.8%` fix30** (`149.5` inliers, `0.120 m` med / `0.576 m` p90).
  - **Harsh Dim/Yaw-Blur Stress (`0.35x` dim + 7 px blur + gain noise + CLAHE)**: **XFeat `97.4%` fix20 / `92.2%` fix30** (`88.5` inliers) vs SuperPoint `60.3% / 37.1%` (`23.5` inliers) vs ORB `85.3% / 78.4%`.
  - **Cross-Lighting Gamma-2.2 + 5 px Blur (NO CLAHE vs CLAHE map)**: **XFeat `100.0% / 100.0%`** (`185.5` inliers) vs SuperPoint `87.9% / 68.1%` (`42.0` inliers) vs **ORB `4.3% / 0.0%`** (`7.0` inliers — total collapse!).

### 3. Real Belly Fisheye Floor Homography (`data_bench/belly_20261218/belly_20261218_193902_0000.mkv`, `40` wide-baseline pairs)
- **`XFeat 256x320`**: **`100.0%` fix20**, **`538.0` med inliers** (`3.0x` SuperPoint `240x320`'s `179.5`, `1.75x` ORB's `308.0`), **`7.3 ms`** laptop (`~7.9 ms` est Nano FP16).
- **`XFeat 480x640`**: **`100.0%` fix20**, **`667.5` med inliers**, `17.3 ms` laptop (`~24.9 ms` est Nano FP16).

