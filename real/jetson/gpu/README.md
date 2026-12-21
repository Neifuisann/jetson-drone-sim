# Jetson Nano Maxwell (`sm_53`) CUDA & C++14 Perception Acceleration (`real/jetson/gpu/`)

Date: 2026-12-19

Unlocks the Jetson Nano 4 GB's idle 128-core Maxwell GPU (`Tegra X1 / GM20B`, Compute Capability `sm_53`, CUDA 10.2, JetPack 4.6.1 / L4T R32.7.1) and replaces Python/NumPy bottlenecks with a unified C ABI (`include/drone_gpu_api.h`) backed by:

1. **`libdrone_gpu_cuda.so`** — Custom CUDA 10.2 `sm_53` kernels (`-arch=sm_53 -O3 --use_fast_math`).
2. **`libdrone_gpu_cpu.so`** — Portable C++14 shared library (`-O3`, ARM64 Cortex-A57 NEON on Nano / AVX2 on laptop).
3. **Pure NumPy / OpenCV fallback** — Automatic, zero-dependency fallback inside `accel.py` (Python 3.6 compatible).

Select backend at runtime via `DRONE_GPU_BACKEND=auto|cuda|cpp|cpu` (default: `auto` -> CUDA -> C++ CPU -> NumPy).

---

## 1. Tegra X1 (`sm_53`) Memory Architecture & NVIDIA VPI 1.2 Analysis

### Tegra X1 (`sm_53`) Memory Rules
- **No hardware I/O coherency on `sm_53`** (I/O coherency arrived on Xavier `sm_72+`). Although the Nano shares 4 GB LPDDR4 (25.6 GB/s) between its 4× Cortex-A57 CPUs and 1 SM × 128 Maxwell CUDA cores:
  - **`cudaMalloc` device memory** is cached in Maxwell's **256 KB L2 + 48 KB/SM read-only `__ldg()` cache**. All multi-read / random-access tables (`DroneCsmMap` distance LUT & BnB pyramid levels, 8×8 CLAHE tile CDFs = 16 KB, depth range histograms) live in persistent `cudaMalloc` allocations. Notably, a 400×400 `uint8` CSM LUT is **160 KB**, fitting 100% inside Maxwell's 256 KB L2 cache.
  - **`cudaHostAllocMapped` (zero-copy pinned memory)** is used **strictly for single-pass read-once/write-once streaming buffers** (640×480 IR/depth frames, small output vectors), always paired with explicit `cudaStreamSynchronize()` before CPU read-back to avoid stale non-coherent cache reads.
  - **`cudaMallocManaged` is intentionally avoided** (triggers software page-fault storms under CUDA 10.2 on `sm_53`).
  - All kernels execute on a dedicated non-blocking `cudaStream_t` (`cudaStreamNonBlocking`) so perception kernels never stall TensorRT inference streams.

### NVIDIA VPI 1.2 (JetPack 4.6.1 / L4T R32.7.1) Findings
- VPI 1.2 ships natively with JetPack 4.6.1 (`libnvvpi1`, `vpi1-dev`, `python3-vpi1` under `/opt/nvidia/vpi1`).
- **Nano hardware backends**: **CPU**, **CUDA** (Maxwell `sm_53`), and **VIC** (Video Image Compositor). **No PVA** and **no OFA** exist on Jetson Nano (PVA/OFA requests fail on Nano).
- **Optimal VPI split on Nano** (implemented with OpenCV fallback in `vpi_backend.py`):
  - **VIC (`vpi.Backend.VIC`)**: 0% CPU / 0% GPU fixed-function rescale & format conversion (belly 640×360 -> 160×90, depth 640×480 -> 80×60 preview).
  - **CUDA (`vpi.Backend.CUDA`)**: Pyramidal LK Optical Flow (`vpi.optflow_pyr_lk`) for `belly_flow.py` (opt-in via `BELLY_USE_VPI=1` or `Tracker(..., use_vpi=True)`).
- **Docker passthrough** (see `Dockerfile.gpu`): requires `--runtime nvidia` plus `/dev/nvhost-ctrl`, `/dev/nvhost-ctrl-gpu`, `/dev/nvhost-gpu`, `/dev/nvhost-vic`, `/dev/nvmap`, and read-only mount `-v /opt/nvidia/vpi1:/opt/nvidia/vpi1:ro`.

---

## 2. Kernels & Interfaces

| Kernel | Files | Purpose & Consumers |
|---|---|---|
| **A. Fused IR LUT + Tile-CLAHE + Glare + ROI/Texture** | `ir_tone_cpu.cpp`, `ir_tone_cuda.cu`, `rs_ir_pub.py` | Single-pass LUT + OpenCV-compatible 8×8 tile CLAHE (constant-mem LUT, shared-mem 256-bin tile histograms, 16 KB L1-cached CDF bilinear interpolation, zero intermediate frame buffer) + glare bbox/soft-clamp + Zhang ICRA 2017 Sobel gradient + real-time 4×5 visual texture & FAST-9 richness (`left/center/right_richness`) + saturated-depth mask. |
| **B. Correlative Scan Matcher (CSM) & BnB** | `csm_cpu.cpp`, `csm_cuda.cu`, `accel.py` | Persistent `CsmMapHandle` (float32 or uint8 LUT + `O(H*N)` dyadic max-pooled pyramid). Shared-memory rotated scan tile (`<= 2 KB/block`) evaluates 4,000–16,000 `(dx, dy, dyaw)` poses against L2-resident LUT (`csm_search_grid`, `csm_bnb_score_nodes`, `csm_bnb_search`) with exact `scan_loc.py` flattening & parity. |
| **C. Fused D430 Depth Obstacles + Virtual 2D LiDAR** | `depth_cpu.cpp`, `depth_cuda.cu`, `depth_obstacle.py` | 100% bit-exact (`0 cm` diff) 3D levelled polar obstacle bins (`depth_obstacles`), optional 4-neighbor flying-pixel & IR-saturation outlier filter, and levelled yaw-only body FLU Virtual 2D LiDAR slice (`depth_virtual_lidar` -> `(pts_xy [K,2], ranges [K], angles [K])` REP-103 CCW) for sparse-scan fusion (`< 20` S2 Pro hits). |
| **D. Belly Flow Hotspots + VPI PyrLK** | `belly_cpu.cpp`, `belly_cuda.cu`, `belly_flow.py`, `vpi_backend.py` | Zero-allocation 5×5 Sobel Shi-Tomasi min-eigenvalue (`belly_local_min_eig`), zero-mean patch NCC (`belly_patch_ncc`), 1/4-scale specular glare mask (`belly_specular_mask`), and opt-in VPI 1.2 CUDA PyrLK optical flow. |

---

## 3. Flight #11 VIO Feature Starvation Diagnosis & Front-End Results

Analysis of Flight #11 (`data_bench/flight_sessions/20261219_202902/jetson/vio_live.log`, `rec_20261209_103835`, `belly_flow_20261209_173612.csv`):
- **Airborne `ToneMapper` CPU bottleneck -> 1,346 IR overruns**: On the ground, `depth masked (IR >= 250)` was 31–45% (`> glare_max_frac = 5%`), skipping glare soft-clamp (`14–15 Hz`). Airborne, saturated area dropped to `0.4–4.1%` (`< 5%`), triggering `ToneMapper` glare soft-clamp + `CLAHE(1.2)` on BOTH 640×480 frames on CPU every frame -> **1,346 clean IR overruns** across the session (`8.2–12.5 Hz` airborne; in Flight 2 / RTH 2 `rec_20261209_103835`: **12.24 Hz**, **21.6% (`482/2227`) inter-frame gaps > 100 ms**, p90/p95 `dt = 133.4 ms`, max `266.7 ms`, stamp lag `118–335 ms`) while pinned at `exp = 14000 us, gain = 248`.
- **`belly_flow.py` CPU starvation**: `proc_ms p50 = 42.0 ms`, `p95 = 118.5 ms`, `max = 455.0 ms` (vs 66.7 ms budget at 15 fps).
- **Offline feature-survival benchmark on real dim gain-248 hall IR bags** (320×240 OpenVINS half-res, 5×4 grid, 120 stereo pairs each):
  - `rec_20261202_121922` (`exp=12000 us, gain=248, grey=64`):
    - Baseline `CLAHE(1.2) + FAST(10)` @ 15 Hz: `FAST p10/50/90 = 161/303/383`, `KLT_ok p10/50 = 76/110`
    - Simulated 2× overrun drop (10 Hz yaw): `KLT_ok p10/50 = 62/89` (`-18.4% / -19.1%`)
    - Adaptive CLAHE (`1.2..2.4` only when `texture_score < 28`, `--adaptive-clahe`) + `FAST(10)` @ 15 Hz: `FAST p10/50/90 = 195/309/391`, `KLT_ok p10/50 = 91/116` (`+19.7%` p10 KLT, no p90 corner blowup)
    - Adaptive CLAHE (`1.2..2.4`) + `FAST(7)` @ 15 Hz: `FAST p10/50/90 = 377/548/656`, `cells p10/50 = 18/20`, `KLT_ok p10/50 = 124/150` (`+63.2%` p10 KLT, still 6.2× below `log85`'s 4,084-corner cliff)
  - `rec_20261204_131232` (`exp=14000 us, gain=248, grey=94`):
    - Baseline `CLAHE(1.2) + FAST(10)` @ 15 Hz: `KLT_ok p10/50 = 103/116` (drops to `79/90` under 2× overrun)
    - Adaptive CLAHE (`1.2..2.4`) + `FAST(7)` @ 15 Hz: `FAST p10/50/90 = 346/390/447`, `KLT_ok p10/50 = 119/143` (`+15.5% / +23.3%`, 9.1× below `log85` cliff)

---

## 4. Benchmarks & Honest Jetson Nano Budget

### A. Measured Laptop Numbers (AMD Ryzen 5 7530U, Ubuntu 24.04, `g++ 13.3.0 -O3`, 1T OpenCV vs `libdrone_gpu_cpu.so`)

| Operation (real `data_bench/` inputs) | Python / OpenCV (1T) | `libdrone_gpu_cpu.so` | Speedup | Numerical Parity |
|---|---:|---:|---:|---|
| IR ROI stats + Zhang Sobel grad (`640×480`) | ~0.22 ms | ~0.05 ms | ~4.4× | `p50=0.0`, `sat=0.0`, `grad=0.0000` |
| IR Stereo Pair LUT+CLAHE+Glare+Texture (`2×640×480`) | 3.48 ms (no tex) | 3.18 ms (+tex) | 1.10× | `max_diff <= 1 DN`, `98.86%` exact |
| Depth Obstacles (`640×480`, step 4 -> 72 bins) | 0.203 ms | 0.071 ms | **2.87×** | **`0 cm` max diff (`100.00%` exact)** |
| Depth Virtual 2D LiDAR Slice (`640×480`, 79 rays) | — | 0.068 ms | — | `max_r_diff < 1e-6 m` vs NumPy |
| Dense CSM (`15,129` poses × 81 pts, `auto_map`) | 2.93 ms | 1.00 ms | **2.93×** | `max_diff = 3.8e-5` |
| BnB 360° Global Reloc (`auto_map`, `xy=2.4 m`) | 7.59 ms | 1.62 ms | **4.68×** | BnB node scores `<= 7.6e-6` |
| Belly `_local_min_eig` (`160` pts, `blur3=True`) | 0.296 ms | 0.029 ms | **10.12×** | `max_diff = 2.91e-10` |
| Belly `_patch_ncc` (`160` pts, 5×5) | 0.166 ms | 0.029 ms | **5.81×** | `max_diff = 4.17e-7` |

### B. Analytical Jetson Nano (`Tegra X1 / GM20B sm_53`, 128 cores @ 921 MHz, 25.6 GB/s LPDDR4) Estimates
*(Not yet measured on physical Jetson Nano hardware; derived from GM20B memory bandwidth 25.6 GB/s, 117.9 GFLOP/s FP32, and measured Dec 12–19 Nano CPU baseline of ~290/400%.)*

| Workload (Nano rate) | Baseline Nano CPU (% of 1 core) | Projected Nano CPU w/ CUDA/C++ | Analytical `sm_53` GPU time / frame | Analytical `sm_53` GPU duty |
|---|---:|---:|---:|---:|
| `rs_ir_pub.py` ToneMapper + CLAHE + glare + mask (15 Hz) | 82% (57–70 ms/pair -> 1,346 overruns) | ~30–40% (capture + ROS pub only) | ~1.2–1.8 ms/pair | ~2.3% |
| `obstacle_px4.py` / `depth_obstacle.py` + Virtual LiDAR (10 Hz) | 22% | ~14–16% (DDS + persistence) | ~0.4–0.7 ms/frame | ~0.6% |
| `pos_supervisor.py` CSM / BnB reloc (6 Hz; 16k poses burst) | 24–26% (spikes 40–120 ms reloc) | ~16–20% | ~0.4–0.9 ms (16k poses) | ~0.5–1.5% |
| `belly_flow.py` eig + NCC + VPI CUDA PyrLK (15 Hz) | 27–35% (p50 42 ms, p95 119 ms) | ~10–15% (with VPI PyrLK) | ~1.2–2.0 ms/frame | ~2.3% |
| **Stack Total (w/ OpenVINS 35%, gst 18%, rest 70%)** | **~290 / 400%** | **~200–225 / 400%** | — | **~6–10% steady (~15% peak)** |

### C. Unified 4 GB LPDDR4 Co-Residency Budget (with `@neural-rl` XFeat-TRT)
- Headless L4T R32.7.1 OS + dockerd: **~550–650 MB**
- Existing `drone-ros:vio` + host services (`belly_cam`, `bench_ctl`, `wfb`): **~950–1,250 MB**
- Per-process CUDA 10.2 primary context overhead on L4T R32.7.1 is **~55–65 MB/process**:
  - `rs_ir_pub.py` CUDA context + double buffers: **~70 MB**
  - `pos_supervisor.py` CUDA CSM context + persistent pyramid (or `libdrone_gpu_cpu.so` at 0 MB GPU): **~0–70 MB**
  - Optional `belly_flow.py` VPI/CUDA context: **~0–70 MB**
  - `@neural-rl` XFeat-TRT FP16 + 550-KF lite map (`max_workspace_size <= 64 MB`): **~120–165 MB**
- **Combined Total**: **~2.0–2.35 GB / 3.96 GB** (**~1.6 GB free headroom**, zero swap pressure), **> 80% Maxwell GPU headroom** for on-demand XFeat-TRT relocalization.

---

## 5. Build & Verification Commands

```bash
# Laptop or Jetson CPU library (C++14 + AVX2/NEON):
make -C real/jetson/gpu cpu

# Jetson Nano CUDA sm_53 library (requires /usr/local/cuda-10.2/bin/nvcc):
make -C real/jetson/gpu CUDA_ARCH=sm_53 all

# Or via CMake:
cmake -S real/jetson/gpu -B real/jetson/gpu/build && cmake --build real/jetson/gpu/build -j2

# Run offline parity, unit, Python 3.6 AST, CUDA syntax, and microbenchmark suite:
MAVLINK20=1 python3 -m pytest real/laptop/test_gpu_accel.py -v
```

## 6. What Requires Jetson Nano Hardware Verification
1. Native `nvcc -arch=sm_53` compilation of `libdrone_gpu_cuda.so` on L4T R32.7.1 / CUDA 10.2 (all 4 `.cu` files passed host `g++ -std=c++14 -Wall -Wextra -fsyntax-only` type-checking against CUDA 10.2 signatures, but `nvcc` is absent on this laptop).
2. Physical Maxwell `sm_53` kernel latencies, GPU duty cycle (`tegrastats`), per-process CUDA context RAM, and zero-overrun verification on `rs_ir_pub.py --profile-ir` during a 60 s disarmed + flight run.
3. VPI 1.2 Docker passthrough (`/dev/nvhost-vic`, `/opt/nvidia/vpi1`) and `BELLY_USE_VPI=1` accuracy/latency on real belly camera stream (`belly_flow.py`).
4. Live OpenVINS replay / flight A/B with `--adaptive-clahe` and `fast_threshold: 7..8` in dim night hall lighting.

## References
- Fontana, E. & Lodi Rizzini, D. (2023). *Accurate Global Point Cloud Registration Using GPU-Based Parallel Angular Radon Spectrum* (`Cud-ARS`), Sensors 23(8).
- Hess, W. et al. (2016). *Real-Time Loop Closure in 2D LIDAR SLAM* (Google Cartographer Correlative Scan Matcher & Branch-and-Bound), ICRA 2016.
- Zhang, Z., Forster, C., & Scaramuzza, D. (2017). *Active Exposure Control for Robust Visual Odometry in HDR Environments*, ICRA 2017.
- NVIDIA VPI 1.2 Documentation (JetPack 4.6.1 / L4T R32.7.1) & CUDA C++ Programming Guide (Tegra X1 / Maxwell `sm_53` Shared Memory & Non-Coherent Mapped Memory).
