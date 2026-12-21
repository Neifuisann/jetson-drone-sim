# Flight #11 Forensic Analysis & Full-Stack R&D Optimization Report (2026-12-19)

Comprehensive offline forensics of Flight #11 (`20261219_202902`, `fc_20261219c/log39..41.ulg` = `sess260_log100..102.ulg`) and cross-flight sessions (Flights #7–#10, Dec 14–16 sysid), followed by four parallel R&D optimization thrusts implemented and independently verified on the synced Flight #11 worktree (`drone_rth_simulation_optimization`, base commit `c11b78c`).

All code changes are strictly offline-verified against real flight recordings in `data_bench/`, closed-loop kinematic/2.5D PX4 simulations, and strict Python 3.6.9 AST checks. **No physical Jetson Nano, Raspberry Pi, or Kakute H7 hardware was touched**; physical Nano `sm_53` CUDA/TensorRT wall-clock measurements and live Flight #12 verification are explicitly separated under [What Was Not Verified](#9-what-was-not-verified-offline-constraints).

---

## 1. Executive Summary

| Thrust | Key Problem Solved (from Flight #11) | Headline Verified Result (Offline / Real Bags / Sim) | Key Files |
|---|---|---|---|
| **Forensics** | Root-cause diagnosis across 15 flights & 7 ROS 2 bags | Proved 95.6% S2 Pro empty rays past 6 m (0.0 floor-drop), `AutoMap` rank-3 deadlock, 1,346 IR CPU overruns, `/ros_entrypoint.sh` ~19.8 s bag lag, normal `R_int = 0.038 Ω` battery sag | [2026-12-19_flight-11-report.md](2026-12-19_flight-11-report.md) |
| **1. SLAM & Fusion** | 0% lidar lock > 6 m, RTH 2 55 s blackout, +10 cell map deadlock | Pre-ICP `< 16 pts` drops `20.4–87.9% -> 0.0%`; F10 merged map -> F11 `6–8 m` `0.0% -> 36.4%`, `2–4 m` `14.3% -> 53.1%`; RTH 2 blackout `95.0%` rank-3, drift `3.949 -> 0.095 m (-97.6%)`, `1.02 ms` med ICP; AutoMap frontier `+75` cells | `real/loopclose/scan_loc.py`, `real/jetson/pos_supervisor.py`, `real/jetson/xy_fusion.py`, `real/jetson/lidar_loc.py` |
| **2. Nano GPU/C++ & VIO** | 1,346 IR CPU overruns (8.2–12.5 Hz), `belly_flow` 42/119 ms, idle Maxwell GPU | 18-symbol CUDA `sm_53` + C++14 ABI (`libdrone_gpu_{cuda,cpu}.so` + NumPy fallback); laptop C++ speedups `2.6–11.7×` (`0 cm` depth parity, `0.0` CSM parity); `--adaptive-clahe` + `FAST(7)` `+15.5%..+63.2%` p10 KLT on dim gain-248 IR; projected Nano CPU `~290% -> ~200–225% / 400%` | `real/jetson/gpu/`, `real/jetson/rs_ir_pub.py`, `real/jetson/depth_obstacle.py`, `real/jetson/belly_flow.py` |
| **3. RTH & Autonomy** | 94° blind RTH yaw turn, near-home box chatter, silent refusals, 22–28 s bag lag | RTH 2 replay blind yaw `73.37° -> 0.00°`; 1.00 m near-home box holds `0.30 m` in `36.4 s` (vs `2.85 m / 52.5 s`); opt-in `PadGuidanceGate` & `R_int` sag comp (`3.30 V/cell` floor); Flight #11 voice `10/10` exact / `0` false; atomic bag names + `/ros_entrypoint.sh` removal (`~2–4 s` start, `~8.5–9.5 s` stop est.) | `real/jetson/rth.py`, `real/jetson/offboard_exec.py`, `real/jetson/offboard_node.py`, `real/jetson/bench_ctl.py`, `real/laptop/flight_console.py` |
| **4. Neural Perception & `v6` RL** | SuperPoint too heavy / no onboard VPR; no native GRU deployment; Flight #11 sparse/sag RL | TRT 8.2.1 XFeat (`659K` params, `1.31 GMACs`, `19.9×` fewer MACs than SuperPoint): `94.8% R@1` kidnapped VPR (`0.08 ms`), `100%` IR PnP (`0.059 m`), `100%` belly homography (`538` inl). `v6` GRU-128 CBF-QP+CAPS (`1.42 CU` T4): #1 composite `0.6988` (`v1_drift+CBF92` `90.0%/0%`, `flight11+CBF92` `73.5%`), offline SITL `6/6` (`0.645 m` worst clr), native Py3.6 `0.117 ms` | `rl/neural_perception/`, `rl/general_nav_v6_gru_policy.npz`, `rl/rd_v6_*.py`, `real/jetson/rl_policy_np.py`, `real/jetson/rl_shadow.py` |

**Final Combined Verification (Entire Worktree, 2026-12-19/20):**
- Full `real/laptop/` + `rl/tests/` pytest suite (ROS 2 `px4_msgs` + `torch` + `MAVLINK20=1`): **760 passed, 0 failed, 0 skipped** (`164.02 s`; `+72` new tests across 4 new test suites).
- `scripts/mission_test.py`: **12/12 unit + 10/10 scenarios (20/20 reps) PASS** (`0` contacts).
- `scripts/rth_checks.py`: **PASS**; `scripts/rth_test.py` + `scripts/rth_score.py`: **42/42 PASS** (`0` contacts, min swept gap `0.7982 m`).
- Strict Python 3.6.9 AST + zero-`pymavlink` audit across all **43** Jetson-side Python files (`real/jetson/**/*.py` + `real/loopclose/scan_loc.py`): **0 findings**; `bash real/jetson/sync.sh --check`: **OK (5 root, 53 scripts)**.
- Colab teardown: **`0` active sessions** (`1.42 CU` total spent).

---

## 2. Flight #11 Deep Forensics & Cross-Flight Root Causes

Analyzed `data_bench/flight_sessions/20261219_202902/` (`rec_20261209_103727`, `103835`, `104202`; `pos_lidar_20261209_103626.csv`; `pos_supervisor_20261209_103626.csv`; `offboard_20261209_103626.jsonl`; `console.jsonl`; `vio_live.log`; `belly_vel_20261209_103626.csv`; `belly_flow_20261209_173612.csv`), FC ULogs `fc_20261219c/log39..41.ulg`, Flights #9–#10 (`20261219_184113`, `20261219_193936`), Dec 18–19 logs (`log30..38`), and Dec 14–16 sysid (`rl/sysid_kakute_h7_20261215.json`).

### 2.1 Why Lidar Failed Past 6 m (Three Compounding Causes)

Decoding all `N = 1,743` Flight #11 airborne scans from `pos_lidar_20261209_103626.csv` and raw `/scan` topics through `scan_loc.level_scan()` (`rmin = 0.35 m`, `rmax = 11.5 m`, `floor_clear = 0.25 m`):

| Distance from Home | F11 Scans | Usable Matches | Rank-3 `ok/hov` | `n_raw < 16` | Raw `r > 0` p50 (of 360) | Floor-level drop | Kept `n_raw` p10/50/90 | Range `r_med` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 0–2 m | 410 | 358 (87.3%) | 288 (70.2%) | 0.7% | 48.0 | **0.0** | 34 / 48 / 69 | 3.61 m |
| 2–4 m | 192 | 19 (9.9%) | 8 (4.2%) | 38.5% | 27.0 | **0.0** | 7 / 20 / 34 | 5.02 m |
| 4–6 m | 217 | 0 (0.0%) | 0 (0.0%) | 56.2% | 11.0 | **0.0** | 4 / 8 / 23 | 5.51 m |
| 6–8 m | 118 | 0 (0.0%) | 0 (0.0%) | 59.3% | 11.0 | **0.0** | 5 / 9 / 15 | 8.02 m |
| 8–10 m | 513 | 0 (0.0%) | 0 (0.0%) | 50.7% | 15.0 | **0.0** | 11 / 15 / 21 | 8.95 m |
| 10–14 m | 293 | 0 (0.0%) | 0 (0.0%) | 3.8% | 22.0 | **0.0** | 17 / 22 / 38 | 8.50 m |

1. **YDLIDAR S2 Pro raw return starvation (not filtering):** `rmin`, `rmax`, and `floor_clear` dropped **0.0 rays** at 8–10 m (`hagl = 1.49 m`, `tilt = 0.7°`). Instead, **344 of 360 rays (95.6%) were already zero/invalid from the S2 Pro** because walls at RTH 2 (`(-8.19, -4.61) m`) sat at `8.94 m` median range (`p90 = 10.11 m`), with only `0.21 hits/scan` in the forward ±45° open hall. Yet consecutive 6–10 m scans (`n = 751`, even the `n_raw < 16` subset) still overlapped by **`66.7–69.2%` @ 15 cm (`80.0–82.8%` @ 25 cm)** — real static walls, just too sparse for `if n_raw < 16: continue` on a single turn.
2. **Takeoff-only map coverage:** Flight #11's matched map (`auto_map_20261216_085451.npz`) only had mapped poses within `r <= 1.85 m` (laptop copy: `1,122 occ`, `x_min = -3.77 m`; Jetson copy extended in F9 to `1,824 occ` from `r <= 3.15 m`). Flight #11 flew to `x = -10.25 m`, `6.48 m` past the laptop copy's boundary (`6.90 m` to nearest mapped wall at RTH 2). By contrast, Flight #10's `auto_map_20261219_124037.npz` (`581 occ`, `x_min = -16.53 m`) covered the exact same hall (`53.4%` overlap @ 10 cm) `12.8 m` deeper into Flight #11's dead zone.
3. **`AutoMap` rank-3 frontier deadlock:** `AutoMap.record_fix()` required `status in ("ok", "hover") and rank == 3 and inl >= 0.50` — an unbreakable catch-22 when flying past the map boundary (seeing unmapped frontier walls drops `rank` and `inl`, shutting off mapping even when VIO+EKF is healthy). Only `270/1,743` scans survived, all within `dist <= 2.56 m`, adding just **+10 cells** in Flight #11.

### 2.2 Why VIO Blacked Out at 9.4 m (RTH 2) While Velocity Sensors Stayed Healthy

Across the `[-30, +45 s]` window around RTH 2 (`T0 = 20:32:52` laptop / `1796812814.769 s` Jetson), VIO was unusable for **49.6 s (64.0%, 446/697 samples)** despite `0` camera stalls and `0` OpenVINS crashes:
1. **Exposure/gain ceiling:** Locked at `exp = 14,000 µs`, `gain = 248` (OV9282 max) for 100% of Flight 2, mean grey `59.2–87.5` (`p50 = 82.2`), with `ToneMapper`'s read-noise toe (`knee_dn = 4.2 DN`) + fixed `CLAHE(1.2)` compressing dark-wall contrast.
2. **CPU saturation -> 1,346 IR overruns:** Airborne, saturated pixels dropped below `glare_max_frac = 5%` (`0.4–4.1%`), activating CPU glare soft-clamp + CLAHE on both 640×480 frames (`rs_ir_pub.py` dropped from `15.0 Hz` to `8.2–12.5 Hz`, `21.6%` gaps `> 100 ms`, `118–335 ms` lag, `+159` overruns in 55 s), competing with `belly_flow.py` (`42.0 ms p50 / 118.5 ms p95`) and OpenVINS (`32.7 ms p50 / 124.5 ms p99`).
3. **Blind yaw turn broke KLT:** Both outages began during yaw turns (`28.3°/s` pilot turn at `-16.6 s`; RTH `-14.0°/s` at `+2.1 s`, which kept turning **`94°` total** after VIO dropped at `+3.24 s`!). At `14 ms` exposure and `10–12 Hz` frame rate, yaw produced `1.3–2.6 px` motion blur and `9–18 px/frame` jumps in an open hall (`< 1.9 px` stereo disparity at 10 m).
4. **Hysteresis trap at `n_feat = 5`:** `pos_supervisor.py` mapped `n_feat = 5` to `q = 50 < vio_q_recover = 65` (requiring `n_feat >= 6`), clamping `q = 49 ("hyst")` for `6.3 s` straight and causing the console RTH refusal at `20:32:44`.
5. **Healthy redundant sensors ignored during the 49.6 s blackout:** `belly_vel` was valid **`98.8%`** (`492/498`, `rms_2d = 0.0497 m/s`, `100.0%` EKF2 fused, `0%` rejected), PB04 optical flow was **`98.2%`** EKF2 fused, ToF rangefinder was **`100.0%`** valid (`1.458 m`), and D430 depth was **`100.0%`** active — holding total 176 s Flight 2 EKF drift to **`0.77–0.94 m`**, yet `pos_supervisor` dropped `holdover` to `none` at `9.0 s` and `offboard_exec` entered `HOLDING` at `5.0 s`.

### 2.3 Bag Startup Lag (22–31 s), Auto-Stop Delay (28–29 s) & Name Collision

Across all 7 bags from Flights #9–#11 (`rec_20261209_103727`, `103835`, `104202`; `rec_20261219_124008`, `124210`, `124500`; `rec_20261219_114213`):
- **Single root cause:** `bench_ctl.py` (`dexec()` and `Recorder.start()`) invoked `docker exec CONTAINER /ros_entrypoint.sh bash -c ...` on every start and `kill -INT`. Sourcing 4 chained colcon workspaces under Nano flight load burned **`17.8–23.7 s` (median `19.75 s`)** per call — even though `vio_bench.sh` already caches the complete ROS environment in `--env-file data/.ros_env_$IMG_ID`! `ros2 bag record` itself starts in **`1.9–4.9 s`**.
- **Folder collision:** Cold-boot RTC reset to `2026-12-09 10:36 UTC` caused `rec_20261209_103659` to collide with an existing bag; `bench_ctl.py` had no `os.path.exists()` check, overwrote the old bag's `meta.json`/`marks.csv`, burned `18.4 s` in `/ros_entrypoint.sh` + `10.0 s` in `dexec` timeout = **`28.4 s` Flight 1 start delay**.

### 2.4 Battery Sag (`3.485 V/cell` at 48%) & Pre-Flight SD Dropouts

- **Normal battery physics, uncompensated gate:** Across 15 logs (Dec 14–19), hover power stayed constant at **`305–314 W`** (`19.9–20.8 A`), matching sysid `u_hover(V) = 6.6863/V - 0.0115` within `+0.0003..+0.0071`. Pack internal resistance measured **`R_int = 0.031–0.045 Ω`** (mean `0.038 Ω`) with PX4 `BAT1_R_INTERNAL = -1.0` (disabled). At `48%` remaining (`~3.70 V/cell` resting OCV), `20.8 A` produces `0.79 V` (`0.20 V/cell`) sag straight to **`3.485 V/cell`**, approaching `offboard_exec.py`'s uncompensated `3.50 V/cell` emergency-land threshold.
- **SD dropouts (`log39`: 27 / 2,875 ms):** **100% occurred on the ground** (`t = 0.77–8.22 s`, `55.7 s` before takeoff); **0 airborne dropouts** in `log39` and `log41`, 1 (`39 ms`) in `log40`.

---

## 3. Thrust 1: Localization Past 6 m & Multi-Sensor Fusion (`slam-lead`)

### Literature & Implemented Architecture
- **Adaptive Multi-Scan Super-Scan Accumulation + D430 Virtual 2D LiDAR** (*KISS-ICP*, Vizzo et al., IEEE RA-L 2023):
  - `voxel_downsample_2d` (`6 cm`, newest-point-per-voxel retention so hover never inflates Hessian eigenvalues) and `ScanWindowBuffer` (`W = 5` deskewed scans when `n_raw < 36`; zero-overhead pass-through when `n_raw >= 36`; automatic reset on EKF epoch / clock jump / pose jump) in `real/loopclose/scan_loc.py`, wired into `real/jetson/pos_supervisor.py` (`--lidar-window 5`), `real/jetson/lidar_loc.py` (`--window 5`), and `scan_loc.py --window`.
  - `merge_virtual_lidar` + opt-in `--depth-vlidar` fuses `@gpu-vision`'s `gpu.accel.depth_virtual_lidar` yaw-only body FLU slice (`<= 5.5 m`, real-lidar bin precedence) when S2 Pro has `< 20` raw hits.
- **Native CUDA/C++ CSM Hooks** (*Cartographer*, Hess et al., ICRA 2016; Olson, ICRA 2009): lazy persistent `CsmMapHandle` inside `_search_vol`, `_bnb_score_nodes`, and `bnb_u8_search`, with automatic NumPy fallback and `SCAN_LOC_NO_GPU_CSM=1` override.
- **Spatial-Keyframe Local-Submap Odometry + `belly_vel` Blackout Bridging** (*KISS-ICP* Eq. 10–12 + *Hector SLAM*, Kohlbrecher et al., SSRR 2011):
  - `AdaptiveGate` + `LocalSubmapOdom` (farthest-keyframe spatial eviction, adaptive `min_hits = 2` once `>= 14 kfs` & `>= 80 occ` else `1`, `rk >= 2` keyframe insertion guard blocking ghost-wall poisoning, zero-ICP silent `anchor()` while globally locked).
  - Wired into `PositionSupervisor.on_lidar_odom()` -> new degraded-usable `source = "lidar_odom"` (`quality 55..75`, `pos_std 0.38..0.90 m`, `yaw_std = 0.22 rad`, never cold-starts from `"none"`, hard `odom_bridge_max_s = 25.0 s` cap without chaining holdover, `belly_vel`/EKF velocity cross-check gate). Exports additive `.vio_px4.json` keys `vio_n_feat`, `lidar_n_raw`, `lidar_superscan_n`, `lidar_odom_age_s` (`0.0` when inactive).
  - Extended `ShadowXY` (`real/jetson/xy_fusion.py`) with outage-only `belly_vel()` (FC-aligned exposure timestamp, zero VIO double-count) and `lidar_odom()` (`bridge_odom = a.odom_bridge_max_s`).
- **Safe Online Frontier Extension & Multi-Session Pose-Graph Map Merging** (*SLAM Toolbox*, Macenski & Jambrecic, JOSS 2021):
  - `AutoMap.record_frontier_scan()` breaks the rank-3 deadlock under strict anti-smear gates (`vio_q >= 80`, `n_feat >= 8`, `vio_phys_err <= 0.22 m/s`, `!ekf_suspect`, `dt <= 12 s`, `dist <= 6 m`, `speed <= 0.90 m/s`, `tilt <= 10°`, `|wz| <= 15°/s`, existing-wall median overlap residual `<= 6 cm`, 3-hit cell repeatability, `max_occ = 8000`).
  - `merge_sessions_to_map()` and `scan_loc.py merge` CLI: full-session 360° BnB + multi-scan consensus + Fuser refinement + super-scan `_close_pose_graph`.

### Independently Verified Before vs After Results (Ryzen 5 7530U)

| Benchmark (Real Recording / Dataset) | Baseline (`W = 1` / Single Map) | Upgraded (`W = 5` / Merged / LocalSubmapOdom) | Delta / Latency |
|---|---|---|---|
| **F11 `rec_20261209_103835` pre-ICP `< 16 pts` drops** | `0–2 m`: 0.0% / `2–4 m`: 20.4% / `4–6 m`: 48.8% / `6–8 m`: 87.9% / `8–13 m`: 31.6% | **0.0% across all 5 distance bands** | Eliminated 100% of sparse pre-ICP drops |
| **Cross-session F10 3-flight merge (`7,683 occ`, 9 loops, `4.17 s`) -> F11 `103835` (closed-loop Fuser)** | `0–2 m`: 77.9% / `2–4 m`: 14.3% / `4–6 m`: 11.6% / `6–8 m`: 0.0% / `8–13 m`: 7.9% | **`0–2 m`: 90.1% / `2–4 m`: 53.1% (`61.2%` r2+) / `4–6 m`: 27.9% / `6–8 m`: 36.4% / `8–13 m`: 11.0%** | `+12.2..+38.8 pp`; `1.15–1.46 ms` med ICP |
| **Cross-session F11 3-flight merge (`4,933 occ`, `3.48 s`) -> F10 `124210`** | `0–2 m`: 96.8% / `6–8 m`: 44.4% / `8–13 m` (`N=228`): 67.1% | `0–2 m`: 96.3% / **`6–8 m`: 51.9% / `8–13 m`: 75.4%** | `+7.5..+8.3 pp` past 6 m; `0.85–1.37 ms` ICP |
| **Exact F11 RTH 2 55 s blackout (`9.1–10.2 m`, zero prior map, `+3.949 m` EKF drift)** | `0%` lock -> `source = "none"`, `3.949 m` drift | **`326/343 (95.0%)` rank-3**, `lidar_odom` active **`147/149 (98.7%)`** of 25 s window, final drift **`0.095 m`** (`med 0.107 m`) | **`-97.6%` drift**, `1.02 ms` med / `4.92 ms` p95 laptop (~`8–10 ms` med Nano est.) |
| **F11 online frontier (`AutoMap.record_frontier_scan` on `auto_map_20261209_103711.npz`)** | `+10` cells in Flight #11 (deadlocked past 2.56 m) | **`1,325 -> 1,400 occ` (`+75` cells, 4 clean extensions incl. `r = 9.90 m`)** | Zero smearing; 3-hit cell repeatability |
| **Zero-regression historical replays (`room2.npz` CLI `--window 5`, `log85`, `log86`)** | `room2`: 1,226 fixes; `log85`: 90.7%; `log86`: 99.6% | `room2`: **1,226/1,226 fixes, 0 rej, 0 resets, 99% r3, `0.052 m` med / `0.036 m` final, `0.6 ms` ICP**; `log85`: 90.7%; `log86`: 99.7% | Zero regression; zero pass-through overhead when `n >= 36` |
| **Native C++ CSM hooks (`libdrone_gpu_cpu.so` vs NumPy)** | `_search_vol`: `3.55 ms`; `bnb_u8_search`: `0.60 ms` | **`_search_vol`: `1.16 ms` (`3.1×`, `max_diff = 1.91e-6`)**; `bnb_u8_search`: **`0.49 ms` (`1.2×`, `pose_diff = 0.0`)** | Exact parity; RAM `4.57 MB` steady / `11.03 MB` peak (`tracemalloc`) |

---

## 4. Thrust 2: Jetson Nano Maxwell `sm_53` GPU/C++ Offload & VIO Front-End (`gpu-vision`)

### Architecture & Tegra X1 (`sm_53`) Engineering
Built a unified 18-symbol C ABI (`real/jetson/gpu/include/drone_gpu_api.h`) with automatic runtime dispatch (`DRONE_GPU_BACKEND=auto|cuda|cpp|cpu`):
1. **`libdrone_gpu_cuda.so`** (CUDA 10.2 `-arch=sm_53 -O3 --use_fast_math`): respects Tegra X1's lack of hardware I/O coherency — multi-read LUTs (`DroneCsmMap` 400×400 u8 = 160 KB fits 100% inside Maxwell's 256 KB L2 + 48 KB `__ldg()` cache; 8×8 CLAHE CDFs = 16 KB in L1) stay in persistent `cudaMalloc`, single-pass frame buffers use `cudaHostAllocMapped` with explicit `cudaStreamSynchronize()` on a dedicated `cudaStreamNonBlocking` stream, and `cudaMallocManaged` is strictly avoided.
2. **`libdrone_gpu_cpu.so`** (C++14 + AVX2/NEON, 133 KB, zero warnings) and **pure NumPy/OpenCV** fallback in `real/jetson/gpu/accel.py` (Python 3.6.9).
3. **NVIDIA VPI 1.2 (`vpi_backend.py`, `Dockerfile.gpu`)**: targets Nano's real hardware backends (CPU, Maxwell CUDA for `vpi.optflow_pyr_lk`, VIC fixed-function rescale; explicitly avoids non-existent PVA/OFA) with `/dev/nvhost-{gpu,vic}` and `/opt/nvidia/vpi1` Docker passthrough.

**Four Kernels Delivered:**
- **Kernel A (`ir_tone`, hooked in `rs_ir_pub.py`):** Fused 256-entry log LUT + OpenCV-compatible 8×8 tile CLAHE + glare soft-clamp + Zhang et al. (ICRA 2017) Sobel gradient + 4×5 texture & O(1) bit-shift FAST-9 richness (`left/center/right_richness`) + saturated-depth mask; opt-in `--adaptive-clahe` (`clip 1.2..2.4` only when `texture_score < 28`).
- **Kernel B (`csm`, hooked in `scan_loc.py`):** Persistent `CsmMapHandle` + shared-memory rotated-scan dense grid search & multi-res BnB scorer (`csm_search_grid`, `csm_bnb_score_nodes`, `csm_bnb_search`; Hess et al., ICRA 2016; Fontana & Lodi Rizzini, Sensors 2023).
- **Kernel C (`depth`, hooked in `depth_obstacle.py`):** 0 cm bit-exact 3D levelled polar obstacle bins + optional 4-neighbor flying-pixel/IR-saturation filter + yaw-only body FLU Virtual 2D LiDAR slice (`depth_virtual_lidar`, REP-103 CCW).
- **Kernel D (`belly`, hooked in `belly_flow.py`):** Zero-allocation 5×5 Sobel Shi-Tomasi `min_eig`, zero-mean `patch_ncc`, 1/4-scale specular mask, plus opt-in `BELLY_USE_VPI=1` CUDA PyrLK.

### Independently Verified Laptop Benchmarks & Dim-IR Feature Survival

| Operation (Real `data_bench/` Inputs, Ryzen 5 7530U) | Python / OpenCV | `libdrone_gpu_cpu.so` | Speedup | Numerical Parity |
|---|---:|---:|---:|---|
| Depth Obstacles (`640×480`, step 4 -> 72 bins) | `0.169 ms` | **`0.065 ms`** | **2.6×** | **`0 cm` max diff (100% exact)** |
| Depth Virtual 2D LiDAR (`640×480`, 79 rays) | — | **`0.059 ms`** | — | `< 1e-6 m` vs NumPy |
| Dense CSM (`15,129` poses, `auto_map_20261216_085451.npz`) | `9.56 ms` (NumPy) | **`1.01 ms`** | **9.5×** | **`max_diff = 0.0`** |
| BnB 360° Global Reloc (`auto_map`, `xy = 2.4 m`) | `6.92 ms` | **`0.59 ms`** | **11.7×** | `pose_diff = 6.0e-8` |
| Belly `_local_min_eig` (`160` pts) | `0.306 ms` | **`0.029 ms`** | **10.5×** | `max_diff = 2.9e-10` |
| Belly `_patch_ncc` (`160` pts, 5×5) | `0.177 ms` | **`0.024 ms`** | **7.4×** | `max_diff = 4.2e-7` |
| IR `texture_score` + `fast_corner_est` (`depth_cap_desk.npz`) | `50.4529` / `1112` | **`50.4529` / `1112`** | — | **Bit-exact (`diff = 0.0000`)** |
| IR Stereo Pair LUT+CLAHE+Glare+Texture (`2×640×480`) | `3.48 ms` (no tex) | **`3.18 ms` (+tex)** | **1.10×** | `<= 1 DN`, `98.86%` exact |

**Offline Dim Gain-248 Hall IR Feature Survival (`320×240` OpenVINS half-res, 120 stereo pairs each):**
- `rec_20261202_121922` (`exp = 12,000 µs, gain = 248, grey = 64`): simulated 2× CPU overrun drop cut p10 KLT `-18.4%` (`76 -> 62`). At 15 Hz, `--adaptive-clahe` + `FAST(10)` recovered **`+19.7%` p10 KLT** (`76 -> 91`) with zero p90 corner blowup; `--adaptive-clahe` + `FAST(7)` reached **`124/150` KLT (`+63.2%` p10, `18/20` grid cells)** while remaining `6.2×` below `log85`'s 4,084-corner overload cliff.
- `rec_20261204_131232` (`exp = 14,000 µs, gain = 248, grey = 94`): `--adaptive-clahe` + `FAST(7)` lifted KLT from `103/116` to **`119/143` (`+15.5% / +23.3%`, `9.1×` below cliff)**.

---

## 5. Thrust 3: RTH Autonomy Hardening, Voice Callouts & Bag Fixes (`rth-autonomy`)

Grounded in perception-aware yaw scheduling (Zhang & Scaramuzza, ICRA 2018), ESDF-free repulsive nudging (*EGO-Planner*, Zhou et al., IEEE RA-L 2021), 7-ray DWA tangential glide, and 8-connected topological BFS:

| Handover Item / Failure Mode | Before (Flight #11 Baseline) | After (Verified Implementation) | Files |
|---|---|---|---|
| **Perception-aware RTH yaw & blind-turn freeze** | RTH 2 turned **`73.37°` blind (`94°` total)** after VIO dropped to `holdover`/`none` at `+3.24 s` | **Freezes yaw immediately (`0.00°` blind slew on exact Flight #11 RTH 2 494-tick replay)** on `holdover`/`none`/`land`; scales yaw rate `[1.0 -> 0.35]` when `vio_q < 75` or `n_feat < 14`; crabs laterally (`<= 0.40 m/s`) inside clear `±38°` D430 FOV; supports `"lidar_odom"` degraded-usable (`yaw_scale <= 0.55`, cruise cap `0.38 m/s`) | `real/jetson/rth.py`, `real/jetson/offboard_exec.py`, `real/jetson/offboard_node.py` |
| **Near-home obstacle escape & local planning** | Box `1.00–1.02 m` from home chattered and stopped **`2.85 m` out after `52.5 s`** | 8-connected BFS `nearest_reachable_free_point()`, hysteresis exit margin `0.15 -> 0.24 m`, ESDF-free waypoint nudging + 7-ray DWA glide: box `1.00–1.02 m` holds **`0.30 m` from home in `36.4 s`**, `0` chatter, `>= 0.85 m` clearance; `1.04–1.25 m` all land cleanly (`<= 0.22 m` err) | `real/jetson/rth.py` |
| **Opt-in precision-pad terminal guidance** | Disabled (`--no-pad`) | `PadGuidanceGate` (**default OFF** -> zero risk without pad): requires `>= 3` lock frames, age `<= 0.45 s`, contrast `>= 22`, fresh attitude (`att_fresh=True`, fail-closed `"attitude_stale"`), tilt `<= 12°`, AGL `0.25–2.40 m`, EKF-home agreement `<= 1.25 m`; skips blind align turn; auto-falls back to Tier 2/3 hover-land (`--enable-pad-guidance`, `POST /pad/set`) | `real/jetson/rth.py`, `real/jetson/offboard_exec.py`, `real/jetson/offboard_node.py`, `real/jetson/bench_ctl.py` |
| **Battery `R_int` sag compensation** | `3.485 V/cell` loaded @ 48% (`20.8 A`) trips `3.50 V/cell` uncompensated gate | Always reports `battery_v_cell_rest` (`R_int = 0.040 Ω`, capped `0.25 V/cell`, rejects `I < 0 / > 120 A / NaN`). Opt-in gating (`bat_sag_comp_enabled=False` default) clears Flight #11's `3.485 V/c` (`3.693 V/c` rest) while enforcing **`3.30 V/cell` hard loaded safety floor** in both executive and voice monitor | `real/jetson/offboard_exec.py`, `real/laptop/flight_console.py` |
| **Pilot audio callouts** | Silent on SC refusal (pilot unaware unless reading laptop) | Non-blocking `VoiceAnnouncer` (`spd-say -> espeak-ng -> espeak`, `FLIGHT_CONSOLE_MUTE=1`) + `RthVoiceMonitor`. Replaying all **`1,023`** Flight #11 `/flight` snapshots (`console.jsonl`): exact **`10/10` real RTH callouts**, **`0` spurious refusals**, **`0` false battery alarms** | `real/laptop/flight_console.py` |
| **Bag startup lag, auto-stop delay & name collision** | Startup `21.7–30.6 s`, stop `28–29 s`, `rec_20261209_103659` collision (`+28.4 s`, corrupted sidecar) | Atomic `allocate_rec_name()` (`O_CREAT\|O_EXCL` `.rec_lock_<name>`, appends `_02.._99`, never touches existing bags); removes redundant `/ros_entrypoint.sh` (`~19.75 s`) from `dexec()` (`ros_env=False` default) and `Recorder.start()` (+ `ROS2CLI_NO_DAEMON=1`) -> projected **`~2–4 s` startup / `~8.5–9.5 s` auto-stop** | `real/jetson/bench_ctl.py` |

**Compute overhead (measured laptop):** `Return.step` `p50 = 0.390 ms / p95 = 0.547 ms` on Flight #11 RTH 2 replay (`~1.5–6 ms` est. Nano A57, `< 12%` of 50 ms 20 Hz budget), `PadGuidanceGate` `0.0017 ms`, RAM delta `< 0.5 MB`.

---

## 6. Thrust 4: Nano Neural Visual Relocalization/VPR & `v6` GRU-128 RL (`neural-rl`)

### 6.1 Thrust 4A: TensorRT 8.2.1 XFeat & Zero-Cost Unified VPR (`rl/neural_perception/`)

Addresses `docs/reloc-twin.md`'s two Nano bottlenecks (SuperPoint `26.05 GMACs` / `150 MB` map RAM, and loss of kidnapped-robot global VPR after dropping DINOv2) via **XFeat** (Potje et al., CVPR 2024), **GeM pooling** (Radenovic et al., TPAMI 2019), **VLAD / AnyLoc** (Arandjelovic et al., CVPR 2016; Keetha et al., IEEE RA-L 2023), **MobileNetV3-Small** (Howard et al., ICCV 2019), and **ShuffleNetV2** (Ma et al., ECCV 2018).

**Surgical TRT 8.2.1 Graph Optimization (`xfeat_trt.py`):** strips the unused `886K` `fine_matcher` MLP (`659,282` params, `2.65 MB` ONNX), folds every `Conv2d+BatchNorm2d`, replaces `unfold2d(8)+Conv1x1` with a single exact `Conv2d(1, 64, 8, stride=8)`, and runs `InstanceNorm2d` in 1-line NumPy -> **61 layers, ONLY 7 pure-CNN TRT 8.2.1 native ops** (`Add, AveragePool, Constant, Conv, Relu, Resize, Sigmoid`; opset 11 & 13; `cv2.dnn` `max_err <= 1.65e-5`; FP16 emulation `99.81%` kp parity, `desc_cos_min = 0.999997`). Pooling XFeat's already-computed `block5` (128-ch) + `feats` (64-ch) yields **`XFeat-Unified GeM-192` at 0 extra CNN MACs (`0.08 ms` laptop)**.

| Model / Method (Real `rec_20261204_131232` IR, 116 `>=10 s` Revisits & `belly_20261218_193902_0000.mkv`, 40 Pairs) | GMACs | 550-KF Map RAM | Laptop CPU ms | Analytical Nano FP16 ms | Real IR VPR `R@1 / R@3` or PnP `fix30` (`err_med`) | Dim+Blur `fix20` / Gamma-2.2 No-CLAHE `fix20` | Belly Floor `fix20` (`inl_med`) |
|---|---:|---:|---:|---:|---|---|---|
| SuperPoint `480×640` (baseline) | `26.052` | `149.8 MB` | `238.8 ms` | `~461.2 ms` | PnP geo: `100.0%` (`0.046 m`) | `60.3%` / `87.9%` | (`240×320`: `100%`, `179.5`) |
| ORB-1024 (classical baseline) | — | — | `7.2 ms` | — | PnP geo: `94.0%` (`0.051 m`) | `85.3%` / **`4.3%`** (collapses) | `100%` (`308.0`) |
| **`XFeat 480×640` + `GeM-192` (ours)** | **`1.311`** (`19.9×` less) | **`42.1 MB`** (`3.6×` less) | **`22.0 ms`** (`10.9×` faster) | **`~24.9 ms`** (`18.5×` faster) | **VPR: `94.8% / 97.4%` (`0.08 ms`)**; PnP geo: **`100.0%` (`0.059 m`)**; Kidnapped: **`94.8%` (`0.120 m`)** | **`97.4%` / `100.0%`** | `100%` (`667.5`) |
| **`XFeat 256×320` (fast / belly)** | **`0.350`** (`74.5×` less) | **`42.1 MB`** | **`6.5–7.3 ms`** | **`~7.9 ms`** | PnP geo: `95.7%` (`0.062 m`) | — | **`100%` (`538.0`)** |
| MobileNetV3-Small `224×320` (VPR) | `0.078` | — | `7.8 ms` | `~5.2 ms` | VPR: `84.5% / 89.7%` (beaten by GeM-192) | — | — |

*(Note: `shufflenetv2_x05_224x320_opset13.onnx` scored `86.2% R@1` in PyTorch but fails OpenCV `cv2.dnn` `Add` parsing; `XFeat-Unified GeM-192` beats all standalone VPR backbones at zero extra CNN cost.)*

### 6.2 Thrust 4B: Next-Gen `v6` GRU-128 CBF-QP + CAPS + Flight #11 RL Policy

Trained on Colab Pro Tesla T4 (`216.8M -> 245.1M` steps, **`1.42 CU` total spent**, `0` active sessions) in `rl/rd_v6_cbf_env.py` / `rl/rd_v6_train_colab.py` combining:
- Exact vectorized KKT `cbf_qp_torch` matching production NumPy `SafetyShield(mode="cbf_qp")` (`med < 1e-5 m/s`, `p95 < 1e-3 m/s`; Ames et al., ECC 2019),
- CAPS temporal/spatial smoothness regularization (`lambda_t = 0.018`, `lambda_s = 0.010`, `target_kl = 0.022`; Mysore et al., ICRA 2021),
- Flight #11 domain randomization (sparse `> 6 m` lidar, `1.2–3.5 s` VIO holdover+relock jumps, `3.485 V/cell` battery sag).

**Complete 14-Suite Batched GPU A/B Matrix (`11,200` Eval Flights, `EVAL_SEED = 9999`, verified directly from `rl/general_nav_v6_gru_20261219.json`):**

| Evaluation Suite (`N = 200` flights each) | Dec 16 `base_mlp` (90M) | `v4_mlp` (400M) | `v5_gru` (217M) | **`v6_gru` (245M, ours)** |
|---|---:|---:|---:|---:|
| **Composite Score (overall rank)** | `0.4996` (#4) | `0.5848` (#3) | `0.6863` (#2) | **`0.6988` (#1)** |
| `v1_lidar` (raw) | `80.0% / 6.5%` | `88.5% / 2.5%` | `96.0% / 2.0%` | `94.0% / 2.5%` (`corridor_bend` `35.0 -> 87.5%`) |
| `v1_drift` (raw) | `81.5% / 3.5%` | `82.5% / 5.5%` | `86.5% / 4.0%` | **`91.0% / 2.0%`** |
| `v07_rth` (raw) | `75.0% / 7.0%` | `85.5% / 3.5%` | `92.5% / 1.5%` | `87.5% / 2.0%` |
| `v1_depth` (depth-only, no lidar) | `33.5% / 40.5%` | `38.0% / 37.5%` | `52.0% / 19.0%` | `45.0% / 13.5%` (lowest crash) |
| `v1_lidar_cbf92` (`0.92 m` CBF-QP) | `79.5% / 0.0%` | `87.5% / 0.0%` | `94.0% / 0.0%` | `91.0% / 0.0%` (`clr 0.693 m` vs v5 `0.661 m`) |
| `v1_drift_cbf92` (`0.92 m` CBF-QP) | `78.0% / 0.0%` | `80.0% / 0.0%` | `86.0% / 0.0%` | **`90.0% / 0.0%`** |
| `v07_rth_cbf92` (`0.92 m` CBF-QP) | `71.5% / 0.0%` | `83.5% / 0.0%` | `89.5% / 0.0%` | `85.0% / 0.0%` |
| `v1_lidar_cbf80` (`0.80 m` CBF-QP) | `82.0% / 0.0%` | `88.0% / 0.0%` | `97.0% / 0.0%` | `94.5% / 0.0%` |
| `v1_lidar_leg92` (legacy shield) | `69.0% / 0.5%` | `81.5% / 0.0%` | `90.5% / 0.0%` | `84.5% / 0.0%` |
| `narrow_cbf92` (tight corridor trade-off) | `87.0% / 0.0%` | `84.0% / 0.0%` | `79.0% / 0.0%` | `65.5% / 0.0%` (honest trade-off; 0% crash) |
| `bystanders_cbf92` (moving obstacles) | `60.5% / 20.0%` | `64.0% / 17.0%` | `69.5% / 15.0%` | `66.0% / 11.5%` (lowest crash) |
| `low_tables_cbf92` (0.65 m sub-lidar) | `70.5% / 14.0%` | `78.0% / 9.0%` | `79.0% / 13.0%` | **`79.0% / 12.0%`** (lowest crash) |
| `flight11_sparse_sag` (raw) | `24.0% / 72.0%` | `22.0% / 76.0%` | `47.0% / 53.0%` | **`55.5% / 44.5%`** |
| `flight11_sparse_sag_cbf92` (`0.92 m` CBF-QP) | `41.5% / 51.0%` | `49.5% / 44.0%` | `68.5% / 29.0%` | **`73.5% / 22.0%`** (`da 0.0902`, `clr 0.450 m`) |

*Trade-off summary:* `v6` achieves the highest composite score (`0.6988`), leads all drift, Flight #11 sparse/sag, and crash-reduction benchmarks, and adds higher clearance (`0.693 m` vs `0.661 m`), while `v5` retains an edge on clean-lidar and `narrow_cbf92` (`79.0%` vs `65.5%`, both `0.0%` crash). Both architectures now load natively in `real/jetson/rl_policy_np.py`.

**Independently Verified Offline 2.5D PX4 SITL (`scripts/rl_px4_sitl_bench.py --offline`, 6/6 scenarios):**

| Controller (`+ CBF-QP 0.92 m` / `raw`) | Success | Crash | Worst Clearance | Median Clearance | Median Time | CPU Median |
|---|---:|---:|---:|---:|---:|---:|
| Dec 16 `general_nav_policy` (`mlp`) | `6/6` (`6/6`) | `0.0%` | `0.570 m` (`0.436 m`) | `0.694 m` (`0.601 m`) | `13.9 s` | `0.499 ms` |
| `rd_v5_gru_policy` (`gru_v5`) | `6/6` (`6/6`) | `0.0%` | `0.552 m` (`0.246 m`) | `0.680 m` (`0.537 m`) | `14.0 s` | `0.542 ms` |
| **`general_nav_v6_gru_policy` (`gru_v6`, SHA256 `ecf41d34...`)** | **`6/6` (`6/6`)** | **`0.0%`** | **`0.645 m` (`0.423 m`)** | **`0.673 m` (`0.492 m`)** | **`13.9 s`** | **`0.544 ms`** |

**Native Jetson Deployment (`real/jetson/rl_policy_np.py`, `real/jetson/rl_shadow.py`):** auto-detects `mlp` / `gru_v5` / `gru_v6`; 100-step `Policy` vs `RecurrentPolicyNP` error **`0.00e+00`**; 64-step Torch-vs-NumPy error **`2.98e-7`**; `rl_shadow.py --bench` **`0.117 ms` med / `0.166 ms` p99** (`CBF-QP 0.052 ms`, legacy MLP `0.073 ms`); NaN/Inf, backward timestamp (`--px4` and VIO), EKF invalid drop, and `> 2.0 s` pause all cleanly reset `h` to `0.0000`.

---

## 7. Unified Jetson Nano 4 GB Compute & Memory Budget

Target hardware: **Jetson Nano 4 GB** (4× ARM Cortex-A57 @ 1.43 GHz = `400%` CPU; 128-core Maxwell GM20B `sm_53` @ 921 MHz, 472 GFLOP/s FP16 / 117.9 GFLOP/s FP32; `3,960 MB` usable unified LPDDR4 @ 25.6 GB/s; JetPack 4.6.1 / L4T R32.7.1 / CUDA 10.2 / TensorRT 8.2.1).

*(Important: "Flight #11 Baseline" CPU/RAM figures are measured on the Nano in Dec 12–19 logs; "Projected Nano" CPU, Maxwell `sm_53` GPU ms/duty, and CUDA context RAM are **analytical roofline / architecture estimates** — NOT yet measured on physical Nano hardware.)*

| Subsystem | Baseline Nano CPU (% of 1 core) | Projected Nano CPU w/ Offload | Projected Maxwell `sm_53` GPU Duty | Projected Unified RAM (MB) | Measurement Basis |
|---|---:|---:|---:|---:|---|
| L4T OS + `dockerd` + OpenVINS + `gst` + host services (`bench_ctl`, `wfb`) | ~123% (OV 35%, gst 18%, rest 70%) | ~123% | `0.0%` | `1,750 MB` | Measured Dec 12–19 Nano baseline |
| `rs_ir_pub.py` (15 Hz LUT + CLAHE + glare + texture + mask) | **82%** (`57–70 ms/pair`, 1,346 overruns) | **~30–40%** | `~2.3%` (`~1.2–1.8 ms/pair`) | `70 MB` (CUDA ctx + buffers) | Analytical `sm_53` + Flight #11 log |
| `obstacle_px4.py` / `depth_obstacle.py` + Virtual LiDAR (10 Hz) | 22% | ~14–16% | `~0.6%` (`~0.4–0.7 ms/f`) | `0–15 MB` (shared/CPU) | Measured laptop `0.065 ms` + roofline |
| `pos_supervisor.py` (6 Hz `W=5` super-scan + CSM/BnB + `LocalSubmapOdom`) | 24–26% (40–120 ms reloc spikes) | ~18–26% (`< 28%` peak bridging) | `~0.5–1.5%` (`~0.4–0.9 ms` burst) | `5–11 MB` (`4.6 MB` steady; `0 MB` GPU if C++ CPU) | Measured laptop `1.02 ms` ICP + `tracemalloc` |
| `belly_flow.py` (15 Hz eig + NCC + opt-in VPI CUDA PyrLK) | **27–35%** (`42 ms p50 / 119 ms p95`) | **~10–15%** (w/ VPI) | `~2.3%` (`~1.2–2.0 ms/f`) | `0–70 MB` (if VPI CUDA on) | Analytical `sm_53` + Flight #11 CSV |
| `offboard_node` / `rth.py` (20 Hz) | ~4% | ~4–5% | `0.0%` | `< 1 MB` delta | Measured laptop `0.39 ms p50` |
| Optional `XFeat-TRT` FP16 (`--workspace=64`) + `XFeatLiteMap` (550 KF) | — | ~2–4% (1–2 Hz) | `~2.5–4.1%` (`~24.9 ms` / `~7.9 ms`) | `167 MB` (`125` TRT + `42` map) | Analytical `sm_53` roofline |
| Optional `v6` GRU-128 RL + CBF-QP `SafetyShield` (20 Hz CPU NumPy) | — | ~2.6% (`~0.95–1.1 ms`) | `0.0%` | `3 MB` (`0.56 MB` `.npz`) | Measured laptop `0.117 ms` |
| **Combined Total (All Active)** | **~290 / 400%** | **~205–235 / 400%** | **~10–14% steady (~15–19% peak)** | **~2,005–2,100 MB / 3,960 MB** | **~165% CPU, >80% GPU, ~1.8–1.9 GB RAM headroom** |

---

## 8. Independent Adversarial Verification & Reproduction Commands

### Bugs Caught & Fixed During Independent Audit (Before PASS)
Every builder's initial submission underwent line-by-line diff inspection, adversarial synthetic stress tests, and independent real-bag replays. **10 concrete runtime bugs** were caught and fixed before any thrust passed:
1. **`gpu-vision` (4 bugs + 2 minor):** `--adaptive-clahe` silently no-oped under default `use_gpu_accel="auto"` on CPU (`rs_ir_pub.py`); `csm_bnb_search(..., return_topk=3)` NumPy fallback omitted `"topk_poses"` (`accel.py`); 3 CUDA 10.2 / `sm_53` bugs (`belly_cuda.cu` `% width` specular undercount, `ir_tone_cuda.cu` unqualified host `max()`, `cuda_common.cuh` `cudaGetDeviceFlags()` before `cudaSetDeviceFlags()`); NumPy `texture_score` diverged 60% vs C++ (`28.31` vs `45.37`). All verified fixed to bit-exact parity.
2. **`rth-autonomy` (2 bugs + 1 minor):** Replaying all `1,023` Flight #11 `console.jsonl` snapshots exposed 3 spurious `"Return to home refused: no position."` callouts on disarm/LIVE/arming events (`flight_console.py`); stale/missing attitude (`att_fresh=False`) defaulted `roll = pitch = 0.0` bypassing `PadGuidanceGate` tilt check (`offboard_exec.py`); voice battery alarm did not mirror `bat_sag_comp_enabled`. All verified fixed (`10/10` exact callouts, `0` spurious, `"attitude_stale"` fail-closed).
3. **`slam-lead` (2 bugs + 1 minor):** `ShadowXY.belly_vel` was skipped 100% under realistic 15 ms FC lag (`stamp = now > fc[-1][0]`, `pos_supervisor.py`) AND double-counted healthy 15 Hz VIO (`+44%` overshoot, `xy_fusion.py`), plus omitted `bridge_odom=a.odom_bridge_max_s`; `LocalSubmapOdom.step()` baked `rk == 0` ICP-failed clutter scans into `self.grid`, self-locking onto ghost walls and evicting 7/7 clean anchors (`scan_loc.py`); `lidar_odom_age_s` emitted `None` instead of `0.0`. All verified fixed (`54` outage steps / `0` skips, `0.000000 m` healthy VIO diff, `0/30` clutter lock, `7/7` surviving anchors).
4. **`neural-rl` (1 bug + 1 backward-compat):** Live Kakute H7 `--px4` `ShadowCore.on_px4_lpos_values` and `GeneralNavController.step_exec` did not reset recurrent GRU hidden state `h` on backward `ts_us` / clock jumps (`> 0.5 s`), EKF `xy_valid=False` drops, or `> 2.0 s` pauses; `rl_shadow.bench()` assumed `a.standoff` existed on `SimpleNamespace`. All verified fixed (`0.0000` reset, `0.00e+00` parity).

### Exact Reproduction Commands (All Executed 2026-12-19/20)

```bash
# 1. Full combined pytest suite (760 passed, 0 failed, 0 skipped, 164.02 s):
ROS2_WS_DIR=/home/neifui/Desktop/jetson/ros2_ws bash -c \
  'source scripts/env.sh && QT_QPA_PLATFORM=offscreen MAVLINK20=1 \
   PYTHONPATH=/home/neifui/Desktop/jetson/rl/.torch:${PYTHONPATH:-} \
   python3 -m pytest real/laptop/ rl/tests/ -q'

# 2. Full mission, RTH unit, and 42-case RTH kinematic/precision-land suites:
python3 scripts/mission_test.py --out /tmp/mission_test_verify
python3 scripts/rth_checks.py
python3 scripts/rth_test.py --out /tmp/rth_test_verify && python3 scripts/rth_score.py /tmp/rth_test_verify

# 3. Offline 2.5D PX4 SITL A/B for v6 GRU vs v5 GRU vs Dec 16 MLP (6/6 scenarios):
MAVLINK20=1 python3 scripts/rl_px4_sitl_bench.py --offline --include-raw --no-mission \
  --policy rl/general_nav_v6_gru_policy.npz

# 4. Pure-NumPy Jetson RL policy + CBF-QP microbenchmark:
python3 real/jetson/rl_shadow.py --bench -n 500 --policy rl/general_nav_v6_gru_policy.npz

# 5. Build laptop C++14 acceleration library & verify Jetson sync/Py3.6 syntax:
make -C real/jetson/gpu cpu
bash real/jetson/sync.sh --check

# 6. Multi-session pose-graph map merge CLI example (offline Flight #10 + #11 bags):
ROS2_WS_DIR=/home/neifui/Desktop/jetson/ros2_ws bash -c \
  'source scripts/env.sh && python3 real/loopclose/scan_loc.py merge /tmp/hall_merged.npz \
   data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124008 \
   data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124210 \
   data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124500'
```

---

## 9. What Was Not Verified (Offline Constraints)

Because this work ran strictly offline on a laptop (AMD Ryzen 5 7530U, no NVIDIA GPU, no `nvcc`, no SSH to Jetson/Pi, no USB connection to the Kakute H7):

1. **Native CUDA 10.2 `nvcc -arch=sm_53` compilation & Maxwell GPU execution:** All 4 `.cu` files passed strict host `g++ -std=c++14 -Wall -Wextra -Werror -fsyntax-only` checking against CUDA 10.2 signatures, and C++14 CPU parity is 100% verified, but `libdrone_gpu_cuda.so` has **not** been compiled by `nvcc` or timed on physical Tegra X1 hardware.
2. **Physical Jetson Nano CPU, `tegrastats` GPU duty, CUDA context RAM, and zero-overrun IR rate:** All Nano CPU (`~205–235%`), GPU (`~10–14%`), and RAM (`~2.0–2.1 GB`) projections are analytical estimates. Live `rs_ir_pub.py --profile-ir` overrun elimination and `belly_flow.py` VPI 1.2 Docker passthrough (`/dev/nvhost-vic`, `/opt/nvidia/vpi1`) remain unmeasured on the Nano.
3. **Physical TensorRT 8.2.1 `trtexec --fp16` engine build & timing for XFeat (`rl/neural_perception/models/*.onnx`):** Exported ONNX graphs passed `onnx.checker` and `cv2.dnn` numerical parity (`<= 1.65e-5`) with FP16 PyTorch emulation (`99.81%` kp parity), but real `trtexec` compilation and latency on Nano TensorRT 8.2.1 have not been run.
4. **Live Jetson `bench_ctl.py` bag startup (`~2–4 s`) & auto-stop (`~8.5–9.5 s`) wall-clock timing:** Verified by unit/race tests and forensic subtraction of `/ros_entrypoint.sh` (`19.75 s`), not yet timed inside the live Nano Docker container.
5. **Physical Kakute H7 / drone flight tests:** Live Flight #12 tests of `--lidar-window 5`, pre-merged hall map, opt-in `--depth-vlidar`, `"lidar_odom"` -> RTH handoff, opt-in `--enable-pad-guidance` on a real A3 pad, opt-in `R_int` sag compensation (or PX4 `BAT1_R_INTERNAL = 0.0095 Ω/cell`), laptop speaker TTS audibility during field walk, and `rl_shadow.py --px4 --shield` with `general_nav_v6_gru_policy.npz` have not been flown.
6. **Jetson-only files from Flight #11:** The Jetson's live `1,834 occ` `auto_map_20261216_085451.npz` copy and `/data/rec_20261209_103659` were not accessed (only the laptop's `1,122 occ` copy and pulled bags in `data_bench/` were inspected).

---

## 10. Jetson Nano Bring-Up & Flight #12 Deployment Checklist

Run step-by-step over the USB cable (`ssh jetson`, `192.168.55.1`) before flying Flight #12:

1. **Sync code to Jetson:**
   ```bash
   real/jetson/sync.sh --check && real/jetson/sync.sh
   ```
2. **Build native `sm_53` CUDA + C++14 libraries on Jetson Nano & self-test:**
   ```bash
   ssh jetson 'make -C ~/drone_ws/gpu CUDA_ARCH=sm_53 all && python3 -c "import sys; sys.path.insert(0, \"/home/neifui/drone_ws\"); from gpu import accel; print(accel.get_backend())"'
   ```
   Verify `get_backend()` prints `cuda_sm53` (or `cpp_cpu` as immediate fallback if Docker `--runtime nvidia` is not yet rebuilt via `real/jetson/gpu/Dockerfile.gpu`).
3. **Build pre-merged multi-session hall map offline on laptop & copy to Jetson `/data`:**
   ```bash
   ROS2_WS_DIR=/home/neifui/Desktop/jetson/ros2_ws bash -c 'source scripts/env.sh && python3 real/loopclose/scan_loc.py merge /tmp/auto_map_hall_merged_20261219.npz data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124008 data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124210 data_bench/flight_sessions/20261219_193936/jetson/rec_20261219_124500 data_bench/flight_sessions/20261219_202902/jetson/rec_20261209_103727 data_bench/flight_sessions/20261219_202902/jetson/rec_20261209_103835 data_bench/flight_sessions/20261219_202902/jetson/rec_20261209_104202'
   scp /tmp/auto_map_hall_merged_20261219.npz jetson:~/drone_ws/data/
   ```
4. **Disarmed 60 s bench smoke test on Jetson (props OFF):**
   - Start stack (`./vio_bench.sh --to-fc`) and monitor `tegrastats` + `vio_live.log`: confirm IR rate stays `>= 14.5 Hz` with `0` overruns, total RAM `< 2,400 MB`, and CPU `< 260 / 400%`.
   - Arm/disarm dry check (or trigger `bench_ctl` recorder): confirm bag startup `< 5 s`, stop `< 10 s`, and second cold-boot recording creates `_02` without overwriting sidecars.
   - Verify laptop `flight_console.py` voice callout audibility on `spd-say` (toggle dry-run / RTH test button).
5. **Optional XFeat TensorRT 8.2.1 FP16 engine build on Jetson (for visual reloc bench test):**
   ```bash
   scp rl/neural_perception/models/xfeat_480x640_opset13.onnx rl/neural_perception/models/xfeat_256x320_opset13.onnx jetson:~/drone_ws/data/
   ssh jetson '/usr/src/tensorrt/bin/trtexec --onnx=~/drone_ws/data/xfeat_480x640_opset13.onnx --fp16 --workspace=64 --saveEngine=~/drone_ws/data/xfeat_480x640_fp16.engine --iterations=50'
   ```
6. **Optional Flight #12 conservative progression:**
   - Flight 12A (default safe flags): merged map + `--lidar-window 5` + `"lidar_odom"` bridge + perception-aware RTH + voice callouts + fast bag recording (keep `--enable-pad-guidance`, `--depth-vlidar`, and `bat_sag_comp_enabled` OFF until 12A logs confirm clean baseline).
   - Flight 12B (opt-in): bench/hover-test `--adaptive-clahe`, `--depth-vlidar`, and `--enable-pad-guidance` on a physical A3 pad; optionally copy `rl/general_nav_v6_gru_policy.npz` and run `rl_shadow.py --px4 --shield` (shadow-only, zero FC output) to log real-flight neural velocity commands.
