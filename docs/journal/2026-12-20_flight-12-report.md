# Flight #12 Report & R&D Comparison (2026-12-20)

First airborne flight of the M1–M3 R&D stack (CUDA `sm_53` IR backend, adaptive multi-scan lidar super-scan, `LocalSubmapOdom`, AutoMap frontier extension, perception-aware RTH yaw, voice callouts, fast recorder).

- **Flight date (verified):** `2026-12-20 16:19–16:29 UTC+07:00` (local).
- **FC ULogs:** `data_bench/fclog/fc_20261220/sess261_log100.ulg` (`146.9 s`, `74.0 s` air), `sess261_log101.ulg` (`92.3 s`, `90.7 s` air), `sess261_log102.ulg` (`94.5 s`, `91.6 s` air).
- **Jetson session:** `data_bench/flight_sessions/20261220_161906/`
  - ROS 2 bags: `rec_20261220_091929` (`16:19:29`, `86.1 s`, 11 topics), `rec_20261220_092105` (`16:21:06`, `102.9 s`, 11 topics), `rec_20261220_092257` (`16:22:57`, `103.5 s`, 11 topics) — all `stop: auto: disarmed`.
  - Sidecars: `offboard/offboard_20261220_091911.jsonl`, `vio_px4/pos_supervisor_20261220_091911.csv`, `vio_px4/pos_lidar_20261220_091911.csv`, `vio_px4/pos_timing_20261220_091911.csv`, `vio_px4/belly_vel_20261220_091911.csv`, `console.jsonl`, `vio_live.log`, `auto_map_20261216_101648.npz`.
  - Launch args (`.vio_args.json`): `exposure: 0, gain: 160, calib: kalibr, alternate: true, lidar: true, lidar_map: auto, supervisor: true, mode: flight`.

## 1. Flight #11 vs R&D Targets vs Flight #12 Actual

| Metric | Flight #11 (2026-12-19) | R&D Target | Flight #12 Actual (2026-12-20) |
|---|---:|---:|---:|
| **RTH success** | 2 / 3 | 3 / 3 | **3 / 3** (`dry_run=False`) |
| **RTH #1** | landed | land | `4.18 m -> 0.03 m` land start -> **`0.14 m`** end (`28.9 s`, `min_obs 1.81 m`) |
| **RTH #2** | lost VIO, blind turn | freeze + bridge | `6.93 m -> 0.05 m` land start -> **`0.02 m`** end (`36.6 s`, `min_obs 1.70 m`) |
| **RTH #3** | landed | land | `9.88 m -> 0.19 m` land start -> **`0.29 m`** end (`35.3 s`, `min_obs 1.61 m`) |
| **Blind yaw slew** | `73.37 deg` (`94 deg` total) | `0.00 deg/s` | **`0.00 deg/s` on all 3 RTHs** (`crabbing` 113, `frozen_blind` 16, `lidar_odom` 16 ticks on RTH #2) |
| **IR camera rate / overruns** | `8.2–12.5 Hz` / `1,346` | `>= 14.5 Hz` / `0` | **`15.0 Hz` / `1` total** (`IR backend: cuda_sm53`) |
| **Lidar rank-3 (r2+) by band** | `4–10 m: 0.0%` | usable > 6 m | `0–2 m: 78.1% (83.6%)`, `2–4 m: 70.1% (77.7%)`, `4–6 m: 43.9% (67.0%)`, `6–8 m: 6.2% (44.4%)`, **`8–10 m: 63.7% (94.8%)`** |
| **AutoMap frontier growth** | `+10` cells | unlock frontier | **`+630` cells (`928 -> 1,558 occ`, 22 live extensions)** |
| **EV fusion / real rejections** | `17.1%` false flags | `0.0%` real rej | **`99.7–100.0%` fused, `0.0%` real rej** (`0` air EKF resets in `log101`/`log102`; `1` benign `0.8 cm` in `log100`) |
| **EV max gap** | — | `< 500 ms` | **`954 ms` FAIL (`log100`)**, `231 ms` WARN (`log101`/`log102`) — **fixed below** |
| **Belly velocity vs EKF** | `98.8%` sent | `>= 98%` | **`99.4%` sent (`2,378/2,392`), `0.0853 m/s` RMS** (`p50 0.0530`, `p95 0.1716 m/s`) |
| **Voice callouts** | silent | clean RTH cues | **`6/6` clean** (`rth_started` + `rth_landing` × 3, `0` spurious refusals) |
| **Touchdown error (console)** | — | `< 0.50 m` | **`0.097 m`, `0.079 m`, `0.277 m`** |
| **Bag auto-start / stop** | `22–31 s` lag, collision | `< 5 s` / `< 10 s` | **3/3 clean** (`86.1 s`, `102.9 s`, `103.5 s`, 11 topics) |
| **FC SD dropouts (air)** | `0, 1, 0` | `0` | `0, 0, 1` (`18 ms` in `log102`) |
| **Battery (loaded / OC min)** | `3.485 V/c` dip | `>= 3.30 V/c` | `log100: 3.684 V/c` (`OC 4.049`), `log101: 3.636 V/c` (`OC 3.843`), `log102: 3.546 V/c` (`OC 3.806`), `R_int 0.032–0.041 ohm` |

### `flight_report.py` Summary
- `sess261_log100.ulg`: `1 FAIL` (EV gap `954 ms` at `77.4 s`), `2 WARN` (battery aging, FC CPU `71.7%` med).
- `sess261_log101.ulg`: `0 FAIL`, `3 WARN` (EV max gap `231 ms`, battery aging, FC CPU `71.6%` med).
- `sess261_log102.ulg`: `0 FAIL`, `5 WARN` (1 air SD dropout `18 ms`, EV max gap `231 ms`, battery dip `3.55 V/c`, battery aging, FC CPU `71.7%` med).
- All 3 flights passed `obstacles` (`8.8–9.3 Hz`, `min 130–172 cm`), `imu` (dual-IMU vib OK), `esc` (`74–80 °C`), `propulsion` (0 slip/desync/link-loss), `physics` (`eta_aero 0.2655–0.2659`), and `resonance`.

## 2. Bugs Found & Fixes Applied (2026-12-21)

### Bug 1: `scan_loc.search()` `1,059.8 ms` BnB GIL stall -> `954 ms` EV gap (`[FAIL]` in `log100`)
- **Evidence:** In `pos_lidar_20261220_091911.csv`, `did_search=2` (`init_wait` at `t_scan=1797758375.31`) took `icp_ms = 1,059.8 ms`; subsequent `did_search=2` calls took `190–359 ms` (`icp_ms p50 = 4.50 ms, p95 = 42.29 ms`). At the exact same timestamp (`ros=1797758376.33`), `pos_timing_20261220_091911.csv` logged `tick_dt = 941.3 ms`, `pub_dt = 961.861 ms`, causing `log100`'s only `[FAIL]` (`954 ms` EV gap at `77.4 s`).
- **Root cause:** `real/loopclose/scan_loc.py:search()` routed wide searches (`xy >= 1.2` or `yaw_deg >= 15.0`) through float32 `bnb_pyramid()` + pure-Python `bnb_search_batched()`, holding the Python GIL and bypassing the native C++14/CUDA `csm_bnb_search()` path.
- **Fix:**
  1. `real/loopclose/scan_loc.py:search()`: route wide BnB through `bnb_pyramid_u8()` + `bnb_u8_search()` (native `csm_bnb_search()`, releases GIL), keeping `bnb_search_batched()` as a safe fallback.
  2. `real/jetson/pos_supervisor.py`: added `_prewarm_map_search(g)` on the background threads (`match_auto_map`, `extend_auto_map`) so the uint8 BnB pyramid is built before the map is swapped in.
  3. Added regression tests `TestSearchWideU8Bnb` in `real/laptop/test_slam_loc_opt.py`.
- **Offline benchmark on Flight #12 map (`auto_map_20261216_101648.npz`, `xy=2.0 m, yaw=25 deg`, 10 runs):**
  - Before (float32 Python): `build 14.62 ms + search 5.90 ms` (laptop); `190–1,059.8 ms` on Nano under flight load.
  - After (uint8 C++ `csm_bnb_search`): `build 2.45 ms`, **`search p50 0.26 ms, max 3.72 ms`** (laptop, **~23× faster search**, GIL released).

### Secondary observation: `vio_view.py` idle CPU (no code change)
- `real/jetson/vio_view.py` already drops the `/ov_msckf/trackhist` subscription when no client is connected to `:8091` (lazy subscription at L327) and avoids encoding frames without viewers. Its remaining idle overhead is `rclpy` waking on the 15 Hz `/camera/infra1` and `/ov_msckf/poseimu` topics (needed for the divergence watchdog and 1 Hz brightness check for `bench_gui.py`). Left untouched to keep the watchdog active.

## 3. R&D Tech Utilization Matrix (Flight #12 vs Flight #13 Ready)

| Technology | Flight #12 State | Offline Benchmark on Flight #12 Data / Notes |
|---|---|---|
| CUDA `sm_53` IR backend | **ACTIVE** | `15.0 Hz`, `1` overrun total (was `1,346`) |
| Adaptive super-scan (`--lidar-window 5`) + `LocalSubmapOdom` | **ACTIVE** | `8–10 m: 63.7% r3 / 94.8% r2+`; `lidar_odom` bridged RTH #2 |
| AutoMap frontier extension | **ACTIVE** | `928 -> 1,558 occ` (`+630` cells, 22 extensions) |
| Perception-aware RTH yaw + voice callouts | **ACTIVE** | `0.00 deg/s` blind yaw; `3/3` RTH landed `0.02–0.29 m`; `6/6` cues |
| Fast recorder (`bench_ctl.py`) | **ACTIVE** | `3/3` clean bags, `11` topics each |
| **Belly `--online-cal` (`BellyOnlineCalibrator`)** | **READY (opt-in)** | Replaying `belly_vel_20261220_091911.csv` (`934` updates, `scale=0.9547, theta=-5.23 deg`): all-air RMS **`0.0853 -> 0.0756 m/s (-11.3%)`**, moving `>=0.25 m/s` RMS **`0.1101 -> 0.0956 m/s (-13.2%)`** |
| **Merged hall map (`hall_merged_20261220.npz`)** | **READY (staging)** | `4,892 occ` (`762×664`, `x=[-21.38, 12.67], y=[-12.09, 17.06]`) vs live `auto_map_20261216_101648.npz` `1,558 occ` (`623×630`, `x=[-12.89, 9.66], y=[-9.64, 17.36]`) — **3.1× more wall coverage** |
| **Wide `search()` uint8 C++ BnB** | **FIXED TODAY** | `p50 0.26 ms` laptop, eliminates `1,059.8 ms` GIL stall |
| `--depth-vlidar`, `--adaptive-clahe`, `--fusion-ekf`, `bat_sag_comp_enabled`, `--enable-pad-guidance` + `--pad-shm`, `v6` GRU `rl_shadow` | **READY (opt-in)** | Keep opt-in until tested one at a time on Flight #13 |

## 4. Not Verified
- The `scan_loc.search()` uint8 C++ BnB fix was verified offline on the laptop (`libdrone_gpu_cpu.so` and `SCAN_LOC_NO_GPU_CSM=1` fallback), not yet flown on the Jetson Nano.
- `BellyOnlineCalibrator` numbers are causal replay of the Flight #12 CSV, not yet enabled in flight.
