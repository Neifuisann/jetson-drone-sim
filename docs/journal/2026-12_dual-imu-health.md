# Dual-IMU Health Monitor — Experiment Journal (2026-12)

## 2026-12-16 — Phase 1: Real Kakute H7 Flight ULog Analysis (26 Flights)

Source logs: `/home/neifui/Desktop/jetson/data_bench/fclog/` (Kakute H7, `SENS_IMU_MODE=1`, `EKF2_MULTI_IMU=1/3`).

### Hardware & PX4 uORB Confirmation

Confirmed from `sensor_selection` and `vehicle_imu_status[0,1]` across all recent logs (`log17`, `log13`, `sess229`, `log0`, `log67`):
- `vehicle_imu_status[0]` = **ICM-42688-P**: `accel_device_id=2490402`, `gyro_device_id=2490402`, `accel_raw_rate_hz=7911–7916 Hz`, `gyro_raw_rate_hz=7911–7916 Hz` (primary gyro, **idle accel**).
- `vehicle_imu_status[1]` = **BMI088**: `accel_device_id=6953225`, `gyro_device_id=6711561`, `accel_raw_rate_hz=400.5–401.9 Hz`, `gyro_raw_rate_hz=395.8–398.0 Hz` (primary accel, **idle gyro**).
- PX4 source audit (`~/src/px4_v118_test/src/modules/sensors/vehicle_imu/VehicleIMU.{hpp,cpp}`):
  - `kIMUStatusPublishingInterval = 100_ms` (`10 Hz` live on uORB; ULog logger decimates to `2 Hz`).
  - `_status.mean_accel` (`VehicleIMU.cpp:591`) and `_status.mean_gyro` (`VehicleIMU.cpp:615`) are rotated to FRD body frame (`R * _raw_*_mean.mean()`) **before calibration offset subtraction** — explaining the persistent `[-0.002, +0.011, -0.006] rad/s` (`~0.013 rad/s`) static difference seen across every Dec 2–16 log.
  - `_status.var_accel` (`VehicleIMU.cpp:595`) is the raw 8 kHz Welford covariance diagonal over the `100 ms` window; `sqrt(sum(var_accel))` directly measures wideband mechanical vibration and impact energy before PX4's IIR `accel_vibration_metric` (`0.99 * prev + 0.01 * |da|`, `tau ~ 0.4 s`).

### Quantitative Results Across 12 Healthy Flights (`4,024.0 s = 1.12 hr` airborne)

Evaluated via `python3 real/laptop/imu_health_eval.py --repeats 2` (both status-only and status+50Hz `vehicle_acceleration` modes):

| Flight | Air (s) | ICM vib med (`m/s²`) | ICM vib max (`m/s²`) | ICM std max (`m/s²`) | Gyro diff max (`rad/s`, 2.5s med) | HF impulse max (`m/s²`) | ICM clips | False alarms (status / +hf) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fc_20261216/log17_20000101_070604.ulg` | 261.5 | 1.53 | 2.82 | 20.4 | 0.0628 | 7.6 | 0 | 0 / 0 |
| `fc_20261215/log13_20000101_070700.ulg` | 324.0 | 1.31 | 3.01 | 27.6 | 0.0762 | 11.3 | 0 | 0 / 0 |
| `fc_20261214/sess229_log100.ulg` | 296.0 | 1.86 | 3.35 | 25.1 | 0.0540 | 11.8 | 0 | 0 / 0 |
| `log142_20000101_071012.ulg` | 551.5 | 0.60 | 4.26 | 31.6 | 0.0698 | 34.3 | 0 | 0 / 0 |
| `log145_20000101_070814.ulg` | 365.1 | 0.53 | 2.96 | 23.7 | 0.0584 | 13.2 | 0 | 0 / 0 |
| `log140_20000101_070934.ulg` | 497.4 | 0.71 | 3.00 | 32.4 | 0.0633 | 15.0 | 0 | 0 / 0 |
| `log147_20000101_070636.ulg` | 112.0 | 0.47 | 2.43 | 27.8 | 0.0431 | 18.5 | 0 | 0 / 0 |
| `log148_20000101_070814.ulg` | 64.0 | 0.48 | 3.16 | 23.4 | 0.0951 | 8.3 | 0 | 0 / 0 |
| `log127_20000101_071048.ulg` | 294.5 | 0.65 | 2.09 | 20.2 | 0.0681 | 9.8 | 0 | 0 / 0 |
| `log85_20000101_070920.ulg` | 428.0 | 1.12 | 2.83 | 21.0 | 0.0506 | 5.7 | 0 | 0 / 0 |
| `log94_20000101_071050.ulg` | 440.0 | 0.66 | 5.23 | 31.4 | 0.0625 | 30.6 | 0 | 0 / 0 |
| `log95_20000101_070840.ulg` | 390.0 | 0.75 | 2.46 | 20.8 | 0.0381 | 24.2 | 0 | 0 / 0 |

### Gyro Residual Decomposition (Real Calibrated `vehicle_imu` 10 Hz vs `vehicle_imu_status` 2 Hz)

- Cross-correlation lag between ICM-42688-P and BMI088 gyro across 7 healthy flights (`log17`, `log13`, `sess229`, `log142`, `log145`, `log140`, `log85`): **`+15 to +25 ms`** (BMI088 internal 47 Hz LPF + 400 Hz ODR lag).
- Per-axis RMS of `vehicle_imu` calibrated `g_icm - g_bmi` (10 Hz): roll `0.021–0.052 rad/s`, pitch `0.018–0.044 rad/s`, yaw `0.007–0.018 rad/s` (roll/pitch carry 3–5x higher 80–250 Hz arm-bending energy seen by wideband ICM).
- Thermal drift of `mean_gyro_icm - mean_gyro_bmi` across full flights (`31–72 °C` on ICM): only `0.0025–0.0113 rad/s`.
- Pairing asynchronous ICM/BMI updates inside `update_imu()` (instead of only on `step()`) cut `log142` max `gyro_diff_rads` from `0.2117` to `0.0698 rad/s` and eliminated `log67` pre-crash false warnings (`6 -> 0`).

### Historical High-Vibration & Real Crash / Impact Flights (`11` flights)

| Flight | Air (s) | ICM vib max (`m/s²`) | ICM std max (`m/s²`) | ICM clips | Expected / Detected `t` (s) | Pre-event false alarms | Trigger reason |
|---|---:|---:|---:|---:|---:|---:|---|
| `log77_20000101_071044.ulg` (Dec 3 high-vib) | 194.0 | 5.06 (med 3.17) | 31.1 | 0 | vib_warn `497.59` | — | sustained `icm_vib >= 3.5` (`warn_inspect`, 0 gyro/impact) |
| `fc_20261214/log0_20000101_070532.ulg` (Motor-2 cutout) | 253.9 | 9.23 | 85.4 | 174 | `324.39` / `324.39` | 0 | `icm_clips=99,icm_std=85.4,accel_diff=25.6,mean_accel=16.9` |
| `log67_flight.ulg` (Motor-1 loss) | 184.0 | 10.83 | 75.0 | 149 | `1436.31` / `1436.31` | 0 | `icm_clips=87,icm_std=75.0,accel_diff=43.4,mean_accel=36.6` |
| `log86_20000101_070604.ulg` (Dec 5 impact) | 220.5 | 8.13 | 18.8 | 64 | `352.30` / `352.64` | 0 | `icm_clips=64,icm_vib=8.13` |
| `log79_20000101_000158.ulg` (Dec 3 impact) | 17.5 | 7.08 | 56.1 | 16 | `112.30` / `112.31` | — | `icm_clips=16,icm_std=56.1` |
| `log80_20000101_000226.ulg` (Dec 3 kill-drop) | 17.4 | 8.33 | 29.5 | 0 | `139.50` / `139.82` | — | `icm_vib=8.33` |
| `log82_20000101_070514.ulg` | 272.5 | 10.00 | 75.2 | 122 | `307.40` / `307.37` | — | `icm_clips=122,icm_std=75.2,icm_vib=8.53` |
| `log128_20000101_070108.ulg` | 22.4 | 10.20 | 15.8 | 183 | `68.00` / `67.95` | 0 | `icm_clips=131,icm_std=84.7,accel_diff=13.5,icm_vib=8.18` |
| `log131_20000101_070158.ulg` | 22.9 | 11.78 | 28.9 | 217 | `117.80` / `117.81` | 0 | `icm_clips=154,icm_std=71.4,accel_diff=15.9,icm_vib=8.09` |
| `log134_20000101_070402.ulg` | 96.5 | 10.34 | 21.5 | 237 | `241.50` / `241.45` | 0 | `icm_clips=226,icm_std=96.0,icm_vib=10.33` |
| `log139_20000101_070604.ulg` | 72.0 | 9.77 | 22.7 | 185 | `358.40` / `358.42` | 0 | `icm_clips=167,icm_vib=8.46` |

### Synthetic Fault Injections Overlaid on Real `log17` & `log142` (2 Repeats, 100% PASS)

| Scenario | Detection latency (2 repeats) | Action transition | `step_ms` p99 (ms) |
|---|---|---|---|
| `prop_chip_log17` (`+2.2 m/s²` ICM) | `3.63 s` / `3.63 s` | `ok -> warn_inspect` | `0.022 / 0.024` |
| `prop_chip_rel_log142` (`+2.1 m/s²` on `0.60` baseline) | `3.57 s` / `3.57 s` | `ok -> warn_inspect` | `0.022 / 0.025` |
| `severe_vib_rth_log17` (`icm_vib = 5.8 m/s²`) | `2.62 s` / `2.62 s` | `ok -> rth_now` | `0.020 / 0.024` |
| `hf_bearing_ratio_log17` (`ratio = 8.6`, `icm = 3.0`) | `3.63 s` / `3.63 s` | `ok -> warn_inspect` | `0.021 / 0.022` |
| `gyro_bias_step_log17` (`+0.20` -> `+0.42 rad/s`) | `2.62 s` warn / `2.64 s` fault | `ok -> warn_inspect -> rth_now` | `0.022 / 0.021` |
| `gyro_freeze_log17` (constant `mean_gyro`, `var=0`) | `2.62 s` / `2.62 s` | `ok -> rth_now` | `0.023 / 0.025` |
| `collision_impulse_log17` (`std=58.3`, `12` clips) | `0.000 s` (same sample) | `ok -> abort_mission` | `0.017 / 0.022` |
| `auto_route_swapped_log17` (slot 0/1 swapped) | `0` false alarms (`med=1.534`) | `ok` | `0.019 / 0.021` |
| `dual_stream_dropout_log17` (both IMUs frozen `+1.5 s` via `extrapolate_px4_time`) | `ages=(1.50, 1.58 s)` | `ok -> warn_inspect` (`dual_imu_stale`) | `0.005 / 0.005` |

## 2026-12-16 — Phase 2: Firmware Patch, CPU Optimization & Live PX4 v1.18 Gazebo SITL

### Firmware DDS Patch Verification
- `real/firmware/px4_kakuteh7/uxrce_imu_status_v1.18.0.patch`:
  - `git -C ~/src/px4_v118_test apply --check` -> **PASS**.
  - `generate_dds_topics.py` dry-run in `/tmp/` generated valid C++ `SendTopicsSubs` entries for `ORB_ID(vehicle_imu_status)` `instance = 0` (`/fmu/out/vehicle_imu_status0`) and `instance = 1` (`/fmu/out/vehicle_imu_status1`) at `100 ms` (`10 Hz`, `ucdr_topic_size_vehicle_imu_status() = 132 B`).
  - `VehicleImuStatusCdrParser` round-trip self-test against `/dev/shm/px4_msgs_v118`: **PASS** (`136 B` CDR, `6.65 us/msg`).

### Nano CPU Optimization (`real/jetson/imu_health.py --bench`)
- Initial NumPy-per-step implementation: `med = 0.189–0.204 ms`, `p99 = 0.413–0.436 ms`.
- Replaced per-step 3-vector NumPy allocations with scalar tuple math + running sums + sorted 25-element median: **`med = 0.043–0.044 ms`, `p99 = 0.099–0.102 ms`** (`4.7x` faster, `~5x` below the `0.5 ms` budget; Python 3.6 AST clean).

### Bug Caught by Live PX4 v1.18 SITL
- Live PX4 v1.18 publishes `VehicleStatus` with `MESSAGE_VERSION = 4` (`/fmu/out/vehicle_status_v4`), not `_v1`. Updated `real/jetson/imu_health.py` (`_px4_topic_variants()`) and `scripts/imu_health_sitl_test.py` to resolve version suffixes dynamically from `msg_cls.MESSAGE_VERSION`.

### Live No-GST PX4 v1.18 + Gazebo Harmonic SITL (`scripts/imu_health_sitl_test.py --repeats 2`)
- Config: `/dev/shm/px4_v118_build`, `/dev/shm/px4_msgs_v118`, `GZ_SIM_SERVER_CONFIG_PATH=/dev/shm/px4_v118_server_nogst.config`, `-i 6`, `ROS_DOMAIN_ID=82`, `UXRCE_PORT=8970`, `GZ_PARTITION=px4_imu_health_6`, `gz_x500` in `default.sdf`.

| Metric | Repeat 1 | Repeat 2 |
|---|---:|---:|
| Live uORB `vehicle_imu_status` (`px4-listener`) | `True` | `True` |
| Stock v1.18 DDS exports `vehicle_imu_status` (`px4.log`) | `False` | `False` |
| `uxrce_imu_status_v1.18.0.patch` `git apply --check` | `True` | `True` |
| Zero UDP `5600`/`5601` sockets (`ss -u -n -a`) | `True` | `True` |
| Flight A (nominal takeoff + `2 m` wp + `90°` yaw + return + smooth land) | `alt=2.42 m`, `wp_x=2.15 m`, `189` samples, **`0` false alarms** | `alt=2.42 m`, `wp_x=2.16 m`, `190` samples, **`0` false alarms** |
| Flight B hover baseline lock (`vib_baseline_m_s2`) | `1.45 m/s²` | `1.45 m/s²` |
| Prop damage `warn -> warn_inspect` / `critical -> rth_now` / recovery `-> ok` | `3.60 s` / `2.70 s` / `6.60 s` | `3.60 s` / `2.70 s` / `6.60 s` |
| Gyro drift `+0.22` `warn` / `+0.42` `fault` / recovery `-> ok` | `2.40 s` / `2.40 s` / `5.70 s` | `2.60 s` / `2.50 s` / `5.60 s` |
| Simultaneous dual-IMU stream dropout (`dual_imu_stale -> warn_inspect`) & recovery | `1.10 s` / `0.20 s` | `1.10 s` / `0.20 s` |
| Gyro freeze during live yaw oscillation (`gyro_frozen -> rth_now`) | `1.70 s` | `1.70 s` |
| Hard collision impulse (`impact_detected -> abort_mission`) | **`0.199 s`** (`55.0 m/s²`, `45` clips) | **`0.199 s`** (`55.0 m/s²`, `45` clips) |
| Live `imu_health.py` step CPU (`raw_cdr=True` + atomic `/dev/shm` JSON) | `med=0.0213 ms`, `p99=0.0371 ms` | `med=0.0151 ms`, `p99=0.0260 ms` |
| Total wall time / Verdict | `75.1 s` / **PASS** | `75.3 s` / **PASS** |
