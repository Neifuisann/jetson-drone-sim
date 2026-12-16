# Dual-IMU Health, Vibration, Impact, and Gyro Watchdog (Kakute H7)

State on 2026-12-16. Full measurement tables across 26 real flights and live PX4 v1.18 SITL runs are in [journal/2026-12_dual-imu-health.md](journal/2026-12_dual-imu-health.md).

## Why this exists

On the Kakute H7 (`SENS_IMU_MODE=1`, `EKF2_MULTI_IMU=0/1`), PX4 selects **ICM-42688-P** (`vehicle_imu_status[0]`, `7,915 Hz` raw wideband, `device_id=2490402`) as primary gyroscope and **BMI088** (`vehicle_imu_status[1]`, `401 Hz` accel / `397 Hz` gyro, internal hardware LPF, `accel_id=6953225`, `gyro_id=6711561`) as primary accelerometer. That leaves two physical sensors idle:

1. **ICM-42688-P accelerometer (`7,915 Hz` wideband, 16 G)**: sees `3.0–5.5x` higher `accel_vibration_metric` and `15–35x` higher wideband RMS (`sqrt(sum(var_accel))`) than the hardware-LPF BMI088, plus hardware 16 G clipping counters (`accel_clipping[3]`).
2. **BMI088 gyroscope (`397 Hz` independent MEMS die)**: provides a redundant angular-rate cross-check against the primary ICM-42688-P gyro.

`real/jetson/imu_health.py` monitors both via the two 10 Hz uXRCE-DDS topics `/fmu/out/vehicle_imu_status0` and `/fmu/out/vehicle_imu_status1` (`132 B` CDR each, `~2.64 KB/s` total = `< 1.4%` of the 2 Mbps TELEM2 link; zero 250 Hz `rclpy` callbacks on the Jetson Nano) and writes atomic JSON status to `/dev/shm/drone_vio/.imu_health.json` (zero SD card sync writes).

## What actually works — and what does NOT (honest findings from 26 real flights)

Measured across 12 healthy flights (`4,024.0 s = 1.12 hr` airborne, Dec 4–16), 1 historical high-vibration flight (`log77`, Dec 3), and 10 real crash/impact events (`log0`, `log67`, `log86`, `log79`, `log80`, `log82`, `log128`, `log131`, `log134`, `log139`):

- **Meaningful — Fast crash / collision impact detection on ICM accel vs BMI accel**:
  - Across all 12 healthy flights and every normal landing (`4,024 s` airborne): **`0` ICM accel clips**, max `icm_std_m_s2 = 32.4 m/s²`, max debiased `|mean_accel_icm - mean_accel_bmi| = 3.8 m/s²`, max `icm_vib_m_s2 = 5.23 m/s²` (`<= 3.35 m/s²` on Dec 14–16 flights).
  - Across all 10 real crash impacts: `9/10` clip **`16–237` times on ICM** (`0–2` on BMI), `icm_std_m_s2` jumps to **`56.1–85.4 m/s²`** within `100 ms` while `bmi_std_m_s2` is only `0.8–1.0 m/s²` (`85–94x` sharper on `log0` and `log67`), `|mean_accel_icm - mean_accel_bmi|` jumps to **`25.6–43.4 m/s²`**, and `10/10` reach `icm_vib_m_s2 = 7.08–11.78 m/s²`.
  - Evaluating impact triggers while armed **or within `3.0 s` of last airborne** catches kill-switch drops (`log80`, `log128`, `log131`, `log134`) where motors disarm just before ground impact.
- **Meaningful — Prop / bearing vibration monitor on sustained airborne ICM accel**:
  - Modern healthy Dec 11–16 flights hold `icm_vib` median `0.53–1.86 m/s²` and 3 s sustained cruise max `<= 2.25 m/s²` (Dec 14–16) / `<= 2.63 m/s²` (all 12 flights). Historical pre-soft-mount `log77` (Dec 3) ran `3.17 m/s²` median / `4.38 m/s²` sustained and is cleanly flagged as `vib_status = "warn"`.
  - **Honest limitation of `vib_ratio` alone**: `icm_vib / bmi_vib` is `2.7–5.9` in healthy flight and stays `3.9–4.2` during high-vibration `log77/79/80` because broadband prop imbalance (`80–180 Hz`) lifts both IMUs proportionally. Therefore `vib_ratio` is **NOT** used as the sole prop-damage alarm; it is used alongside absolute + flight-baseline-relative `icm_vib` to flag high-frequency (`> 200 Hz`) bearing/frame resonance above BMI088's hardware LPF (`vib_ratio >= 7.0` with `icm_vib >= 2.5 m/s²`).
- **Meaningful — ICM vs BMI gyro bias-drift & freeze watchdog (only after debiasing + median filtering)**:
  - **Honest trap found in real logs**: `vehicle_imu_status.mean_gyro` is **raw (uncalibrated)** (`VehicleIMU.cpp:484,615`), carrying a constant `[-0.002, +0.011, -0.006] rad/s` (`~0.013 rad/s`) offset between ICM and BMI across all Dec 2–16 flights, plus `15–25 ms` BMI088 LPF group delay. Naive instantaneous `|g_icm - g_bmi|` spikes to `0.24–0.78 rad/s` on touchdown bounces (`log85`) and aggressive roll/pitch flicks — too noisy on its own.
  - **Fix proven in logs**: calibrate static raw offset while disarmed & still (`|g| < 0.15 rad/s`), freeze the offset on arming, pair ICM/BMI updates immediately inside `update_imu()` (eliminating asynchronous ULog/DDS pairing gaps), and compute the **2.5 s per-axis rolling median vector norm**. That cuts the worst healthy flight (`log85` `0.775 -> 0.0506 rad/s`; all 12 healthy flights `<= 0.0951 rad/s`; Dec 14–16 `<= 0.0762 rad/s`), giving `1.58x` margin to `0.15 rad/s` warn and `3.15x` margin to `0.30 rad/s` fault.
  - **Gyro freeze**: across all 26 real flights, airborne `mean_gyro` has `0` consecutive bit-identical repeats; freezing ICM gyro (`var_gyro = 0`, constant `mean_gyro` for `>= 1.5 s` while BMI varies) triggers `gyro_status = "fault"` -> `rth_now`.
- **Honest limitation — Soft-landing touchdown detection**:
  - On firm landings (`log13`, `log142`, `log145`), ICM accel sees the impact spike `1.5–1.9 s` before PX4's `vehicle_land_detected` latches (`log142`: `17.2 m/s²` on ICM vs `3.3 m/s²` on BMI = `5.2x` sharper).
  - On ultra-soft landings (`log17`: `2.3 m/s²` peak `|a|-g`), the impulse overlaps normal hover maneuvers (`1–4 m/s²`). Touchdown flags (`touchdown_detected`, `touchdown_hard`) are therefore exposed as non-alarm diagnostics only and do not replace `vehicle_land_detected`.

## Files & Architecture

| File | Role |
|---|---|
| [real/jetson/imu_health.py](../real/jetson/imu_health.py) | Pure-Python 3.6 + NumPy `DualImuHealthMonitor`, self-verifying fast CDR unpacker (`VehicleImuStatusCdrParser`, `6.65 us/msg`), standalone ROS 2 node writing atomic `/dev/shm/drone_vio/.imu_health.json`, `--bench` mode. |
| [real/firmware/px4_kakuteh7/uxrce_imu_status_v1.18.0.patch](../real/firmware/px4_kakuteh7/uxrce_imu_status_v1.18.0.patch) | Adds `vehicle_imu_status` `instance: 0` & `instance: 1` at `10 Hz` to `src/modules/uxrce_dds_client/dds_topics.yaml` (`ORB_ID=296`, DDS topic IDs `296` and `628 < 2047`). |
| [real/laptop/imu_health_eval.py](../real/laptop/imu_health_eval.py) | Chronological ULog replay across 23 real flights + 8 synthetic fault injections + ROC margin summary (`--repeats 2`). |
| [scripts/imu_health_sitl_test.py](../scripts/imu_health_sitl_test.py) | Isolated no-GST PX4 v1.18 + Gazebo Harmonic SITL verifier (`-i 6`, `ROS_DOMAIN_ID=82`, zero UDP `5600/5601`, `--repeats 2`). |

## Thresholds & Action Arbiter

| Detector | Warning (`warn_inspect`) | Critical / Fault | Action Priority |
|---|---|---|---|
| **Impact / Collision** (armed or `<= 3.0 s` post-airborne) | — | Any of: `dclip_icm >= 4`, `icm_std >= 45.0 m/s²`, `accel_diff >= 12.0 m/s²`, `icm_vib >= 7.0 m/s²`, `hf_accel >= 45.0 m/s²` (latched until next arm) | **1 (`abort_mission`)** |
| **Prop / Bearing Vibration** (airborne, motors active) | `icm_vib >= 3.5 m/s²` (`3.0 s`), OR `>= max(2.5, 2.5*bl)` (`3.5 s`), OR `vib_ratio >= 7.0` & `icm_vib >= 2.5` (`3.0 s`), OR `icm_clips >= 5` | `icm_vib >= 5.5 m/s²` (`2.0 s`), OR `>= max(4.5, 3.5*bl)` (`2.5 s`), OR `icm_std >= 38.0 m/s²` (`2.0 s`), OR `icm_clips >= 25` | **2 (`rth_now`)** / **3 (`warn_inspect`)** |
| **Gyro Watchdog** (armed, non-impact) | `gyro_diff_rads >= 0.15 rad/s` (`1.0 s`) or `gyro_err_delta >= 5` | `gyro_diff_rads >= 0.30 rad/s` (`1.0 s`), OR `gyro_frozen` (`1.5 s`), OR `gyro_err_delta >= 20` | **2 (`rth_now`)** / **3 (`warn_inspect`)** |
| **Dual-IMU Stream Loss** | Armed & either IMU age `> 1.0 s` (after init / `2.0 s` grace) | — | **3 (`warn_inspect`)** |

## Atomic `/dev/shm/drone_vio/.imu_health.json` Contract

Written atomically (`tmp.<pid>` + `os.replace`) at `10 Hz`. Required fields:

```json
{
  "vib_status": "ok",
  "icm_vib_m_s2": 1.452,
  "bmi_vib_m_s2": 0.361,
  "vib_ratio": 4.022,
  "icm_clips": 0,
  "gyro_diff_rads": 0.0182,
  "gyro_status": "ok",
  "impact_detected": false,
  "touchdown_impulse_m_s2": 1.12,
  "recommend_action": "ok"
}
```

Valid `recommend_action` values: `"ok"`, `"warn_inspect"`, `"rth_now"`, `"abort_mission"`. Extended diagnostic keys (`icm_std_m_s2`, `bmi_std_m_s2`, `vib_baseline_m_s2`, `gyro_bias_delta_rads`, `gyro_frozen`, `impact_reason`, `touchdown_detected`, `touchdown_hard`, `dual_imu_ok`, `step_ms`, `reason`, etc.) are included for logging and console inspection.

## Commands

```bash
# Offline ULog verification across all real flights + synthetic injections (2 repeats)
python3 real/laptop/imu_health_eval.py --repeats 2

# Standalone pure-NumPy CPU latency benchmark (target < 0.5 ms/step)
python3 real/jetson/imu_health.py --bench

# Live no-GST PX4 v1.18 + Gazebo Harmonic SITL verification (2 repeats, -i 6, domain 82)
python3 scripts/imu_health_sitl_test.py --repeats 2 --instance 6 --domain 82

# Apply PX4 v1.18 firmware DDS patch (dry-run check)
git -C ~/src/px4_v118_test apply --check real/firmware/px4_kakuteh7/uxrce_imu_status_v1.18.0.patch
```

## What was NOT verified yet

- Physical Kakute H7 flight with `uxrce_imu_status_v1.18.0.patch` flashed and real `/fmu/out/vehicle_imu_status{0,1}` streaming over the 2 Mbps TELEM2 UART link (zero hardware touched).
- Physical Jetson Nano ARM64 runtime CPU / RAM alongside live OpenVINS (`step_ms` measured on x86_64 laptop only: `0.020–0.100 ms` p99; raw CDR unpack `6.65 us`).
- Live multi-IMU Gazebo physics plugin: stock PX4 v1.18 SITL `gz_bridge` instantiates one Gazebo IMU and stock `dds_topics.yaml` omits `vehicle_imu_status`, so `scripts/imu_health_sitl_test.py` verified `px4-listener vehicle_imu_status` on live uORB, verified `uxrce_imu_status_v1.18.0.patch` via `git apply --check` + `generate_dds_topics.py` C++ codegen, and drove live Kakute-calibrated `/fmu/out/vehicle_imu_status{0,1}` streams from live Gazebo/PX4 flight telemetry into the real `imu_health.py` ROS 2 node.
