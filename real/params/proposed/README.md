# Proposed FC changes from log94 / log95 (2026-12-07)

Read-only analysis of `data_bench/fclog/log94_20000101_071050.ulg` (440 s airborne, hover) and
`log95_20000101_070840.ulg` (390 s, moving + 360 deg yaw), with `log77` and `log85` as references.
Nothing here is applied to the FC. Already settled and not revisited: `MPC_LAND_SPEED 0.30`,
`LNDMC_TRIG_TIME 0.75`, `MPC_THR_HOVER 0.45`.

**Short version:** the control loops are at the right gains for this hardware. The rate loop is
limited by a 35-40 ms motor/ESC delay, and raising gains would cut a gain margin that is already
only ~5 dB. The one change worth making now is a safety one (battery failsafe, see item 1). The next real
improvements are hardware.

## What the logs say now

| Item | log94 | log95 | Comment |
|---|---|---|---|
| Attitude error roll / pitch, rms | - | 0.52 / 0.62 deg (max 4.3) | good |
| Rate tracking error roll / pitch / yaw, rms | - | 1.8 / 1.8 / 1.4 deg/s | rate setpoint std 3-9 deg/s |
| Rate closed-loop phase at 4 Hz roll / pitch | - | -79 / -80 deg | bandwidth ~4-5 Hz |
| 3-8 Hz rate band (log77 stutter: 0.075-0.081 rad/s) | 0.017 / 0.018 | 0.014 / 0.010 rad/s | stutter gone |
| Plant delay torque -> angular accel roll / pitch | 35 / 40 ms | 35 / 35 ms | log77 50 ms, sess142 22-26 ms |
| Gyro vibration metric (ICM), median / max | 0.017 / 0.046 | 0.021 / 0.059 rad/s | 0 clips |
| Accel vibration ICM / BMI088, median | 0.66 / 0.18 | 0.75 / 0.18 m/s^2 | 0 clips |
| FFT peaks | 105 Hz, 195-215 Hz | same | 1P and 2P of 10" props, notch tracks them |
| Motor command above 10 Hz, rms | - | 0.0038-0.0040 | very quiet |
| Motor saturation / unallocated torque | - | 0 % / < 0.0006 | lots of headroom |
| XY hold error vs setpoint, rms / p95 / max | 0.064 / 0.114 / 0.21 m | 0.068 / 0.124 / 0.28 m | max is the first hold after takeoff |
| Z hold error, rms / p95 | 0.015 / 0.029 m | 0.025 / 0.048 m | |
| Stop after stick release (20 stops, 0.2-0.55 m/s) | - | 0.35-0.63 s, overshoot <= 0.15 m | |
| Yaw split (M1+M2)-(M3+M4) | -0.015..-0.028 | -0.036..+0.028 | was +0.146 in log82: frame is fixed |
| Hover draw | ~22.5 A, 337 W, 109 W/kg | current sensor faulty | |

## Recommendations, in priority order

### 1. Battery failsafe - do it (files from the battery work, not this analysis)

Use `kakuteh7_px4_bat_interim_no_current.params` until the ESC `CUR` pin is fixed, then
`kakuteh7_px4_bat_after_current_fix.params` (LOW 0.35 / CRIT 0.22 / EMERGEN 0.12, plus V_EMPTY,
V_CHARGED and R_INTERNAL). Details in `docs/battery-endurance.md`.
What this analysis found: `BAT_CRIT_THR` and `BAT_EMERGEN_THR` are both 0.05, so Land fires with
~225 mAh (~36 s) left, and with the faulty current sensor `remaining` read 0.10-0.15 high in log95
(0.42 at 14.97 V after landing vs 0.27 at 14.80 V in log94). A replay of PX4's battery estimator
showed raising thresholds alone is not enough, because the voltage model itself reads ~0.10 high.
`kakuteh7_px4_bat_failsafe.params` is superseded and holds no parameters.

### 2. Rate and attitude gains - leave them

A simple loop model (plant gain and delay fitted from the logs, PX4 PID + gyro filters) reproduces
log77: P 0.18 with a 50 ms delay gives crossover 5.0 Hz and 1.4 dB gain margin, and log77 had a
5.0-5.3 Hz stutter. For today's gains (P 0.14, I 0.24, D 0.0036, att P 6):

| Case | Crossover | Phase margin | Gain margin |
|---|---|---|---|
| pitch now (K 118, 40 ms) | 3.0 Hz | 67 deg | 4.9 dB |
| pitch, P 0.16 | 3.5 Hz | 66 deg | 4.2 dB |
| pitch, P 0.16, K 140 (worst fitted) | 4.6 Hz | 58 deg | 2.8 dB |
| pitch, P 0.18 | 4.0 Hz | 60 deg | 3.8 dB |

More rate P buys ~0.5 Hz of bandwidth and spends most of the margin. Attitude error is already
0.5-0.6 deg rms, so there is little to win. The fitted plant has r^2 0.3-0.5 in hover (small
excitation), so treat the numbers as +-1 dB. `MC_AT_EN 1` autotune is not advised for now: its
excitation could reach the 3-motor detector (healthy peak 0.1335 in log94 vs `FT_3MOT_GATE` 0.145,
8 % margin).

Optional (file: `kakuteh7_px4_gyro_lpf_relax.params`): `IMU_GYRO_CUTOFF` 40 -> 60 Hz and
`IMU_DGYRO_CUTOFF` 20 -> 30 Hz. The gyro is quiet enough, and the model gives +0.4 dB gain margin and
+3 deg phase. Low value; only if you want the margin. Validation steps are in the file.

### 3. Position, height and yaw - leave them

XY hold 6-7 cm rms and Z 1.5-2.5 cm rms (EKF frame), stops in ~0.5 s with <= 0.15 m overshoot,
EV and range innovations small (p95 test ratio 0.11 / 0.002). The 0.28 m worst error is the
Stabilized -> Position takeoff, which the new Altitude / Land / Position switch removes. Yaw rate
tracks at 0.85 gain with 140 ms lag (`MC_YAW_TQ_CUTOFF` 2 Hz); slow yaw helps the LiDAR ICP and VIO,
so no change.

### 4. Where the next gains are (hardware, not params)

- **Motor/ESC delay (35-40 ms) is the ceiling on every loop.** 10" props on XRotor 3115 900KV at
  3.087 kg is a 2.1:1 thrust-to-weight (7.6 N hover of 16 N max per motor). Less weight or a faster
  power train is what would allow higher gains.
- **Efficiency:** 337 W hover = 109 W/kg. With the 280 mm arms, larger props would cut hover power
  but add rotor inertia (more delay) and need lower-KV motors. A design decision, not a tune.
- **Heat:** ICM-42688P reached 66.7 C (log95) and the SPA06 baro hit PX4's 60 C clamp at 370 s
  (log94). Height uses the rangefinder so it is harmless today, but shading the FC from ESC heat
  would make the baro usable again as a backup.
- **Motor 1:** no cutout in log94 or log95 (830 s together) after the two 1000 uF caps; still
  worth the planned bench isolation before long flights.

### 5. One filter-tuning log flight (file: `kakuteh7_logger_topics_filtertune.txt`) - when convenient

Today's logs sample rates and motors at 100 Hz, so nothing above 50 Hz is visible after filtering.
This logger list logs `vehicle_angular_velocity` at full rate and motors at 500 Hz for one 60-90 s
hover, dropping a few diagnostic topics to stay under the ~101 KB/s SD card. Check the ulog for
dropouts, then restore the normal list. That flight would settle item 2's optional filter change
with measured data instead of a model.
