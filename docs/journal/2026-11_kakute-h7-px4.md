# Kakute H7 on PX4 v1.17.0 (2026-11)

Evidence behind [../kakute-h7-improvements.md](../kakute-h7-improvements.md). Board and flight
history: [../kakute-h7.md](../kakute-h7.md).

## 2026-11-26: analysis of the seven PX4 flights of 2026-11-25

Logs: `~/Documents/log_bay/kakute_20261125/kakute_20261125_sess<NNN>_log<NNN>.ulg` (ten files,
copied from the Antigravity scratch folder where they were the only copy). sess113 and sess114 were
flown after the Flight 5 build and params (`MAN_DEADZONE 0.14`, `MPC_TKO_RAMP_T 1.0`), so they are
Flight 6; the 2026-11-26 handoff called Flight 5 "not flown".

Tools (all in `real/laptop/`, run with `-W ignore`):

```bash
python3 real/laptop/px4_hagl_check.py ~/Documents/log_bay/kakute_20261125/*.ulg
```

```bash
python3 real/laptop/px4_flow_timing.py ~/Documents/log_bay/kakute_20261125/kakute_20261125_sess113_log100.ulg
```

```bash
python3 real/laptop/px4_log_metrics.py ~/Documents/log_bay/kakute_20261125/kakute_20261125_sess113_log100.ulg
```

```bash
python3 real/laptop/px4_alt_lock_check.py ~/Documents/log_bay/kakute_20261125/kakute_20261125_sess113_log100.ulg
```

### Flight 6 checks (sess113, sess114)

| Check | sess113 | sess114 |
|---|---|---|
| Air time | 79.7 s | 53.6 s |
| First stick > +0.15 to take-off detected | 0.81 s | 1.22 s |
| First stick > +0.15 to rangefinder +5 cm (Flight 5: 7.6 / 7.8 s) | 3.8 s | 1.4 s |
| Max `dist_bottom`, time > 1.50 m, > 1.75 m | 1.47 m, 0 s, 0 s | 1.61 m, 7.1 s, 0 s |
| Auto land: duration, last-second vz | 6.5 s, 0.02 m/s | 7.1 s, 0.02 m/s |
| Stick in lock band (POSCTL) | 54.6 s (68 %) | 2.3 s (4 %) |
| Lock hold | 54.5-91.5 s: +0.002 m/s; 99.9-117.5 s: spread 1.03 m | 33.2-35.4 s: +0.015 m/s |

sess113 99.9-117.5 s: `dist_bottom` ran +0.5 m above the rangefinder at 104.5 s and at 111.0 s
(range innovation +0.5-0.6 m, test ratio only 0.01, fused every sample). The lock pushed the
drone down; the rangefinder fell 0.91 -> 0.72 m and then 0.84 -> 0.37 m. At 121.9 s the EKF
selector switched to the BMI088 instance (combined test ratio 1.0 vs 0.63).

### Height above ground against the rangefinder (`px4_hagl_check.py`)

| Log | p50 | p95 | max | > 0.15 m | corr with body rate |
|---|---|---|---|---|---|
| sess102 log100 | 0.028 m | 0.089 m | 0.315 m | 1.0 s | +0.25 |
| sess105 log100 | 0.033 m | 0.089 m | 0.320 m | 1.0 s | +0.31 |
| sess105 log101 | 0.044 m | 0.123 m | 0.354 m | 3.2 s | +0.19 |
| sess107 log100 | 0.018 m | 0.086 m | 0.640 m | 1.9 s | +0.18 |
| sess108 log100 | 0.023 m | 0.077 m | 0.168 m | 0.1 s | +0.47 |
| sess108 log101 | 0.022 m | 0.065 m | 0.176 m | 0.1 s | +0.24 |
| sess111 log100 | 0.019 m | 0.078 m | 0.252 m | 0.7 s | +0.53 |
| sess111 log101 | 0.058 m | 0.162 m | 0.289 m | 2.5 s | +0.18 |
| sess113 log100 | 0.042 m | 0.288 m | 0.726 m | 11.4 s | +0.28 |
| sess114 log100 | 0.051 m | 0.126 m | 0.272 m | 1.2 s | +0.32 |

`opt_flow_terrain` was on 96-100 % of the air time in every log (`EKF2_HGT_REF 0`).

### MTF-01P timing (`px4_flow_timing.py`, sess113 / sess114)

- `timestamp_sample` equals `timestamp`: PX4 stamps the flow when the MAVLink message arrives.
- `pixel_flow` lags the FC gyro by 36 / 38 ms (x / y, sess113; corr 0.74 / 0.64) and 36 / 24 ms
  (sess114). The sensor's own `delta_angle` lags by 6 / 8 ms (corr 0.99): the image is ~30 ms
  behind the gyro it is compensated with.
- Left-over rotation after compensation: corr 0.37 / 0.20 (sess113), 0.22 / -0.04 (sess114).
- Flow 50.1 Hz, 20.0 ms integration, quality median 79-88, fused 97-99.8 %. Rangefinder 100 Hz.
  In flight, no flow or range gaps > 50 ms after sess102 (sess102: 3 gaps of 250-260 ms).

### IMUs (`px4_log_metrics.py`, in the air)

| Log | ICM accel vib | BMI accel vib | ICM z var | BMI z var | ICM mean az | BMI mean az | ICM z clips |
|---|---|---|---|---|---|---|---|
| sess105 log101 | 12.62 | 1.16 | 55.3 | 0.49 | -9.585 | -9.798 | 132 |
| sess113 | 10.16 | 1.00 | 37.0 | 0.21 | -9.754 | -9.795 | 0 |
| sess114 | 9.30 | 0.96 | 47.7 | 0.26 | -9.795 | -9.828 | 0 |

Variances in (m/s²)², accel in m/s². Gyro FFT peaks (sess113): 90 / 174 / 181 Hz (x), 82-93,
169-185, 230-246 Hz across logs. ICM temperature 47.0-54.8 °C.

### Motors, CPU

- Motor means (sess113): 0.349 / 0.373 / 0.331 / 0.337 (PX4 motors 1-4). CCW pair (1, 2) 0.361,
  CW pair (3, 4) 0.334; front 0.340, rear 0.355. Torque setpoint mean x / y / z = +0.006 / -0.011 /
  +0.013. Hover thrust estimate 0.346-0.353 at 15.3-15.5 V, 11.0 A.
- CPU in the air: 60.2-60.4 % median, 64.6-67.5 % max. `perf_top` snapshots: `log_writer_file`
  18.0 % (post-flight) and 33.8 % (start-up), `mavlink_rcv_if0` 6.4-7.9 %, `wq:INS0` / `INS1`
  2.2-3.5 % / 1.0-2.3 %. SPI1 (SD card) has no DMA in the board's DMA map.
- `sensor_combined` and `ekf2_timestamps` are logged at 124 Hz (8.09 ms median, 62 % of
  intervals > 6 ms), not at the 200 Hz EKF2 replay needs.

### Trap found

`estimator_event_flags` is published again every 1.0 s with the previous flags still set
(`EKF2::PublishEventFlags`), so counting `reset_hgt_to_baro` gave 38-146 per flight. The counter
`information_event_changes` reached 4 in sess114, and `z_reset_counter` moved 1 -> 2.

## 2026-11-26: Kakute H7 stage in SITL, calibrated against sess113/114

Model `kakute_quad` / airframe 4052 (docs/sim.md "Kakute H7 stage"), `indoor_1k`, flight
`scripts/kakute_hagl_test.py`, logs in `logs/kakute_sim/calib/` (git-ignored). Two calibration
flights, stock EKF (`EKF2_OF_TERR 1`):

| Metric | Real sess113 / sess114 | Sim calib_stock (first guess) | Sim calib2_stock (fitted) |
|---|---|---|---|
| Hover thrust estimate | 0.346-0.353 | 0.311 | 0.348 |
| sensor_combined accel std x / y / z | 2.9-3.3 / 4.0-4.5 / 1.6-1.8 m/s² | 1.85 / 2.44 / 1.58 | 3.01 / 4.11 / 1.62 |
| sensor_combined gyro std x / y | 0.11-0.17 rad/s | 0.113 / 0.114 | 0.170 / 0.169 |
| Accel vibration metric | 9.3-10.2 | 4.89 | 9.62 |
| Body rate rms | 0.14-0.23 rad/s | 0.147 | 0.225 |
| Tilt p95 / max | 5.6-8.9 / 10.3-12.3 deg | 3.7 / 7.5 | 6.9 / 9.6 |
| Flow image lag behind FC gyro | 34-38 ms | 52 ms | 32 ms |
| Sensor gyro lag behind FC gyro | 2-8 ms | 12 ms | 12 ms |
| Rotation leak gain x / y | 0.35-0.60 / 0.19-0.34 | 0.30 / 0.31 | 0.41 / 0.45 |
| dist_bottom - rangefinder p95 / max | 0.065-0.288 / 0.17-0.73 m | 0.075 / 0.195 | 0.114 / 0.209 |
| corr of its growth with body rate | +0.18 to +0.53 | +0.35 | +0.33 |

Fitted values (now in `sim/tools/make_kakute_airframe.py`): frame `--hover 0.39`,
`SIM_OF_IDLY 20`, `SIM_OF_GDLY 0`, `SIM_OF_SCALE 1.11`, `SIM_VIB_ACC 8.7`, `SIM_VIB_GYR 0.13`,
`SIM_VIB_FSCL 1.17`, `SIM_VIB_H2 1.0`, axis weights 0.73 / 1.0 / 0.40, yaw gyro 1.0.

- The sim's camera and bridge already add ~16 ms to the image and ~6 ms to the gyro, so
  `SIM_OF_IDLY 36 / GDLY 6` measured 52 / 12 ms.
- The sim's sensor gyro cannot get below 12 ms: it is a 20 ms window average ending at the
  publish time. The image-to-gyro gap is therefore 20 ms in the sim, against ~30 ms real. The leak
  gain (rad/s of body rate left in the compensated flow per rad/s; `px4_flow_timing.py`) is what
  matters, and it lands inside the real range. The correlation is higher in the sim (0.55-0.60
  against 0.15-0.37) only because the sim's flow is less noisy (rms 0.11 against 0.11-0.26 rad/s).
- With the throttle centred the whole time, the stock sim's true height spread 0.53 m (p2-p98)
  over 134 s of altitude lock, minimum 0.80 m from a 1.0 m start.

## 2026-11-26: sim A/B of the height fixes (EKF2_OF_TERR, EKF2_TERR_NOISE)

Same setup as the calibration above (airframe 4052 fitted, `indoor_1k`). Flat-floor flights
`scripts/kakute_hagl_test.py` (1.0 m, throttle centred, ~95 s of stick moves); table flights
`scripts/kakute_obstacle_test.py` (1.4 m cruise, four crossings of the 0.8 m `table_low`).
Cases: `sim/kakute_cases_ab.txt`, `_ab2.txt`, `_tn.txt`, `_obstacle.txt`, `_obstacle_tn.txt`;
logs `logs/kakute_sim/{ab,ab2,ab3,obs}/` (git-ignored). Scores:

```bash
python3 -W ignore real/laptop/px4_hagl_check.py logs/kakute_sim/ab*/*.ulg
```

```bash
python3 -W ignore scripts/kakute_obstacle_score.py logs/kakute_sim/obs/*.ulg
```

### Patch v1 (only the terrain gain zeroed) broke take-off

With `EKF2_OF_TERR 0` the EKF's height climbed on the ground: 1.60 m and 5.35 m of fake climb
before lift-off in ofterr0_1 / ofterr0_2, against 0.01-0.24 m in the eight runs with
`EKF2_OF_TERR 1`. In ofterr0_2 the drone never left the floor (ground truth -0.01 m, motors 0.35
for 30 s): the climb-rate loop was satisfied by the fake climb. Cause, in
`optical_flow_fusion.cpp`: `update_terrain = false` zeroes only the terrain gain, but flow depends
on HAGL = terrain - z, so flow moved z instead. Patch v2 drops both terms from the flow Jacobian
(velocity-only flow while the rangefinder fuses terrain): lift-off 6.3-6.5 s, fake climb
0.05-0.09 m, like stock. v2 is what `real/firmware/px4_kakuteh7/ekf2_of_terr.patch` holds.

### Flat floor (two runs per case; stock has three)

| Case | HAGL vs truth p95 | max | Lock: true height p2-p98 | EKF height error p2-p98 |
|---|---|---|---|---|
| Stock (`TERR_NOISE 5.0`) | 0.101 / 0.101 / 0.106 m | 0.20-0.22 m | 0.20 / 0.64 / 0.53 m | 1.43 / 2.14 / 2.31 m |
| Image in time with its gyro, `OF_DELAY 15` | 0.102 / 0.092 m | 0.22 / 0.41 m | 0.50 / 0.53 m | 1.49 / 1.77 m |
| `EKF2_OF_DELAY 35` | 0.117 / 0.131 m | 0.29 / 0.30 m | 0.29 / 0.52 m | 1.71 / 2.27 m |
| Patch v2 (`EKF2_OF_TERR 0`) | 0.083 / 0.073 m | 0.15 / 0.13 m | 0.41 / 0.36 m | 2.18 / 1.87 m |
| `EKF2_TERR_NOISE 2.0` | 0.083 / 0.096 m | 0.17 / 0.19 m | 0.26 / 0.26 m | 1.25 / 1.16 m |
| `EKF2_TERR_NOISE 1.0` | 0.103 / 0.084 m | 0.17 / 0.18 m | 0.21 / 0.24 m | 0.52 / 0.72 m |
| `EKF2_TERR_NOISE 0.5` | 0.068 / 0.063 m | 0.15 / 0.15 m | 0.14 / 0.13 m | 0.33 / 0.34 m |
| v2 + `TERR_NOISE 0.5` | 0.073 / 0.089 m | 0.12 / 0.15 m | 0.16 / 0.17 m | 0.11 / 0.22 m |

Horizontal velocity error 0.24-0.26 m/s in every case.

- **The flow timing is not what moves the height in the sim.** With the image in time with its
  gyro and the flow delay matched, the results equal stock.
- **The vertical channel is.** With `EKF2_HGT_REF 0` the height reference is the baro at
  `EKF2_BARO_NOISE 10 m`, and with `EKF2_TERR_NOISE 5 m/s` the rangefinder's corrections go into
  the terrain state, not into z and vz. z then drifts with accel noise (EKF height error 1.4-2.3 m
  p2-p98 in a 150 s flight; stock_2 `-z` went from +1.0 to -0.66 m while the drone was at
  0.9-1.3 m). The lock holds dist_bottom through a position loop that runs on that vz, so a vz
  bias becomes a height offset (bias / `MPC_Z_P`). Lower terrain noise makes the rangefinder
  correct z and vz: error 0.33 m, lock spread 0.13-0.14 m at 0.5.

### Across the 0.8 m table (1.4 m cruise)

| Case | Lowest clearance over the top | Median clearance | dist_bottom - range p95 | EKF height error |
|---|---|---|---|---|
| Stock (one run crossed; the other stopped at 1.31 m under the ceiling) | 0.33 m | 1.35 m | 0.17 m | 1.96 m |
| `TERR_NOISE 2.0` (one run crossed; the other stopped at 1.27 m) | 0.30 m | 1.41 m | 0.16 m | 1.13 m |
| `TERR_NOISE 1.0` | 0.43 / 0.49 m | 1.59 / 1.56 m | 0.16 / 0.17 m | 1.21 / 1.13 m |
| `TERR_NOISE 0.5` | 0.61 / 0.51 m | 1.63 / 1.57 m | 0.23 / 0.25 m | 1.27 m |
| Patch v2 | 0.44 / 0.37 m | 1.31 / 1.37 m | 0.15 / 0.13 m | 1.56 / 1.28 m |
| v2 + `TERR_NOISE 0.5` | 0.55 / 0.49 m | 1.61 / 1.60 m | 0.23 / 0.25 m | 1.33 / 1.25 m |

- With low terrain noise the EKF takes the 0.8 m step partly as a drop in its own height, so
  over the table the drone flies ~0.2 m higher than the 1.4 m lock (true height up to 2.77 m over
  the floor, i.e. 1.97 m above the table, past the 1.75 m hard ceiling). 2.0 behaves like stock.
- **First table runs at 1.0 m cruise all flew into the table's side** (stuck 30-56 s while the
  stick pushed; obs_stock_1 then shot to 7.5 m when Gazebo released it; logs in
  `logs/kakute_sim/obs_1m_collided/`). The rangefinder is 12 cm behind the centre, so the front of
  the frame reaches an edge before the beam sees it. At 1.0 m the frame's underside clears a 0.8 m
  table by only 0.1-0.2 m. The same holds for the real drone.
- The sim takes ~6 s from stick to a 5 cm lift-off; the real drone took 1.4-3.8 s in Flight 6 and
  lifts at motor commands 0.22-0.34 against the sim's 0.35 (no ground effect in Gazebo).

### Not reproduced

The sim does not produce sess113's +0.5 m dist_bottom-over-range excursions (sim max 0.2-0.46 m
in any case). Not modelled and candidates: vibration rectification and clipping (the sim's tones
are zero-mean), the real flow's noise and texture (sim flow rms 0.11 vs real 0.11-0.26 rad/s),
the rangefinder's own glitches, and the second EKF instance on the BMI088.

## 2026-11-26: Flight 8 (sess117), first flight with EKF2_TERR_NOISE 0.5

Indoor POSCTL flight, two logs: `sess117/log100.ulg` (68.2 s in the air) and `log101.ulg`
(94.2 s). sess115/116 are on-ground boots. Copied over MAVFTP to
`~/Documents/log_bay/kakute_20261126/kakute_20261126_sess<NNN>_log<NNN>.ulg`. Pilot report: position
hold OK, height drifts while moving, hard to control.

**The estimator fix worked.** `px4_hagl_check.py`, `|dist_bottom - range*cos(tilt)|`:

| Log | p50 | p95 | max | time > 0.15 m |
|---|---|---|---|---|
| sess113 (`TERR_NOISE 5`) | 0.042 m | 0.288 m | 0.726 m | 11.4 s |
| sess114 (`TERR_NOISE 5`) | 0.051 m | 0.126 m | 0.272 m | 1.2 s |
| sess117 log100 (`0.5`) | 0.036 m | 0.103 m | 0.165 m | 0.2 s |
| sess117 log101 (`0.5`) | 0.044 m | 0.161 m | 0.274 m | 6.0 s |

With the stick in the lock band, dist_bottom held: 7 of 8 segments > 2 s had a slope of 0.000-0.029 m/s and a
spread of 0.04-0.16 m. The exception came right after a full-throttle climb (log100 61.7-66.8 s,
climb at 0.83-0.94 m/s, then the stick centred): range 0.99 -> 0.88 -> 1.21 m, a 0.32 m bounce.
Moving (> 0.3 m/s) inside the lock band, the error mean was +0.07 m (+0.03 m still; sess113 +0.15 m).

**The height drift is the throttle stick.** The throttle (non-centring) rested just outside the
`MAN_DEADZONE 0.14` band: at +0.15 (log100 20-30 s), -0.22 (41-56 s), and -0.22 to -0.25 for most of
the moving in log101 (44-68 s). Throttle inside the band: 19 % / 29 % of POSCTL time, and 22 %
of the moving time in log101. It sat at 0.14-0.30 for 49 % / 49 % of POSCTL time (71 % of the moving
time in log101), which commanded a steady 0.020 / 0.033 m/s climb or descent: 0.59 m / 1.46 m
of unintended height change. Example: log101 57-68 s, throttle -0.25, range 1.06 -> 0.80 m
while flying at 0.4-0.9 m/s.
Widening `MAN_DEADZONE` would also deaden roll, pitch and yaw (`Sticks.hpp` applies it to all four),
so a throttle-only centre band belongs on the radio (curve) or in a firmware throttle-only parameter.

**Why it feels hard to control.** Attitude is fine (rate and angle lag 20 ms, no torque
saturation). Velocity follows its setpoint within 0.05-0.10 s. But the setpoint lags the stick by
0.40-0.45 s (`MPC_POS_MODE 4`, `MPC_ACC_HOR 1.5`, `MPC_JERK_MAX 4`): 0.4-0.8 s to reach 0.3 m/s,
and after the stick is released 0.25-1.35 s and 0.07-0.51 m of coasting before < 0.1 m/s. Nearly every
move used full stick (peak 0.97-1.41 combined) for 0.6-0.97 m/s (`MPC_VEL_MANUAL 1`, the indoor
safety limit). Sticks centred: speed rms 0.12 / 0.19 m/s.

Other numbers: ICM42688P vibration 10.5 / 11.4 (BMI088 1.0), hover thrust 0.33-0.36,
CPU 60 %, both soft landings at -0.01 / -0.02 m/s, ceiling max 1.54 m (2.8 s above 1.50 m in
log100).

## 2026-11-26: sim A/B of the stick response (MPC_JERK_MAX, MPC_ACC_HOR)

Kakute stage (airframe 4052, `indoor_1k`, `EKF2_TERR_NOISE 0.5` as on the FC), flight
`scripts/kakute_hagl_test.py` (36 stick moves of 0.5-1.0 for 0.7-1.2 s, throttle centred), two runs
per case. Cases `sim/kakute_cases_jerk.txt`, logs `logs/kakute_sim/jerk/`, scored with the new
`real/laptop/px4_stick_response.py` (medians over the 36 moves):

```bash
SIM_BATCH_AUTOSTART=4052 SIM_BATCH_MODEL=gz_kakute_quad SIM_BATCH_FLIGHT=kakute_hagl_test.py SIM_BATCH_TOPICS=$PWD/sim/kakute_logger_topics.txt scripts/sim_batch.sh logs/kakute_sim/jerk sim/kakute_cases_jerk.txt 3
python3 -W ignore real/laptop/px4_stick_response.py logs/kakute_sim/jerk/*.ulg
```

| Case | stick -> setpoint lag | stick -> velocity lag | to 0.3 m/s | stop after release | coast (max) | pull-back (max) | tilt p95 / max | true height in lock p2-p98 / min |
|---|---|---|---|---|---|---|---|---|
| Real sess117 (JERK 4) | 0.41-0.42 s | 0.44-0.51 s | 0.74-0.78 s | 0.50-0.52 s | 0.06-0.14 m (0.40) | 0.12-0.22 m/s (0.84) | 5.2-7.1 / 14.0 deg | - |
| JERK 4, ACC_HOR 1.5 (now) | 0.49 / 0.49 s | 0.63 / 0.63 s | 0.62 / 0.64 s | 0.52 / 0.52 s | 0.14 m (0.40) | 0.21 / 0.20 m/s (0.55) | 6.4 / 9.7 deg | 0.18-0.22 / 0.91-0.96 m |
| JERK 8 | 0.30 / 0.31 s | 0.46 / 0.45 s | 0.54 / 0.54 s | 0.42 / 0.45 s | 0.11-0.12 m (0.27) | 0.10 / 0.10 m/s (0.56) | 5.6 / 10.6 deg | 0.15-0.22 / 0.80-0.83 m |
| JERK 8, ACC_HOR 2.0 | 0.30 / 0.30 s | 0.44 / 0.44 s | 0.48 / 0.50 s | 0.40 / 0.43 s | 0.11-0.12 m (0.27) | 0.14 / 0.15 m/s (0.62) | 6.7 / 13.1 deg | 0.17-0.24 / 0.92-0.94 m |

- The stock case matches the real sess117/sess113 moves to within ~0.1 s, so the stage is fit for this.
- `MPC_JERK_MAX 8` cuts the setpoint lag by 0.19 s (39 %) and the velocity lag by 0.17 s, stops
  0.08 s sooner, cuts the worst coast from 0.40 to 0.27 m, and halves the median pull-back (0.21 ->
  0.10 m/s): the drone stops more cleanly, no wobble. Tilt is lower. HAGL error is unchanged
  (p95 0.080-0.097 vs 0.077-0.080 m). The lowest true height in the lock was 0.1 m lower (0.80-0.83 vs
  0.91-0.96 m), with the same spread.
- `MPC_ACC_HOR 2.0` on top gains only 0.05 s to 0.3 m/s, brings back half the pull-back, and tilts
  to 12-13 deg (limit 15). Not worth it.
- Not modelled: motor imbalance and the real roll/pitch tune's margins. The Flight 1 wobble came
  from a 200 ms roll lag (now 20 ms), which the sim reproduces at the current tune.

Applied on the FC 2026-11-26 17:38: `MPC_JERK_MAX 8` (`real/params/kakuteh7_px4_flight9_jerk.params`),
read back after a reboot. Full backup first: `real/params/fc_backup/kakuteh7_px4_1170_20261126_1737.params`
(904 params; since 16:07 only flight counters and the accel offsets PX4 saves after a flight changed).

## 2026-11-26: rate gains rescaled for the T810-plate frame (motors at r ~280 mm)

The drone moved to the T810-plate quad (docs/frame-t810-quad.md): 250 mm arms, motors at r ~280 mm
(user) instead of r 212 mm (30 x 30 cm square). Same motors, props, battery; all-up mass assumed
still 2.8 kg (`MPC_USE_HTE 1` learns the hover thrust anyway).

- PX4's allocator rescales the effectiveness matrix (`ControlAllocationPseudoInverse::
  normalizeControlAllocationMatrix`), so `CA_ROTORx_PX/PY` (+-1) do not need changing: a full roll
  command is full motor differential on any arm length.
- Inertia estimate (body 0.0037 / 0.0091 kg m² from `sim/tools/make_frame.py`, 4 x 117 g motor +
  prop + mount, 16 x 14 CF tube at 73 g/m, 176 g plates): roll/pitch 0.0148 -> 0.0240 kg m² (x1.62),
  yaw 0.0313 -> 0.0497 kg m² (x1.59). At r 285 mm: x1.67 / x1.63.
- Roll/pitch angular accel per command scales with r/I: x1.32 / 1.62 = x0.82, so gains x1.23
  (x1.24 at r 285). Yaw torque is prop drag (no arm), so yaw gains x1.59. Halving or doubling the
  body inertia gives 1.13-1.30 and 1.45-1.7.
- Set x1.20 / x1.50 (low side): rate P 0.15 -> 0.18, I 0.20 -> 0.24, D 0.003 -> 0.0036; yaw P
  0.20 -> 0.30, I 0.10 -> 0.15. Applied 17:59 with `real/params/kakuteh7_px4_t810_frame.params`, FC
  rebooted (uptime 21.6 s at the check), 8/8 read back. Backup first:
  `fc_backup/kakuteh7_px4_1170_20261126_1758.params` (904 params; only difference to `_1737` is
  `MPC_JERK_MAX 8`).
- Not tested in sim: there is no SITL model of this frame (`sim/models/kakute_quad` is the r 212 mm
  frame). Not flown.
