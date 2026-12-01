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
  [Corrected 2026-11-29: the MTF-01P sends no gyro; that `delta_angle` is PX4's FC-gyro window
  over [arrival - 20 ms, arrival]. See "2026-11-29: flow leak".]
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
- [Corrected 2026-11-29: the real sensor has no gyro, so `SIM_OF_GYRO 1` modelled one that does not
  exist; the sim now runs `SIM_OF_GYRO 0`.] The sim's sensor gyro cannot get below 12 ms: it is a 20 ms window average ending at the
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

## 2026-11-26: sim check of the T810 rate gains

Two frames from `sim/tools/make_frame.py` that differ only in arm length, both with the T810 parts
list (117 g per motor + prop + mount, 16 x 14 mm CF tubes at 73 g/m), hover 0.39, 2.8 kg:
`kakute_r212_frame` (30 cm square, r 212 mm: Ixx / Iyy / Izz 0.0145 / 0.0176 / 0.0305 kg m²) and
`t810_frame` (r 280 mm: 0.0230 / 0.0261 / 0.0475, so x1.59 / x1.48 / x1.56). Models
`kakute_r212_quad` / `t810_quad` are `kakute_quad` on those frames. Airframe 4052, `indoor_1k`,
Kakute vibration, `EKF2_TERR_NOISE 0.5`, `MPC_JERK_MAX 8`. Flight `scripts/rate_step_test.py`: 12
Altitude-mode roll/pitch doublets (0.4-1.0 stick = 6-15 deg, 0.4 s each way) and 4 yaw doublets.
Scored with `real/laptop/px4_rate_track.py`; cases `sim/kakute_cases_t810*.txt`, logs
`logs/kakute_sim/t810/` (git-ignored). Gains: old = 0.15 / 0.2 / 0.003, yaw 0.2 / 0.1; new = set
on the FC (x1.2, yaw x1.5).

| Case | roll lag / gain | pitch lag / gain | tilt rise to 90 % | yaw lag / gain | yaw rise / overshoot | hover motor noise |
|---|---|---|---|---|---|---|
| r212, old gains (reference, 2 runs) | 34-36 ms / 0.95 | 38 ms / 0.95-0.96 | 262-279 ms | 194 ms / 0.97 | 359-365 ms / 0 % | 0.0086-0.0098 |
| T810, old gains (2) | 38-40 ms / 0.94 | 40 ms / 0.95 | 262-274 ms | 248-316 ms / 0.63-0.72 | never reaches 90 % | 0.0088-0.0134 |
| T810, new gains (2) | 34-36 ms / 0.94-0.95 | 38 ms / 0.95-0.96 | 271-280 ms | 220-222 ms / 0.82-0.83 | 369-370 ms / 0 % | 0.0106-0.0115 |
| T810, new + yaw x1.8 (P 0.36, I 0.18) (2) | 34-36 ms / 0.94-0.95 | 38 ms / 0.95 | 271-278 ms | 210 ms / 0.85-0.86 | 331-332 ms / 3.8 % | 0.0110-0.0123 |
| T810, new x1.5 (1) | 30 ms / 0.95 | 36 ms / 0.88 | 274-290 ms | 310 ms / 0.38 | 299 ms / 15.3 % | 0.0171 |
| T810, new x2 (1) | 36 ms / 0.73 | 44 ms / 0.87 | 300-304 ms | 320 ms / 0.12 | 270 ms / 25.1 % | 0.0301 |

- Roll/pitch: old and new gains score the same on the T810 frame, both equal to the reference
  within the run-to-run spread. In the sim the rate loop is fast enough (~35 ms) that a 0.82x
  plant gain does not show; the tilt rise (~270 ms) is set by `MC_ROLL_P 7`.
- Yaw is where the frame shows: with the old gains the yaw rate lags 250-320 ms and reaches only
  0.63-0.72 of its setpoint. The new gains bring it to 220 ms / 0.82 with the reference's rise time
  and no overshoot. Yaw x1.8 gains 10 ms, adds 3.8 % overshoot: kept x1.5.
- Margin: tracking degrades from x1.5 of the new gains (pitch gain 0.88, yaw overshoot 15 %, motor
  noise x1.6) and clearly at x2 (roll gain 0.73, yaw overshoot 25 %, motor noise x2.8, hover gyro
  rms 0.21-0.69 rad/s). The new gains sit 1.5-2x below that, so the body-inertia guess (+-15 %
  on the factor) is covered.
- Not in the sim: the gyro FFT notch, the arm bending mode (~88-91 Hz), motor imbalance. FC params
  unchanged by this check.

## 2026-11-28: param re-check on the T810 frame, flow pod moved to the front

Live dump before: `real/params/fc_backup/kakuteh7_px4_1170_20261128_1017.params` (905 params),
taken with `real/laptop/px4_flow_rot_check.py params` (read-only; QGC must be closed).

- Flow pod moved (user): now 12 cm in front of the FC (was 12 cm behind), still 4 cm below, MTF-01P
  arrow to the nose (was the tail).
- Rock test, props off, 25 s (`px4_flow_rot_check.py flow`): 1219 samples, quality med 84 (min 75),
  0.24 m; 55 samples above 0.3 rad/s. `SENS_FLOW_ROT 4` (yaw 180): flow/gyro +0.99 x / +0.90 y,
  rms 0.456 rad/s. The old `0`: -0.99 / -0.90, rms 1.027 (both axes reversed). Next best was 14
  (rms 0.564, y gain +0.47).
- Rangefinder on its legs on the table: 0.24-0.26 m (med 0.25, 108 samples); tape 0.17 m, so the
  MTF-01P reads ~8 cm long at this range.
- QGC accel calibration (after the BMI088 remount) had set `CAL_ACC0_PRIO 50` / `CAL_ACC1_PRIO 75`
  again; gyro priorities were still 75 / 50.
- Motor spin: `CA_ROTOR0..3_KM` were props-out (-,-,+,+) in the 09:51 backup and PX4 default
  props-in (+,+,-,-) at 10:17. The user confirmed the build is props-in, so they stay.

Applied `real/params/kakuteh7_px4_t810_flow_fix.params` 2026-11-28 10:25 and rebooted: `SENS_FLOW_ROT`
0 -> 4, `EKF2_OF_POS_X` / `EKF2_RNG_POS_X` -0.12 -> +0.12 m, `EKF2_MIN_RNG` 0.22 -> 0.25 m,
`CAL_ACC0_PRIO` 75, `CAL_ACC1_PRIO` 50. Re-dump after the reboot
(`fc_backup/kakuteh7_px4_1170_20261128_1025.params`): these 6 changed, nothing else. Re-rocked by the user with ROT 4 live: 1220 samples, quality med 115,
0.67 m, 867 above 0.3 rad/s; ROT 4 best, rms 0.722 rad/s (next 1.612), gain x +1.30 / y +0.93.
The x excess is likely sideways translation from a hand pivot (roll moves the sensor more than
pitch); `SENS_FLOW_SCALE 0.90` left until a hover log. Not flown. Still open: QGC motor test (order + spin, props off); `MPC_THR_HOVER 0.365`
is from the old frame (the hover thrust estimator is on).

## 2026-11-28: "so unstable" on the T810 frame = the baro now reads board temperature

Logs pulled over MAVFTP (QGC closed) to `~/Documents/log_bay/kakute_20261128/`
(`kakute_20261128_sess<NNN>_log<NNN>.ulg`, sess118-sess136; sess135 not copied, 248 kB). Flights:
sess118 (96.6 s in the air), sess119 (111.6 s), sess136/log100 (47.3 s), log101 (15.5 s), log102 (9.7 s).
sess134 was a props-off run (2.1 A); sess120-133 are bench boots.

**Cause.** The onboard baro (`0x76`, I2C1, device id 15234569) stopped reading air pressure between
boot sess126 and sess127. Since then its pressure follows the chip temperature:

| Boots | Pressure | Board temp | Slope |
|---|---|---|---|
| sess118-126 (good) | 1008.0-1008.9 hPa, flat | 32-55 C | -0.13 ... +0.05 Pa/s |
| sess136/log100 | 1004 -> 1052 hPa | 29.6 -> 39.2 C | +61 Pa/s (~5 hPa/C) |
| sess130-132 (bench, warm) | 1120-1122 hPa | 47-54 C | -4 ... +3 Pa/s |

No parameter and no firmware changed between sess126 and sess127 (same `d6f12ad` build, identical
param sets), so it is physical: something sealing the vent (air in a closed pocket gains ~3.3 hPa/C)
or a damaged chip. Live after the fix: still 1032 hPa at 35 C and 1043 hPa at 37 C.

**Why it flies badly.** `EKF2_HGT_REF 0` makes the baro the height reference. In sess136/log100 the
baro innovation ran out to -62 ... -85 m and the EKF reset its height 6 times (by -62, +83, +74,
+70, +74 m) in 75 s; between resets the baro dragged EKF vz to +0.133 m/s (down, mean in the air;
p95 0.43 m/s) while the rangefinder said level (`px4_log_metrics.py`; sess118/119: +0.029 / +0.018
m/s, p95 0.156, 1 reset each). POSCTL holds the EKF's vz, so the drone kept climbing and the pilot
held the throttle stick at about -0.46 to stay level. Attitude was fine (rate error rms 0.071 /
0.102 rad/s, as in sess117); vibration unchanged (ICM42688P 9.3 m/s2, BMI088 0.9).

**The two crashes were the kill switch** (ch8, 999 -> 2000, 0 lost RC frames): log101 at 14.07 s
with the throttle already at zero (~0.4 m up), log102 at 8.31 s at ~1.0 m with the throttle at
1535. `actuator_outputs` went to 0 on all four motors; the drone fell (accel z near 0 g for
150 ms) and flipped. Not a motor or ESC fault.

**Sim A/B** (`sim/kakute_cases_baro.txt`, logs `logs/kakute_sim/baro/`, Kakute stage, airframe 4052,
`indoor_1k`, `kakute_hagl_test.py`, 2 runs each; "sealed" = `SIM_BARO_DRF_F 10` + `_S 50`, pressure
up ~40 hPa at hover, the closest the sim gets to the real ramp):

| Case | Landed | z resets | vz err mean / rms | true height max | lock spread p2-p98 | HAGL p95 |
|---|---|---|---|---|---|---|
| good baro | 2/2 | 1 | +0.009 / 0.031-0.038 m/s | 1.00-1.01 m | 0.17-0.19 m | 0.070-0.079 m |
| sealed | **0/2** | 4 | +0.006-0.015 / 0.041-0.046 | **1.95-1.96 m** (in Land) | 0.19-0.50 m | 0.069-0.094 m |
| sealed + `EKF2_BARO_CTRL 0` | 2/2 | 0 | 0.000 / 0.020-0.022 | 0.98-1.00 m | 0.10-0.12 m | 0.077-0.081 m |
| good + `EKF2_BARO_CTRL 0` | 2/2 | 0 | +0.003-0.006 / 0.024 | 0.97-0.99 m | 0.11-0.12 m | 0.072-0.074 m |

With the sealed baro the sim drone climbed past the 1.75 m hard ceiling in Land mode and was still
airborne 60 s after the land command. Without baro fusion it flies better than with a good baro.
With `EKF2_HGT_REF 0` and the baro off, PX4's fallback (`checkHeightSensorRefFallback`) takes the
rangefinder as the reference without calling `stopRngTerrFusion()` (that only happens when the
*parameter* is 2), so `dist_bottom` stays valid.

**Applied** 2026-11-28 17:24: `real/params/kakuteh7_px4_baro_off.params` (`EKF2_BARO_CTRL` 1 -> 0),
backup `fc_backup/kakuteh7_px4_1170_20261128_1723.params` (905 params), read back after a reboot.
On the bench with the rangefinder powered (0.22 m): `ESTIMATOR_STATUS` VEL_VERT + POS_VERT_ABS +
POS_VERT_AGL valid, `hagl_ratio` 0.0001, z 0.000 m, while the baro read 1043 hPa. Without the
rangefinder powered there is no vertical estimate at all (no baro backup now). Not flown.

Baro fixed by the user (2026-11-28 evening). Live re-check over USB, 150 s, rangefinder on:
1008.43-1008.50 hPa (std 1.8 Pa, slope -0.015 Pa/s) while the board warmed 32.2 -> 35.6 C, i.e.
-1.3 Pa/C (broken: ~+500 Pa/C, which would have been +17 hPa here). Same level as the good boots
sess118-126 (1008.0-1008.9 hPa). `EKF2_BARO_CTRL` is still 0 on the FC.

Baro fusion back on, 2026-11-28 evening (user's call): `real/params/kakuteh7_px4_baro_on.params`
(`EKF2_BARO_CTRL` 0 -> 1), read back after a reboot. 75 s on the bench, rangefinder on (0.22 m):
VEL_VERT + POS_VERT_ABS + POS_VERT_AGL valid, `pos_vert_ratio` 0.002, `hagl_ratio` 0.010, EKF z
-0.11 ... +0.04 m, baro 1008.41-1008.46 hPa over 36.1 -> 37.3 C. Back to the 2026-11-26 height
setup; not flown since. If the baro moves with temperature again, apply `kakuteh7_px4_baro_off.params`.

## 2026-11-28 evening: "height okay now but it drifts everywhere" (sess137)

`sess137/log100.ulg` (61.0 s in the air, baro fixed, `EKF2_BARO_CTRL 1`), copied to
`~/Documents/log_bay/kakute_20261128/`. Height: EKF vz vs rangefinder +0.071 m/s, p95 0.152, 0
height resets after take-off. No param change since sess136.

**1. The new level trim makes the drone lean back-left.** The level calibration done on the T810
frame (`SENS_BOARD_X_OFF` +0.24 -> -0.57, `SENS_BOARD_Y_OFF` -1.21 -> +0.77 deg, from sess127) means
the drone has to tilt 2.3-2.4 deg to hover in place. Sticks-centred POSCTL hover, position
controller acceleration setpoint (body frame) and estimated attitude (medians):

| Flight | Offsets x / y | accel sp fwd / right | hover roll / pitch |
|---|---|---|---|
| sess118/log100, log101, sess119 | +0.24 / -1.21 | +0.10..+0.14 / -0.04..-0.06 m/s2 | -0.19..-0.33 / -0.58..-0.82 deg |
| sess136/log100 | -0.57 / +0.77 | +0.33 / +0.25 m/s2 (2.4 deg) | +1.48 / -1.87 deg |
| sess137/log100 | -0.57 / +0.77 | +0.26 / +0.29 m/s2 (2.3 deg) | +1.81 / -1.59 deg |

At zero tilt command it accelerates back-left at ~0.4 m/s2, and the velocity integrator
(`MPC_XY_VEL_I_ACC 0.4`) has to rebuild that after stick moves. In sess137 the position lock sat at
(0.23, -0.05) from 36 s while the estimate swung -0.32..+0.34 m in x on a ~10 s cycle and then sat
0.18 / 0.12 m off it. Motor torque trim is ~0 (`[0.005 0.000 0.000]`), so it is not CG. Prepared
`real/params/kakuteh7_px4_hover_trim.params` (X_OFF +1.08, Y_OFF -0.96 deg = old offsets plus the
mean hover attitude; PX4 stores the measured attitude as the offset, `level_calibration.cpp:154-166`).

**2. The flow saw less of the floor.** Flow quality median 48 (sess118/119/136: 78-82); it fell from
~110 to 40-50 at 33 s when the drone settled at its hover spot and stayed there until landing, then
went back to 95 on the ground. Flow velocity against EKF velocity (gain, 120 ms lag): sess137
0.34-0.76, sess136 0.80-1.09, sess118/119 0.78-1.14. EKF flow innovation std 0.234 / 0.246 rad/s
(sess136 0.137 / 0.150). Same placement as sess136, so likely the floor or light at that spot, or
something now in the sensor's view (lens, legs, D430, cables). A flow that under-reads lets the drone
drift without the EKF seeing it.

Applied 2026-11-28 18:19: `real/params/kakuteh7_px4_hover_trim.params` (`SENS_BOARD_X_OFF` -0.57 ->
+1.08, `SENS_BOARD_Y_OFF` +0.77 -> -0.96 deg), backup `fc_backup/kakuteh7_px4_1170_20261128_1818.params`
(905 params), read back after a reboot. On the bench table it now reads roll -0.65, pitch +3.09 deg
(the table and legs are not level; sess136/137 read pitch -2.42 / +0.85 on their take-off spots).
Not flown. Check on the next flight: sticks-centred hover accel setpoint < 0.1 m/s2 and hover
attitude within ~0.5 deg of 0. A new QGC level calibration overwrites these; do it only on a
surface checked level, or re-trim from a hover log.

## 2026-11-28 night: sess138, two flights that behave differently = two different IMUs

`sess138/log100.ulg` (135.3 s in the air) and `log101.ulg` (84.2 s), same boot, after the hover
trim (`SENS_BOARD_X_OFF` +1.08, `_Y_OFF` -0.96). Copied over MAVFTP to
`~/Documents/log_bay/kakute_20261128/`. Pilot report: less stable, one bad and one good take-off,
moving sometimes hard and sometimes OK, height drifts while trying to hold it.

**log100 flew on the ICM42688P, log101 on the BMI088.** `CAL_ACC0/GYRO0_PRIO 75` (ICM42688P,
2490402) beats `50` (BMI088, 6953225), and every earlier flight ran on the ICM. log100 ended
with the kill switch at 146.3 s (after Land mode at 140.1 s); the impact sent EKF0's combined test
ratio to 1.0, and at 148.3 s the selector moved to EKF1 and `sensor_selection` to the BMI088
accel + gyro. Nothing switches back without a reboot, so log101 was armed and flown on the BMI088.

| | log100 (ICM) | log101 (BMI088) | sess137 (ICM) | sess118 / 119 (ICM) |
|---|---|---|---|---|
| EKF vz - rangefinder rate, mean | +0.093 m/s | -0.000 | +0.071 | +0.029 / +0.018 |
| throttle median, sticks centred | -0.34 (39 % in deadzone) | -0.11 (47 %) | -0.33 (1 %) | +0.04 / -0.19 |
| accel sp fwd / right, sticks centred | -0.13 / +0.02 m/s2 | +0.19 / -0.11 | +0.28 / +0.31 | +0.15 / -0.05, +0.10 / -0.04 |
| hover roll / pitch | +0.05 / +0.72 deg | -0.69 / -1.14 | +1.86 / -1.67 | -0.17 / -0.89 |
| rate error rms roll / pitch | 0.055 / 0.049 rad/s | 0.090 / 0.089 | 0.107 / 0.100 | |
| stick: vel lag / time to 0.3 / pull-back mean, max | 0.33 s / 0.74 s / 0.05, 0.24 m/s | 0.45 / 1.18 / 0.31, 0.78 | 0.32 / 0.50 / 0.27, 0.49 | |
| flow quality med, EKF flow innov std | 89, 0.101 / 0.094 rad/s | 72, 0.145 / 0.177 | 48, 0.234 / 0.246 | 78-82 |

(Sticks-centred numbers over POSCTL in the air minus 3 s at each end; stick numbers from
`px4_stick_response.py`; vibration ICM 9.3-9.4 m/s2, BMI088 0.9 in both.)

**1. The two IMUs are 2.5 deg apart in pitch.** Median ICM - BMI088 accel, x: +0.42 m/s2 on the
ground before take-off and +0.41 ... +0.51 in the air in sess136-138 (-0.41 ... -0.56 in
sess118/119, before the BMI088 remount). Same on the ground and in the air, so it is mounting angle
(0.42 m/s2 = 2.5 deg), not vibration. The hover trim was fitted on the ICM, so on the BMI088 the
drone needs -0.69 / -1.14 deg to hover and the velocity integrator has to hold +0.19 m/s2 forward.
That is the "drifts" / "sometimes hard" half of log101.

**2. The ICM's vertical vibration error grew, so its vz is biased.** ICM - BMI088 accel z in the air:
-0.01 / +0.08 m/s2 in sess118/119, +0.11 / +0.13 / +0.25 / +0.21 in sess136 / 137 / 138 log100 /
log101; on the ground about 0 (-0.05 ... +0.04; log101 +0.14). In hover the ICM reads
-9.55 ... -9.68 m/s2 against the BMI088's -9.77 ... -9.80. EKF0 cannot track this fast enough, so its
vz runs +0.07 ... +0.09 m/s (down) against the rangefinder; holding that "zero" makes the drone
climb, and the pilot holds the throttle at -0.34 to stop it. Out of the deadzone, POSCTL does not
lock height, so it drifts. On the BMI088 (log101) the vz error is 0.000 m/s. The ICM's total
vibration fell (12.9 / 11.9 -> 9.3-9.9 m/s2) but the spectrum moved to 88-91 Hz, so the rectified
part is larger.

**3. Moving: log101 was slower and pulled back more.** With the BMI088 as gyro the rate loop runs
on ~400 Hz samples instead of ~8 kHz; rate error rms went 0.055 -> 0.090 rad/s, the velocity lag
0.33 -> 0.45 s, the mean pull-back after a stick release 0.05 -> 0.31 m/s (max 0.78). Its flow fit
was also worse (quality 72, innovation std 0.145 / 0.177 rad/s).

**4. Take-offs.** log100: throttle 0.44-0.59, so it sat at 0.25-0.44 m (`EKF2_MIN_RNG` 0.25, in
ground effect) for ~3 s; from 1.5 s the pilot pulled pitch to -0.79 ... -1.00 and roll to -0.59, and
it reached 12.4 deg pitch at 0.45-0.77 m. The EKF saw at most 0.16 m/s before that input, so the log
cannot show what the pilot reacted to. log101: throttle 0.60-0.68, 1.0 m in 5 s, no correction,
within 1.7 deg. sess119 (good): throttle 0.80. A slow climb out of 0.25-0.45 m is the common factor
of the bad one, not the IMU.

**5. Learned ICM offset written to the calibration.** At log101's disarm PX4 (`SENS_IMU_AUTOCAL 1`)
committed `ACC 0 offset [-0.002 0.056 -0.121] -> [0.012 0.070 0.146]`: +0.27 m/s2 in z, the
vibration error learned in flight (EKF0 bias z 0.231). On the next ICM flight the ground reading is
0.27 m/s2 off, so the take-off vz will differ again. No parameter was changed after this analysis.

## 2026-11-28 night: can a filter make the ICM42688P as good as the BMI088? (IMU split)

New tool `real/laptop/px4_imu_compare.py` (vehicle_imu 0/1, which these logs keep only at 10 Hz, so
the filters are block means of 0.2-10 s; fast noise and lag need raw topics).

**Accel: no.** rms of ICM - BMI088 accel z in the air after a block mean of W s, sess138/log100:
0.85 (0.2 s), 0.56 (0.5), 0.46 (1), 0.38 (2), 0.31 (5), 0.28 m/s2 (10 s). Noise alone would be
~0.12 at 10 s; it levels off at the mean, +0.24 m/s2. x levels off at its +0.50 mean (the
mount angle). Flight-mean test (start and end at rest, so mean specific force in NED = (0, 0, -g)):

| Log | ICM vertical | BMI088 vertical | ICM - BMI088 x, ground / air |
|---|---|---|---|
| sess118/log100 | +0.060 m/s2 (reads light) | -0.025 | -0.48 / -0.47 (old BMI mount) |
| sess136/log100 | +0.131 | -0.011 | +0.25 / +0.29 |
| sess137/log100 | +0.100 | +0.002 | +0.43 / +0.37 |
| sess138/log100 | +0.208 | -0.003 | +0.41 / +0.50 |
| sess138/log101 | +0.051 | -0.016 | +0.43 / +0.45 (log starts armed) |

The ICM's in-flight error is a mean that changes flight to flight (0.05-0.21 m/s2); a linear
filter keeps the mean, so filtering cannot remove it. With the EKF on the BMI088 (log101) its
flight-mean horizontal leftover was 0.041 m/s2 (0.24 deg), i.e. it needed no correction.

**Gyro: yes, the ICM is usable.** ICM - BMI088 gyro mean, ground -> air: +3.4/-7.6/+1.0 ->
+4.1/-6.1/+1.5 mrad/s (log100), +6.1/-5.6/+2.9 -> +9.7/-8.4/+3.2 (log101): <= 3.6 mrad/s from
vibration. The BMI088 gyro has a 47 Hz filter in the chip and comes in 10 ms batches over I2C
(patched driver); the ICM is filtered by PX4 (`IMU_GYRO_CUTOFF` 40 Hz + FFT notch) and drives the
rate loop at ~1 kHz. Flown: rate error 0.055 (ICM) vs 0.090 rad/s (BMI088, log101).

**Split in PX4 v1.17.** `SENS_IMU_MODE 1` votes accel and gyro separately by `CAL_ACCx_PRIO` /
`CAL_GYROx_PRIO` (`voted_sensors_update.cpp:195-250`) and runs one EKF on `sensor_combined`.
Trap: `sensor_combined` is published at the gyro's `vehicle_imu` rate (200 Hz) but carries the latest
accel sample with that sample's own dt (`:166-170`); the BMI088's is 10 ms, and EKF2 builds
`delta_vel = accel * accelerometer_integral_dt` (`EKF2.cpp:686-687`), so it would count every
BMI088 sample twice. `IMU_INTEG_RATE 100` (min 100, reboot) makes both 10 ms; the rate loop does not
use it. Prepared `real/params/kakuteh7_px4_imu_split.params` (`SENS_IMU_MODE 1`,
`IMU_INTEG_RATE 100`, `CAL_ACC0/1_PRIO 50/75`, gyro 75/50, trim X +0.45 / Y -1.78 deg estimated from
log101). Not applied; needs a bench log check of both dt fields before flight. The root cause is
the FC's mount: the ICM shakes 9.3-12.9 m/s2 against 0.9-1.3 for the BMI088 on the same frame.

Applied 2026-11-28 18:47 (user's go, props off, QGC closed): backup
`fc_backup/kakuteh7_px4_1170_20261128_1846.params` (905/905; it shows `CAL_ACC0_ZOFF` 0.147, the
offset committed after log101), then `kakuteh7_px4_imu_split.params`, read back after a reboot.
`sensors status`: selected accel 6953225 (BMI088), gyro 2490402 (ICM42688P). No boot log on USB power
(`SDLOG_BOOT_BAT 1`), so checks were made in the MAVLink shell (`uorb top`, `listener`).

**Second trap: `IMU_GYRO_RATEMAX 1000` made the EKF run at 85 Hz.** The ICM's `sensor_gyro` came
every 1010.4 us; a 10 ms step needs 10 samples, more than the topic queue (8), so `VehicleIMU`
rounds to even counts (`VehicleIMU.cpp:689-693`) and published a mix of 10.1 / 13.1 ms steps:
`vehicle_imu 0`, `sensor_combined`, `estimator_states` 85 Hz against the BMI088's 100 Hz, i.e. the
EKF counted 0.85 s of accel per second and skipped ~15 % of BMI088 samples. Still on the bench this
is invisible (velocity <= 0.006 m/s). `IMU_GYRO_RATEMAX 800` added to the file and applied: ICM
`sensor_gyro` every 1263.1 us (FIFO 7917 Hz / 10), 8 samples per step; `sensor_combined` and
`estimator_states` 99 Hz, `gyro_integral_dt` 10105-10107 us, `accelerometer_integral_dt`
9154-10000 us (BMI088 batch jitter, interval SD 304 us), rate loop (`vehicle_angular_velocity`)
792 Hz. `gyro_fft` still runs at 7917 Hz (10815 FFTs); it found no peaks with motors off.

Bench checks (props off, USB): 60 s and 30 s still: velocity mean 0.000 / max 0.006 m/s,
horizontal drift <= 2 mm, attitude within 0.03 deg, EKF flags 495, `vel_ratio` <= 0.053. 40 s
hand-rocked (roll -76 ... +88, pitch -58 ... +31 deg, carried ~1 m up): attitude followed, horizontal
speed up to 1.18 m/s while carried, back to 0.001 m/s mean (max 0.004) within ~2 s of setting down,
flags back to 495, no messages. The EKF missed part of the slow lowering (z -0.87 m on the table after
40 s, -0.44 m about a minute later, rangefinder 0.22 m, `hagl_ratio` 0.007): baro weighted low,
rangefinder tilted out of range; a hand test cannot check the vertical channel. Not flown.

## 2026-11-28 night: first flights on the IMU split (sess139)

`sess139/log100.ulg` (105.0 s in the air) and `log101.ulg` (78.7 s), same boot, copied over MAVFTP
to `~/Documents/log_bay/kakute_20261128/`. Pilot: the first is OK; in the second the drone
struggles to hold height at first, moving OK.

**The split works.** Accel 6953225 (BMI088) + gyro 2490402 (ICM42688P) the whole time,
`sensor_combined` / rate setpoints 99 Hz. EKF vz vs rangefinder -0.001 / -0.003 m/s (sess138 on the
ICM: +0.093). log100 hover, sticks centred, 70.8 s: accel setpoint +0.01 / +0.04 m/s2, attitude
+0.19 / -0.04 deg, so the trim estimate was right. Rate error 0.050 / 0.046 rad/s. The ICM's vibration
metric fell from 9.4 to 1.35 m/s2 (gyro 0.20 -> 0.03 rad/s), but the mount did not change (user,
2026-11-28): PX4 computes the metric from successive `vehicle_imu` integrals, and `IMU_INTEG_RATE`
200 -> 100 made them 10 ms, which averages out most of the 88 Hz shake (the BMI088's metric, 10 ms
before and after, stayed 0.91-0.95). The metric is not comparable across that change. The ICM
still reads +0.14 ... +0.16 m/s2 light in flight (`px4_imu_compare.py`), the BMI088 -0.010 / +0.012.

**"Struggles to hold height" = the throttle stick, not the estimate.** Throttle rested at +0.25
(deadzone 0.14) for 6-30 s, so POSCTL commanded a climb (vz setpoint -0.05 m/s) and got -0.02
... -0.04 (0.6 -> 1.2 m in ~17 s). log100 rested at +0.21 the whole flight (2 % of the time in the
deadzone) but sat at the 1.5 m ceiling, so it looked level. Same throttle as sess117: the stick has no centring spring and stays where it is left (user, 2026-11-28). `MAN_DEADZONE` is shared by roll, pitch, yaw and throttle (`lib/sticks/Sticks.hpp:67-70`), so a throttle-only band has to come from the radio: a throttle curve that is flat around the middle.

**Yaw spin -> fake accel bias.** log101 42-54 s: heading -13 -> -349 deg. EKF accel bias x
-0.146 -> -0.395 (at `EKF2_ABL_LIM` 0.4; "High Accelerometer Bias" at 48.9 s), y +0.038 -> -0.12.
Sticks-centred hover before / after: accel setpoint -0.10 / -0.34 m/s2, pitch +0.60 / +2.02 deg.
Ground ICM - BMI088 x was +0.469 before log100 and +0.467 before log101, so the BMI088 did not move
and its bias did not change: the EKF read the 2.7 deg accel-to-gyro angle (BMI088 accel vs ICM gyro)
as a body-fixed bias once the drone yawed. At disarm `SENS_IMU_AUTOCAL` committed it:
`ACC 1 offset [-0.054 0.036 0.080] -> [-0.457 -0.081 0.099]`, so the FC now flies a different
trim. Prepared `real/params/kakuteh7_px4_accel_align.params`: `CAL_ACC1_XOFF -0.523` (the full
ground gap), Y/Z offsets back to +0.036 / +0.080, `SENS_BOARD_Y_OFF` -1.78 -> +0.30 deg (estimate)
to keep log100's hover. Not applied.

Applied 2026-11-28 19:17 (user's go, props off): backup `fc_backup/kakuteh7_px4_1170_20261128_1916.params`
(900/900; shows the committed `CAL_ACC1_*OFF` -0.457 / -0.082 / +0.100), then
`kakuteh7_px4_accel_align.params`, 4/4 read back after a reboot (the split file now differs only in
`SENS_BOARD_Y_OFF`). Bench, still: ICM / BMI088 accel x 0.237 / 0.207 m/s2 (low-passed; gap 0.03,
was 0.47), EKF accel bias -0.002 / +0.002 / +0.017 m/s2, 30 s velocity <= 0.013 m/s, drift <= 2 mm,
roll -0.04 ... +0.03 deg, table pitch +1.20 ... +1.30 deg (was +0.82 ... +0.98 on the same table
before), selection and rates unchanged. Not flown. Next flight: sticks-centred hover accel setpoint
< 0.1 m/s2 before and after a 360 deg yaw spin, EKF accel bias x stays < 0.1 m/s2, no "High
Accelerometer Bias".

## 2026-11-28 night: spring-centred throttle

The user fitted a centring spring to the Pocket's throttle and recalibrated the sticks (rest was
-12 / -13 % before the calibration). Asked: set the drone for it and stop it climbing like a
rocket. The flight-mode switch only has POSCTL / ALTCTL / LAND (`COM_FLTMODE1-6` 2 2 1 1 11 11)
and `MPC_THR_CURVE 0` puts the stick centre at hover thrust, so a centred stick holds height; the
fast part is full stick (1.0 m/s at up to 4 m/s2, floor to the 1.5 m ceiling in ~1.3 s). Take-off
in POSCTL triggers at throttle > +0.3 (`FlightTaskManualAltitude.cpp:334`), independent of the
climb limit. Applied 19:48 (backup `fc_backup/kakuteh7_px4_1170_20261128_1948.params`, 900/900):
`real/params/kakuteh7_px4_centred_throttle.params`, `MPC_Z_VEL_MAX_UP` 1.0 -> 0.7 m/s,
`MPC_ACC_UP_MAX` 4 -> 2 m/s2, read back (live, no reboot). `MAN_DEADZONE` stays 0.14. No RC on
USB power, so the rest point was not checked from the FC; check it in the next log
(`manual_control_setpoint.throttle` with the stick released within +-0.05). Not flown.
RC check over USB, same night (radio on, receiver powered): released throttle -0.006 (ch3 1497-1499 us),
0 lost frames, kill switch ch8 at 2000 (engaged) on the bench. 15 s sweep: ch3 989-2012 us, PX4
throttle -1.000 ... +1.000 (full travel both ways), every release back to -0.010 ... -0.002.

## 2026-11-28 night: sess140, first flights on the full set (split + alignment + centred throttle)

`sess140/log100.ulg` (86.7 s in the air), `log101.ulg` (193.6 s), `log102.ulg` (135.7 s), copied
over MAVFTP to `~/Documents/log_bay/kakute_20261128/`. Pilot: flies pretty well; log102 ended with
the battery slipping out of a temporary mount (kill switch at 134.9 s), so it is left out of trims.

| | log100 | log101 | log102 |
|---|---|---|---|
| EKF vz - rangefinder rate, mean | -0.001 m/s | -0.000 | -0.005 |
| EKF accel bias x, end (max abs) | +0.041 (0.097) | -0.004 (0.123) | -0.026 (0.040) |
| sticks-centred accel sp fwd / right | -0.07 / +0.05 m/s2 | -0.07 / +0.04 | -0.13 / +0.03 |
| hover attitude roll / pitch | +0.30 / +0.44 deg | +0.22 / +0.39 | +0.22 / +0.74 |
| throttle released, median / in deadzone | -0.01 / 49 % | -0.01 / 89 % | -0.01 / 62 % |
| height-lock drift per hold (> 2 s) | <= 0.020 m/s, pp 0.04-0.15 m | <= 0.004 (one 0.040 at landing), pp 0.14-0.42 | |
| rate error rms roll / pitch | 0.066 / 0.059 rad/s | 0.079 / 0.071 | 0.127 / 0.157 |
| stick vel lag / time to 0.3 / pull-back mean | 0.39 s / 0.53 / 0.08 m/s | 0.41 / 0.55 / 0.12 | 0.41 / 0.60 / 0.06 |
| hover thrust estimate (median) | 0.335 | 0.347 | 0.357 |

ICM - BMI088 accel x in the air +0.05 ... +0.09 m/s2 (was +0.47 before `CAL_ACC1_XOFF -0.523`). Seven
yaw turns of 300-1076 deg (log101, log102): bias x stayed within +-0.04 m/s2, no "High
Accelerometer Bias"; bias y swung +0.05 -> -0.21 m/s2 in one (log101 75-95 s) and came back. Yaw
followed its setpoint 1:1 up to 88 deg/s (`MPC_MAN_Y_MAX` 90). No motor above 0.95 in the air; at
most 0.16 % of the time any motor under 0.1 (log102 1.37 %, the battery slip). Dynamic notch peaks
80-250 Hz. Ceiling: max 1.64 m, 3.4 s above 1.50 m (log101).

**Tune applied 20:15** (backup `fc_backup/kakuteh7_px4_1170_20261128_2014.params`, 900/900):
`real/params/kakuteh7_px4_sess140_tune.params`, read back after a reboot. `SENS_BOARD_X_OFF`
+0.45 -> +0.70, `SENS_BOARD_Y_OFF` +0.30 -> +0.62 deg (from the last two trim steps: 0.18 / 0.22
m/s2 per deg), `MPC_THR_HOVER` 0.365 -> 0.35, `EKF2_ACC_B_NOISE` 0.01 -> 0.003 (PX4 default; the
0.01 was for the ICM's vibration error, which the EKF no longer uses). Bench still 20 s: velocity
<= 0.006 m/s, flags 495; table attitude roll -0.04 -> -0.36, pitch +1.25 -> +0.88 deg (as the offsets
predict). Rate gains, `MPC_JERK_MAX`, `MPC_ACC_HOR` and `MAN_DEADZONE` left alone. Not flown.

## 2026-11-28 late: sess140 second look (hands-off hold, flow leak, one push, vibration)

Same three logs. Scratch analysis (sticks all < 0.05 and throttle in the deadzone for > 4 s, first
1.5 s after release skipped), `px4_flow_timing.py`, `px4_log_metrics.py`.

- **The pilot rarely lets go.** Hands-off hover: 11 s of 86.7 s (log100), 34 s of 193.6 s (log101),
  7 s of 135.7 s (log102). In those holds the EKF position wandered 0.02-0.10 m rms (max 0.05-0.21 m),
  net drift 0.006-0.044 m/s. This is EKF position from flow: true drift is not measured.
- **Flow rotation leak is the hold's main limit.** log101: `pixel_flow` lags the FC gyro by
  32 / 28 ms, the sensor's own `delta_angle` by 6 ms [corrected 2026-11-29: no sensor gyro, it is the
  FC gyro window; the 38 / 36 % is mostly motion, see "2026-11-29: flow leak"], so after compensation 38 / 36 % of each body
  rate is left in the flow (leak gain; sess113 0.37 / 0.20). At 1.4 m, 0.3 rad/s of rotation reads as
  ~0.16 m/s of fake speed. EKF flow innovation std in hold 0.17-0.48 rad/s. `EKF2_OF_DELAY` is
  100 ms (set in F1 from a flow-vs-accel lag of 140 ms), against the ~30 ms image lag measured here.
- **log101 147.2 s and 159.5 s: two hand pulls (user's test, 2026-11-28), sticks centred.** First
  pull: body horizontal specific force peaked at 4.3 m/s2 (100 ms mean) for 0.35 s with the frame
  level, yaw kicked -2.0 -> +3.2 deg, motor 2 fell to 0.19; nothing else in the three logs passes
  2.5 m/s2. Second pull was slower (0.65 m/s held ~1 s while the drone tilted 6-8 deg against it).
  Response, EKF position against the locked setpoint (MPC_POS_MODE 4):

  | Pull | Pulled away | Max speed / tilt | Back within 0.15 m | Then past the setpoint |
  |---|---|---|---|---|
  | 147.2 s | 1.06 m | 1.10 m/s, 11.6 deg | 2.3 s after the peak | 0.42 m (x 2.10 vs 1.68), still 0.4-0.6 m off when the pilot took over at 154.8 s |
  | 159.5 s | 1.50 m | 0.86 m/s, 10.7 deg | 2.7 s after the peak | 0.30 m (x 1.58 vs 1.28) when the pilot took over at 166.5 s |

  The return overshoots by 30-40 % of the pull and settles slowly (speed 0.54 -> 0.04 m/s over
  2.5 s past the setpoint): the velocity integrator (`MPC_XY_VEL_I_ACC` 0.4) winds up while the hand
  holds the drone (tilt stays under the 15 deg limit, so no anti-windup). Candidates for a sim A/B
  with a push: `MPC_XY_VEL_I_ACC` 0.4 -> 0.2, `MPC_XY_P` 0.55 -> 0.8-1.0. EKF position only; true
  overshoot not measured. Flow quality 34-40 before both pulls (80-108 after) is the floor spot.
- **Vibration peak at 88-91 Hz across hover throttle 0.31-0.41** (all axes, `sensor_gyro_fft`,
  15.5 Hz bins, so the flatness is only indicative), second peak 170-173 Hz. The arm model in
  docs/frame-t810-quad.md puts the uncut 250 mm arm at 91 Hz bare / 79 Hz with the motor mass, i.e.
  on the rotor's once-per-rev at this hover. ICM z variance still 78-86 (m/s2)2, BMI088 0.29-0.35.
- **Motors and power are fine.** Motor means within 4 % (0.340-0.355), no saturation, roll torque
  trim +0.008. Hover 167-174 W, 10.4-11.4 A; 600 mAh in 193.6 s, so ~14 min of hover to 20 % on the
  3300 mAh pack at today's weight (no Jetson / D430 yet).

## 2026-11-28 night: hand-pull A/B in the sim (position-hold gains)

New: `scripts/kakute_push_test.py` (hover at 1.2 m, sticks centred, 8 pulls through Gazebo's
ApplyLinkWrench: the real snatch 3.4 m/s2 x 0.5 s + 1.4 m/s2 x 1.0 s and drag 1.25 m/s2 x 2.3 s,
towards N/S/E/W, 12 s hands-off after each) and `real/laptop/px4_push_response.py` (finds pulls
from the accelerometer, so real and sim logs score the same way). Model `gz_t810_quad` (2.58 kg),
airframe 4052 plus the FC's params of 20:14 (cases `sim/kakute_cases_push*.txt`, logs
`logs/kakute_sim/push_ab*`, `push_stick`). Traps: the FC's `THR_MDL_FAC 0` / `MPC_THR_HOVER 0.35`
keep the sim on the floor (the airframe's 0.75 fits the sim motors); clear and set of a persistent
wrench in the same step wipe the new force (20 ms between them now); 2 of 23 runs sat on the floor
with one motor wound to 1.0 (the test now retries the lift-off once).

Sim vs real with today's gains: impulse 2.55-2.88 vs 2.73-2.94 m/s, pulled away 1.07-1.35 vs
1.26-1.49 m, back within 0.15 m 1.6-1.9 vs 3.0-3.2 s, past the lock point 0.46-0.65 vs 0.26-0.46 m.
Hands-off hover tilt std 0.2-0.4 deg in the sim, 0.36 / 0.58 in log101. EKF and true position agree
within 0.05 m in the sim.

Medians over 8 pulls per run (EKF position; true position within 0.05 m):

| Case | Pulled away | Back | Past lock point | Settled < 0.10 m | Hover tilt std roll / pitch |
|---|---|---|---|---|---|
| base (FC: XY_P 0.55, VEL_P 1.2, VEL_I 0.4), 2 runs | 1.20 m | 1.8 s | 0.53-0.54 m | 7.7-8.4 s | 0.20-0.37 / 0.29-0.38 deg |
| VEL_I 0.2, 2 | 1.33-1.36 | 2.6 | 0.44-0.45 | 11.9 | 0.16-0.19 / 0.22 |
| XY_P 0.8, 2 | 1.08-1.09 | 1.4 | 0.52-0.54 | 6.2-6.4 | 0.24-0.27 / 0.34-0.46 |
| XY_P 1.0, 2 | 0.98-0.99 | 1.1-1.2 | 0.55 | 5.3-5.4 | 0.16-0.18 / 0.22-0.76 |
| VEL_P 1.8, 2 | 0.87-0.89 | 1.7 | 0.27 | 8.5-9.1 | 0.19-0.24 / 0.28-0.38 |
| VEL_I 0.2 + XY_P 0.8, 2 | 1.17-1.19 | 1.8-1.9 | 0.40 | 7.9-9.2 | 0.17 / 0.26-0.32 |
| VEL_I 0.2 + XY_P 0.8 + VEL_P 1.8, 2 | 0.81-0.82 | 1.5-1.6 | 0.14-0.20 | 7.2-7.7 | 0.13-0.25 / 0.35-0.39 |
| VEL_P 1.8 + XY_P 0.8, 2 | 0.77 | 1.1 | 0.24 | 6.5-7.1 | 0.18 / 0.27-0.32 |
| VEL_P 1.8 + VEL_I 0.6, 2 | 0.82-0.83 | 1.3 | 0.28 | 7.2-7.6 | 0.12-0.15 / 0.29-0.45 |
| VEL_P 2.4, 2 | 0.71 | 1.6-2.0 | 0.14 | 7.4-8.4 | 0.22-0.28 / 0.24-0.49 |
| **VEL_P 2.4 + XY_P 0.8**, 2 (third lift-off failed) | 0.59-0.62 | 1.0-1.1 | 0.12-0.13 | 4.7-5.5 | 0.20-0.27 / 0.31-0.52 |
| VEL_P 2.4 + XY_P 0.8 + VEL_I 0.6, 2 | 0.59-0.60 | 0.8-0.9 | 0.14-0.16 | 4.7-5.9 | 0.19-0.23 / 0.34-0.40 |
| VEL_P 3.0 + XY_P 0.8, 1 | 0.60 | 1.1 | 0.10 | 1.8 | 0.23 / 0.63 |
| VEL_P 3.6 + XY_P 1.0, 1 | 0.48 | 0.7 | 0.06 | 0.7 | 0.34 / 0.48 |
| VEL_P 4.8 + XY_P 1.0, 1 | 0.23 | 0.5 | 0.04 | 1.7 | 0.35 / 0.34 |

- The overshoot is the soft velocity loop, not integrator windup: VEL_I 0.2 cut it only
  0.53 -> 0.44 m and made the final creep slower; VEL_P 1.2 -> 1.8 -> 2.4 cut it 0.53 -> 0.27 ->
  0.14 m. XY_P sets how fast it comes back, not how far it overshoots.
- No ringing up to VEL_P 4.8 in the sim, so 2.4 has ~2x margin there. The sim's flow is cleaner
  than the real one (rms 0.11 vs 0.11-0.26 rad/s), so the real margin is smaller.
- Stick moves (`kakute_hagl_test.py`, 2 runs each, `px4_stick_response.py`), base -> VEL_P 2.4 +
  XY_P 0.8: velocity lag 0.45 -> 0.44-0.46 s, coast 0.11 -> 0.11-0.12 m, pull-back mean 0.09-0.11
  -> 0.11 m/s (max 0.55-0.56 -> 0.61-0.62), tilt p95 5.5 -> 6.3-6.4 deg, max 10.1-10.4 ->
  11.3-12.1 deg; height spread with the throttle centred 0.10 / 0.25 -> 0.23 / 0.21 m (within
  spread). No sign of Flight 1's stop wobble.

Prepared `real/params/kakuteh7_px4_xy_hold.params` (`MPC_XY_VEL_P_ACC` 2.4, `MPC_XY_P` 0.8). Not
applied, not flown.

## 2026-11-29: flow leak (no sensor gyro; FC-gyro delay patch; sim A/B)

### The MTF-01P sends no gyro

sess140 log101: the `delta_angle` PX4 compensated with is the FC gyro (`sensor_combined`)
integrated over [arrival - 20 ms, arrival]: corr 0.988 / 0.994 / 0.999 (x / y / z), leftover rms
0.00049 / 0.00035 / 0.00045 rad against 0.0031 / 0.0031 / 0.0105 rad of signal (the leftover is
about what the 124 Hz `sensor_combined` log allows), and `delta_angle[2]` is finite in 100 % of
samples. So "the sensor's own gyro lags 6 ms" (sess113/114, sess140 second look) was PX4's own
FC-gyro window, centred 10 ms before arrival, while the image is ~30 ms before arrival: the gap is
~20 ms. The sim's `SIM_OF_GYRO 1` modelled a clean sensor gyro that does not exist; airframe 4052
now has `SIM_OF_GYRO 0` (PX4 then uses the vibrating FC gyro, as on the drone).

### What the leak costs on the real flight

sess140 log101, compensated flow recomputed from `sensor_combined` with the gyro window centred
10 ms (stock) to 40 ms before arrival, 188 s airborne, 91 s with sticks centred, 1.26 m median:

| Window centre | 10 ms (stock) | 20 ms | 30 ms | 35 ms | 40 ms |
|---|---|---|---|---|---|
| Flow rms x, sticks centred (rad/s) | 0.1550 | 0.1532 | 0.1521 | 0.1517 | 0.1515 |
| Flow rms y, sticks centred (rad/s) | 0.1881 | 0.1854 | 0.1832 | 0.1824 | 0.1817 |

The part moving the window removes (stock - 30 ms) is 0.031 / 0.029 rad/s rms with sticks
centred, ~0.04 m/s of fake speed at 1.26 m. It adds in quadrature to the rest, so the total drops
2-3 %. `px4_flow_timing.py`'s "leak gain" 0.34-0.60 is mostly real motion that goes with rotation:
on sim logs it reads 0.37-0.53 where ground truth gives an in-phase leak near 0.

### Patch `flow_fc_gyro_delay.patch` (`SENS_FLOW_GDLY`)

`VehicleOpticalFlow`: `SENS_FLOW_GDLY >= 0` integrates the FC gyro over the flow window centred
that many ms before arrival (stock -1 = window ending at arrival). Gyro buffer 32 -> 128 samples
(32 are 40 ms at 800 Hz). Two bugs found in the sim and fixed before the A/B below:
- popping samples from the buffer broke overlapping windows (the sim's windows alternate 20 / 40 ms
  every 20 ms), so 42 % of samples fell back;
- a window that could not be filled fell back to the stock path, which erases the samples it uses,
  so the next windows failed too and the run stayed on stock timing (3 of 7 patched runs in the
  first batch, `logs/kakute_sim/flowgyro_bug/`). Now an unfilled window sends no gyro for that
  sample and EKF2 uses its own.
FC image with it: 1,598,636 B (87.12 %). Built, not flashed.

### Sim A/B

`sim/kakute_cases_flowgyro.txt` (11 cases x 2), airframe 4052, `gz_t810_quad`, `indoor_1k`,
`scripts/kakute_hagl_test.py`, FC params as of 2026-11-28 20:14, `SIM_OF_GYRO 0`; logs
`logs/kakute_sim/flowgyro/` (git-ignored); all 22 flew and landed. Scored with
`real/laptop/px4_flow_leak_score.py` (truth columns) and `real/laptop/px4_hagl_check.py`.
These runs used the Gazebo flow plugin before its doubled-image fix ("hover hold").
Innovation = EKF flow innovation rms (what the EKF actually sees after its own gyro choice). The
sim's image is 30-36 ms behind the FC gyro (fitted tau).

| Case (2 runs) | Shift x (ms) | EKF flow innovation (rad/s) | EKF vxy error vs truth (m/s) | Hands-off speed (m/s) | HAGL vs truth p95 (m) | Height spread p2-p98 (m) |
|---|---|---|---|---|---|---|
| Stock, `OF_DELAY 100` (the FC now) | -7.4 / -7.1 | 0.096 / 0.106 | 0.062 / 0.059 | 0.030 / 0.021 | 0.086 / 0.124 | 0.26 / 0.23 |
| Stock, `OF_DELAY 30` | -8.3 / -5.9 | 0.105 / 0.110 | 0.058 / 0.062 | 0.032 / 0.031 | 0.136 / 0.136 | 0.22 / 0.21 |
| Stock, `EKF2_OF_GYR_SRC 1`, `OF_DELAY 20` | (EKF gyro) | 0.042 / 0.037 | 0.060 / 0.057 | 0.026 / 0.026 | 0.126 / 0.124 | 0.21 / 0.14 |
| Stock, `EKF2_OF_GYR_SRC 1`, `OF_DELAY 30` | (EKF gyro) | 0.042 / 0.043 | 0.056 / 0.058 | 0.021 / 0.022 | 0.124 / 0.138 | 0.15 / 0.22 |
| `GDLY 20`, `OF_DELAY 30` | -9.0 / -7.7 | 0.062 / 0.073 | 0.055 / 0.059 | 0.021 / 0.023 | 0.131 / 0.096 | 0.21 / 0.20 |
| `GDLY 30`, `OF_DELAY 10` | -4.9 / -4.2 | 0.049 / 0.047 | 0.063 / 0.059 | 0.049 / 0.021 | 0.128 / 0.128 | 0.23 / 0.24 |
| `GDLY 30`, `OF_DELAY 20` | -4.4 / -4.4 | 0.051 / 0.050 | 0.056 / 0.060 | 0.026 / 0.030 | 0.089 / 0.126 | 0.14 / 0.18 |
| `GDLY 30`, `OF_DELAY 30` | -3.1 / -4.4 | 0.051 / 0.049 | 0.061 / 0.059 | 0.032 / 0.027 | 0.127 / 0.122 | 0.27 / 0.16 |
| `GDLY 30`, `OF_DELAY 40` | -4.5 / -5.0 | 0.061 / 0.047 | 0.061 / 0.057 | 0.024 / 0.024 | 0.110 / 0.133 | 0.24 / 0.22 |
| `GDLY 30`, `OF_DELAY 100` | -4.6 / -4.3 | 0.051 / 0.050 | 0.058 / 0.059 | 0.024 / 0.026 | 0.097 / 0.118 | 0.24 / 0.22 |
| `GDLY 40`, `OF_DELAY 30` | +0.3 / +0.3 | 0.041 / 0.042 | 0.060 / 0.058 | 0.027 / 0.022 | 0.109 / 0.131 | 0.21 / 0.19 |

- **The patch removes the leak.** With `GDLY 40` the residual timing shift is 0 ms (stock -6 to
  -8 ms) and the EKF's flow innovation falls from 0.096-0.110 to 0.041-0.042 rad/s; at `GDLY 30`
  it is 0.047-0.061. On the real log the best centre was also 35-40 ms, not 30.
- **Stock firmware does the same with `EKF2_OF_GYR_SRC 1`** (the EKF's own gyro at the delayed
  fusion time): innovation 0.037-0.043 rad/s, at `OF_DELAY` 20 and 30.
- **None of it moves the hold.** EKF velocity error 0.055-0.063 m/s (re-scored 2026-11-29 after the
  scorer fix in "hover hold": it read 0.21-0.23 m/s before the truth was rotated into the EKF heading), hands-off speed
  0.021-0.032 m/s (one 0.049 run), HAGL p95 0.086-0.138 m and height spread 0.14-0.27 m are the
  same in every case, stock included, within run-to-run spread. `EKF2_OF_DELAY` 10-100 makes no
  difference either.
- So the ~20 ms gap is real but is not what limits the hold. Not worth flashing the patch for; the
  parameter-only equivalent (`EKF2_OF_GYR_SRC 1`, `EKF2_OF_DELAY 20` on the drone, since its flow
  window is 20 ms against the sim's mean 30 ms) is harmless but showed no gain. Nothing changed on
  the FC.

## 2026-11-29: hover hold (what limits the hands-off hover; sim flow fixed; A/B)

Goal: the hands-off POSCTL hover (sticks centred, flow + rangefinder, no GPS) as tight as possible.
Real logs `kakute_20261128_sess140_log10{0,1,2}`, `sess139_log10{0,1}` (EKF only, no truth). New tools:
`real/laptop/px4_hover_hold.py` (per stick release: speed at release and when the lock engages, how far
past the lock point, settle time, steady hold; truth and estimator drift on sim logs) and
`scripts/kakute_hover_test.py` (1.2 m, 30 s hold, 10 flicks with 15 s hands-off after each: four
full-stick 1.0 s pitch/roll, two half-stick, two diagonal, two full-stick 1.0 s yaw; 40 s hold).

### Two sim traps found first

- **The "0.22 m/s EKF velocity error" in every sim case was the scorer.** Without a compass the EKF's
  heading starts 86-92 deg off Gazebo's, and `px4_flow_leak_score.py` compared unrotated velocities. With
  the truth rotated into the EKF's heading: 0.055-0.063 m/s over the 22 flow-leak runs of 2026-11-29 (0.04
  in hover, 0.08 at 0.05-0.5 m/s, 0.14 above). 1 s EKF displacements match truth within 0.96-1.02x. The
  scorer is fixed; the flow-leak conclusion still holds (`EKF2_OF_DELAY`, `EKF2_OF_GYR_SRC` and
  `SENS_FLOW_GDLY` give 0.055-0.063 m/s in every case).
- **The Gazebo flow plugin sent every image twice.** Its rate limiter (output rate = camera rate 50 Hz,
  publish only when > 20 ms have passed) let every other frame through as a 40 ms window, and
  `OpticalFlowSensor` also published the frame in between on its own with quality -1, which PX4 reads as
  255: 4651 of 9302 samples in `flowgyro/stock_d100_1` were these 20 ms copies. So the EKF fused each
  image twice, half of them at the best quality (noise `EKF2_OF_N_MIN` 0.15 rad/s), the rest at ~153
  (0.30). The real MTF-01P sends one 20 ms window per frame, quality 39-109 (log101 p10-p90), which the
  same params map to 0.39-0.48 rad/s. Fixed in `OpticalFlowSensor.cpp` (output rate = 2x the camera
  rate, held-back frames not sent; `sim/patches/px4-gz-optical-flow-one-window.patch`): now 50 Hz of
  20 ms windows, quality p50 179, 15 % of frames quality 0 (rejected by `EKF2_OF_QMIN` 15). All
  earlier Kakute sim results used the doubled flow.
- **The sim flow was cleaner than the real one**, so two bridge params were added
  (`px4-gz_bridge-vibration.patch`): `SIM_OF_QUANT` rounds each sample to whole counts (the MTF-01P's
  step is 0.001917 rad per 20 ms frame after `SENS_FLOW_SCALE` 0.9 = 0.096 rad/s = 0.115 m/s at 1.2 m;
  `SIM_OF_QUANT 0.00213` before the scale), `SIM_OF_NOISE` adds white noise (0.075 rad/s used).
  "rf" (real-like flow) below = both. With rf, the EKF-side steady hold reads 0.055-0.064 m like the real
  0.044-0.129 m (clean sim 0.036-0.051).

### What limits the real hover, ranked by evidence

1. **The stop after each stick release (largest visible error).** PX4 brakes along its own velocity
   setpoint and locks the position the moment that setpoint reaches zero
   (`StickAccelerationXY::lockPosition`), at the EKF position. The soft velocity loop (`MPC_XY_VEL_P_ACC`
   1.2) leaves the drone behind the braking curve, so it is still moving at the lock, runs past it and
   crawls back under `MPC_XY_P` 0.55. log101 266-287 s: lock at 270.0 s while moving 0.10 m/s, 0.26 m
   past the lock point at 272 s, back at 0.09 m/s for 6 s (velocity setpoint -0.14 m/s = 0.55 x 0.26),
   then within +-0.04 m for 9 s. Per release (`px4_hover_hold.py`, medians per log):

   | Log | Releases | Speed at release | At lock | Past the lock point | Steady hold (lock + 5 s on) |
   |---|---|---|---|---|---|
   | sess140 log100 | 6 | 0.17 m/s | 0.06 m/s | 0.16 m | 0.044 / 0.129 m (2 holds) |
   | sess140 log101 | 9 | 0.55 | 0.10 | 0.14 (1.27 / 1.49 with hand pulls) | 0.051 (one 0.706 with a pull) |
   | sess139 log100 | 2 | 0.16 | 0.07 | 0.27 | 0.060 |
   | sess139 log101 | 3 | 0.36 | 0.09 | 0.16 | 0.057 / 0.070 |

   So most of the "0.02-0.10 m rms wander" of the sess140 second look is this stop transient, not the
   steady hold. The pilot flies in flicks: roll/pitch stick is 0 or +-1.0 (p90 1.0) and centred only
   35-83 % of the airborne time; 1-9 releases per flight last >= 3 s.
2. **Yawing moves the drone without the EKF noticing.** Real logs: with yaw rate 0.5-2 rad/s the
   compensated flow is off by 0.05-0.23 rad/s against the EKF velocity, its sign following the yaw
   direction (log101: +0.10 / +0.12 at +0.75 / +1.25 rad/s, -0.09 / -0.23 at -0.75 / -1.75 rad/s);
   a fit of `a * wz + b * sign(wz)` gives different signs for sess139 and sess140, so it is not one
   lever arm or mount tilt that a parameter could correct. The pilot yawed above 1.5 rad/s for ~38 s
   of the three sess140 flights. Sim, 1 s full-stick yaw at `MPC_MAN_Y_MAX` 90: the drone moved
   0.09-0.30 m while the EKF saw 0.01-0.09 m, estimator error 0.07-0.25 m per flick (clean flow) and
   0.06-0.24 m (rf); translation flicks 0.00-0.05 (clean) / 0.01-0.15 m (rf). At 45 deg/s: 0.01-0.08
   (clean) and 0.02-0.12 m (rf). (Heading error is not the cause: the drone stayed 0.2-0.6 m from the
   origin and the EKF heading moved 0-6 deg per flick.)
3. **The flow's resolution and noise set the floor.** Flow arrives in steps of 0.096 rad/s per sample
   (0.115 m/s at 1.2 m); in hover the noise is about one step (EKF flow innovation per axis p50
   0.10 rad/s, robust sigma 0.09, p99 1.1, max 3.6 rad/s over the three flights). White noise like that
   alone walks the true position ~0.06 m in 15 s and ~0.12 m in 60 s at 1.2 m (half that per metre
   lower). Sim with rf flow: estimator drift 0.004-0.007 m/s (clean flow 0.001-0.002), true steady hold
   0.074-0.103 m rms in every case. Below ~0.5 m the flow breaks down: log100 49.5-56.5 s at 0.29-0.46 m
   had flow bursts to +-4 rad/s and 9 rejections in 7 s.
4. **Not limiting:** flow quality at the hover spot (innovation 0.17-0.19 rad/s at quality 0-55 against
   0.29-0.33 at 55-120; quality says nothing about the noise); trim (steady-hold body accel setpoint
   -0.06..+0.01 fwd / -0.05..+0.04 right m/s2 on sess140; sess139 log101 -0.19); accel bias (EKF
   estimate within -0.11..+0.12 m/s2 on log101's yaw turns); height (vz -0.02..+0.05 m/s, z std
   0.006-0.065 m in the holds); the flow leak and `EKF2_OF_DELAY` (2026-11-29, re-scored above).

### Sim A/B (`sim/kakute_cases_hover.txt`, `sim/kakute_cases_push_rf.txt`)

Airframe 4052, `gz_t810_quad`, `indoor_1k`, FC params now (fc_backup 20:14 + sess140_tune), fixed flow
plugin; logs `logs/kakute_sim/hover/`, `push_rf/` (git-ignored). rn = EKF flow noise pinned at 0.44 rad/s
(`EKF2_OF_N_MIN` = `N_MAX` = 0.44, what the real EKF uses at quality 39-109); nNN = pinned at 0.NN
(on the drone that is `N_MAX` 0.NN); xh = `MPC_XY_VEL_P_ACC` 2.4 + `MPC_XY_P` 0.8
(`kakuteh7_px4_xy_hold.params`); y45 = `MPC_MAN_Y_MAX` 45. 31 hover runs, one (`base_2`) stayed on the
floor (known sim trap) and was re-flown as `base_3`. Medians over 10 releases per run:

| Case | Lock at (m/s) | Past (m) | EKF hold (m) | True past (m) | True hold (m) | Drift (m/s) | EKF vxy err (m/s) |
|---|---|---|---|---|---|---|---|
| base (quality-mapped noise), 2 | 0.05-0.06 | 0.10 | 0.035-0.036 | 0.089-0.099 | 0.052-0.060 | 0.002 | 0.043-0.054 |
| rn, 2 | 0.05 | 0.09 | 0.036-0.051 | 0.102-0.106 | 0.061-0.066 | 0.001-0.002 | 0.046-0.058 |
| rn + xh, 2 | 0.04-0.06 | 0.08 | 0.040-0.051 | 0.087-0.092 | 0.058-0.061 | 0.002 | 0.054-0.060 |
| rn + xh + y45, 2 | 0.02-0.03 | 0.07-0.09 | 0.033-0.036 | 0.081-0.103 | 0.050-0.055 | 0.001-0.002 | 0.046-0.050 |
| n20, 2 | 0.05 | 0.10 | 0.035-0.046 | 0.082-0.122 | 0.039-0.057 | 0.002 | 0.042-0.043 |
| n20 + xh, 2 | 0.03-0.04 | 0.09 | 0.021-0.025 | 0.077-0.081 | 0.038-0.042 | 0.002-0.003 | 0.041-0.043 |
| n30 + xh, 2 | 0.03-0.04 | 0.09-0.12 | 0.033 | 0.085-0.092 | 0.044-0.048 | 0.001-0.002 | 0.046-0.049 |
| rf + rn (the drone now), 2 | 0.04-0.05 | 0.12-0.14 | 0.055-0.064 | 0.122-0.167 | 0.084-0.088 | 0.005-0.006 | 0.051-0.052 |
| rf + rn + xh, 2 | 0.04-0.05 | 0.10 | 0.044-0.054 | 0.120-0.128 | 0.075-0.086 | 0.004-0.006 | 0.056-0.060 |
| rf + rn + xh + y45, 2 | 0.04-0.05 | 0.11 | 0.060-0.069 | 0.130-0.144 | 0.074-0.098 | 0.005 | 0.056-0.062 |
| rf + n30 + xh, 2 | 0.03 | 0.09-0.11 | 0.034-0.043 | 0.138-0.156 | 0.087-0.103 | 0.006 | 0.047-0.051 |
| rf + n20 + xh, 2 | 0.04 | 0.09-0.11 | 0.031-0.035 | 0.118-0.123 | 0.074-0.077 | 0.005-0.007 | 0.047-0.052 |

The medians mix the 0.6 m/s flicks with slow ones. The four full-stick flicks alone (0.58-0.64 m/s at
release, 8 per case over 2 runs), rn -> rn + xh: speed at the lock 0.03-0.09 (median 0.06) -> 0.01-0.06
(0.015) m/s, EKF past the lock 0.07-0.18 (0.10) -> 0.06-0.14 (0.08) m, true past 0.05-0.23 (0.11) ->
0.05-0.16 (0.08) m; on rf flow lock 0.03-0.07 (0.055) -> 0.01-0.09 (0.025), past 0.06-0.19 (0.11) ->
0.07-0.14 (0.09), true past 0.07-0.20 (0.11) -> 0.06-0.15 (0.09) m. The sim's stop is milder than the
real one (real lock at 0.06-0.10 m/s, past 0.14-0.27 m), so the sim understates what the gain fixes.

- **xh is the fix for the stop.** On real-like flow it also holds against pulls: hand-pull test
  (`kakute_push_test.py`, 8 pulls per run) rf + rn -> rf + rn + xh: pulled away 1.20-1.26 -> 0.59-0.60 m,
  back 1.8 -> 1.0-1.1 s, past the lock point 0.48-0.49 -> 0.13 m (true 0.50-0.51 -> 0.05-0.13 m). No
  ringing. Hold tilt std 0.15-0.23 -> 0.24-0.42 deg, the fast part (minus a 1 s mean) 0.09-0.10 ->
  0.13-0.15 deg, accel setpoint std 0.05-0.06 -> 0.08-0.09 m/s2; the real logs show 0.45 deg / 0.16-0.19
  deg fast on sess140 log100.
- **Flow noise params help only on the clean sim flow.** n20 + xh cut the true steady hold 0.061-0.066
  -> 0.038-0.042 m on clean flow; on rf flow it is 0.074-0.077 against 0.075-0.086 for rn + xh, inside
  the spread. A tighter noise also narrows the gate (`EKF2_OF_GATE` 3) against the real flow's bursts
  (p99 1.1 rad/s), which the sim does not have. Not recommended.
- **y45** cuts the estimator error per yaw flick ~3x (rf: 0.06-0.24 -> 0.02-0.12 m). It does not move the
  10-release medians (2 of 10 releases are yaw flicks). A stick-feel change, so optional.
- No firmware change is needed for any of this.

Prepared: `real/params/kakuteh7_px4_xy_hold.params` (unchanged values, header now has the hover results)
and `real/params/kakuteh7_px4_yaw_slow.params` (optional). Not applied, not flown. Test card in
docs/kakute-h7-improvements.md item 8.

## 2026-11-29 16:20: xy_hold applied, bench check after the leg-joint swap

Props off, USB only (no battery, `vbat` 65.535 = none). Backup `fc_backup/kakuteh7_px4_1170_20261129_1619.params`
(900/900); against the 2026-11-28 20:14 backup it differs only in the four sess140-tune params, so no
calibration was lost. Applied `real/params/kakuteh7_px4_xy_hold.params` (`MPC_XY_VEL_P_ACC` 1.2 -> 2.4,
`MPC_XY_P` 0.55 -> 0.8), 2/2 read back after a reboot. Not flown.

30 s still on the bench table: CPU load 35.5 %, all enabled sensors healthy, EKF flags 495, no status
text, rangefinder 0.22 m, flow quality 70-85, velocity 0.022 m/s mean (max 0.072), z drift <= 0.033 m.
Attitude roll +0.33 +- 0.03, pitch +0.78 +- 0.05 deg (IMU accel tilt agrees: +0.33 / +0.78). Last
reading on this table with the old leg joints (2026-11-28 20:15, same trim): roll -0.36, pitch +0.88 deg.
Turned 180 deg on the same spot, 20 s: roll -0.93 +- 0.01, pitch -1.42 +- 0.01 deg. Half the sum is the
drone, half the difference the table: **drone on level ground roll -0.30, pitch -0.32 deg** (as the FC
reads it, trim offsets included; ~1.4-1.5 mm across the 272 mm foot spacing, feet at 192 mm radius);
table roll +0.63, pitch +1.10 deg. So the new leg joints sit level within 0.3 deg; the 0.69 deg roll
change from 2026-11-28 is mostly where it stood on the table (no rotated reading exists for the old legs).

## 2026-11-29 evening: sess142, first flights on xy_hold (weight drop, push)

`sess142/log100.ulg` (99.6 s in the air) and `log101.ulg` (288.2 s), same boot, re-armed 3.5 s after
the first landing; copied over MAVFTP to `~/Documents/log_bay/kakute_20261129/` (`sess141/log100.ulg`,
4.4 s, not a flight). Both logs carry every change since sess140: `xy_hold` (`MPC_XY_VEL_P_ACC` 2.4,
`MPC_XY_P` 0.8), `sess140_tune`, `centred_throttle`, `accel_align`. Pilot: log100 = hover, then a heavy
object put on the drone; log101 = normal flying with one hand push (confirmed by the user).

**Weight drop (log100, at 70.3 s from log start).** Thrust setpoint 0.330 -> 0.378 (+14.5 %, battery
16.0 V both sides, so ~+14 % mass). The drone sank 0.31 m (rangefinder 1.03 -> 0.725 m in 1.2 s), peak
thrust only 0.396, and was back on the height setpoint 5.2 s after the drop (75.5 s), no overshoot
above 0.06 m. Horizontal position moved < 0.05 m. The hover thrust estimator took ~25 s to learn the
new weight (0.332 -> 0.377 at 95 s); the z velocity integrator held the height until then. Hover trim
(steady accel setpoint fwd / right) -0.05 / +0.17 before, -0.04 / +0.12 m/s2 after: the object sat near
the centre. The sag is set by `MPC_Z_VEL_P_ACC` 2.5 (0.5 m/s error -> +0.04 thrust), not by limits.

**Push (log101, boot time 236.2 s, `px4_push_response.py`).** Impulse 4.26 m/s (peak 2.97 m/s2, 2.1 s),
1.04 m away, back within 0.15 m in 2.1 s, 0.27 m past the lock point, settled (within 0.10 m) in 9.6 s.
sess140 pulls with smaller impulses (2.94 / 2.73 m/s): 1.26 / 1.49 m away, back in 3.2 / 3.0 s, 0.46 /
0.26 m past, never settled in the window. Distance per impulse 0.24 m per m/s, was 0.43-0.55. Sim
predicted 0.13 m overshoot; the real one is 0.27 m.

**Stick releases (`px4_hover_hold.py --events`, 9 in log101 + 1 in log100).** Lock speed after full
flicks still 0.08-0.12 m/s (sess140 0.06-0.13; card target <= 0.03), past the lock 0.05-0.18 m (median
0.14; sess140 0.14-0.16), but now settles (4.7-10.1 s; sess140 never within 0.05 m). Steady hold
0.039 (log100, 75 s) and 0.047-0.086 m rms EKF (sess140 0.044-0.129). Hands-off tilt std roll 0.33,
pitch 0.53 deg. Velocity tracking (setpoint vs EKF, active stretches): rms error vx 0.246 -> 0.125,
vy 0.166 -> 0.102 m/s, lag 60-90 ms both.

**Health.** EKF vz vs rangefinder rate mean -0.003 / +0.003 m/s; flow fused 99.8-99.9 %, quality
median 54 / 64; rate and torque never saturated; CPU 54-55 % median. log101 hover thrust 0.336 -> 0.356
with the battery 15.97 -> 15.17 V (object off). **Accel bias came back:** log100 (hover only, no yaw)
kept x/y within 0.02 / -0.04 m/s2; log101 learned +0.15 / -0.15 m/s2 within 30 s and the hover trim
moved to +0.23 fwd / +0.05 right. `SENS_IMU_AUTOCAL` committed ACC1 at disarm: [-0.523 0.036 0.080] ->
[-0.371 -0.113 0.077] (the `accel_align` x of -0.523 was 0.15 too far). Nothing changed on the FC.

## 2026-11-29 evening: weight drop A/B in the sim (height-hold gains)

New flight `scripts/kakute_weight_test.py` (gz_t810_quad, 2.58 kg, indoor_1k, 1.2 m hover, sticks centred):
a downward force of +14.5 % (like sess142 log100) and then +30 % of the model's weight, each on for 30 s and
off for 20 s. New scorer `real/laptop/px4_weight_response.py` finds lasting thrust-setpoint steps (> 6 %,
still >= 2/3 of it 5-10 s later, so pushes and pilot throttle are skipped) and measures the rangefinder
against its mean over the 3 s before. On sess142 log100 it reads: thrust 0.333 -> 0.388 (+16.5 %), sag
-0.374 m at 1.04 s, back within 0.05 m at 4.0 s, 0.196 m high after, hover thrust estimate settled in 23 s.
Every case = the FC's params now (rf_rn_xh line of `sim/kakute_cases_push_rf.txt`) + the change named,
cases `sim/kakute_cases_weight.txt`, logs `logs/kakute_sim/weight/`, 16/16 PASS. Per run (2 runs each):

| case (Z_VEL P / I / Z_P) | sag +14.5 % | back | sag +30 % | back | sag off (-14.5 / -30 %) | z rms +8..15 s |
|---|---|---|---|---|---|---|
| zb: 2.5 / 1.5 / 1.0 (FC now) | 0.42-0.44 m | 3.5-3.6 s | 0.84-0.85 m | 6.2-6.4 s | 0.33-0.36 / 0.63-0.70 | 0.02-0.12 |
| zp4: 4.0 / 1.5 / 1.0 | 0.24-0.31 | 4.8 s / never | 0.56-0.60 | 6.2-7.2 | 0.21-0.28 / 0.44-0.54 | 0.04-0.24 |
| zp4i2: 4.0 / 2.0 / 1.0 | 0.24-0.28 | 3.1-4.2 | 0.50-0.53 | 5.8-5.9 | 0.23-0.25 / 0.36-0.37 | 0.01-0.09 |
| zp4i3: 4.0 / 3.0 / 1.0 | 0.22-0.23 | 2.3-2.7 | 0.45-0.48 | 3.3-4.8 | 0.18-0.20 / 0.29-0.36 | 0.02-0.07 |
| **zp4i3zp15: 4.0 / 3.0 / 1.5** | **0.21-0.22** | **1.9-2.0** | **0.43-0.44** | **2.8-3.7** | 0.16-0.19 / 0.28-0.29 | 0.01-0.14 |
| zp5i4: 5.0 / 4.0 / 1.0 | 0.16-0.20 | 2.0-3.2 | 0.30-0.37 | 2.5-3.2 | 0.16-0.22 / 0.30-0.40 (back 5-10 s) | 0.01-0.26 |
| zp6i5: 6.0 / 5.0 / 1.0 | 0.13 | 1.8 / 11.5 | 0.26-0.27 | 2.5-2.6 | 0.12-0.18 / 0.26-0.27 | 0.03-0.14 |
| zbhte: zb + HTE_HT_NOISE 0.01 | 0.43 | 3.3-3.8 | 0.86 | 5.7-5.9 | 0.29-0.37 / 0.57-0.70 | 0.02-0.06 |

Sim against real at today's gains: sag 0.42-0.44 vs 0.37 m (the sim's thrust step is +18.8 vs +16.5 %),
back 3.5 vs 4.0 s, estimator 21-26 vs 23 s. The real 0.20 m "high after" does not show in the sim (0.00-0.10).
Raising P alone slows the return (the I/P ratio drops); I has to rise with it. A faster hover thrust
estimator (9-13 s) does not change the sag. P 5-6 cut the sag further but the height wanders between runs
(reference heights 1.01-1.08 vs 1.15-1.28 m, z rms up to 0.26 m) and the "weight off" return slows to 5-10 s,
so the pick is zp4i3zp15 -> `real/params/kakuteh7_px4_z_hold.params`. Hover
rangefinder noise (0.010 m) and thrust jitter (0.002) are the same in every case: the sim has no
rangefinder glints, the cause of the Flight 3 bounce at P 4.0. sess142 had 3 / 6 single-sample spikes
(<= 0.17 m) in log100 / log101; most > 0.10 m jumps (9 / 25) were real steps above 1.5 m. The first sim
climb of every run (old and new) shows "invalid setpoints / blind land" for 6 s at 34 s (ALTCTL, then back
to POSCTL), before any weight step; it is in 29 older sim logs too.

Applied 18:20, props off, USB: backup `fc_backup/kakuteh7_px4_1170_20261129_1819.params` (900/900; against
the 16:19 backup it differs only in xy_hold, the autocal ACC1 offsets [-0.372 -0.114 0.077] and the flight
counters), `px4_set_params.py --reboot`, then 3/3 read back. Not flown.

## 2026-11-29 night: did the soft-mounted FC stack (fc_mount.stl) cut the ICM vibration? No

User: sess142 was the first flight with the stack on the printed base `fc_mount.stl` on grommets
(base -> grommets -> ESC -> the FC's own grommets -> FC, two rubber stages in series); the BMI088 stays
on double-sided foam tape on the bottom plate. Same IMU params and logger profile in sess139-142
(`IMU_INTEG_RATE` 100, `IMU_GYRO_RATEMAX` 800, `IMU_GYRO_CUTOFF` 40, FFT notch on, `SDLOG_PROFILE` 1),
hover thrust 0.33-0.36 in all, so these logs compare directly. In the air, medians:

| Log | ICM accel vib (m/s2, med / p90) | BMI088 accel vib | ICM gyro vib (rad/s) |
|---|---|---|---|
| sess139 log100 / 101 | 1.36 / 1.54, 1.42 / 1.86 | 0.91, 0.95 | 0.029, 0.031 |
| sess140 log100 / 101 / 102 | 1.28 / 2.01, 1.42 / 2.90, 1.77 / 3.69 | 0.90, 0.88, 1.05 | 0.029, 0.033, 0.043 |
| sess142 log100 / 101 (new mount) | 2.96 / 4.90, 4.72 / 5.74 | 0.89, 1.22 | 0.079, 0.108 |

ICM gyro (`sensor_combined`, 99 Hz) rms in 15-30 Hz: x 10.3-10.7 -> 22.1-40.3, z 7.0-7.7 -> 41.7-69.0
mrad/s. That band is mostly not real 15 Hz motion: the low peak moves between 10.8 and 19.3 Hz from one
8 s window to the next, is the same on x and z, and 99 Hz minus it is 80-88 Hz, where the in-FC FFT
finds its peaks in the same windows. So it is the 80-90 Hz line (1P / arm mode) folded down by the
10 ms integrals, and that line got stronger on the ICM; the FFT finds it more often (80-100 Hz bin
1381 / 1327 / 647 hits on x / y / z in log101 vs 504 / 448 / 954 in sess140 log101) and peak SNR rose
11-12 -> 13-17. Likely the two rubber stages put the stack's own mode near 80-90 Hz (the doc guessed
100-300 Hz), so it amplifies 1P instead of isolating it. 160-190 Hz hits fell (x 931 -> 416), which fits
a mode below them. Without raw FIFO data the real amplitudes at 85 and 170 Hz are unknown.
Motor commands 10-20 Hz (also aliased) 0.0066-0.0072 -> 0.0111-0.0146.

Unchanged: ICM accel vertical vibration error (air-only z +0.129 / +0.152 m/s2 in sess140, +0.120 /
+0.145 in sess142; the EKF uses the BMI088 accel since the IMU split anyway), ICM - BMI088 gyro mean
(air +2..+6 / -6..-8 mrad/s in both).

New: the FC sits at a different angle. ICM - BMI088 accel x on the ground +0.008 / +0.032 m/s2 in
sess140 -> -0.249 / -0.231 in sess142 (~1.4 deg pitch), y +0.079 -> +0.145 between the two landings of
the same boot (0.4 deg roll moved on the rubber). That fits the accel bias +0.15 / -0.15 seen in
sess142 log101's yawing and the autocal ACC1 change at its disarm: `accel_align` was fitted to the old
angle. Nothing changed on the FC.

## 2026-11-30 night: sess144, first flight fully loaded (~3 kg), no flow, kill-switch drop

Log `kakute_20261130_sess144_log100.ulg` (194.7 s, copied over MAVFTP 2026-12-01 to
`~/Documents/log_bay/kakute_20261130/`; `sess143` is a 10 s ground boot). The drone carried the new
PB04 flow + ToF module, still in its factory BAMU protocol, so PX4 got no flow and no range all boot:
`vehicle_optical_flow` and `distance_sensor` never published, `local_position_invalid` and
`local_velocity_invalid` set for the whole log. That is why Position mode would not arm ("Arming
denied: Resolve system health failures first" at 5.2, 22.8, 39.4, 49.7 s) and why switching to
Position in the air at 71.2 s was refused. The pilot armed in Altitude (baro height) at 67.0 s, take-off
74.7 s.

Flight 75-188 s in Altitude: hover thrust 0.42-0.45 (0.33-0.36 at the sess139-142 weight), motors
0.36-0.51, no saturation and zero unallocated torque. Rate error rms 3-10 deg/s per 20 s window, max
42-58 deg/s during stick moves. In the last 2.7 s the pilot rocked pitch full forward/back
(stick -0.97 / +1.00 every ~0.5 s); the drone followed (pitch rate error rms 25.6 deg/s, max 82 deg/s,
angle within 1-9 deg of the setpoint, lagging ~0.1 s).

End: RC ch8 (kill switch, SD) 999 -> 2000 at 188.71 s with the throttle stick at the bottom; motor
outputs 0 at 188.81 s. Free fall from 188.79 s (accel 1-2 m/s2), first contact 189.016 s. No control
fault in the log before the kill.

Impact (`sensor_combined`, 10 ms means at `IMU_INTEG_RATE` 100): 8.6 g along body -Y (side first),
10.9 g along body -Z at 189.087 s, 6.7 g at 189.31 s, 6.0 g along +Z at 189.52 s (upside down, roll
178 deg). The ICM-42688P clipped at its +-16 g range on 147 z samples (11 x, 1 y), the BMI088 on 1:
the true peak at the FC was at least 16 g. Speed at first contact from integrated accel: 2.6 m/s down
after a 0.36 m drop (baro said 0.75 m above the arming point, which would be 3.8 m/s).
`fd_critical_failure` set at 189.4 s (after the flip).

### sess144 payload look (analysed 2026-12-01)

Window 78.8-185.5 s (Altitude mode, before the kill), compared with sess142 log100 (2026-11-29,
lighter, soft FC mount) and sess140 log101 (2026-11-28, lighter). Params are the same as sess142
except `kakuteh7_px4_z_hold.params` (first flight with it) and no flow.

| | sess144 (~3 kg) | sess142 log100 | sess140 log101 |
|---|---|---|---|
| hover thrust sp mean | 0.43 | 0.35 | 0.35 |
| HTE start -> end | 0.416 -> 0.438 | 0.335 -> 0.374 | 0.368 -> 0.351 |
| motor peak (all 4) / p99 | 0.71 / 0.60 | 0.79 / 0.42 | 0.73 / 0.53 |
| current p50 / max | 18.2 / 25.7 A | 12.1 / 18.4 A | 11.2 / 21.1 A |
| power mean | 283 W | 196 W | 174 W |
| mAh per minute in the air | 299 | 203 | 187 |
| CW - CCW motor split | +0.037 | +0.014 | +0.002 |
| yaw rate integrator | -0.017 | -0.007 | -0.001 |
| ICM accel vib metric | 0.70 | 2.83 | 1.39 |
| accel std x/y/z | 0.21/0.21/0.41 m/s2 | 0.47/0.75/0.51 | 0.53/0.82/0.68 |
| rate lag roll/pitch/yaw | 46/46/86 ms | 44/46/398* ms | 46/48/90 ms |
| rate gain roll/pitch/yaw | 1.03/1.05/0.99 | 0.95/0.96/0.19* | 1.02/1.02/0.98 |

\* sess142 log100 had almost no yaw input, so its yaw fit is meaningless (log101: 92 ms, 0.99).

- Thrust: hover 0.43, so 57 % of the command range is left. Peak motor 0.71 during the pitch rocking
  at the end; no saturation, zero unallocated torque. HTE rose 0.022 in 107 s as the pack sagged,
  so expect ~0.5 near the end of a pack. `MPC_THR_HOVER` is still 0.35; HTE corrected it in the air.
- Endurance: 299 mAh/min, so 3300 mAh to 20 % left is ~8.8 min (sess140 weight: ~14 min). Pack
  went 16.75 V (4.19 V/cell) before take-off to 14.64 V minimum (3.66 V/cell) at the 25.7 A peak.
  Current scale (`BAT1_A_PER_V` 17) has not been checked against a charger refill, and
  docs/drone-layout.md expects ~565 W to hover at 3087 g (logged: 283 W), so the reading may be ~2x
  low and 8.8 min is an upper bound (journal 2026-12 "loaded sim model").
- Power +45 % over sess142. With hover power ~ m^1.5 that is +28 % mass, so if this was 3.0 kg the
  sess142 drone weighed ~2.35 kg.
- Centre of gravity: back motors 0.014 above the front and left 0.012 above the right, i.e. the CG
  is ~3-6 mm behind and left of the motor centre. Negligible.
- Yaw: the CW motors run 0.037 above the CCW (8.6 % of hover). It grew from 0.002 (sess140) and
  0.014 (sess142), faster than the thrust, so it is not only a fixed motor tilt. The yaw loop holds it
  (integrator -0.017). Check that the motors are vertical and the arms have not rotated in the clamps.
- Vibration is lower than both lighter flights (ICM metric 0.70, accel std halved). Gyro FFT lines
  at 96 and 105 Hz (88-91 Hz at the lighter weight; ~+11 % RPM fits sqrt(0.43/0.35)) and ~200 Hz.
- Rate loop: lag and gain match the lighter flights, so the T810 rate gains still fit at 3 kg.
  Altitude-mode stick moves: roll rise 166 ms, overshoot 28 %; pitch rise 256 ms, overshoot 0 %
  (pitch inertia is larger with the D430 in front and the pod behind). Pilot inputs, not clean doublets.
- Altitude hold (baro only, first flight of `z_hold`): sticks in the deadzone 86 % of the time,
  vertical speed there mean +0.014, rms 0.045 m/s. 60 % of the vz power sits at 1.0-1.3 Hz
  (sess142: 6 %); amplitude ~1 cm, not a problem, but it is where a too-stiff `Z_VEL_P` would show.
- Not tested loaded: Position mode (no flow this boot), a full pack, the rangefinder with `z_hold`.
- Why baro-only height held so well (user saw it hold "incredibly well"): the baro, fixed on
  2026-11-28, read 20.07-20.33 m (20 s means) while its temperature rose 42 -> 51 C, so it no longer
  follows temperature. `EKF2_BARO_NOISE` is 10 m, so short-term height is integrated accel; the EKF
  accel z bias stayed -0.011 m/s2 from 60 to 185 s and vibration was the lowest of recent flights.
  EKF height stayed within ~0.3 m of the baro; baro innovation rms 0.17 m (sess140/142: 0.27-0.29).
  No ground truth in this log (no rangefinder); only 105 s were flown.
