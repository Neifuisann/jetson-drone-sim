# Kakute H7 + PX4: where the drone is limited, and what to change

State on 2026-11-26, after seven PX4 flights (sess102-sess114, 2026-11-25). The evidence for every
number is in [journal/2026-11_kakute-h7-px4.md](journal/2026-11_kakute-h7-px4.md); the board and
flight history is in [kakute-h7.md](kakute-h7.md).

The Flight 5 fixes were flown as sess113 (79.7 s in the air) and sess114 (53.6 s): PX4 declared
take-off 0.8-1.2 s after the first stick input, and the rangefinder rose 5 cm after 3.8 / 1.4 s
(Flight 5: 7.6 / 7.8 s); the 1.50 / 1.75 m ceiling held (max 1.47 / 1.61 m), and both soft
landings touched down at 0.02 m/s. The altitude lock held 0.002 m/s in a
37 s hover. What is left is below, most important first.

## 1. Height hold drifts: the rangefinder does not anchor the EKF's own height (parameter; sim-tested)

**Symptom.** In sess113 at 104-114 s, with the throttle stick centred, PX4's `dist_bottom` ran
0.5 m above the rangefinder twice. The altitude lock (`MPC_ALT_MODE 1`) follows `dist_bottom`, so
it pushed the drone down: the rangefinder fell from 0.84 m to 0.37 m. In the same stretch the
EKF's own height (`-z`) swung -0.56 ... +0.68 m. Across all ten logs `|dist_bottom - rangefinder|`
is 0.07-0.29 m at p95 and up to 0.73 m.

**What the sim showed** (Kakute stage fitted to sess113/114: docs/sim.md "Kakute H7 stage";
runs in [journal](journal/2026-11_kakute-h7-px4.md)):
- With `EKF2_HGT_REF 0` the height reference is the baro at `EKF2_BARO_NOISE 10 m`, and with
  `EKF2_TERR_NOISE 5 m/s` (default) the rangefinder's corrections go into the terrain state, not
  into z and vz. So vertical speed is effectively unaided and drifts with accel noise: the EKF
  height error spread 1.4-2.3 m in a 150 s sim flight. The lock holds `dist_bottom` through a
  position loop running on that vz, and the true height wandered 0.20-0.64 m (p2-p98) with the
  throttle centred.
- `EKF2_TERR_NOISE 0.5` makes the rangefinder correct z and vz: EKF height error 0.33 m, lock
  spread 0.13-0.14 m, HAGL p95 0.063-0.068 m (stock 0.10 m). Cost over furniture: across a 0.8 m
  table the drone flew ~0.2 m higher than the lock (1.57-1.63 m median clearance for 1.4 m), and the
  true height above the table passed the 1.75 m hard ceiling. `2.0` behaves like stock over the
  table and holds 0.26 m on the flat floor (both runs).
- The MTF-01P timing (image ~30 ms behind arrival, while PX4's FC-gyro window is centred 10 ms
  before it; the sensor sends no gyro, corrected 2026-11-29) is real but did not move the height in
  the sim: with the image in time and the flow delay matched, results equalled stock. The sim did
  not reproduce the +0.5 m excursions of sess113 either (max 0.2-0.46 m), so part of that is
  still unexplained (vibration rectification, real flow noise, rangefinder glitches).

**Next flight (parameter only, current firmware):** `EKF2_TERR_NOISE 0.5` over the flat test
floor; `2.0` if the flight goes over furniture. **Set on the FC 2026-11-26 16:07** (5.0 -> 0.5,
verified after reboot; backup after the change `real/params/fc_backup/kakuteh7_px4_1170_20261126_1607.params`).
**Flown 2026-11-26 as sess117:** HAGL error p95 0.10 / 0.16 m, max 0.17 / 0.27 m (sess113: 0.29 / 0.73 m);
the lock held 0.000-0.029 m/s in 7 of 8 segments. The height drift the pilot felt while moving was
the non-centring throttle resting at 0.14-0.30, just outside the lock band (item 7; journal).

**Firmware patch `EKF2_OF_TERR` (built, not flashed, default = stock):** `0` fuses flow as a
velocity-only measurement while the rangefinder fuses terrain. In the sim it lowered the worst
`dist_bottom` errors (max 0.13-0.15 m vs 0.20-0.22 m, table steps p95 0.13-0.15 vs 0.17 m) but did
not improve the hold on its own (0.36-0.41 m). Not needed for the next flight. The first version of
it (terrain gain only) let flow move z and kept one sim take-off on the ground; it was replaced.

**Flying near furniture at ~1 m:** the rangefinder sits 12 cm behind the centre, so the front of
the frame reaches a table edge before the beam sees the step. In the sim every run at 1.0 m flew
into the side of a 0.8 m table.

## 2. Frame vibration on the onboard IMU (hardware)

In the air the ICM42688P reads 9.3-12.6 accel vibration metric against 1.0 for the BMI088 on the
same frame, and 37-55 (m/s²)² z-accel variance against 0.2-0.5. In sess105 log 101 it clipped
132 times on z and its mean vertical accel was off by 0.21 m/s² (0.04 m/s² in sess113, no clips).
FFT peaks: 82-93, 169-185, 230-246 Hz. Soft-mount the FC, balance the props, check bearings; use
the BMI088's 1.0 as the target. Items 3 and 6 wait on this.

## 3. EKF on the cleaner IMU (firmware; log first)

`EKF2_MULTI_IMU 3` already runs a second EKF on the BMI088, but the selector only switches when
the other instance's combined test ratio is 0.2 better (`EKF2_SEL_ERR_RED`). In sess113 at 121.9 s
the ICM EKF hit 1.0 against 0.63 before it switched. PX4 cannot use one IMU for the rate loop
(ICM, 8 kHz, low delay) and another for the EKF. Next: log `estimator_local_position` for both
instances, compare each to the rangefinder, and only then patch `EKF2Selector.cpp` to prefer the
BMI088 instance.

## 4. SD logging eats CPU and blocks EKF replay (firmware)

SPI1 (SD card) has no DMA in `boards/holybro/kakuteh7/nuttx-config/include/board_dma_map.h` (only
SPI4 and USART2 do). `log_writer_file` takes 18-34 % in the CPU snapshots; flight load is 60 %
median, 67.5 % max, before the Jetson's uXRCE-DDS link is added. The logs also hold
`sensor_combined` / `ekf2_timestamps` at only 124 Hz (cause not confirmed), and EKF replay needs
every sample. Fix: DMA streams for SPI1 on DMA2 (5 streams free) and `CONFIG_STM32H7_SPI1_DMA=y`,
bench-tested. Payoff: replay the EKF on the laptop (PX4's `replay` module) to tune flow and noise
parameters in minutes instead of one flight per change.

## 5. Motor and balance (hardware)

The CCW pair (PX4 motors 1, 2) runs 8 % harder than the CW pair (0.361 vs 0.334) with a constant
yaw torque of +0.0134, the same split ArduPilot showed on 2026-11-23 (~7 %). Look for twisted
motor mounts; swap props between positions to see if it follows. The rear pair runs 4 % harder:
move the battery forward. `THR_MDL_FAC 0` means no thrust linearisation; measure it rather than
guess.

## 6. Gyro filters and tune (after item 2)

Bidirectional DShot capture is in this PX4 tree (`stm32_common/dshot/dshot.c`); the BLHeli_S ESCs
need Bluejay. Check on the bench that `DSHOT_BIDIR_EN 1` gives RPM, then use the RPM notch instead
of the FFT notch, whose third peak (230-246 Hz) sits at `IMU_GYRO_FFT_MAX` 250 Hz. With cleaner
data, `IMU_GYRO_CUTOFF` 40 -> ~80 Hz cuts the gyro filter's phase lag at 10 Hz from 20.7 to
~10 deg, and `IMU_DGYRO_CUTOFF` 20 -> 30-40 Hz cuts the D-term filter's from 26.6 to 14-18 deg.
Then autotune (`MC_AT_EN`).

**T810-plate frame (motors at r ~280 mm instead of 212 mm), set on the FC 2026-11-26 17:59.** PX4
normalises the mixer, so the arm length only shows up in the physics: roll/pitch torque per command
x1.32, roll/pitch inertia x1.62 (estimated 0.0148 -> 0.0240 kg m²), yaw inertia x1.59 (0.031 ->
0.050 kg m²), yaw torque unchanged. Matching the old rate loop needs roll/pitch P/I/D x1.23 and yaw
x1.59; the body-inertia guess moves these to 1.13-1.30 and 1.45-1.7, so the low side was used:

| Param | Old frame | T810 frame |
|---|---|---|
| `MC_ROLLRATE_P` / `MC_PITCHRATE_P` | 0.15 | 0.18 |
| `MC_ROLLRATE_I` / `MC_PITCHRATE_I` | 0.20 | 0.24 |
| `MC_ROLLRATE_D` / `MC_PITCHRATE_D` | 0.003 | 0.0036 |
| `MC_YAWRATE_P` | 0.20 | 0.30 |
| `MC_YAWRATE_I` | 0.10 | 0.15 |

File `real/params/kakuteh7_px4_t810_frame.params`, verified after reboot; backup before it
`fc_backup/kakuteh7_px4_1170_20261126_1758.params`. Angle gains and filters unchanged. Not flown.
**Sim check (`t810_quad` vs `kakute_r212_quad`, journal 2026-11-26):** roll/pitch score the same as
the old frame with the old tune (lag 34-38 ms, gain 0.95, tilt rise 270 ms). Yaw on the T810 frame
with the old gains lags 250-320 ms at gain 0.63-0.72; the new gains give 220 ms / 0.82, the
reference 194 ms / 0.97. Tracking degrades from x1.5 of the new gains, so there is 1.5-2x margin.
First flight: short hover, then check the rate tracking and the gyro FFT for a fixed peak at the
arm mode (~88-91 Hz on 250 mm tubes, docs/frame-t810-quad.md), then autotune.

## 7. Small items

- **Throttle centre band and stick response (sess117).** The throttle does not centre, and it rested at
  0.14-0.30 for 49 % of POSCTL time, just outside `MAN_DEADZONE 0.14`, so PX4 climbed or sank
  0.02-0.03 m/s (0.6 / 1.5 m per flight). `MAN_DEADZONE` also deadens roll, pitch and yaw, so give the
  throttle alone a flat centre on the radio (curve, ~+-30 %) instead. Horizontal setpoints lag the
  stick 0.40-0.45 s (`MPC_JERK_MAX 4`, `MPC_ACC_HOR 1.5`) and coast 0.1-0.5 m after release; these
  were softened in F1 against a wobble that came from a 200 ms roll lag, now 20 ms.
  Sim A/B (journal 2026-11-26): `MPC_JERK_MAX 8` cuts the setpoint lag 0.49 -> 0.30 s, the worst coast
  0.40 -> 0.27 m and the pull-back by half, with HAGL unchanged; `MPC_ACC_HOR 2.0` on top is not worth it.
  Score real or sim logs with `real/laptop/px4_stick_response.py`. **Set on the FC 2026-11-26 17:38**
  (4 -> 8, `real/params/kakuteh7_px4_flight9_jerk.params`, verified after reboot; backup before it
  `fc_backup/kakuteh7_px4_1170_20261126_1737.params`). Not flown yet: watch for wobble when stopping.
- **Position hold against a push (2026-11-28).** The user's hand pulls in sess140/log101 came back in
  3.0-3.2 s, then ran 0.26-0.46 m past the lock point and crept back. The sim push test
  (`scripts/kakute_push_test.py`, scored by `real/laptop/px4_push_response.py`) traced the overshoot to
  the soft velocity loop (`MPC_XY_VEL_P_ACC` 1.2, set after Flight 1), not to integrator windup.
  `MPC_XY_VEL_P_ACC` 2.4 + `MPC_XY_P` 0.8 in the sim: pulled away 1.20 -> 0.59-0.62 m, back 1.8 ->
  1.0-1.1 s, overshoot 0.53 -> 0.12-0.13 m, hover jitter and stick feel unchanged, no ringing up to
  VEL_P 4.8. Prepared `real/params/kakuteh7_px4_xy_hold.params`; not applied, not flown (journal
  2026-11-28 "hand-pull A/B"; hover results and test card in item 8).
- **Flow rotation leak (2026-11-29, sim-tested, nothing changed).** The MTF-01P sends no gyro, so
  PX4 compensates with the FC gyro over [arrival - 20 ms, arrival] while the image is ~30 ms before
  arrival. On sess140 log101 that gap leaves ~0.03 rad/s of rotation in the flow (~0.04 m/s at
  1.26 m), 2-3 % of the flow's error. Patch `flow_fc_gyro_delay.patch` (`SENS_FLOW_GDLY 40`) or stock
  `EKF2_OF_GYR_SRC 1` removes it in the sim (EKF flow innovation 0.10 -> 0.04 rad/s), but velocity
  error (0.055-0.063 m/s once the scorer rotates truth into the EKF's heading), hold and HAGL did
  not change (22 runs, journal 2026-11-29 "flow leak" and "hover hold"). Not worth flashing.
- Rangefinder `signal_quality` is always -1; 7-42 steps > 0.10 m per flight.
- Thermal calibration is off (`TC_G_ENABLE 0`); the ICM runs at 47-55 °C. The post-flight `Gyro 0
  inconsistent` warning in sess113 came 0.4 s after the automatic offset save, at 0.062 rad/s
  against a 0.25 rad/s limit.

## 8. Hands-off hover hold (2026-11-29; xy_hold.params applied 16:20, flown sess142)

What limits the POSCTL hover with the sticks centred, ranked by evidence (sess139 / sess140 logs, EKF only;
sim with truth; journal 2026-11-29 "hover hold"). Score any log with `real/laptop/px4_hover_hold.py`.

1. **The stop after each stick release.** PX4 locks the position when its braking velocity setpoint
   reaches zero; with `MPC_XY_VEL_P_ACC` 1.2 the drone is still moving then (0.06-0.10 m/s, medians per
   log), runs 0.14-0.27 m past the lock point and crawls back for 5-10 s under `MPC_XY_P` 0.55. This was
   most of the 0.02-0.10 m rms "wander"; the steady hold after it is 0.044-0.070 m rms (EKF).
   **Fix: `real/params/kakuteh7_px4_xy_hold.params`** (`MPC_XY_VEL_P_ACC` 2.4, `MPC_XY_P` 0.8). Sim on
   real-like flow: lock speed after a 0.6 m/s flick 0.055 -> 0.025 m/s (medians), true distance past the
   lock 0.11 -> 0.09 m, pulls 1.20-1.26 -> 0.59-0.60 m away with 0.48-0.49 -> 0.13 m overshoot, hold tilt
   std 0.15-0.23 -> 0.24-0.42 deg. The sim's stop is milder than the real one, so expect more on the drone.
2. **Yawing moves the drone without the EKF noticing.** The flow reads 0.05-0.23 rad/s of bias while the
   drone yaws at 0.5-2 rad/s, its sign following the yaw direction; no lever arm or mount tilt fits it, so
   no EKF parameter removes it. Sim: each 1 s full-stick yaw (90 deg/s) left a 0.06-0.25 m true position
   error; at 45 deg/s 0.01-0.12 m. **Fly the hold without yawing**, or optionally
   `real/params/kakuteh7_px4_yaw_slow.params` (`MPC_MAN_Y_MAX` 90 -> 45; slower turns).
3. **Flow resolution is the floor.** The MTF-01P flow comes in steps of 0.096 rad/s per 20 ms sample
   (0.115 m/s at 1.2 m) and the hover noise is about one step (robust sigma 0.09 rad/s; bursts to
   1-4 rad/s). That walks the true position ~0.06 m in 15 s and ~0.12 m in 60 s at 1.2 m, less when
   lower; below ~0.5 m the flow breaks down (bursts to +-4 rad/s). Sim with real-like flow: true steady
   hold 0.074-0.103 m rms in every case. Changing `EKF2_OF_N_MIN/N_MAX` helped only on the clean sim
   flow (0.061-0.066 -> 0.038-0.042 m), not on real-like flow (inside the spread): left as is.
4. Not limiting: flow quality at the hover spot, trim (steady accel setpoint within +-0.06 m/s2 on
   sess140), accel bias, height (vz within 0.05 m/s, z std <= 0.065 m in holds), flow leak, `EKF2_OF_DELAY`.

**Flown sess142 (2026-11-29 evening, journal "sess142"):** push 1.04 m away from a 4.26 m/s impulse
(sess140 1.26-1.49 m from 2.7-2.9 m/s), back in 2.1 s (3.0-3.2), 0.27 m past (0.26-0.46), settles in
9.6 s; velocity tracking error halved (vx 0.246 -> 0.125 m/s rms). Stop after a flick not improved:
lock speed 0.08-0.12 m/s, 0.14 m past (median), but now settles in 4.7-10 s. Weight drop of ~+14 % mass:
0.31 m sag, back in 5.2 s, xy < 0.05 m.

### Test card for the next flight (with xy_hold.params applied)

Props off: apply `kakuteh7_px4_xy_hold.params` after a backup (`fc_backup/`), check both values after
reboot. Fly over the usual textured floor at 1.0-1.3 m (not below 0.6 m), throttle centred, no yaw unless
the step says so. Mark the floor under the drone with tape at each "let go".

1. Take off, hover 10 s, then **let go for 30 s**. Watch for a fast (1-3 Hz) twitch: if any, land and
   revert (fc_backup of the flight before).
2. Four flicks, each **full stick for ~1 s then let go for 15 s**: forward, back, right, left. Look at how
   far it runs past where it stopped and how long it takes to sit still.
3. Two slow 90 deg yaws (half stick, ~2 s), letting go for 15 s after each; then two full-stick yaws.
   Watch whether it slides away after the yaw (item 2).
4. One hand pull (like sess140), let go, 15 s.
5. Last: **60 s hands-off**, then land.

After the flight, `python3 -W ignore real/laptop/px4_hover_hold.py <log> --events` and
`real/laptop/px4_push_response.py <log>`. Targets from the sim: lock speed <= 0.03 m/s after the full-stick
flicks (sess140: 0.06-0.10), past the lock point <= 0.10 m (sess140: 0.14-0.27), steady hold <= 0.05 m
EKF rms, hold tilt std < 0.5 deg, pull overshoot ~0.15 m (sess140: 0.26-0.46). Tape marks against the
drone's final spot give the only real truth: compare them after the 60 s hold.

## 9. Height hold against a weight (2026-11-29; z_hold.params applied 18:20, not flown)

sess142/log100: a heavy object put on the hovering drone (+16.5 % thrust) made it sink 0.37 m, back within
0.05 m in 4.0 s, then 0.20 m high; the hover thrust estimator took 23 s. Sim weight test (docs/sim.md
weight drop, 2 runs per case) says the soft height loop (`MPC_Z_VEL_P_ACC` 2.5, `I` 1.5, `MPC_Z_P` 1.0) is the
cause. **`real/params/kakuteh7_px4_z_hold.params`** (P 4.0, I 3.0, `MPC_Z_P` 1.5): sag 0.42-0.44 -> 0.21-0.22 m
at +14.5 % and 0.84-0.85 -> 0.43-0.44 m at +30 %, back 3.5 -> 2.0 s. Faster hover thrust learning
(`HTE_HT_NOISE` 0.01: 23 -> 9-13 s) does not change the sag. Risk not in the sim: rangefinder glints at the
1.5 m ceiling (Flight 3 bounced at 0.79 Hz with P 4.0 and `EKF2_RNG_NOISE` 0.05; 0.15 now). First flight:
20 s hands-off at 1.0-1.2 m, watch for a slow up-down bounce, then a weight drop and one pass near the ceiling.

## Log-analysis trap

`estimator_event_flags` is re-published every 1.0 s with the last flags still set. Counting its
`reset_*` fields gives 38-146 fake resets per flight; the real count (`information_event_changes`,
or the `*_reset_counter` fields of `vehicle_local_position`) was 1-4.

## 10. Dec 14–15 PX4 v1.18 + MicoAir 70A AM32 findings (2026-12-16; proposed files, not applied)

Full forensics in [journal/2026-12_kakute-h7-px4.md](journal/2026-12_kakute-h7-px4.md) (2026-12-16) and
[journal/2026-12_sensor-fusion.md](journal/2026-12_sensor-fusion.md) (2026-12-16); run
`python3 real/laptop/flight_report.py <log.ulg> --console <console.jsonl>` after every flight.

- **FC CPU load (`72.2 %` med / `75.3 %` p95 / `79.1 %` max in `log13`, vs `59.9–60.2 %` med in `log0`/`sess229`)**:
  `IMU_GYRO_DNF_EN = 3` (ESC RPM + FFT) ran `IMU_GYRO_FFT_EN = 1` alongside active BDShot RPM telemetry.
  Prepared `real/params/proposed/kakuteh7_px4_v118_dec15_opt.params` (`IMU_GYRO_DNF_EN 1`, `IMU_GYRO_FFT_EN 0`);
  pending PX4 v1.18 SITL check before applying to the FC.
- **AM32 v2.22 EDT "111 C" reading (`log13`)**: confirmed as **AM32 Issue #376** (`AT32F421` ADC/VREF drift: `ESC_V`
  rose to `19.75–21.00 V` = `1.34–1.44x` FC `14.66 V` while raw `ESC_T` hit `97–111 C`, `corr = 0.77–0.86`), not
  MOSFET overheating. Live DDS ESC monitoring requires `real/firmware/px4_kakuteh7/uxrce_esc_status_v1.18.0.patch`
  (adds `/fmu/out/esc_status` at `rate_limit: 2.`, checked with `git apply --check`; not compiled/flashed yet).
  Console and `pos_supervisor.py` cross-check `esc_voltage` against `battery_status.voltage_v` so drifted readings
  never trigger false red alarms.
- **Current scale & filter (`BAT1_A_PER_V`, `BAT1_I_FILT`)**: calibrated on `2026-12-16` (`log17`: `BAT1_A_PER_V = 84.0`,
  `BAT_V_OFFS_CURR = 0.100`, `BAT1_CAPACITY = 3300` -> `current_average_a = 20.47 A` med, `1,468–1,486 mAh` in `262–266 s`),
  but `BAT1_I_FILT = 0.0` left raw `current_a` swinging `-2.67..+58.00 A` (`std 12.75 A`). Added `BAT1_I_FILT 0.5` (`100 Hz`
  ADC `AlphaFilter`, `< 0.05 %` bias) to `kakuteh7_px4_v118_dec15_opt.params` and `1.0 s` EMA `current_filt_a` in
  `pos_supervisor.py` / `flight_console.py`. Console always shows `V/cell` directly (`3.70` warn / `3.60 V/cell` fail armed).
- **AM32 patched ESCs verified in real flight (`log17`, 2026-12-16)**: `0` PX4 thermal warnings (vs `38` in `log13`), clean
  uniform `+41..+44 C` rise (`max 75–89 C`), `0.00 V / 0.0 A`, `dErr_air = [0, 0, 2, 0]`.
- **Not verified yet on physical hardware**: `kakuteh7_px4_v118_dec15_opt.params` (`IMU_GYRO_DNF_EN=1`, `IMU_GYRO_FFT_EN=0`,
  `BAT1_I_FILT=0.5`), `uxrce_esc_status_v1.18.0.patch`, and live Jetson Nano flight with `_SelfMapWorker` / updated console.
