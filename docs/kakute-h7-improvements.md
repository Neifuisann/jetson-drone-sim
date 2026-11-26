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
- The MTF-01P timing (image ~30 ms behind its own gyro) is real but did not move the height in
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
- Rangefinder `signal_quality` is always -1; 7-42 steps > 0.10 m per flight.
- Thermal calibration is off (`TC_G_ENABLE 0`); the ICM runs at 47-55 °C. The post-flight `Gyro 0
  inconsistent` warning in sess113 came 0.4 s after the automatic offset save, at 0.062 rad/s
  against a 0.25 rad/s limit.

## Log-analysis trap

`estimator_event_flags` is re-published every 1.0 s with the last flags still set. Counting its
`reset_*` fields gives 38-146 fake resets per flight; the real count (`information_event_changes`,
or the `*_reset_counter` fields of `vehicle_local_position`) was 1-4.
