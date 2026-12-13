# PX4 drone: vibration fix and re-tune

The PX4 quad (MicoAir H743 V3DUAL, custom PX4 1.18 beta `v3b-handoff`); not the ArduPilot drone
([ardupilot-drone.md](ardupilot-drone.md)). Parameter files are in `real/params/`, logs in
`~/Documents/log_bay` (layout in [systems.md](systems.md)). Dated notes from Nov 12-15 2026.

Findings from the logs in `~/Documents/log_bay` (Nov 12-13, board MICOAIR_H743_V3DUAL), made with
`scripts/flight_summary.py`:

- Vibration is very high: IMU vibration metric 11-27 (healthy: below 10), raw gyro spread
  0.25-0.5 rad/s, accelerometer spread 6-10 m/s2. The peak is at prop-rotation frequency.
- The gyro low-pass was raised to 80 Hz (PX4 default 40) and no notch filter is on, so almost all
  of that vibration reaches the rate controller: rate errors are larger than the commanded rates.
- Motors 1 and 2 (one diagonal) run about 0.05-0.1 higher than 3 and 4 in every flight: a
  constant yaw torque from a twisted motor mount or mismatched props.
- The firmware (`v3b-handoff`, PX4 1.18 beta) has no gyro FFT module and no bidirectional DShot
  parameter, so a dynamic notch is not possible yet. It has the low-pass filter and two static
  notches (`IMU_GYRO_NF0_*`, `IMU_GYRO_NF1_*`).
- The true vibration frequency is not certain from these logs (the gyro is logged at ~200 Hz):
  the newer board shows 80-95 Hz, but an older flight with a wide throttle range behaves like a
  130-150 Hz peak folded back. Hence the raw-gyro log below before setting a notch.

## Step 1: hardware (before anything else)

1. Balance the props, replace any chipped or bent one. All four the same model and pitch.
2. Check every motor sits flat and is not twisted on its arm (fixes the motor 1+2 imbalance).
3. Soft-mount the flight controller (foam or gel pads); keep wires from pulling on it.
4. Tighten frame screws, check the arms do not flex.

## Step 2: load `real/params/vibration_pretune.params` and reboot

| Parameter | Old | New | Why |
|---|---|---|---|
| `IMU_GYRO_CUTOFF` | 80 | 40 | PX4 default. Cuts a 90 Hz peak by about 14 dB and a 130 Hz peak by about 20 dB, against about 4 and 9 dB at 80. Adds a little lag; the re-tune absorbs it. |
| `IMU_DGYRO_CUTOFF` | 20 | 20 | Unchanged, listed so the file is the full filter set. |
| `SDLOG_PROFILE` | 1 | 257 | Adds raw high-rate gyro (FIFO) to the log, so the real vibration frequency can be measured. Logs get larger (tens of MB per minute); set back to 1 after. |
| `MPC_THR_HOVER` | 0.50 | 0.43 | The measured hover thrust, so take-off and altitude hold start from the right value. |

### Sim check (Nov 15)

The sim was given prop vibration at the real drone's gyro level (`scripts/sim.sh x500_full
--vibration real`: one tone per motor at its rotation rate, 88 Hz in hover), then flew a 1.5 m
hover from a fresh start each time, on the sim's stock rate gains:

| Gyro low-pass | Hover passed | Gyro noise reaching the controller | Motor command jitter |
|---|---|---|---|
| 40 Hz (new) | 4 of 5 (one flipped at take-off) | 0.07-0.09 rad/s | 0.03 |
| 80 Hz (old) | 0 of 5 (lost height, or lost control) | 0.42-3.6 rad/s | 0.19-0.49 |

At 80 Hz the sim shows the same filtered gyro noise as the real drone's logs (0.25-0.56 rad/s).
With normal-sized gains that is not flyable; the real drone only copes because its autotune
pulled the gains down (roll rate P 0.027), which is likely why those gains are so low and uneven.

Two conclusions for the real drone:
- The 40 Hz filter cuts the noise reaching the motors by about 7x. Load it.
- It is not enough on its own at today's vibration level (one flip in five, and position hold
  drifted 0.4-0.9 m against 0.07 m without vibration). Do the hardware step first.

Limits of the sim check: the sim IMU runs at 250 Hz (real: kHz), so it cannot show a tone above
125 Hz properly, and its accelerometer vibration is set lower than real because at 250 Hz it
folds into a slow wobble that upsets the height estimate far more than on the real drone.

## Step 3: one test flight, then measure

Hover 60 s in Position mode at 1-2 m, a few gentle climbs and descents (changing throttle makes the
vibration frequency move, which identifies it). Copy the log off the SD card, then:

```bash
python3 scripts/flight_summary.py <path to the new .ulg>
```

Send me the log path: the raw gyro gives the true peak, and from it the static notch
(`IMU_GYRO_NF0_FRQ` / `IMU_GYRO_NF0_BW`) can be set.

Target before re-tuning: vibration metric below 10, motors within 0.03 of each other.

### Result of that flight (log sess014, Nov 15; copy in `~/Documents/log_bay/3/log/sess014/`)

107 s in the air, flow + rangefinder module now 10 cm behind the centre (`EKF2_OF_POS_X` and
`EKF2_RNG_POS_X` = -0.10). Hover thrust has gone up to 0.53 (was 0.43): the drone is heavier.

- **Rangefinder: fine.** Fused all flight, innovations under 0.1 m, reads 0.19 m on the ground.
  What looked odd was the barometer, below.
- **Barometer: drifts badly.** Pressure fell 1340 Pa during the flight (looks like 110 m of
  climb): about 5 hPa within seconds of take-off, then another 10 hPa over two minutes, and it did
  not come back after landing. Every log so far shows 4-15 hPa per flight, on both boards, so it
  is the mounting (airflow / temperature), not one bad chip. Because the baro is fused, it pulled
  the height estimate 0.27 m away from the rangefinder and tripped EKF instance 0's "bad vertical
  accel" check (7.4 s), which made PX4 switch to instance 1 (the noisier IMU).
- **Vibration peaks, from the raw 8.4 kHz gyro:** 100-130 Hz (motor rotation, all three axes)
  and 190-245 Hz (twice rotation, two humps at 204 and 229 Hz because motors 1+2 spin faster
  than 3+4). Raw level 0.19 rad/s roll/pitch. The 40 Hz low-pass already cuts what reaches the
  controller to about 0.02 rad/s (it was 0.05-0.06 at the old 80 Hz).
- **Motors 1+2 run 0.13 above 3+4** (was 0.05-0.1): the yaw controller holds +0.06 torque all
  flight against it. Twisted motor mounts or mismatched props; worse than before.
- **Roll tracks poorly, but not because of vibration.** The roll rate error is as big as the
  roll rate command (0.31 rad/s RMS against 0.05 on pitch), and it is slow (about 1 Hz). The roll
  gains are very low (P 0.027, I 0.022 against pitch 0.099 / 0.109), from an autotune done while
  the vibration was bad. Step 4 fixes that.

### Height: rangefinder only (`real/params/height_rangefinder_only.params`)

| Parameter | Old | New | Why |
|---|---|---|---|
| `EKF2_BARO_CTRL` | 1 | 0 | Stop fusing the drifting baro. Height comes only from the rangefinder. |
| `EKF2_BARO_NOISE` | 3.5 | 15 | The least trust PX4 allows, in case baro fusion is turned back on. |
| `EKF2_HGT_REF` | 2 | 2 | Unchanged: the rangefinder is the height reference. |
| `EKF2_RNG_CTRL` | 2 | 2 | Unchanged: use the rangefinder at every height and speed. |
| `EKF2_MIN_RNG` | 0.01 | 0.19 | What it really reads on the ground; used if it gives no reading while landed. |

Sim check (`scripts/sim.sh x500_full --world indoor --baro real`, same Position-mode flight as
the real one): with the drift and the baro fused, the height estimate slid 0.06 m further from the
truth over the flight and PX4 reported "height estimate not stable" after landing. With
`EKF2_BARO_CTRL 0` it stayed flat, the same as a run with no drift at all.

Limits that come with it: with no baro there is no height source the rangefinder cannot see.
Stay below about 10 m (the MTF-01P's limit is 12 m), and over a floor it can read (very dark or
shiny floors can make it drop out). A short dropout is bridged by the IMU; a long one leaves the
height estimate unaided and drifting, and PX4 goes to its failsafe. Keep the RC in hand. The proper fix is in hardware: cover the
baro with open-cell foam and shield the flight controller from prop wash, then the baro can be
fused again as a backup.

### IMU: notch filters (`real/params/imu_notch.params`)

| Parameter | Old | New | Why |
|---|---|---|---|
| `IMU_GYRO_NF0_FRQ` / `_BW` | 0 / 20 | 115 / 40 | First notch over the rotation peak (95-135 Hz). |
| `IMU_GYRO_NF1_FRQ` / `_BW` | 0 / 20 | 215 / 60 | Second notch over the twice-rotation peak (185-245 Hz). |
| `IMU_GYRO_CUTOFF` | 40 | 40 | Unchanged. Raising it gives the noise back (checked: at 60 Hz the notches only break even). |
| `MPC_THR_HOVER` | 0.43 | 0.53 | The new measured hover thrust. |

Checks:
- PX4's own filter chain run over the real raw gyro: noise reaching the rate controller drops by
  about 45% on roll and yaw and 25% on pitch, for 2.5 degrees more lag at 10 Hz.
- Sim with the real vibration (`scripts/sim.sh x500_full --world indoor_1k --vibration sess014`:
  1 kHz IMU, tones at 109 and 218 Hz at the real gyro's level, baro fix on), four flights each:
  hover position wobble (true position) x/y/z 6 / 7.6 / 7.3 cm without the notches, 1.6 / 1.9 /
  0.6 cm with them, against 0.6 / 1.5 / 0.2 cm with no vibration at all. All eight flights passed.
  Without notches the sim's gyro noise at the controller matched the real-data number (0.015 /
  0.021 rad/s roll / pitch), so the sim vibration is a fair copy.

The notches are static: they fit the hover speed (motor command ~0.53). A much heavier or
lighter drone, or flying with a lot more throttle, moves the peaks; re-check from a new raw-gyro
log after any change of props, motors, battery or payload.

To load: `real/params/sess014_fix.params` holds both sets in one file (or load
`height_rangefinder_only.params` and `imu_notch.params` separately, any order). Reboot, then a
short hover to confirm before Step 4.

## Step 4: re-tune

Autotune (`MC_AT_EN` is already 1) in Altitude or Position mode, in calm air, with space around.
The current rate gains (roll P 0.027, pitch P 0.099) were tuned against the vibration; expect
autotune to land on higher, more even values once it is gone. Then set `SDLOG_PROFILE` back to 1.

## Later: firmware with a dynamic notch

When the firmware is rebuilt (for the DDS link to the Jetson: `real/firmware/README.md`), include the `gyro_fft` module and,
if the ESCs support it (BLHeli32/AM32/Bluejay), bidirectional DShot. Then `IMU_GYRO_DNF_EN`
follows the vibration as the motors speed up, which a static notch cannot.

## Baro off (2026-12-11)

The baro broke: `sensor_baro` is never published and arming failed (`health_error_flags 2`, absolute
pressure). Set `SYS_HAS_BARO 0` and `EKF2_BARO_CTRL 0` (`real/params/micoair743_px4_baro_off.params`;
backup before: `real/params/fc_backup/micoair743_px4_20261211_2105_pre_baro_off.params`). Height comes
from the rangefinder only (`EKF2_HGT_REF 2`, `EKF2_RNG_CTRL 2`, unchanged). After the reboot:
`health_error_flags 0`, arming allowed in Manual/Stabilized/Altitude/Position, `z_valid` and
`dist_bottom_valid` true (`0.178 m` on the bench). Modes that need GPS (Mission, Hold, RTL) stay blocked.
No height backup: if the rangefinder drops out (beyond `12 m`, or a bad surface), height is lost.
Put `SYS_HAS_BARO 1` / `EKF2_BARO_CTRL 1` back once the baro is replaced.
