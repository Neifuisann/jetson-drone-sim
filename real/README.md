# Real drone: vibration fix and re-tune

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

## Step 2: load `params/vibration_pretune.params` and reboot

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

## Step 4: re-tune

Autotune (`MC_AT_EN` is already 1) in Altitude or Position mode, in calm air, with space around.
The current rate gains (roll P 0.027, pitch P 0.099) were tuned against the vibration; expect
autotune to land on higher, more even values once it is gone. Then set `SDLOG_PROFILE` back to 1.

## Later: firmware with a dynamic notch

When the firmware is rebuilt (see the main README, phase 2), include the `gyro_fft` module and,
if the ESCs support it (BLHeli32/AM32/Bluejay), bidirectional DShot. Then `IMU_GYRO_DNF_EN`
follows the vibration as the motors speed up, which a static notch cannot.
