# PX4 v1.17.0 for the Kakute H7 v1.5 (on the board since 2026-11-25)

The `PX4-Autopilot/` tree is git-ignored, so this folder is the only copy of our changes.

- `kakuteh7_v1.17.0_d6f12ad.patch`: the 12 changed files against stock PX4 `v1.17.0` (`d6f12ad`).
  Board config trimmed to fit the ArduPilot bootloader's 1,703,936 B cap, external BMI088 on I2C1
  (`-R 6`), BMI088 I2C driver fixed to 400 Hz ODR, rangefinder ceiling `GF_MAX_VER_DIST`
  (1.50 m soft / 1.75 m hard) in ALTCTL/POSCTL, SmoothVel keeps the `MPC_ALT_MODE 1` ground lock,
  filtered IMU topics over uXRCE-DDS. Why each change: `docs/kakute-h7.md`, `docs/kakute-h7-handoff.md`.
- `px4_v1.17.0_d6f12ad_kakuteh7_20261125_2025.px4`: the build flashed after Flight 5
  (`.bin` 1,597,020 B, 87 % of flash). Flown 2026-11-25 as sess113 and sess114.
- `ekf2_of_terr.patch` (2026-11-26, on top of the patch above; **built, not flashed**): new
  parameter `EKF2_OF_TERR`. `1` = PX4 stock (optical flow also corrects the terrain estimate);
  `0` = while the rangefinder fuses terrain, flow is fused as velocity only (it corrects neither
  terrain nor height). Default 1, so flashing it changes nothing until the parameter is set.
  Image with both patches: 1,597,708 B (87.07 %). The first version (only the terrain gain
  zeroed) let flow move the height instead and stopped one sim take-off; do not use it. Sim
  results: `docs/journal/2026-11_kakute-h7-px4.md`.

Rebuild and flash (from the repo root, in a shell without ROS sourced):

```bash
git -C PX4-Autopilot checkout v1.17.0 && git -C PX4-Autopilot apply ../real/firmware/px4_kakuteh7/kakuteh7_v1.17.0_d6f12ad.patch ../real/firmware/px4_kakuteh7/ekf2_of_terr.patch
make -C PX4-Autopilot holybro_kakuteh7_default
python3 PX4-Autopilot/Tools/px_uploader.py --port /dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00 \
  PX4-Autopilot/build/holybro_kakuteh7_default/holybro_kakuteh7_default.px4
```

After any QGC IMU calibration, check `CAL_ACC0/GYRO0_PRIO 75` and `CAL_ACC1/GYRO1_PRIO 50`.
