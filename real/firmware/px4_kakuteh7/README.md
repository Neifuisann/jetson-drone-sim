# PX4 for the Kakute H7 v1.5 (v1.18.0 on the board since 2026-12-08; v1.17.0 from 2026-11-25)

The `PX4-Autopilot/` tree is git-ignored, so this folder is the only copy of our changes.

## On the FC now: PX4 v1.18.0 port (since 2026-12-08)

- **Image flashed 2026-12-23 17:55** (first flown in flight #16 the same day): `px4_v1.18.0_kakuteh7_port12_crsf_rx_fix_only_gcc10_20261223.px4`
  (1,629,388 B, 88.79 %): the image of 2026-12-16 plus only `crsf_rx_overrun_v1.18.0.patch`. All 990 params were unchanged after it. `ver all` still shows
  the Dec 16 13:50:51 build time. No copy of the 2026-12-16 image itself exists: to go back, build without that patch, or flash the image below.
- **Image flashed 2026-12-12** (first flown in log142 the same day):
  `px4_v1.18.0_kakuteh7_port12_local_tko_3motfix_bdshotfd_ihdg_gcc10_20261211.px4` (1,627,268 B, 88.68 %),
  built with gcc 10 in the scratch tree `~/src/px4_v118_test` (stock `v1.18.0` `935addf1d6`). `ver all` still shows
  the 2026-12-08 17:43 build time (incremental build); `MPC_XY_I_HDG` existing is the check (docs/kakute-h7.md "Yaw in place").
  Before it, from 2026-12-08: `px4_v1.18.0_kakuteh7_port12_local_tko_gcc10_20261208.px4` (`ver_sw 0cda9a8`).
- **What the image holds, in order** (name parts in brackets):
  - `v1.18.0_port/0001-0012` (`port12`), apply with `git am`: the v1.17 patches below ported to v1.18
    (board trim, BMI088 I2C, ceiling, DDS filtered IMU, `range_max_invalid`, `usart3_tel3`, `pb04_bamu_driver` with
    the PB04 device IDs moved to `0xF3`/`0xF4`, `usart1_dma`, `ekf2_of_terr`, `flow_fc_gyro_delay`), the 3-motor FTC
    (0009-0010), `SYSTEMCMDS_BL_UPDATE` removed so the ArduPilot bootloader stays (0011), and PX4 main's `esc_4way` ESC
    passthrough (0012, host tool `v1.18.0_port/esc_4way.py`).
  - `v1.18.0_port/0013` (`local`, `git apply`): BMI088 start retried once at boot, serial DShot telemetry (`/dev/ttyS5`) not started, a unit-test fix.
  - `auto_takeoff_nogps_v1.18.0.patch` (`tko`): Takeoff and Hold without GPS (docs/auto-takeoff-land.md).
  - `v1.18.0_port/0014` (`3motfix`): 3-motor allocator change (`mixThreeMotor()`), runs only with `FT_3MOT_EN 1`.
  - `v1.18.0_port/0015` (`bdshotfd`): eRPM motor-failure fast path, runs only with `FT_3MOT_EN 1` and BDShot.
  - `mpc_xy_i_hdg_v1.18.0.patch` (`ihdg`): param `MPC_XY_I_HDG` (below).
  - `v1.18.0_port/kakuteh7_v1.18.0_full_3motor_port.patch`: one diff of 0001-0011 against stock v1.18.0 (71 files).
- **Settings on it**: `FT_3MOT_EN 0` since 2026-12-11 (`real/params/kakuteh7_px4_3motor_off.params`,
  docs/3motor-emergency-landing.md), one-way DShot300 (`PWM_MAIN_TIM0/1 -4`) since 2026-12-09 20:49
  (docs/kakute-h7.md "ESCs"), `MPC_XY_I_HDG 1`.
- Plan, port notes, flash budget and v1.18 param changes: `docs/px4-v1.18-migration.md`. After every flash, run
  `real/jetson/px4_msgs_update.sh ~/src/px4_v118_test` so the Jetson's px4_msgs match (docs/jetson.md).
- The SITL tree stays on v1.17.0 (`mpc_xy_i_hdg_v1.17.0_sitl.patch` is the same `MPC_XY_I_HDG` change for it).

## PX4 v1.17.0 patches (on the FC 2026-11-25 to 2026-12-08)

- `kakuteh7_v1.17.0_d6f12ad.patch`: the 12 changed files against stock PX4 `v1.17.0` (`d6f12ad`).
  Board config trimmed to fit the ArduPilot bootloader's 1,703,936 B cap, external BMI088 on I2C1
  (`-R 2` since the 2026-11-28 remount; was `-R 6`), BMI088 I2C driver fixed to 400 Hz ODR, rangefinder ceiling `GF_MAX_VER_DIST`
  (1.50 m soft / 1.75 m hard) in ALTCTL/POSCTL, SmoothVel keeps the `MPC_ALT_MODE 1` ground lock,
  filtered IMU topics over uXRCE-DDS. Why each change: `docs/kakute-h7.md`, `docs/journal/2026-11-25_kakute-h7-handoff.md`.
- `px4_v1.17.0_d6f12ad_kakuteh7_20261125_2025.px4`: the build flashed after Flight 5
  (`.bin` 1,597,020 B, 87 % of flash). Flown 2026-11-25 as sess113 and sess114.
- `ekf2_of_terr.patch` (2026-11-26, on top of the patch above; **built, not flashed**): new
  parameter `EKF2_OF_TERR`. `1` = PX4 stock (optical flow also corrects the terrain estimate);
  `0` = while the rangefinder fuses terrain, flow is fused as velocity only (it corrects neither
  terrain nor height). Default 1, so flashing it changes nothing until the parameter is set.
  Image with both patches: 1,597,708 B (87.07 %). The first version (only the terrain gain
  zeroed) let flow move the height instead and stopped one sim take-off; do not use it. Sim
  results: `docs/journal/2026-11_kakute-h7-px4.md`.
- `flow_fc_gyro_delay.patch` (2026-11-29, on top of both; **built, not flashed**): new parameter
  `SENS_FLOW_GDLY`. `-1` = PX4 stock (flow sensor's gyro, or the FC gyro over the flow window
  ending at arrival; the MTF-01P sends no gyro, so the latter). `>= 0` = FC gyro over the flow
  window centred that many ms before arrival, to match the image's lag (sim and sess140 log101:
  best at 35-40 ms). Gyro buffer 32 -> 128 samples. Image with all three patches: 1,598,636 B
  (87.12 %). In the sim it removed the rotation leak but did not improve the hold, and stock
  `EKF2_OF_GYR_SRC 1` does the same, so it is not needed (journal 2026-11-29 "flow leak").

- `range_max_invalid.patch` (2026-12-01, **flashed 2026-12-01** on top of the Kakute patch only):
  a MAVLink DISTANCE_SENSOR reading >= its max_distance gets signal_quality 0, so EKF2 ignores it.
  The PB04 reports "no laser return" as exactly 5.00 m = its max, which stock PX4 fuses as real
  height. Image `px4_v1.17.0_d6f12ad_kakuteh7_rngmax_20261201.px4` (`.bin` 1,597,036 B). Note: the
  image on the FC before it also had `ekf2_of_terr.patch` (param `EKF2_OF_TERR` existed, at 1 = stock);
  the new image does not, which changes nothing in flight.
- `usart3_tel3.patch` (2026-12-02, on top of the Kakute patch + `range_max_invalid.patch`; **built,
  not flashed**): USART3 (pads T3/R3) stops being the NuttX debug console and becomes a normal port,
  TELEM3 = `/dev/ttyS2`, so the GPS can stay on T3/R3 (`GPS_1_CONFIG 103`, params
  `real/params/kakuteh7_px4_gps_tel3.params`). Same setup as the MicoAir H743 and Cube Orange boards
  (`# CONFIG_DEV_CONSOLE is not set`). Lost: the boot log on T3/R3; the `nsh` shell over USB (QGC
  MAVLink Console) still works, and a board that does not boot can still be reflashed by DFU.
  Image `px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_20261202.px4` (`.bin` 1,596,796 B, 240 B smaller).
- `pb04_bamu_driver.patch` (2026-12-02, on top of `usart3_tel3.patch`; **built, not flashed**): new
  driver `pb04` (`src/drivers/optical_flow/pb04/`) reads the PB04 in its own BAMU protocol (18-byte
  frames, ~50 Hz) and publishes `sensor_optical_flow` + a downward `distance_sensor`, so the SD boot
  script that switched it to MAVLink is no longer needed. If no frame arrives for 1.5 s it sends
  `<Agreement:0>` every 2 s. New params `SENS_PB04_CFG` (port), `PB04_CONF_MIN` (-1 = off: dTOF
  confidence not used to reject). Range 5000 mm (no return) -> `signal_quality 0`, otherwise the
  confidence clamped to 1-100. Flow fields as the module's MAVLink PX4 mode (value / 1e6, quality
  0/245, no gyro), limits NaN so `SENS_FLOW_*` apply. Parser host test:
  `pb04_test/test_pb04_parser.cpp` (7 cases incl. the spec's example frame). Params
  `real/params/kakuteh7_px4_pb04_bamu.params`. Image with the TEL3 patch:
  `px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_20261202.px4` (`.bin` 1,600,496 B, 87.22 %).
- `pb04_bamu_driver.patch` **fix (2026-12-02 bench)**: the first image (`..._rngmax_tel3_pb04_20261202.px4`:
  do not flash it) opened `/dev/ttyS4` in `init()`, from the shell task that ran `pb04 start`, and
  used that fd in `Run()` on `wq:ttyS4`. NuttX fds belong to the task that opened them: `pb04 status`
  showed 0 frames and `<Agreement:0> sent 0` with the work item running at 246.7 Hz. Now only `Run()`
  opens the port. After the fix: 49.6 Hz frames (20.2 ms), 1 bad of 688, `<Agreement:0>` sent once
  (switched the module out of MAVLink mode), range 0.196 m on its legs, flow quality 245.
- `usart1_dma.patch` (2026-12-02, on top of all the above; **flashed 2026-12-02**): RX + TX DMA on
  USART1 (TEL1 = `/dev/ttyS0`, pads T1/R1), DMA2 streams as on Holybro's `kakuteh7dualimu`. TEL1 carries
  uXRCE-DDS to the Jetson at 921600 through a USB-TTL adapter (`real/params/kakuteh7_px4_uxrce_tel1.params`,
  docs/vio-px4.md); without DMA every byte is an interrupt on an FC that runs ~66 % busy while logging.
  DMA2 streams in use: SPI4 RX/TX, USART2 RX, USART1 RX/TX (5 of 8).
  Image with all five patches: `px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_20261202.px4`
  (`.bin` 1,601,288 B, 87.26 %).
- `3motor_ftc_v1.17.0_kakuteh7.patch` & `kakuteh7_v1.17.0_full_3motor_20261207.patch` (2026-12-07,
  **flashed 2026-12-07**): low-altitude 3-motor emergency spinning landing (`FT_3MOT_EN` + 28 tuning
  params, sensorless 3-axis roll/pitch/thrust CUSUM motor-failure detector, reduced-attitude FTC with
  `FT_3MOT_PTILT=14 deg` and gyroscopic feedforward, `CA_R0..3_SLEW` emergency bypass, EKF2 spin hardening,
  and `250 Hz` tilt-compensated PB04 proactive near-ground cutoff; see `docs/3motor-emergency-landing.md`).
  Built on top of the full Kakute H7 stack (Kakute base + `range_max_invalid` + `usart3_tel3` +
  `pb04_bamu_driver` with fd fix + `usart1_dma` + `ekf2_of_terr` + `flow_fc_gyro_delay`).
  Image: `px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_3mot_20261207.px4`
  (`.bin` `1,623,256 B`, `88.46 %` flash, `80,680 B` under the `1,703,936 B` ArduPilot bootloader cap;
  SHA-256 `c6b326e034c94c9c24de8bc5967d93d22680aabedcb4530ef5eed225c18d8852`).
- `tree_wip_backup_20261202b.patch`: the `PX4-Autopilot/` WIP saved before the 2026-12-02 DMA build (the
  same changes as below; the tree's untracked `src/drivers/optical_flow/pb04/` was saved separately and
  put back); restored byte-identical. The tree's `pb04` driver has the fd fix.
- `tree_wip_backup_20261202.patch` (`git diff --binary`, the 2026-12-01 WIP + `range_max_invalid`):
  `PX4-Autopilot/` working changes saved before the TEL3 clean build; restored, byte-identical.
  The tree now also has `pb04_bamu_driver.patch` applied (not `usart3_tel3.patch`).
- `tree_wip_backup_20261201.patch`: the `PX4-Autopilot/` working changes (sim, of_terr, gyro delay,
  MicoAir) saved before the clean build; already restored, kept as a second copy.

**On the FC from 2026-12-07 17:44 to the v1.18 flash on 2026-12-08 (the rollback image): full Kakute H7 stack + 3-motor emergency landing (`FT_3MOT_EN=1`)**
(image `px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_3mot_20261207.px4`, `Verify 100.0%`, `25.8 s`).
Pre-flash backup: `real/params/fc_backup/kakuteh7_px4_1170_20261207_1743.params` (`924/924` params).
Params applied after flash: `real/params/kakuteh7_px4_3motor_land.params` (`FT_3MOT_EN=1`, `EKF2_OF_TERR=0`,
`CA_R0..3_SLEW=0.08`) and `real/params/kakuteh7_px4_rng_hgt_ref.params` (`EKF2_HGT_REF 0 -> 2`).
Previously on FC (2026-12-02 12:50): `..._rngmax_tel3_pb04_u1dma_20261202.px4` (`1,601,288 B`). `/fs/microsd/etc/extras.txt` renamed to
`extras.txt.pb04_mavlink_mode` (it would switch the PB04 out of BAMU 3 s after boot).

Rebuild and flash (from the repo root, in a shell without ROS sourced). The ARM compiler is not on
PATH by default: `export PATH=$HOME/opt/gcc-arm-none-eabi-10-2020-q4-major/bin:$PATH`. Delete
`build/holybro_kakuteh7_default` after a NuttX `defconfig` change. The command below is the
2026-12-02 set (the of_terr and gyro-delay patches are not on the FC):

```bash
git -C PX4-Autopilot checkout v1.17.0 && git -C PX4-Autopilot apply ../real/firmware/px4_kakuteh7/kakuteh7_v1.17.0_d6f12ad.patch \
  ../real/firmware/px4_kakuteh7/range_max_invalid.patch ../real/firmware/px4_kakuteh7/usart3_tel3.patch \
  ../real/firmware/px4_kakuteh7/pb04_bamu_driver.patch ../real/firmware/px4_kakuteh7/usart1_dma.patch
make -C PX4-Autopilot holybro_kakuteh7_default
python3 PX4-Autopilot/Tools/px_uploader.py --port /dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00 \
  PX4-Autopilot/build/holybro_kakuteh7_default/holybro_kakuteh7_default.px4
```

- `mpc_xy_i_hdg_v1.18.0.patch` (2026-12-11, on top of the v1.18 port tree `~/src/px4_v118_test`; **flashed
  2026-12-12**, `MPC_XY_I_HDG 1`, flown from log142; `mpc_xy_i_hdg_v1.17.0_sitl.patch` is the same change for the v1.17 SITL tree): new param `MPC_XY_I_HDG`
  (0..1, default 0 = stock). The horizontal velocity integral (the hover trim) turns with the heading by this
  fraction, so a trim fixed to the airframe doesn't have to be re-learned in a yaw turn. SITL with GPS, 1 deg trim,
  60-90 deg/s: wander during the turn `0.23-0.26 -> 0.12-0.13 m`. Use 1 indoors, 0 in wind. Image
  `px4_v1.18.0_kakuteh7_port12_local_tko_3motfix_bdshotfd_ihdg_gcc10_20261211.px4` (1,627,268 B, 88.68 %).
  Journal 2026-12-11 "why the drone wanders when it yaws in place".
- `crsf_rx_overrun_v1.18.0.patch` (2026-12-23, on top of `crsf_telem_tof_v1.18.0.patch`; **on the FC since 2026-12-23**): `rc_input` reads up to 256 bytes
  per 4 ms cycle instead of 37, and the CRSF parser rejects a frame that holds another frame's header. Without it a 500 Hz ELRS link loses 30 % of
  the bytes and wrong channel values reach PX4 (docs/kakute-h7.md "Receiver bytes lost").
- `param_two_sectors_v1.18.0.patch` (2026-12-23; **built, not flashed**): parameters use flash sectors 15 and 14 (128 KB each) instead of 15 alone. The unused one is
  erased at boot, so a full sector continues in it after a landing without the 1 s erase that makes the ESCs drop out (docs/gotchas.md "All four ESCs silent").
  The old copy is retired only after the new one is complete. Image `px4_v1.18.0_kakuteh7_port12_crsf_rx_param2_gcc10_20261223.px4` (1,629,684 B, 95.64 % of the
  1,664 KB now left for the firmware) = the image on the FC plus only this; its build without the patch differs from the flashed one in the build dates only.
  - Test on the laptop: `param_flash_test/run.sh`, PX4's own flash code on emulated flash. Erases after boot in 200 boots with 6 saves each: 200 with one sector, 0 with two
    (none up to 7 saves per boot; 66 at 8). Power cut at every write of a boot that has to erase: parameters lost at 1,306 of 1,308 points with one sector, 0 of 1,317 with two.
  - **Going back to an older image loses all parameters if they are in sector 14 at that time.** Dump them before any flash and restore them after.
- `timesync_gains_v1.18.0.patch` (2026-12-30; **built, not flashed**): the clock filter of `uxrce_dds_client` uses final gains 0.05 / 0.01 instead of 0.003 / 0.003. It gets one sample per
  second; with the stock gains FC time falls 7-11 ms behind the Jetson in the first 3-7 min ([journal](../../../docs/journal/2026-12-30_vio-first.md)). MAVLink's clock filter keeps the stock gains.
  - Image to flash: `px4_v1.18.0_kakuteh7_port12_crsf_rx_timesync_gcc10_20261230.px4` (1,629,460 B, 72 B more) = the image on the FC plus only this. Without the patch the same tree
    gives the flashed image back: 1,629,388 B, 19 bytes differ, all of them build dates.
  - `..._crsf_rx_timesync_param2_gcc10_20261230.px4` (1,629,764 B) also holds `param_two_sectors_v1.18.0.patch`.
  - Test on the laptop: `timesync_test/run.sh`, PX4's own `Timesync.cpp` with simulated clocks, 7 cases x 40 runs of 20 min: worst error 13.1 ms with the stock gains, 1.97 ms with the new ones.
  - **Which telemetry is in it:** the FC runs the 10 Hz version (`crsf_telem_tof_10hz_v1.18.0.patch`, from commit `9a3473d`). `~/src/px4_v118_test` holds the 20 Hz one, never flown.
    For an image like the one on the FC: take `param_two_sectors`, `timesync_gains`, `crsf_rx_overrun` and `crsf_telem_tof` out (`git apply -R`), then apply the 10 Hz patch, `crsf_rx_overrun` and `timesync_gains`.
- `tko_xy_lock_v1.18.0.patch` (2026-12-14, on top of `mpc_xy_i_hdg_v1.18.0.patch`, i.e. the flashed `ihdg` tree;
  **built, not flashed**): new param `MPC_TKO_XY_LOCK` (bool, default 0 = stock). In the take-off climb below 1 m
  the horizontal trajectory stays at the lift-off point (zero velocity and acceleration) instead of re-seeding from
  the EKF velocity and pulling back at `MPC_JERK_AUTO`, which wobbled 6.9-9.0 deg in log146-148. SIH SITL at jerk 8:
  take-off tilt 8.3-11.2 -> 1.7-2.8 deg, climb as fast; Hold/Position/Land/vision-loss failsafe unchanged
  (docs/auto-takeoff-land.md section 9). gcc 13.2 cloud build of the same tree: 1,609,244 B `.bin`
  (cap 1,703,936 B, 94.4 % of it). Param file `real/params/kakuteh7_px4_v118_tko_xy_lock.params`.

Flashing through the Jetson (Kakute's USB-C in the Jetson; `real/jetson/sync.sh` puts pyserial in
`~/drone_ws/pylib` and `px_uploader.py` in `~/drone_ws/firmware`; 27.8 s, 2026-12-02):

```bash
rsync -a PX4-Autopilot/build/holybro_kakuteh7_default/holybro_kakuteh7_default.px4 jetson:drone_ws/firmware/
ssh jetson 'cd ~/drone_ws && PYTHONPATH=pylib python3.6 firmware/px_uploader.py --port "/dev/serial/by-id/usb-*Kakute*" firmware/holybro_kakuteh7_default.px4'
```

Params and the nsh shell from the laptop through the Jetson: start `python3.6 scripts/fc_tcp_relay.py` there
(detached), then `real/laptop/px4_params.py --port tcp:192.168.55.1:5760 dump|get|apply|shell|reboot`.

After any QGC IMU calibration, check `CAL_ACC0/GYRO0_PRIO 75` and `CAL_ACC1/GYRO1_PRIO 50`.
