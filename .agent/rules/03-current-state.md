# Current state and open items (as of 2026-11-24)

Snapshot from Claude Code's notes. Facts drift: verify a file, flag or parameter still exists
before relying on it, and prefer the topic docs in `docs/` when they disagree.

## Flight controller in use: Kakute H7 (since 2026-11-23) — docs/kakute-h7.md, skill .claude/skills/ap-fc-flash

- Holybro Kakute H7 v1.5, second-hand (seller said unstable under load). ArduCopter 4.7.3
  `d9c5097c` + `flow_mav_average_qualmin.patch`, built in the worktree `~/src/ardupilot-473`,
  apj in `real/firmware/ardupilot_kakuteh7/`. Param backups in `real/params/fc_backup/`
  (`real/params/ap_param_backup.py`).
- CPU load fine (16 % idle, 20 % stressed). BEC not measured (no 5 V sense): needs battery +
  meter test, props off.
- Wiring (2026-11-23 evening): ELRS receiver (CRSF) on SERIAL4 (PROTOCOL 23), MTF-01P flow on
  SERIAL6 (PROTOCOL 2), compass on I2C. FLOW_ORIENT_YAW 0 confirmed by tilt test.
- Switches: SB = ch6 flight mode (up Stabilize, mid AltHold, down Loiter); SD = ch8 motor e-stop.
- ESCs BLHeli_S on DShot300 (MOT_PWM_TYPE 5).
- Indoor safety file `real/params/kakuteh7_safety_indoor.param`: alt fence (user asked 0.9 m after
  1.8 m failed to fire), LOIT_SPEED_MS 1, ATC_ANGLE_MAX 20, action Land. **The fence did not
  fire at 2.29 m** because EKF height is baro (EK3_SRC1_POSZ 1); the fix needs EK3_SRC1_POSZ 2
  (+ RNGFND1_GNDCLR ~0.25). Ask before changing.
- Logging: lean bitmask applied (`real/params/kakuteh7_log_tune1.param`, 43 kB/s disarmed, 0 drops).
  SD card is slow (~81 kB/s); spare 4 GB card reformatted FAT32 "APLOG". Flight logs in
  `~/Documents/log_bay/kakute_20261123*/`. Check EKF altitude ~0 before arming (disarmed loop
  stalls once corrupted it to +8 m).
- Next planned: hover log -> notch filter -> autotune.
- FLOW_QUAL_MIN 15 set; not flown with it yet.

## VIO + flow + depth on the drone — docs/vio-flow-fusion.md

- Design: EKF3 ExtNav from VIO (`real/jetson/vio_mavlink.py`, ODOMETRY at 15 Hz) fused with flow
  (EK3_SRC_OPTIONS FuseAllVelocities), rangefinder height, depth -> OBSTACLE_DISTANCE
  (`depth_obstacle.py`). Launch `vio_bench.sh --to-fc`. Params `real/params/ap_vio_flow.param`.
- Not flown yet. Open before flight: drone-specific Kalibr + time shift (bench calib is for the
  Omnibus), VISO_DELAY_MS, props-off carry test, vibration. GUIDED needs an EKF origin set from
  the GCS (no GPS).

## Sims

- ArduPilot + Gazebo + real OpenVINS closed loop: `sim/ap/` (docs/sim-ap.md). Result: averaging
  flow before the EKF (FLOW_OPTIONS 2) helps; VIO + flow is 2-6x better than flow alone.
- Contest course (UAV 2026 Bang C): `sim/ap/p2p_test.py`, `sim/ap/course.py`
  (docs/competition-p2p.md). Forward D430 depth + lidar matched to the course + ArUco anchors +
  `--realign-after 1` passed 10/10. Contest pace: 3 deliveries in 276-286 s with `--task t6 --fast`.
  Without VIO 5/10 runs hit something. **Rule (2026-11-24): only the way OUT goes through the
  course; the way back is a straight flight** (default now; results before 2026-11-24 flew the
  course back). Real layout not published yet.
- RL navigation policy: `rl/` (training, Kaggle GPU), `real/jetson/rl_policy_np.py` + `rl_shadow.py`
  (docs/rl-policy.md). Shipped `rl-nav-t2`: 80 % of held-out layouts, 12/12 clean in SITL with the
  map-matched estimate. **Shadow mode only: sends nothing to an FC.** Not timed on the Jetson yet.
  Kaggle CLI: `~/.local/bin/kaggle` (never touch the token file).

## Bench / Jetson

- Bench FC: Omnibus F4 Pro (ArduPilot 4.8.0, MPU6000); accel calibration never done (bias
  -0.2 / -0.36 m/s^2), suspected cause of ~1.3 cm/m upward drift.
- D430: USB 2, 640x480 @ 15 fps, auto exposure (own controller in `rs_ir_pub.py`), mid-exposure
  stamps. The D430 IR has no IR-cut filter. USB 2 bus shared with the Wi-Fi radio + FC; it fails
  between ~37 and ~43 MB/s total.
- Wi-Fi radio RTL8812EU runs **wfb-ng from boot** (`wfb-link.service`), so the Jetson has no Wi-Fi
  client unless switched (`sudo bash ~/drone_ws/scripts/wifi_mode.sh wifi`). Tunnel IP 10.5.0.2.
  Belly camera service and `bench-ctl` (:8093) also start at boot (docs/wfb-field.md).
- Lidar YDLIDAR S2 Pro on `/dev/ttyTHS1` (comes up 7-bit: `stty -F /dev/ttyTHS1 115200 cs8 raw`),
  node `real/jetson/ydlidar_s2.py` (docs/lidar.md).
- Ruled out 2026-11-23: VINS-Fusion and ORB-SLAM3 relocalisation as VIO offload (`real/vins`,
  `real/orbslam3`). Don't re-propose without a new angle.

## Old hardware still referenced

- MicoAir743v2 (ArduPilot 4.8, no baro build, flashed over SWD with a WCH-Link + pyocd in
  `~/opt/pyocd-venv` after the USB bootloader stopped reading). SD card dead, baro dead.
- PX4 drone: logs in `~/Documents/log_bay`, summarise with `python3 scripts/flight_summary.py <ulg>`.
  High vibration (peaks ~100-130 and 190-245 Hz).
- Pi 5 camera: `real/camera/cam_stream.py`, service `drone-cam.service`, 120 fps capture,
  30 fps MJPEG on :8000.
