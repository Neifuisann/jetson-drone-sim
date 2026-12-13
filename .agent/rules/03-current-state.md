# Current state and open items (as of 2026-11-24)

Snapshot from Claude Code's notes. Facts drift: verify a file, flag or parameter still exists
before relying on it, and prefer the topic docs in `docs/` when they disagree.

## Flight controller in use: Kakute H7 (since 2026-11-23) — docs/kakute-h7.md, real/firmware/px4_kakuteh7/README.md

Updated 2026-12-13; the rest of this file is still the 2026-11-24 snapshot.
- Holybro Kakute H7 v1.5 on the T810 quad. ArduCopter 4.7.3 until 2026-11-25, PX4 v1.17.0 until 2026-12-08,
  **PX4 v1.18.0 + our port patches since 2026-12-08** (ArduPilot bootloader kept). USB
  `usb-Holybro_PX4_KakuteH7_0-if00`. Params: small files in `real/params/kakuteh7_px4_*.params`, applied with
  `real/laptop/px4_params.py`; backups in `real/params/fc_backup/`.
- Ports: PB04 flow + rangefinder on USART6 (own `pb04` driver), ELRS on UART4, GPS on TEL3, uXRCE-DDS to the
  Jetson on TEL1 (921600, USB-TTL). Bluejay 0.21.0 ESCs on one-way DShot300; 3-motor FTC off (`FT_3MOT_EN 0`).
- The Jetson feeds VIO / lidar / belly-camera velocity into EKF2 as external vision (`vio_bench.sh --to-fc`,
  docs/vio-px4.md) and obstacles for collision prevention (docs/lidar-loc.md).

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
- Wi-Fi radio RTL8812EU: since 2026-12-09 the Jetson's own 5 GHz AP `DroneJetson5G` at 10.43.0.1 by default;
  wfb-ng (tunnel IP 10.5.0.2) only after `sudo bash ~/drone_ws/scripts/wifi_mode.sh wfb` (it ran from boot
  2026-11-21 to 2026-12-09).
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
