# Gotchas (things that already cost time)

Grouped by where they bite. Each was hit at least once in this project.

## Shell, SSH, processes

- **`pkill -f <pattern>` kills your own shell** when the pattern is also in your command line (the
  Bash tool's `bash -c`, or `ssh host 'pkill -f ...'`). Use a bracket pattern
  (`pgrep -f "[r]ecord_loop.sh" | xargs -r kill`) or anchor it (`pkill -f "^/usr/bin/python3.6 -u ..."`).
  The bracket trick does not protect other processes whose command line contains the name: the VIO
  container's `docker run` carries vio_bench.sh's whole inline script, so `pgrep -f "[b]ench_ctl.py"` or
  `"[o]bstacle_px4.py"` on the Jetson also hits it and stops VIO (2026-12-03, twice). Kill a service by
  `systemctl show -p MainPID --value <unit>`, a node by its exact PID. Inside the container too:
  `docker exec drone-ros-vio pgrep -f "[o]ffboard_node.py"` returns PID 1 (docker-init, whose arguments are that
  script) and its bash shells; killing them stopped the container (2026-12-19, vio-autostart restarted it in ~10 s).
  There use `pgrep -f "^python3 /scripts/offboard_node"`.
- **sudo needs a password** on the laptop, Jetson and Pi: hand the user a one-line command.
- Jetson 18.04: `setsid -f` silently does nothing; use `(setsid sh -c "..." </dev/null >/dev/null 2>&1 &)`.
- `timeout ... ros2 bag record` started from `ssh -t` stops on SIGTTIN and writes nothing: give it
  `< /dev/null`.
- Over `ssh -t` in the app's terminal panel, Enter may not end a `read`/`nmcli --ask` prompt:
  `stty sane icrnl` first.
- `neifui-desktop.local` resolves to the USB cable's 192.168.55.1 while the cable is in: for
  anything that must survive unplugging, use the Jetson's Wi-Fi IP with
  `-o HostKeyAlias=neifui-desktop.local` (see [systems.md](systems.md)).
- Files the containers write in `~/drone_ws/data` are root-owned: the user deletes them (sudo).
- Recording folder names (`rec_YYYYMMDD_HHMMSS`) are UTC (container clock); the Jetson's `date`
  prints local time (UTC+7).
- **The Jetson has no clock battery: it boots with an old date** (2026-12-09 17:36 until `install_clock.sh` has run, then the last set
  time). The console sets it on every connect since 2026-12-23. Files of older boots share names and
  times: match a file to a flight by its contents, and the lidar map by the `auto-map matched` line in `vio_live.log`.

## Jetson / ROS 2 / camera

- **Never record open-ended next to live OpenVINS**: 5 GB in 10 min stalled the Jetson. Always
  `vio_bench.sh --record <seconds>`.
- **Only one process can own the D430.** Live VIO, recording, `realsense_ir_check.py` and the boot
  depth supervisor exclude each other. After the supervisor the camera needs a hardware reset.
- Cyclone DDS binds to one interface at start: use `ROS_LOCALHOST_ONLY=1` for single-container
  setups, or pulling the USB cable starves every topic.
- **Depth lost between nodes = kernel UDP buffer cap.** `sysctl net.core.rmem_max` must be 8388608
  (docs/jetson.md "Software"); at the stock 212992, `obstacle_px4` got 0-4.5 Hz of the 15 Hz depth (2026-12-12).
- Copy recordings over the USB cable (~36 MB/s); Wi-Fi is capped (~7 MB/s through the hotspot).
- **Restart bench_ctl with `pgrep -f '^/usr/bin/python3 -u .*bench_ctl.py'`**, not `pgrep -f bench_ctl.py`: the
  `drone-ros-vio` `docker run` command line contains that name too, so the loose pattern also kills VIO
  (vio_autostart brought it back in ~10 s, 2026-12-09).
- **Close GNOME Settings before flying on Wi-Fi.** Its Wi-Fi page makes the laptop scan all channels every 15 s
  for 8 s, which took ping to the Jetson's AP from 1.25 ms avg to 38 ms avg / 182 ms max (2026-12-09).
- `/dev/ttyTHS1` comes up 7-bit after boot: `stty -F /dev/ttyTHS1 115200 cs8 raw` before raw reads.
- **wfb-ng parses `-p` (radio port) and `-i` (link id) with `atoi`**: `-p 0x20` silently becomes 0.
  Use decimal, and give `wfb_rx` the same `-i` as `wfb_tx` or its capture filter drops every frame
  (both cost the first wfb test, 2026-11-21).
- **Setting the Jetson's clock while VIO runs resets OpenVINS** (stamps jump; "VIO RESET: speed 69586
  m/s", D430 "split"/"stalls" counts): use `real/laptop/field_start.sh --clock`, which restarts VIO, and keep the drone still.
- **A GUI started from a desktop-icon terminal dies when that terminal closes**: GNOME kills everything
  left in the terminal's systemd scope, `setsid` or not. Start it with `systemd-run --user --scope`
  (`field_start.sh` does).
- **A user's files in `/dev/shm` vanish when their last SSH session ends** (logind `RemoveIPC=yes`): the VIO
  stop flag did, and autostart restarted a stopped VIO (2026-12-08). Root-owned files survive; flags go in `/run/lock`.
- **After a firmware flash, the Jetson's px4_msgs must match it** (`real/jetson/px4_msgs_update.sh <tree>`): a
  changed message fails to deserialize ("rmw_serialize: invalid data size"), which killed pos_supervisor.py
  ~45 s after start on 2026-12-08 (v1.18 FC, release/1.17 image).
- **PX4's uXRCE client sends nothing until timesync converges** (500 replies < 10 ms): at boot a normal-priority
  agent took 46 s. `vio_bench.sh` runs it with `chrt -f 50` (6 s).
- **PX4 v1.18's clock sync falls 7-11 ms behind in the first 3-7 min** (one sample per second, filter gains 0.003). FC stamps then lie in the future on the
  Jetson. `/fmu_imu` is corrected by `ClockTrim` (2026-12-30, not flown), other FC topics are not until the FC has
  `timesync_gains_v1.18.0.patch` (built, not flashed; [journal](journal/2026-12-30_vio-first.md)).
- `kill -0 <pid>` of a root process fails for a normal user (EPERM): check with `ps -p`.
- OpenVINS publishes **no pose while the bench is still** (its zero-velocity update): "no poses" right
  after init is normal; they start when the bench moves.
- Camera-IMU time shift: 14.8 ms for recordings with `/camera/infra1/exposure` (mid-exposure stamps,
  2026-11-21 on), 14.8 ms - E/2 for older ones (end-of-exposure stamps). Mixing them up is a 1.5-6 ms error.
- OpenVINS `track_frequency` must be above the camera rate: it drops frames stamped less than
  1/track_frequency apart, and the D430's 66.59 ms period is under 1/15 s, so 15.0 ran VIO at 7.5 Hz.
  Use 16.0 for 15 fps.
- **Never enable OpenVINS `histogram_method: "CLAHE"` on top of `rs_ir_pub.py --tone-map`**: double
  contrast on `gain = 248` frames inflated `FAST(10)` 20.3x (`201 -> 4,084` corners/frame in `log85` /
  `rec_20261204_131232`), pushing Nano lag to `1.55 s` (`vio_bench.sh` now sets `"NONE"` automatically).
- **Never write real-time flight state files synchronously to `/data/` (SD card) inside ROS callbacks**:
  Linux dirty-page writeback (`~37.4 s` period during bag recording) blocked `obstacle_px4.py`'s
  `write_state` for up to `2.05 s` (`57` gaps `> 1 s` in `log85`). Put live state JSONs in `/dev/shm/`.
- **A decimating callback does not save rclpy's cost**: the executor spends 1.82 ms of Nano CPU per message
  before an early `return` (2026-12-12). For topics above ~10 Hz that a node only samples, use
  `px4_cdr.PolledSubs` (see [jetson.md](jetson.md#cpu-budget-with-the-flight-stack-running)).
- **Inside `drone-ros-vio` the PIDs differ from the host's**: `docker exec drone-ros-vio kill <host pid>` says
  "No such process" and the old node keeps running. Take the PID from `docker exec drone-ros-vio pgrep -f
  "^python3 /scripts/<name>"`. A restarted `pos_supervisor.py` that overlapped the old one found UDP 14670 busy and
  got no belly frames (it now retries the bind every 1 s).
- **Never mix lagged (`vio` `127-316 ms`) and zero-lag (`lidar`/`holdover`) `timestamp_sample` on `/fmu/in/vehicle_visual_odometry`**:
  switching `vio -> holdover` jumped `timestamp_sample` by `+444..+461 ms` (`> 2 * EV_MAX_INTERVAL = 400 ms` in
  PX4 `ev_control.cpp:102`), forcing `20` airborne `xy_reset_counter++` resets in `log86`. Always propagate to `now`
  and stamp uniformly (`pos_supervisor.py` now does at `10 Hz`).
- **PX4 v1.17 `EKF2_HGT_REF=0` freezes `baro_bias` during thermal drift (`-2.9 m` in `log86`), while `HGT_REF=2` needs `RNG_CTRL=2` (not `1`)**:
  under `--baro real` SITL (`+74.6 m` drift), `HGT_REF=0` drifted `-23.0 m` and aborted, `HGT_REF=2 + RNG_CTRL=1`
  triggered `9` z/vz resets on horizontal moves, and `HGT_REF=2 + RNG_CTRL=2 + BARO_CTRL=1` held `-0.03 m` with
  `0/0` resets (`real/params/kakuteh7_px4_rng_hgt_ref.params`).
- **No VIO while the drone has not moved since the VIO start is normal.** OpenVINS publishes no pose until its first full update
  (`VioManager::initialized()` needs `timelastupdate`), and at rest every frame takes the zero-velocity shortcut. On 2026-12-23 it stayed silent for over
  4 minutes on a still drone (3,979 zero-velocity frames, source `none`). A small movement, take-off included, starts it. Check `[ZUPT]: accepted` lines
  in `data/vio_live.log` to see that it is alive.
- **Replaying bags recorded by `bench_ctl.py` (`TOPICS` / `FLIGHT_TOPICS` include `/ov_msckf/poseimu`)**:
  always pass `--topics /fmu_imu /camera/infra1/image_rect_raw /camera/infra2/image_rect_raw` to
  `ros2 bag play` (`replay_laptop.sh` now does) so the recorded `/ov_msckf/poseimu` does not collide with
  the live replay node.
- OpenVINS yaml: **no colon inside a comment on a value line** (`key: false # note: x`). OpenCV's
  reader turned `zupt_only_at_beginning` into a map, OpenVINS printed "unable to parse all
  parameters" and segfaulted at every start: 0 live poses in rec_20261121_093636, _094947 and
  _101232 (170 in _092048, before the change reached the Jetson). Check with
  `python3 -c "import cv2; f=cv2.FileStorage('<yaml>',0); r=f.root(); print([k for k in r.keys() if r.getNode(k).type() in (5,6)])"` -> `[]`.

## OpenVINS / evaluation

- `save_total_state` / `filepath_est` work only as ROS parameters (`-p ...:=...`), not from the yaml.
- OpenVINS initialises from stillness: a recording that starts in motion initialises only when the
  bench stops (often at the very end). Check before replaying.
- Same config, same bag, different result (threads): compare on 2+ runs, ignore differences below
  the spread (~0.15 m on a 56 m loop).
- `est.txt` quaternion is JPL `q_GtoI` (x y z w); as a Hamilton xyzw quaternion it is R_ItoG.
- OpenCV 4.6 on the laptop segfaults in `cv2.aruco` with the AprilTag dictionary: detect AprilGrid
  corners with Kalibr's detector (`real/kalibr/export_corners.py`) instead.

## Kalibr

- Run tools as `kalibr.sh rosrun kalibr <tool>`: the bare names are not on PATH in this image.
- cam1's focal-length auto-init fails: pipe `printf '385\n385\n' |` into `kalibr_calibrate_cameras`.
- A dim target (25..44 grey) gives zero detections: `rec_to_kalibr.py --stretch`.
- A creased or curled print silently biases focal length and distortion (fx 403 instead of 394).

## Simulator (laptop)

- Do not build or start PX4 from a shell with ROS sourced (two Gazebo copies); `scripts/sim.sh`
  strips the ROS paths.
- Keep NumPy < 2 in `~/.local` (pinned `pandas<2.3`); NumPy 2 breaks ROS's `cv_bridge`.
- PX4 topics carry a version suffix (`/fmu/out/vehicle_status_v1`).
- Without `--no-gcs` PX4 will not arm unless QGroundControl is connected.
- **SITL (PX4 v1.17) never uses the belly velocity unless pos_supervisor gets `--sim-hagl-v118`** (`vio_px4_test.sh --belly-sim` passes it since 2026-12-30): v1.17 calls the height above
  ground invalid with `EKF2_HGT_REF 2`, the drone's v1.18 does not. Check `vel=belly` in `logs/vio_px4_<tag>_ev.log`.
- SITL needs `UXRCE_DDS_SYNCT 0` (set by the airframe) or FC-IMU stamps drift from the cameras'.

## Working with the user

- Hand-carried tests: one short spoken cue at a time (`real/laptop/record_loop.sh`), a taped mark
  agreed beforehand. Long written instructions and clock times failed three recordings.
- Messages are terse; if one is ambiguous mid-run ("retry, i make camera moved"), ask before
  stopping a recording.
- Laptop replays: check that no old OpenVINS node is still running (`pgrep -af "[r]un_subscribe_msckf"`)
  before comparing configs. Until 2026-11-21 `replay_laptop.sh` left the node alive after every replay;
  dozens piled up, loaded the CPU and made results scatter and diverge at random.
- **All four ESCs silent after a landing: unplug the battery, wait, plug it in again.** Arming is refused (`fd_motor_failure`, "ESC1 ESC2
  ESC3 ESC4 offline") and no switch clears it. The Kakute keeps its parameters in one 128 KB flash sector. PX4 saves them 0.3 s after
  disarm, and when the sector is full it erases it first. The FC then stands still for about 1 s (0.96 s without data and 0.85 s lost on the FC
  clock, measured against the Jetson, 2026-12-23), because part of the firmware is in the same flash bank. AM32 resets after 0.5 s without a
  signal, and by its source the bootloader stays when it finds the line high, as it is with BDShot. 4 of 26 landings from 2026-12-19 to
  12-23. Not in the air: PX4 holds the save back while armed. The FC log hides it, its clock stops too. The console says it aloud
  since 2026-12-23.
  A firmware fix is built, not flashed: `param_two_sectors_v1.18.0.patch` (real/firmware/px4_kakuteh7/README.md).
- **PX4 v1.18 on the Kakute's USB says nothing until it hears MAVLink** (2026-12-09): a listen-only pymavlink
  script gets no HEARTBEAT and no LOG_ENTRY. Send a HEARTBEAT first (`real/laptop/px4_params.py` and
  `preflight.py` do); then log download runs at ~240 KB/s.
