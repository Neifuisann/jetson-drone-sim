# Gotchas (things that already cost time)

Grouped by where they bite. Each was hit at least once in this project.

## Shell, SSH, processes

- **`pkill -f <pattern>` kills your own shell** when the pattern is also in your command line (the
  Bash tool's `bash -c`, or `ssh host 'pkill -f ...'`). Use a bracket pattern
  (`pgrep -f "[r]ecord_loop.sh" | xargs -r kill`) or anchor it (`pkill -f "^/usr/bin/python3.6 -u ..."`).
  The bracket trick does not protect other processes whose command line contains the name: the VIO
  container's `docker run` carries vio_bench.sh's whole inline script, so `pgrep -f "[b]ench_ctl.py"` or
  `"[o]bstacle_px4.py"` on the Jetson also hits it and stops VIO (2026-12-03, twice). Kill a service by
  `systemctl show -p MainPID --value <unit>`, a node by its exact PID.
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

## Jetson / ROS 2 / camera

- **Never record open-ended next to live OpenVINS**: 5 GB in 10 min stalled the Jetson. Always
  `vio_bench.sh --record <seconds>`.
- **Only one process can own the D430.** Live VIO, recording, `realsense_ir_check.py` and the boot
  depth supervisor exclude each other. After the supervisor the camera needs a hardware reset.
- Cyclone DDS binds to one interface at start: use `ROS_LOCALHOST_ONLY=1` for single-container
  setups, or pulling the USB cable starves every topic.
- Copy recordings over the USB cable (~36 MB/s); Wi-Fi is capped (~7 MB/s through the hotspot).
- `/dev/ttyTHS1` comes up 7-bit after boot: `stty -F /dev/ttyTHS1 115200 cs8 raw` before raw reads.
- **wfb-ng parses `-p` (radio port) and `-i` (link id) with `atoi`**: `-p 0x20` silently becomes 0.
  Use decimal, and give `wfb_rx` the same `-i` as `wfb_tx` or its capture filter drops every frame
  (both cost the first wfb test, 2026-11-21).
- **Setting the Jetson's clock while VIO runs resets OpenVINS** (stamps jump; "VIO RESET: speed 69586
  m/s", D430 "split"/"stalls" counts): set it before Apply.
- **A GUI started from a desktop-icon terminal dies when that terminal closes**: GNOME kills everything
  left in the terminal's systemd scope, `setsid` or not. Start it with `systemd-run --user --scope`
  (`field_start.sh` does).
- `kill -0 <pid>` of a root process fails for a normal user (EPERM): check with `ps -p`.
- OpenVINS publishes **no pose while the bench is still** (its zero-velocity update): "no poses" right
  after init is normal; they start when the bench moves.
- Camera-IMU time shift: 14.8 ms for recordings with `/camera/infra1/exposure` (mid-exposure stamps,
  2026-11-21 on), 14.8 ms - E/2 for older ones (end-of-exposure stamps). Mixing them up is a 1.5-6 ms error.
- OpenVINS `track_frequency` must be above the camera rate: it drops frames stamped less than
  1/track_frequency apart, and the D430's 66.59 ms period is under 1/15 s, so 15.0 ran VIO at 7.5 Hz.
  Use 16.0 for 15 fps.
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
- SITL needs `UXRCE_DDS_SYNCT 0` (set by the airframe) or FC-IMU stamps drift from the cameras'.

## Working with the user

- Hand-carried tests: one short spoken cue at a time (`real/laptop/record_loop.sh`), a taped mark
  agreed beforehand. Long written instructions and clock times failed three recordings.
- Messages are terse; if one is ambiguous mid-run ("retry, i make camera moved"), ask before
  stopping a recording.
- Laptop replays: check that no old OpenVINS node is still running (`pgrep -af "[r]un_subscribe_msckf"`)
  before comparing configs. Until 2026-11-21 `replay_laptop.sh` left the node alive after every replay;
  dozens piled up, loaded the CPU and made results scatter and diverge at random.
