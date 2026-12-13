# Jetson drone project: map, rules, commands

Repo: `~/Desktop/jetson` (laptop). Exported 2026-11-24 from CLAUDE.md + Claude Code's notes; hardware table
updated 2026-12-13.
The repo's own docs are the source of truth; this file tells you where to look and what bites.

## Read first

1. `CLAUDE.md` (project rules, same as below).
2. `docs/systems.md` before touching any hardware: which machine/FC is which, addresses, networks.
3. `docs/README.md` = index; pick the topic doc for the task.
4. `docs/gotchas.md` before running anything on the Jetson.
5. `docs/journal/` = dated evidence; only read it when you need the "why".

## Hardware (check which one you are talking to)

| Name | What | Firmware / OS | Reach |
|---|---|---|---|
| laptop | this machine | Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, Docker, PX4 v1.17.0 SITL | local |
| Jetson | original Jetson Nano 4 GB, A02 carrier | L4T R32.7.1 / Ubuntu 18.04, **Python 3.6**, ROS 2 Humble **only in Docker** | `ssh jetson` (USB cable, 192.168.55.1); its own Wi-Fi AP `DroneJetson5G` at 10.43.0.1 (default since 2026-12-09); wfb tunnel 10.5.0.2 in wfb mode |
| bench | Jetson + D430 + Omnibus F4 Pro FC on a board (not a drone) | ArduPilot 4.8.0 | FC on the Jetson's USB |
| Kakute H7 | Holybro Kakute H7 v1.5, **FC in use since 2026-11-23** | PX4 v1.18.0 + our patches since 2026-12-08 (PX4 v1.17.0 from 2026-11-25, ArduCopter 4.7.3 before) | USB `usb-Holybro_PX4_KakuteH7_0-if00`; `docs/kakute-h7.md`, `real/firmware/px4_kakuteh7/README.md` |
| ArduPilot drone (old FC) | MicoAir743v2 + MTF-01P flow/rangefinder | ArduCopter 4.8.0 patched, no baro | laptop USB `usb-ArduPilot_MicoAir743v2_*` |
| PX4 drone | MicoAir H743 V3DUAL | custom PX4 1.18 beta (not on laptop) | logs only: `~/Documents/log_bay` |
| Pi | Raspberry Pi 5 + Camera Module 3 | Debian 13 | `ssh duonganthinh@10.42.0.27` (Ethernet), no sudo |

## Where code runs

| Code | Runs on | Notes |
|---|---|---|
| `scripts/`, `sim/` | laptop | `source scripts/env.sh` for ROS; **never build PX4 in a ROS-sourced shell** |
| `sim/ap/` | laptop: ArduCopter SITL + Gazebo + OpenVINS | needs `~/src/ardupilot_gazebo`, `~/src/gust_build`, `~/src/ap_bins` (`docs/sim-ap.md`) |
| `real/laptop/` | laptop, talking to the bench | record / replay / score VIO, field GUI |
| `real/kalibr/` | laptop, Docker image `kalibr` | `real/kalibr/kalibr.sh rosrun kalibr <tool>` |
| `real/jetson/`, `real/openvins_bench/` | Jetson (Py 3.6), ROS 2 Humble in Docker | edit here, then `real/jetson/sync.sh` copies to `~/drone_ws` |
| `rl/` | laptop + Kaggle GPU | RL nav policy; `docs/rl-policy.md` |

Jetson-side Python must run on 3.6: no f-string `=`, no walrus, no pymavlink (needs >= 3.8;
the Jetson tools speak MAVLink with the stdlib).

## Common commands

```bash
ssh jetson                                   # Jetson over USB (192.168.55.1)
real/jetson/sync.sh                          # push Jetson files (--build / --vio rebuild images, up to 1 h)
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh'                 # live VIO
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --record 90'     # record IMU + IR pair, FIXED length
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --to-fc'         # on the drone: VIO + depth into the FC
real/laptop/record_loop.sh                   # closed-loop recording with spoken cues -> data_bench/
real/laptop/replay_laptop.sh data_bench/rec_<t> <cfg dir> <out dir> <domain>
python3 real/laptop/ov_loop_score.py <out dir>               # drift of a closed loop
scripts/sim.sh x500_full --world indoor --no-gcs             # PX4 sim
python3 sim/ap/run_test.py --scenario shiny                  # ArduPilot + Gazebo + real OpenVINS
python3 sim/ap/batch.py sim/ap/cases_sweep.txt --parallel 3  # many scenarios
python3 sim/ap/p2p_test.py ...                               # contest course (docs/competition-p2p.md)
real/laptop/field_start.sh                   # field walk all-in-one (desktop icon "Bench Field Test")
sudo real/laptop/wfb_gs.sh start             # laptop end of wfb-ng (user runs it)
python3 real/laptop/bench_gui.py             # belly video, VIO, start/stop recording over wfb
```

Python tools that read ROS bags need `source /opt/ros/jazzy/setup.bash` first.

## Hard rules (each one already cost hours)

- **Never `pkill -f` a pattern that appears in your own command line** (kills your shell, also
  over `ssh host 'pkill -f ...'`). Use `pgrep -f "[x]yz" | xargs -r kill`.
- **Never record without a fixed duration while live OpenVINS runs**: 5 GB in 10 min stalled the
  Jetson. Always `--record <seconds>`.
- **Only one process can own the D430** (live VIO, recording, checks, boot depth supervisor).
- Anything that must survive pulling the USB cable must be detached on the Jetson:
  `(setsid sh -c "..." </dev/null >/dev/null 2>&1 &)` (`setsid -f` silently does nothing on 18.04)
  and reached over Wi-Fi / wfb IP, **not `neifui-desktop.local`** (mDNS resolves to the USB
  address while the cable is in). Use `-o HostName=<ip> -o HostKeyAlias=neifui-desktop.local`.
- ROS containers on the Jetson: `ROS_LOCALHOST_ONLY=1`, or Cyclone DDS binds to the USB interface
  and every topic dies when the cable is pulled.
- Copy recordings over the cable (~36 MB/s): `scp -r jetson:drone_ws/data/rec_<t> data_bench/`.
  Wi-Fi is capped (~7-13 MB/s). Files in `~/drone_ws/data` are root-owned (user deletes with sudo).
- Recording names `rec_YYYYMMDD_HHMMSS` are UTC; the Jetson's `date` prints UTC+7.
- `timeout ... ros2 bag record` from `ssh -t` writes nothing (SIGTTIN): give it `< /dev/null`.
- The Jetson has no internet of its own; sharing the laptop's needs sudo on both (not persistent).
- Setting the Jetson clock while VIO runs resets OpenVINS: set it before starting.
- A GUI started from a desktop-icon terminal dies when the terminal closes: use
  `systemd-run --user --scope`.
- Keep NumPy < 2 in `~/.local` (NumPy 2 breaks ROS `cv_bridge`).
- No python venv on the laptop without sudo: install tools with `pip install --target` + a wrapper
  (how the Kaggle CLI is set up: `~/.local/bin/kaggle`).

## VIO / OpenVINS facts

- Before scoring a replay: the recording must **start still** (OpenVINS inits from stillness);
  for a loop, first and last views must match. Run each config at least twice.
- No pose while the bench is still after init is normal (zero-velocity update).
- Camera-IMU time shift: 14.8 ms for recordings with `/camera/infra1/exposure` (mid-exposure
  stamps, 2026-11-21 on); 14.8 ms - E/2 for older ones.
- `track_frequency` must be above the camera rate (16.0 for the D430's 15 fps).
- OpenVINS yaml: **no colon inside a comment on a value line** (parser turns it into a map ->
  segfault at start). `save_total_state` / `filepath_est` only work as ROS `-p` params.
- `est.txt` quaternion is JPL `q_GtoI` (x y z w) = Hamilton R_ItoG.
- Before comparing laptop replays, make sure no old node runs: `pgrep -af "[r]un_subscribe_msckf"`.
- Bench defaults: D430 on USB 2 at 640x480 @ 15 fps (on purpose; VIO beats depth), auto exposure,
  night Kalibr calibration (fx ~394 vs factory 385) `openvins_bench/imucam_kalibr_20261120.yaml`.
  Bench drift ~1.1-1.6 % of path on walking loops.

## Kalibr

- `kalibr.sh rosrun kalibr <tool>` (bare names not on PATH). cam1 focal init fails: pipe
  `printf '385\n385\n' |`. Dim target -> `rec_to_kalibr.py --stretch`. A creased print biases fx.

## Simulator traps

- PX4 topics carry a version suffix (`/fmu/out/vehicle_status_v1`); without `--no-gcs` PX4 won't
  arm unless QGroundControl is connected.
- ArduPilot Gazebo: `no_time_sync 1` makes SITL fly on truth; ArduCopter 4.8 uses `WP_SPD`.
- `~/src/ardupilot` may be configured for SITL with extra EKF changes in the tree: reconfigure for
  the board and drop the EKF part before any drone build.

## Docs conventions

- Topic docs = current state first (what to run, numbers in use), then open issues. Don't let them
  become logs. Experiments go into `docs/journal/YYYY-MM_<topic>.md` as a dated section with
  recording names, commands, numbers; then update the topic doc's summary.
- Git-ignored, never commit: `data_bench/`, `real/kalibr/work/`, upstream trees, firmware binaries.
