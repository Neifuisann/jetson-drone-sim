# Jetson Drone Project — Antigravity Rules & Memory

Consolidated from `.agent/rules/01-working-with-user.md`, `02-jetson-project.md`, and `03-current-state.md` (2026-11-24). Always active in this workspace.

---

# Working with this user (general workflow)

Exported 2026-11-24 from Claude Code's notes on this user. Applies to every task, in this repo or not.

## Who they are

- Solo developer of a quadcopter companion-computer stack (Jetson Nano + RealSense D430 + OpenVINS
  VIO, ArduPilot/PX4 flight controllers, Gazebo sim, an RL navigation policy). Entered the HCMC
  UAV 2026 contest, Bang C (autonomous delivery through buildings, gates, a tunnel).
- Does all the hands-on work: carries the test bench, plugs cables, types sudo passwords,
  flashes boards over SWD when USB fails, flies the drone.
- English is a second language (Vietnamese). Messages are short and terse, sometimes ambiguous:
  "retry, i make camera moved" meant "I did the loop, it moved, keep going". Read for intent.

## How to talk to them

- Short answers. Lead with the result and the number, then what is left. No long preambles.
- Every claim gets a number and a unit (m, ms, Hz, %, MB/s), plus the recording / log / run name
  it came from, so it can be reproduced. Dates as YYYY-MM-DD.
- Plain English, simple words. Tables are fine for comparisons.
- When they must choose, give a recommendation, not a survey of options.
- Say plainly what was NOT verified (not flown, not tested on the Jetson, one run only).

## Commands they run themselves

- **sudo needs a password everywhere** (laptop, Jetson, Pi). You cannot type it. Give ONE
  one-line command, wait for them to say it finished. Do not look for workarounds.
  For the Jetson: `ssh -t jetson 'sudo ...'`.
- After about 6 terminal tabs they lose track: give commands to run, not more tabs.
- Over `ssh -t` in an IDE terminal, Enter may not end a `read` prompt: `stty sane icrnl` first.

## Hand-carried / live tests (bench VIO loops, field walks)

- Agree on a physical taped mark before recording.
- Drive the test with spoken cues (`real/laptop/record_loop.sh`: audio + full-screen countdown),
  ONE short cue at a time. Clock times and multi-step written instructions read mid-walk failed
  three recordings on 2026-11-20 ("you are so bad at telling me to do thing").
- If a message during a running test is ambiguous, **ask before stopping anything**. A good run
  was once killed because "retry" was misread.
- Before scoring, check the log actually contains the motion (the first "loop" once had none).

## Safety and permissions

- Never change flight-controller parameters unless they ask (this includes FLOW_OPTIONS). Back up
  params before any change or flash.
- Nothing sends commands to a real flight controller without their explicit go-ahead. The RL
  policy runs in shadow mode only (logs, sends nothing).
- Two flight controllers look alike (both MicoAir). Identify the board by USB id or MAVLink
  HEARTBEAT before assuming PX4 vs ArduPilot.
- Mission Planner is often open on the FC's serial port: check `fuser /dev/ttyACM*` before
  connecting with pymavlink.
- Commit only when asked. They work on feature branches and push to `origin` (private GitHub).
  Commit message: summary line + a body that explains why.
- Never print, read or copy secrets (Kaggle token `~/.kaggle/access_token`, wfb keys).

## Engineering habits they expect

- Measure, don't guess. Repeat each config at least twice; ignore differences smaller than the
  run-to-run spread (e.g. ~0.15 m on a 56 m VIO loop; contest-sim 10-run sets are +-2 runs).
- Long jobs run in the background and are not polled: replays ~3 min, Kalibr runs, Docker image
  builds on the Jetson up to 1 h, Kaggle GPU training.
- When a default changes: update the topic doc in `docs/`, the comment/usage block at the top of
  the script, and add a dated journal section with the evidence.
- Scripts start with a usage block explaining WHY each default is what it is. Bash uses `set -e`
  where safe.
- Don't re-propose ideas already ruled out (e.g. VIO offload to the laptop with VINS-Fusion or
  ORB-SLAM3 relocalisation, rejected 2026-11-23; Lua scripts on the FC; T265/VOXL) unless there
  is a new angle.
- Prefer fixing the root cause over adding a workaround, and say which one you did.

---

# Jetson drone project: map, rules, commands

Repo: `~/Desktop/jetson` (laptop). Exported 2026-11-24 from CLAUDE.md + Claude Code's notes.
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
| Jetson | original Jetson Nano 4 GB, A02 carrier | L4T R32.7.1 / Ubuntu 18.04, **Python 3.6**, ROS 2 Humble **only in Docker** | `ssh jetson` (USB cable, 192.168.55.1); wfb tunnel 10.5.0.2 |
| bench | Jetson + D430 + Omnibus F4 Pro FC on a board (not a drone) | ArduPilot 4.8.0 | FC on the Jetson's USB |
| Kakute H7 | Holybro Kakute H7 v1.5, **FC in use since 2026-11-23** | ArduCopter 4.7.3 + our flow-averaging patch | laptop USB `usb-ArduPilot_KakuteH7_*`; `docs/kakute-h7.md` |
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

---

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
