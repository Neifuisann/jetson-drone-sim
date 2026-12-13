# AGENTS.md

Quadcopter companion-computer stack. A Jetson Nano with a RealSense D430 runs OpenVINS
(visual-inertial odometry) from the D430 IR pair plus a flight-controller IMU. It's developed in a
PX4 + Gazebo simulator on this laptop and on a real test bench, and flies on a Tarot T810 quad with a
Kakute H7 FC (PX4 v1.18.0 + our patches). The user is the only developer,
writes short, terse messages, and does the hands-on work: carrying the bench, plugging cables,
sudo.

## Start here

1. Read [docs/systems.md](docs/systems.md) before touching hardware. There is the Kakute H7 FC in use,
   two older MicoAir FCs on different firmware, a bench FC, a Jetson reachable several ways (cable,
   its own Wi-Fi AP, wfb-ng), and a Pi.
2. Find the topic doc for the task in [docs/README.md](docs/README.md). Read
   [docs/gotchas.md](docs/gotchas.md) before running anything on the Jetson.
3. Topic docs describe the current state. `docs/journal/` keeps the evidence; don't read it unless you need why.

## Where things run

| Code | Runs on | Notes |
|---|---|---|
| `scripts/`, `sim/` | laptop (Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, PX4 v1.17.0 SITL) | `source scripts/env.sh` for ROS; never build PX4 in a ROS-sourced shell |
| `sim/ap/` | laptop: ArduCopter SITL + Gazebo + OpenVINS | needs `~/src/ardupilot_gazebo`, `~/src/gust_build`, `~/src/ap_bins` (docs/sim-ap.md) |
| `real/laptop/` | laptop, talking to the bench | record/replay/score VIO, viewer launcher |
| `real/kalibr/` | laptop, Docker image `kalibr` | `real/kalibr/kalibr.sh rosrun kalibr <tool>` |
| `real/jetson/`, `real/openvins_bench/` | Jetson (L4T 18.04, Python 3.6), ROS 2 Humble **only in Docker** | edit here, then `real/jetson/sync.sh` copies them to `~/drone_ws` |

## Common commands

```bash
ssh jetson                                   # Jetson over the USB cable (192.168.55.1)
real/jetson/sync.sh                          # push Jetson-side files (add --build / --vio to rebuild images)
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh'                 # live VIO (detach it: docs/bench-vio.md)
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --record 90'     # record IMU + IR pair, fixed length
real/laptop/record_loop.sh                   # closed-loop recording with spoken cues -> data_bench/
real/laptop/replay_laptop.sh data_bench/rec_<t> <cfg dir> <out dir> <domain>
python3 real/laptop/ov_loop_score.py <out dir>               # drift of a closed loop
scripts/sim.sh x500_full --world indoor --no-gcs             # simulator; scripts/vio_test.sh for VIO tests
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --to-fc'          # on the drone: VIO + depth into the FC (docs/vio-flow-fusion.md)
python3 real/laptop/sitl_vio_test.py                         # ArduCopter SITL test of the VIO + flow hold
scripts/vio_px4_test.sh --ev vio --mag-type 6 --ev-ctrl 13 --route room   # PX4 SITL: VIO into EKF2 (docs/vio-px4.md)
python3 real/loopclose/scan_loc.py loc run2.npz map1.npz      # lidar map localisation (docs/lidar-loc.md)
python3 sim/ap/run_test.py --scenario shiny                  # ArduPilot + Gazebo + real OpenVINS, one floor (docs/sim-ap.md)
python3 sim/ap/batch.py sim/ap/cases_sweep.txt --parallel 3  # many scenarios; --table re-prints results
real/laptop/field_start.sh                                   # field walk, all in one (desktop icon "Bench Field Test"): clock, link both ends, window
sudo real/laptop/wfb_gs.sh start                             # laptop end of the wfb-ng link (docs/wfb-field.md); auto on plug-in after sudo real/laptop/install_wfb_gs_autostart.sh
python3 real/laptop/preflight.py                             # pre-flight checks (desktop icon "Drone Flight Console" = field_start.sh --flight, docs/flight-console.md)
python3 real/laptop/bench_gui.py                             # field walk: belly video, VIO, start/stop recording over wfb
python3 real/laptop/jetson_link.py                           # which link reaches the Jetson: cable / wfb radio / Wi-Fi fallback (docs/wfb-field.md)
scripts/gemini.sh "question with file paths"               # hand bulk reading to Gemini (Google quota); skill gemini-delegate, docs/gemini-colab.md
```

Python tools that read bags need `source /opt/ros/jazzy/setup.bash` first.

## Rules

- **IMPORTANT: sudo needs a password** on the laptop, the Jetson and the Pi. Give the user a single
  one-line command and wait for it to finish; don't try workarounds.
- **IMPORTANT: never `pkill -f` a pattern that appears in your own command line.** That kills your
  shell. Use `pgrep -f "[x]yz" | xargs -r kill`.
- Never record without a fixed duration while live OpenVINS runs (it stalls the Jetson). Only one
  process can use the D430 at a time.
- Anything that has to survive the USB cable being pulled must be detached on the Jetson
  (`(setsid sh -c "..." </dev/null >/dev/null 2>&1 &)`) and reached over the Jetson's Wi-Fi IP (10.43.0.1 on
  its own AP), not `neifui-desktop.local`.
- Copy large recordings over the cable (`scp -r jetson:drone_ws/data/rec_<t> data_bench/`). Wi-Fi is capped.
- Before scoring a replay, check the recording: it must start still. For a loop, the first and last
  views must match. Run each config at least twice; ignore differences smaller than the run-to-run spread.
- For hand-carried tests, agree on a taped mark first and let `record_loop.sh` give the spoken
  cues. If a message during a run is ambiguous, ask before stopping anything.
- Two FCs are MicoAir and look alike. Check the USB id or HEARTBEAT before assuming PX4 or ArduPilot,
  and don't change flight-controller parameters unless the user asks.
- Long jobs (replays ~3 min each, Kalibr, image builds of up to 1 h) go in the background. Don't poll them.

## Conventions

- Docs: plain English, a number and a unit for every claim, recording names, dates as YYYY-MM-DD.
  When a default changes, update the topic doc and the comment block at the top of the script.
  New experiment results go into a dated journal section. See "Writing docs here" in docs/README.md.
- Scripts: a usage block at the top explains the why behind each default. Bash scripts use
  `set -e` where safe. Jetson-side Python must run on 3.6 (no f-string `=` specifiers, no walrus,
  no pymavlink).
- Commit only when asked. Write a summary line and a body that explains the reason. The user works
  on feature branches and pushes to `origin` (a private GitHub repo).
- Recordings (`data_bench/`), Kalibr working files (`real/kalibr/work/`), upstream trees and
  firmware binaries are git-ignored. Don't commit them.
