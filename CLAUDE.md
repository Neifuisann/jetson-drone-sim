# CLAUDE.md

Quadcopter companion-computer stack. A Jetson Nano with a RealSense D430 runs OpenVINS
(visual-inertial odometry) from the D430 IR pair plus a flight-controller IMU. It's developed in a
PX4 + Gazebo simulator on this laptop and on a real test bench, and flies on a Tarot T810 quad with a
Kakute H7 FC (PX4 v1.18.0 + our patches, MicoAir 70A AM32 ESCs on BDShot300). On the drone the Jetson
also runs a YDLIDAR S2 map localiser (AutoMap), a belly-camera velocity sensor, D430 + lidar obstacles, and
`pos_supervisor.py`, which picks the position source fed to PX4 EKF2 over uXRCE-DDS. No GPS indoors. The user is the
only developer, writes short, terse messages, and does the hands-on work: carrying the bench, plugging cables,
sudo, flying.

## Start here

1. Read [docs/systems.md](docs/systems.md) before touching hardware. There is the Kakute H7 FC in use,
   two older MicoAir FCs on different firmware, a bench FC, a Jetson reachable several ways (cable,
   its own Wi-Fi AP, wfb-ng), and a Pi.
2. Find the topic doc for the task in [docs/README.md](docs/README.md). Read
   [docs/gotchas.md](docs/gotchas.md) before running anything on the Jetson.
3. Topic docs describe the current state. `docs/journal/` keeps the evidence; don't read it unless you need why.
   All flights with their logs, bags and one-line results: [docs/flights.md](docs/flights.md). What to do for the next flight: the
   newest `docs/handoff-*.md`. FC params on the board: [docs/kakute-h7.md](docs/kakute-h7.md) "On the FC now".

## Where things run

| Code | Runs on | Notes |
|---|---|---|
| `scripts/`, `sim/` | laptop (Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, PX4 v1.17.0 SITL) | `source scripts/env.sh` for ROS; never build PX4 in a ROS-sourced shell |
| `sim/ap/` | laptop: ArduCopter SITL + Gazebo + OpenVINS | needs `~/src/ardupilot_gazebo`, `~/src/gust_build`, `~/src/ap_bins` (docs/sim-ap.md) |
| `real/laptop/` | laptop, talking to the bench / drone / FC | flight console, pre-flight, FC params + logs, record/replay/score VIO, `test_*.py` regression suites; `analysis/` = replays and studies over all flights |
| `real/firmware/` | laptop builds, flashed to the FC / ESCs | the only copy of our PX4 v1.18 (`~/src/px4_v118_test`) and AM32 patches; upstream trees are git-ignored |
| `rl/` | laptop, Kaggle / Colab GPU | RL nav policy training; Jetson runs it in shadow mode only (docs/rl-policy.md) |
| `real/kalibr/` | laptop, Docker image `kalibr` | `real/kalibr/kalibr.sh rosrun kalibr <tool>` |
| `real/jetson/`, `real/openvins_bench/` | Jetson (L4T 18.04, Python 3.6), ROS 2 Humble **only in Docker** | edit here, then `real/jetson/sync.sh` copies them to `~/drone_ws` |

## Everyday commands

`scripts/ros.sh <command>` runs anything that needs ROS, px4_msgs, OpenVINS or pyulog (no `source` lines). Everything else is in [docs/commands.md](docs/commands.md).

```bash
scripts/test.sh                              # all regression tests, 5-6 min; "scripts/test.sh quick" about 1 min; any pytest arguments work (-k map_lock)
real/jetson/sync.sh --check                  # local only: Python 3.6 AST, bash -n, JSON/YAML of the Jetson files; before every sync
real/jetson/sync.sh                          # push the Jetson-side files (--build / --vio rebuild images)
ssh jetson                                   # Jetson over the USB cable (192.168.55.1)
real/laptop/field_start.sh --flight          # flight day: clock, link, pre-flight, console (desktop icon "Drone Flight Console")
scripts/ros.sh python3 real/laptop/after_flight.py                  # after a flight: FC logs, Jetson bags and logs, flight list, health reports (--dry-run)
python3 real/laptop/flight_catalog.py --show 14                     # every file of a flight, by number, log, bag, session or date; list: docs/flights.md
scripts/ros.sh python3 real/laptop/analysis/replay_batch.py run ... # flown bags through several versions of pos_supervisor.py, scored
scripts/ros.sh python3 real/laptop/analysis/maplock_sim.py ...      # which map or lock rule finds the right place, all flights in about 1 min
scripts/ros.sh python3 real/laptop/analysis/rth_replay.py <log.ulg> # when would RTH start, why is it refused (sc_replay.py: the SC switch alone)
python3 real/laptop/px4_params.py dump real/params/fc_backup/<name>.params   # back up the FC params (USB-C, QGC closed) before any apply
scripts/vio_px4_test.sh ...                  # PX4 SITL with VIO / supervisor / missions (docs/vio-px4.md)
python3 scripts/check_docs.py                # broken links, after moving or renaming a file
scripts/gemini.sh "question with file paths" # hand bulk reading to Gemini (skill gemini-delegate)
```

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
- FC param changes: dump a backup to `real/params/fc_backup/` first, put the change in a `real/params/*.params` file
  whose header gives the evidence (log name, numbers), apply it, and record it in docs/kakute-h7.md.
- **The GitHub repo is public** (since 2026-12-13, with its `data-bench` release). Never commit secrets, passwords,
  Wi-Fi keys or personal details.
- Long jobs (replays ~3 min each, Kalibr, image builds of up to 1 h) go in the background. Don't poll them.

## Conventions

- Docs: plain English, a number and a unit for every claim, recording names, dates as YYYY-MM-DD.
  When a default changes, update the topic doc and the comment block at the top of the script.
  New experiment results go into a dated journal section. See "Writing docs here" in docs/README.md.
- Scripts: a usage block at the top explains the why behind each default. Bash scripts use
  `set -e` where safe. Jetson-side Python must run on 3.6 (no f-string `=` specifiers, no walrus,
  no pymavlink, no scipy; numpy + cv2 4.5 only) and pass `sync.sh --check`. Live state files go in `/dev/shm`,
  never synchronously to the SD card. Topics above ~10 Hz that a node only samples use `px4_cdr.PolledSubs`.
- A flight-stack fix is done when it has a regression test, an offline replay of the flight that showed the
  problem (ULog + console.jsonl + Jetson bag), and, where it touches PX4, a SITL run. Then it gets flown.
- Commit only when asked. Write a summary line and a body that explains the reason. The user works
  on `main` and feature branches (other agents' branches get merged in) and pushes to `origin`
  (Neifuisann/jetson-drone-sim, public).
- Recordings (`data_bench/`), Kalibr working files (`real/kalibr/work/`), upstream trees and
  firmware binaries are git-ignored. Don't commit them.
