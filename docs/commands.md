# Commands

The everyday ones are in [../CLAUDE.md](../CLAUDE.md). Each script has a usage block at its top with the reason for every default: read that before using a flag.
`scripts/ros.sh <command>` sets up ROS 2, px4_msgs, OpenVINS and pyulog for one command, so no `source` lines are needed. Never build PX4 through it.

## Flight day

| Do | Command |
|---|---|
| Everything before a flight, one window | `real/laptop/field_start.sh --flight` (desktop icon "Drone Flight Console", [flight-console.md](flight-console.md)) |
| Checks in a terminal | `python3 real/laptop/preflight.py` |
| Field walk window: belly video, VIO, recording | `real/laptop/field_start.sh` (icon "Bench Field Test") or `python3 real/laptop/bench_gui.py` |
| Everything after a flight | `scripts/ros.sh python3 real/laptop/after_flight.py [--dry-run] [--session <t>] [--skip fc jetson report]` |
| Only the FC logs | `scripts/ros.sh python3 real/laptop/fc_logs.py [--list]` |
| Which files belong to a flight | `python3 real/laptop/flight_catalog.py --show <number, log, bag, session or date>` |
| Update the flight list | `scripts/ros.sh python3 real/laptop/flight_catalog.py` (what happened: `docs/flights_notes.json`, by hand) |
| Health report of one log | `scripts/ros.sh python3 real/laptop/flight_report.py <log.ulg> --console <console.jsonl>` |
| Which link reaches the Jetson | `python3 real/laptop/jetson_link.py` |
| Laptop end of the radio link | `sudo real/laptop/wfb_gs.sh start` ([wfb-field.md](wfb-field.md)); automatic on plug-in after `sudo real/laptop/install_wfb_gs_autostart.sh` |

## Flown data, offline

| Do | Command |
|---|---|
| One bag through the real `pos_supervisor.py`, scored | `scripts/ros.sh python3 real/laptop/replay_bag_supervisor.py <bag> --truth <truth.npz> --out <dir>` |
| Many bags, several code versions, repeated, one table | `scripts/ros.sh python3 real/laptop/analysis/replay_batch.py snapshot`, `run`, `table` |
| CPU of the four Python nodes on a recorded or made-up flight, several code versions | `scripts/ros.sh python3 real/laptop/analysis/cpu_bench.py --src old=<dir> --src new=<dir>@4 --repeat 3` (`@4` = small pictures) |
| Speed and accuracy of the belly tracker on flight video | `python3 real/laptop/analysis/belly_bench.py` (usage at its top) |
| OpenVINS on a bag with other settings, or with the half-size pictures | `scripts/ros.sh python3 real/laptop/vio_offline.py ... --half` |
| Which map or lock rule finds the right place | `scripts/ros.sh python3 real/laptop/analysis/maplock_sim.py --set 'name=map.npz,...' --loo <dir>` |
| Was the belly camera turned on its mount | `python3 real/laptop/analysis/belly_angle.py` (no ROS needed) |
| How well do the lidar pictures correct home (home picture, way-out pictures) | `scripts/ros.sh python3 real/laptop/analysis/trail_anchor_replay.py data_bench/lidar_truth_20261224` |
| How far from the take-off spot did it really land, by the lidar | `scripts/ros.sh python3 real/laptop/analysis/landing_miss.py <bag>...` |
| Name the take-off spots in a lidar map | `scripts/ros.sh python3 real/laptop/map_start.py <map.npz> --spot X Y --out <new.npz>` |
| Did a map relock move the drone or the map | `scripts/ros.sh python3 real/laptop/analysis/relock_as_flown.py <bag>...` |
| When would RTH start, why is it refused | `scripts/ros.sh python3 real/laptop/analysis/rth_replay.py <log.ulg> [--code <dir>]` |
| False or missed moves of the SC switch | `scripts/ros.sh python3 real/laptop/analysis/sc_replay.py <log.ulg>...` |
| Reference track of a flight | `scripts/ros.sh python3 real/laptop/lidar_truth.py <bag> <map.npz> <out.npz>` |
| One hall map solved from many flights | `scripts/ros.sh python3 real/laptop/hall_map_build.py solve`, `refine`, `map`, `thick` |
| Drift of lidar odometry | `scripts/ros.sh python3 real/laptop/lidar_odom_eval.py <truth.npz>...` |
| Localise a run in a map | `scripts/ros.sh python3 real/loopclose/scan_loc.py loc run2.npz map1.npz` ([lidar-loc.md](lidar-loc.md)) |
| Where a PX4 flight loses performance | `scripts/ros.sh python3 -W ignore real/laptop/px4_log_metrics.py <log.ulg>` |

## Jetson and bench

| Do | Command |
|---|---|
| Check, then push the Jetson-side files | `real/jetson/sync.sh --check`, `real/jetson/sync.sh` (`--build` / `--vio` rebuild images) |
| Map of a long way from one walk there and back (made-up data only so far) | `scripts/ros.sh python3 real/laptop/route_map.py <bag> --hall <map.npz> --out <new.npz>` |
| Learn a new take-off spot from a flight (`after_flight.py` does it by itself) | `scripts/ros.sh python3 real/laptop/learn_spot.py <bag> --add` |
| All of it in one step: backup, code, hall map, restarts, VIO | `real/laptop/install_drone.sh` (`--dry-run` shows what differs); drone disarmed |
| Live VIO on the bench (detach it: [bench-vio.md](bench-vio.md)) | `ssh jetson 'cd ~/drone_ws && ./vio_bench.sh'` |
| Record IMU + IR pair, fixed length | `ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --record 90'` |
| On the drone: VIO, lidar and depth into the FC | `ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --to-fc'` |
| Closed-loop recording with spoken cues | `real/laptop/record_loop.sh` -> `data_bench/` |
| Replay a recording through OpenVINS, then its drift | `real/laptop/replay_laptop.sh data_bench/rec_<t> <cfg dir> <out dir> <domain>`, `scripts/ros.sh python3 real/laptop/ov_loop_score.py <out dir>` |
| FC params: back up, then set and read back | `python3 real/laptop/px4_params.py dump real/params/fc_backup/<name>.params`, `... apply real/params/<file>.params` (refuses while armed) |

## Simulator

| Do | Command |
|---|---|
| PX4 + Gazebo | `scripts/sim.sh x500_full --world indoor --no-gcs`; `scripts/vio_test.sh` for VIO ([sim.md](sim.md)) |
| VIO into EKF2 | `scripts/vio_px4_test.sh --ev vio --mag-type 6 --ev-ctrl 13 --route room` ([vio-px4.md](vio-px4.md)) |
| 110 m delivery and back by the real `offboard_node.py` | `scripts/vio_px4_test.sh --world indoor_long_w3 --route "56.5,0;56.5,38;40,38;stay" --exec --flight-args "--rth" ...` (world: `sim/tools/make_long_route.py 3`) |
| ArduCopter: VIO + flow hold | `scripts/ros.sh python3 real/laptop/sitl_vio_test.py` |
| ArduPilot + Gazebo + OpenVINS, one floor or many | `python3 sim/ap/run_test.py --scenario shiny`, `python3 sim/ap/batch.py sim/ap/cases_sweep.txt --parallel 3` ([sim-ap.md](sim-ap.md)) |

## Repository

| Do | Command |
|---|---|
| Regression tests | `scripts/test.sh`, `scripts/test.sh quick`, `scripts/test.sh -k <name>` |
| Broken links and dead paths in the docs | `python3 scripts/check_docs.py [--paths]` |
| Recordings to or from the GitHub release | `scripts/data_upload.sh`, `scripts/data_fetch.sh` ([cloud-data.md](cloud-data.md); the release is public) |
| Bulk reading by Gemini | `scripts/gemini.sh "question with file paths"` ([gemini-colab.md](gemini-colab.md)) |
