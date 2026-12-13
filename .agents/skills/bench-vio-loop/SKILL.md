---
name: bench-vio-loop
description: Record a hand-carried closed-loop test on the Jetson VIO bench and score OpenVINS on it (replays of one or more configs, drift end-to-start). Use when the user wants to test, compare, tune or check VIO with a walking loop, or asks to "record a loop", "run VIO and optimize", or compare exposures/settings on the bench.
---

# Bench VIO loop test

Background: docs/bench-vio.md (pipeline, defaults, current numbers) and docs/gotchas.md.

## 1. Before recording

- Jetson reachable: `ssh -o ConnectTimeout=4 jetson true` (cable). Note the Wi-Fi IP too
  (`ssh jetson ip -4 -o addr show wlan0` -> `~/.cache/bench-vio/wifi_ip`); `record_loop.sh` falls
  back to it if the cable is pulled.
- Camera free: `ssh jetson docker ps` shows no `drone-ros-vio` (stop it: `docker stop drone-ros-vio`).
- Exposure: the default is rs_ir_pub.py's controller (auto). To compare fixed settings in a new
  place, sweep with the bench on its mark (about 1 min):
  `ssh jetson 'cd ~/drone_ws/scripts && python3 realsense_ir_check.py --reset --width 640 --height 480 --fps 15 --exposures 3000,8000,12000 --gains 160,248'`
  and pass one on with `--rs "--exposure N --gain G"`. Ignore its `fast` column (noise corners).
- Agree on a **taped mark** (two corners of the bench) with the user. Tell them in one short
  message that the laptop will speak the steps.

## 2. Record

```bash
real/laptop/record_loop.sh --seconds 180 [--still 10] [--rs "--exposure 8000 --gain 160"]   # default auto
```

Run it in the background. It speaks the cues, shows a countdown at http://localhost:8092 (open it in
the browser pane), and copies the bag to `data_bench/`. Its log prints the recording name. Don't
interrupt a run on an ambiguous message: ask first.

## 3. Check the recording

```bash
source /opt/ros/jazzy/setup.bash
python3 real/laptop/cam_imu_check.py data_bench/rec_<t>     # KLT corners (median >~150 good), time shift
```

Also confirm that the IMU is still for the first seconds (otherwise OpenVINS initialises late) and
that the first and last IR frames show the same view. If not, it isn't a closed loop: say so and
offer to record again.

## 4. Replay and score

```bash
python3 real/kalibr/ov_calib_configs.py <cfgs> <timeshift>     # FAC_/INTR_/KAL_<ms> dirs
real/laptop/replay_laptop.sh data_bench/rec_<t> <cfgs>/KAL_<ms> <runs>/KAL_a 61 &   # up to 4 at once, distinct domains
python3 real/laptop/ov_loop_score.py <runs>/*
```

Time shift = 0.0148 for recordings with `/camera/infra1/exposure` in metadata.yaml (mid-exposure
stamps, 2026-11-21 on); 0.0148 - exposure/2 for older ones. For variants, copy a config dir and edit one key. Run each
config twice. Report drift (xy, z), yaw and % of path in a table, and call differences within the
run-to-run spread a tie.

## 5. Write it down

Add a dated section to `docs/journal/YYYY-MM_<topic>.md` with the recording, commands and table.
Update the "Where it stands" table in docs/bench-vio.md, and the script's header comment if a
default changed.
