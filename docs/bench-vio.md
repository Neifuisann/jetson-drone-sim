# Bench VIO: OpenVINS on the Jetson with the D430 IR pair and the FC IMU

Current state and how to run, record, replay and score it. Evidence and history behind every
default: [journal/2026-11_jetson-bench-vio.md](journal/2026-11_jetson-bench-vio.md). Calibration:
[calibration.md](calibration.md). Machines and access: [systems.md](systems.md).

## Pipeline (all in the `drone-ros:vio` container, started by `vio_bench.sh`)

```
Omnibus F4 Pro (ArduPilot, USB MAVLink, RAW_IMU 200 Hz) --fc_mavlink_imu.py--> /fmu_imu (FLU)
D430 IR pair 640x480 @ 15 fps, USB 2, projector off ----rs_ir_pub.py-------> /camera/infra{1,2}/image_rect_raw (+ depth)
                                                         OpenVINS (ov_msckf, stereo) -> /ov_msckf/odomimu, poseimu, pathimu
                                                         vio_view.py -> http://localhost:8091 on the Jetson (tunnel it)
```

- Config: `real/openvins_bench/estimator_config.yaml` (15 Hz, 150 points/camera, half-res tracking,
  online calibration OFF, IMU noise in `kalibr_imu_chain.yaml` tripled on the previous FC to stop divergence).
- Camera-IMU file: `real/openvins_bench/imucam_kalibr_20261120.yaml` (Kalibr; default `--calib kalibr`)
  or the factory one written by `rs_ir_pub.py --write-calib` (`--calib factory`). 640x480 only.
- **Defaults (since 2026-11-20): fixed exposure 8000 us / gain 160, time shift = 14.8 ms - exposure/2**
  (10.8 ms), computed by `vio_bench.sh` from `--rs "--exposure ..."`. For bright places (daylit hall,
  windows) use `--rs "--exposure 3000 --gain 160"` and check clipping with
  `realsense_ir_check.py`. Never auto exposure for VIO: the offset moves with the exposure.
- `ROS_LOCALHOST_ONLY=1`: DDS stays on `lo`, so pulling the USB cable or Wi-Fi dropping does not
  starve the nodes (it once sent the pose to kilometres).
- `vio_view.py` restarts OpenVINS when the pose moves > 5 m/s for 0.5 s or gets > 30 m away; hold the
  bench still and it re-initialises.

## Run it live

On the Jetson (after `real/jetson/sync.sh` if anything changed):

```bash
ssh jetson 'cd ~/drone_ws && (setsid sh -c "./vio_bench.sh > data/vio_live.log 2>&1" </dev/null >/dev/null 2>&1 &)'
```

Then tunnel the viewer and open http://localhost:8091 (built-in browser pane is fine):
`ssh -N -L 8091:localhost:8091 jetson` (or over the Wi-Fi IP, see systems.md, if the cable will be
pulled). `curl localhost:8091/state.json` gives `pos`, `yaw`, `rates`, `resets` for logging.
The user's desktop icon **Bench VIO** (`real/laptop/bench-vio-laptop.sh`) does all of this and stops
VIO (restarting the depth service) when its window closes. Stop by hand:
`ssh jetson docker stop drone-ros-vio`.

- **Keep the bench still ~2 s at start**: OpenVINS initialises from stillness (ZUPT). If it never
  logs `[init]: successful`, it saw motion or too few features.
- Healthy log: `published 15.0 Hz ... dropped 0, stalls 0` every 5 s, `[TIME]` lines ~5 ms behind.
- Only one process can own the camera: live VIO, `--record`, `realsense_ir_check.py` and the boot
  depth supervisor exclude each other (`vio_bench.sh` kills the supervisor; it comes back on reboot).

## Record, replay, score (how to tune)

1. **Record a closed loop** (bench starts and ends on a taped mark, so start pose == end pose):
   `real/laptop/record_loop.sh [--seconds 180]`. It starts `vio_bench.sh --record` on the Jetson,
   speaks every cue through the laptop speaker (hold still / go / head back / put it on the mark /
   hold still / done), shows them full screen on http://localhost:8092, then copies the bag to
   `data_bench/` (over the cable if plugged back in). Agree on the mark with the user first; let the
   voice drive the person carrying the bench (written instructions failed three times).
   Plain recording: `ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --record 90'` (fixed length only:
   an open-ended bag next to live OpenVINS filled 5 GB and stalled the Jetson).
2. **Check the recording** before replaying: it must start still (else OpenVINS initialises only at
   the end), and for a loop the first and last frames must show the same view.
   `python3 real/laptop/cam_imu_check.py data_bench/rec_<t>` (Jazzy sourced) also reports KLT
   corners tracked (median < ~150 = too dark / featureless) and the camera-IMU time shift.
3. **Replay** through the laptop's OpenVINS (real time, 4 in parallel on different domains is fine):
   `real/laptop/replay_laptop.sh data_bench/rec_<t> <cfg dir> <out dir> <domain>` -> `log.txt`, `est.txt`.
   Config sets: `python3 real/kalibr/ov_calib_configs.py <out> <timeshift> ...` writes FAC / INTR / KAL
   dirs; copy one and edit a key to make a variant. `real/jetson/replay_jetson.sh` replays on the
   Nano itself (real CPU budget).
4. **Score**: `python3 real/laptop/ov_loop_score.py <out dir> ...` (closed loop: drift end-to-start,
   z part, yaw error, % of path) or, for an AprilGrid recording, `real/kalibr/ov_vs_target.py`
   (ATE / scale vs target poses; see calibration.md). **Run every config at least twice**: the same
   config varies by ~0.15 m on a 56 m loop; differences smaller than that are noise.

## Where it stands (2026-11-21)

| Test | Result |
|---|---|
| Night room, hand-carried 3.6 m loop, live (3000 us) | back on the mark 0.05 m off |
| AprilGrid recording, 0.5 m motion, replays | ATE 1.4 cm (Kalibr), 1.7-2.4 cm (factory) |
| Big dim room (school), walking loop, 3000 us | ~2.5 m upward climb per loop; KLT median 78 corners |
| Same room, closed 56 m walking loop, **8000 us** (`rec_20261120_112708`) | 0.6-0.9 m end-to-start (1.1-1.6 %), mostly +z; factory 2.35 m |
| Hall, 2 x 25 m out-and-back over wfb (~115 m), 8000 us (`rec_20261121_092048`) | live: diverged (ZUPT only at start); replays with **ZUPT throughout** 3.99-5.19 m (3.5-4.6 %, 4/4 runs), z -2.7..-2.9 m; 1 of 3 diverged at the first turnaround with time shift 11.3 ms or gravity 9.78 |

Tuning knobs tried on that loop (IMU noise x0.5/x2, gravity 9.78, more features, more SLAM
features, time shift 8.8-13.8 ms) all tie within run-to-run spread; `up_*_sigma_px 1.0` is worse.
Light and calibration mattered, estimator knobs did not.

Since 2026-11-21 `zupt_only_at_beginning: false` (bench; `--to-fc` keeps true for the drone): with
true, the estimate flew off as soon as the bench stood still after a walk (87 m in 20 s).

**Open:**
- Small upward drift (~1.3 cm per metre walked) in every config. First suspect: the Omnibus
  accelerometer is uncalibrated (FC says "3D Accel calibration needed"; OpenVINS estimates x/y accel
  bias -0.17 / -0.30 m/s2). Do the accel calibration in a GCS, then re-record a loop and compare.
- Daylit-hall loop at 3000 us not done since the Kalibr calibration.
- On the drone the FC IMU must be PX4's *filtered* pair (sim result, [sim.md](sim.md)); firmware
  route in [../real/firmware/README.md](../real/firmware/README.md).
