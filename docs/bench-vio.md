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

- Config: `real/openvins_bench/estimator_config.yaml` (15 Hz: `track_frequency: 16.0`, because 15.0 dropped every second frame and ran at 7.5 Hz until 2026-11-21; 150 points/camera, half-res tracking,
  online calibration OFF, IMU noise in `kalibr_imu_chain.yaml` tripled on the previous FC to stop divergence).
- Camera-IMU file: `real/openvins_bench/imucam_kalibr_20261120.yaml` (Kalibr; default `--calib kalibr`)
  or the factory one written by `rs_ir_pub.py --write-calib` (`--calib factory`). 640x480 only.
- **Defaults (since 2026-11-21): `rs_ir_pub.py`'s own exposure controller (`--exposure 0`) and a fixed
  time shift of 14.8 ms.** Each frame is stamped at the middle of its exposure from the camera's
  per-frame exposure metadata, so the shift no longer depends on the exposure. The controller aims
  for mean grey 80. It raises exposure to 6000 us at gain 80, then gain to 248, then exposure to at
  most 12000 us (blur). It steps <= 1.25x per change, or 2x when the image is > 3x off or > 10 %
  clipped. The lamp-lit hall: 12000 us / 248, grey 48, settled in 3 writes. Outdoors (afternoon)
  needed ~3000 us x 80. Fixed exposure still works: `--rs "--exposure 8000 --gain 160"`.
  Recordings made before 2026-11-21 evening have end-of-exposure stamps: replay those with
  14.8 ms - exposure/2. New ones carry `/camera/infra1/exposure` (exposure us, gain, mean grey per frame).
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
| Hall at night, 14 m loop around the mark, auto exposure (12000 us / 248), **after the accel calibration** (`rec_20261121_112027`) | replays 0.15 / 0.39 / 0.52 m (1.0-3.9 %), z within 0.10 m, yaw -0.1..-2.9 deg, 0 of 3 diverged; live on the Jetson 1.19 m (8.5 %) |
| Hall at night, 70 m walking loop, auto exposure (`rec_20261121_120344`) | live 1.28 m (1.8 %), z -0.17 m; clean laptop replays: old triangulation limits 0.58-1.66 m (z -0.15..-0.18, yaw +2..+11 deg), **new limits 0.83-0.92 m (1.2-1.3 %)**, z +0.13 m, yaw +5..+7 deg; Jetson replays 1.11 / 1.06 m |
| Hall, 102 m walking loop, up to 20 m out (`rec_20261121_124946`) | live 3.08 m (3.0 %); clean replays: old limits 3.45-3.80 m (yaw -14..-20 deg), **new limits 3.04-3.14 m**, yaw -2.5..-4.3 deg; **z +2.3..+3.3 m in every run** (+3 cm/s while walking, see Open) |
| Hall, 74 m loop, same route as `rec_20261121_120344` (`rec_20261121_132942`) | live 3.09 m (4.2 %); clean replays 1.93-2.40 m (2.7-3.3 %), z +1.0 m, yaw +10..+12 deg |

**VINS-Fusion comparison (2026-11-23, laptop replays, `real/vins/`)**: VINS odometry ties OpenVINS on 3 of 4
loops (e.g. rec_20261121_124946 3.11 m vs 3.04-3.14 m, same +2.9 m climb) and is worse on rec_20261120_112708
(1.19-1.49 vs 0.87 m). It diverged in 2 of 24 runs. Stock `loop_fusion` closed 0 loops in 8 runs (5-11 PnP inliers
at the revisit, needs > 25). With `MIN_LOOP_NUM 10` the end pose snaps to 0.06-0.25 m on 3 loops. Verdict: no
VINS offload; a laptop relocalisation map is the cheaper way to get that snap. Details in the journal.

**ORB-SLAM3 (2026-11-23, laptop replays, `real/orbslam3/`)**:
- Stereo-inertial final trajectories (after all loop / BA corrections): 0.28-0.29 m on
  rec_20261120_112708 (OpenVINS 0.87), 0.06 m on rec_20261121_120344 when its loop closed, 1.54-1.96 m on
  rec_20261121_132942 (OpenVINS 1.93-2.40). The live pose jumps 0.5-11 m at random during IMU init, and
  loops closed in only 2 of 8 runs. rec_20261121_124946 broke into 9 and 98 maps in its dark stretch.
- Relocalisation against a map saved from the other recording of the route (86 min apart), one frame
  at a time: on the mark the fixes repeat to 1-3 cm, but while walking only 7-18 % of frames relocalise
  (48-52 % against their own map). The limit is place recognition: a median of 6 BoW matches, and PnP is
  only tried from 15. At 1-2 Hz JPEG keyframes that is 6-18 fixes per ~100 s walk, with 21-44 s gaps.
- A map whose loop never closed holds the start twice, and 5-22 % of fixes on the mark land 0.35-1.8 m
  off. A closed map had none.
- Verdict: a laptop relocalisation map is not worth building as is. Details in the journal.

**Basalt (2026-11-29, laptop, official 0.1.7 binary, `real/basalt/`)**: beats OpenVINS on 1 of 4 loops
(rec_20261120_112708 0.71 vs 0.87 m, or rec_20261121_132942 1.69 vs 1.93-2.40 m, depending on the IMU noise
set), worse on the rest (rec_20261121_120344 2.13-2.44 vs 0.83-0.92 m), and diverged once in 8. Shows the
same +2.4 m climb on rec_20261121_124946. Verdict: keep OpenVINS. No GPU estimator runs on the original
Nano (cuVSLAM needs JetPack 5/6+ on Orin). Details in the journal.

**Learned relocalisation (2026-11-30, laptop, `real/loopclose/`)**: DINOv2 retrieval + SuperPoint/LightGlue +
PnP against a loop-closed map of the other recording of the route, 1 Hz JPEG keyframes as over wfb-ng:
82-84 % of walking keyframes fixed (ORB-SLAM3 7-11 %), max gap 5-9 s (ORB 30-37 s), on the mark 2-3 cm.
Single fixes are noisier than ORB's (6-11 % of fix pairs > 0.5 m; with >= 120 PnP inliers 44-51 % fixed,
1.4-1.8 % > 0.5 m, p99 0.50-0.53 m). Since 2026-11-30 evening the maps are built with SuperPoint at the native
640 px (`--sp-resize 0`) and lc.py runs 3 worker processes x 2 threads: 0.72 s per query wall offline (was 1.84),
77-80 % of walking keyframes fixed (3-5 % fewer), fix pairs > 0.5 m 4.6-9.0 %. One live query on 6 threads is
~1.05 s. With the VIO prior (`--prior`: candidates = the 2 map keyframes near the VIO-predicted position):
0.65 s median / 0.72 s p90 per live query, 68-76 walking fixes (5 % fewer than global top 5), fix-pair p99
0.69-0.93 m (was 0.92-1.20). Fast enough for 1 Hz on the laptop.
Fused into OpenVINS (`real/loopclose/fuse.py`: causal 4-DoF map <- VIO filter, 0.7 s fix latency): end-to-start
0.83 / 2.40 / 3.04 m -> 0.03-0.06 m, about 0.2 m from held-out fixes mid-lap (VIO alone 0.7-1.3 m). Off the mapped
route (102 m loop, a 107 s gap) it is plain OpenVINS until the first fix, which pulls it back in one 3.1-3.7 m
step. Since 2026-12-01 the output moves at most 0.3 m/s toward the filter (largest step per 15 Hz sample
0.02 m, mid-lap error ~0.3 m) and a correction > 1.0 m is a flagged jump (reset_counter for the FC). Planned live
setup: laptop fixes over wfb + a Jetson-sized twin onboard, one filter on the Jetson: [reloc-twin.md](reloc-twin.md)
(offline: an 80 s wfb outage 1.25 / 0.79 m without the twin, 0.23 / 0.29 m with it).

Tuning knobs tried on that loop (IMU noise x0.5/x2, gravity 9.78, more features, more SLAM
features, time shift 8.8-13.8 ms) all tie within run-to-run spread; `up_*_sigma_px 1.0` is worse.
Light and calibration mattered, estimator knobs did not - until the triangulation limits (2026-11-21):
with OpenVINS's defaults (`fi_max_baseline` 40) only ~1 MSCKF feature per update survived in the hall,
Raised to 200 / 20000 (default since 2026-11-21): in clean replays a little better in xy and clearly in
heading (102 m loop: yaw -2.5..-4.3 deg vs -14..-20). Jetson 33 ms per moving frame (27 before).

**Laptop replays before 2026-11-21 ~20:15 ran beside leftover OpenVINS nodes** (replay_laptop.sh killed
`ros2 run` but not the node; 47 were found, some days old, all processing every replay on domains 61-64).
The "random divergences" of 2026-11-20/21 (rec_20261121_092048 with time shift 11.3 ms or gravity 9.78,
1 in 3 on rec_20261121_105445, 3 of 4 on rec_20261121_120344, 3 of 3 on rec_20261121_124946) are not
trustworthy; with the script fixed, 12 of 12 replays held and repeats agree within centimetres.
Jetson replays (Docker --rm) were never affected.

Since 2026-11-21 `zupt_only_at_beginning: false` (bench; `--to-fc` keeps true for the drone): with
true, the estimate flew off as soon as the bench stood still after a walk (87 m in 20 s).

**Open:**
- Height climb on rec_20261121_124946 (102 m, flat floor): +3 cm/s whenever walking, in every heading
  and at every distance from the start, with both triangulation settings and live (+2.3 m). Carry pitch
  (+0.5 deg) and speed (0.83 m/s) match the 70 m loop an hour earlier, which closed within 0.2 m. VINS-Fusion
  (+2.9 m) and Basalt (+2.4 m) climb too, so it is in the data (IMU or calibration), not the estimator. Not
  explained; next: an out-and-back straight line, and a loop walked backwards.
- Re-check the conclusions drawn from laptop replays before the leftover-node fix (above), e.g. the
  2026-11-20 knob sweep and the time-shift / gravity tests on rec_20261121_092048.
- Accel calibrated 2026-11-21 (6-position, ArduPilot; offsets <= 0.09 m/s2, scales within 0.8 %).
  OpenVINS's end accel bias fell from -0.20 / -0.36 m/s2 (x/y) to +0.03..+0.06 / -0.02..+0.01, and the
  z error on the next loop was within 0.10 m. Re-check on a long loop (30 m+).
- Live on the Jetson was worse than every replay of the same bag (1.19 m vs 0.15-0.55 m, 9 replays,
  `rec_20261121_112027`). Ruled out on 2026-11-21: CPU (live 31 ms per moving frame of 66 ms, 7 ms
  behind, same as replays), dropped frames (live and replays processed the same 1808 frames), the
  Jetson build (Jetson replays 0.44 / 0.49 m), extra CPU load (Jetson replays beside 1.5 busy cores
  0.49 / 0.55 m), config (identical files) and initialisation (same orientation and biases). Not
  testable from the bag: the 13 s live OpenVINS ran before the recorder started. On
  `rec_20261121_105445` live matched the best replay (2.87 m). One live sample each: needs more live
  loops before calling it a live penalty.
- Daylit-hall loop at 3000 us not done since the Kalibr calibration.
- On the drone the FC IMU must be PX4's *filtered* pair (sim result, [sim.md](sim.md)); firmware
  route in [../real/firmware/README.md](../real/firmware/README.md).
