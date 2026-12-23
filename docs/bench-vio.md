# Bench VIO: OpenVINS on the Jetson with the D430 IR pair and the FC IMU

Current state and how to run, record, replay and score it. Evidence and history behind every
default: [journal/2026-11_jetson-bench-vio.md](journal/2026-11_jetson-bench-vio.md). Calibration:
[calibration.md](calibration.md). Machines and access: [systems.md](systems.md).

## Pipeline (all in the `drone-ros:vio` container, started by `vio_bench.sh`)

```
Omnibus F4 Pro (ArduPilot, USB MAVLink, RAW_IMU 200 Hz) --fc_mavlink_imu.py--> /fmu_imu (FLU)
D430 IR pair+depth 640x480 @ 30 fps alt, USB 3 ---------rs_ir_pub.py-------> /camera/infra{1,2}/image_rect_raw (15 Hz clean) + depth (15 Hz dotted)
                                                         OpenVINS (ov_msckf, stereo) -> /ov_msckf/odomimu, poseimu, pathimu
                                                         vio_view.py -> http://localhost:8091 on the Jetson (tunnel it)
```

- Config: `real/openvins_bench/estimator_config.yaml` (15 Hz: `track_frequency: 16.0`, because 15.0 dropped every second frame and ran at 7.5 Hz until 2026-11-21; `num_pts: 200` points/camera since 2026-12-05, half-res tracking, `max_clones: 8`, `max_slam_in_update: 15`, `max_msckf_in_update: 30`, `fi_max_baseline: 1000`, `fi_max_cond_number: 1000000` (2026-12-22, was 200 / 20000: far points in a hover were all thrown away; not timed on the Nano yet, see [journal](journal/2026-12-22_map-lock-and-vio.md)), `up_msckf_sigma_px: 1.5`,
  online calibration OFF, IMU noise in `kalibr_imu_chain.yaml` tripled on the previous FC to stop divergence, or `imu_kakute_20261204.yaml` with `--px4`).
- Camera-IMU file: `real/openvins_bench/imucam_kalibr_20261120.yaml` (Kalibr; default `--calib kalibr`)
  or the factory one written by `rs_ir_pub.py --write-calib` (`--calib factory`). 640x480 only.
- **Defaults (updated 2026-12-05 evening): `--exposure 0 --alternate --alt-ae own --alt-exp-max 14000` +
  `ToneMapper` (`c=8.0, headroom=16.0, clahe_clip=1.2, glare_thr=230.0`, tight-BBox `7x7` dilated `15x15` `boxFilter`
  specular glare soft-clamp `<= 200 DN`, `2.14x` faster with `0` pixel diff), decoupled 1-slot clean-IR worker thread
  (keeps 30 fps `wait_for_frames()` `< 2 ms` so dotted depth frames do not drop), non-blocking `ensure_settings()`
  (prevents `200-334 ms` capture stalls during AE writes), `--alternate` normal AE deadband `[0.45, 2.20]` + 3-frame
  debounce (urgent unchanged), tightened `dotted()` label-flip hysteresis (`>= 15` samples/label, `>= 20 %` fill,
  `> 8 pp`), `OPENBLAS_NUM_THREADS=1` for Python nodes (`OMP_NUM_THREADS=2` for OpenVINS in `vio_bench.sh`), optional
  `--stereo-sgbm` (OFF by default; live uses D430 ASIC `rs.stream.depth`), and a fixed mid-exposure time shift of
  14.8 ms (bench) / 9.8 ms (Kakute drone).** Each frame is stamped at the middle of its exposure from the
  camera's per-frame exposure metadata. On USB 3, `rs_ir_pub.py` runs 30 fps with the projector on
  every other frame (15 Hz clean tone-mapped IR for OpenVINS, 15 Hz dotted active depth); pass
  `--no-alternate` for passive 15 fps (USB 2 / A/B). The controller meters on clean-frame ROI median
  (`y 25-87.5 %, x 10-90 %`, ignoring ceiling lamps and sky) with target grey 80 and highlight
  hysteresis (8 % ROI sat). Exposure rises first to 12000 us at OV9282 native unity gain 16, then
  gain to 248, then exposure to 14000 us in `--alternate` (16000 us passive), using a clean-write
  sequence because fw `5.17.0.10` freezes hardware AE when `emitter_on_off=1` (see
  [jetson.md](jetson.md)). The 256-entry log LUT divides `(v - 16.5)` by `(actual_exposure x gain)`
  against a slow log-EMA scene radiance anchor before publishing, preserving sub-DN dark detail
  through OpenVINS's `pyrDown` and keeping KLT locked across hardware exposure jumps. Opt-outs:
  `--no-alternate`, `--no-depth`, `--no-tone-map`, or fixed `--rs "--exposure 8000 --gain 160"`. New
  recordings carry `/camera/infra1/exposure` (exposure us, gain, raw mean grey per frame).
- `ROS_LOCALHOST_ONLY=1`: DDS stays on `lo`, so pulling the USB cable or Wi-Fi dropping does not
  starve the nodes (it once sent the pose to kilometres).
- `vio_view.py` restarts OpenVINS when the pose moves > 5 m/s for 0.5 s or gets > 30 m away; hold the
  bench still and it re-initialises.
- `vio_view.py` shows OpenVINS's track image only to a stream held open > 4 s (a browser on :8091); one-frame grabs
  (`bench_ctl.py /ir.jpg`) get the plain left IR image, and JPEGs are encoded only when a client takes one
  (2026-12-12: 36-40 % -> 17-27 % of a Nano core, and OpenVINS no longer draws track images nobody watches).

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
Raised to 200 / 20000 (default 2026-11-21 to 2026-12-22, now 1000 / 1000000): in clean replays a little better in xy and clearly in
heading (102 m loop: yaw -2.5..-4.3 deg vs -14..-20). Jetson 33 ms per moving frame (27 before).

**Laptop replays before 2026-11-21 ~20:15 ran beside leftover OpenVINS nodes** (replay_laptop.sh killed
`ros2 run` but not the node; 47 were found, some days old, all processing every replay on domains 61-64).
The "random divergences" of 2026-11-20/21 (rec_20261121_092048 with time shift 11.3 ms or gravity 9.78,
1 in 3 on rec_20261121_105445, 3 of 4 on rec_20261121_120344, 3 of 3 on rec_20261121_124946) are not
trustworthy; with the script fixed, 12 of 12 replays held and repeats agree within centimetres.
Jetson replays (Docker --rm) were never affected.

Since 2026-11-21 `zupt_only_at_beginning: false` (bench; `--to-fc` and `--px4` set `true` for the drone): with
true, the estimate flew off as soon as the bench stood still after a walk (87 m in 20 s).

**2026-12-04 late (Kakute H7 drone bags `rec_20261202_111348`, `rec_20261202_121922`, flight `rec_20261204_131232`):**
- **Double-contrast CPU & noise trap fixed (`vio_bench.sh`, `rs_ir_pub.py`):** in `rec_20261204_131232` (`log85`),
  `rs_ir_pub.py --tone-map` published log-LUT images at `gain = 248`, and OpenVINS still ran `histogram_method: "CLAHE"`
  (`clipLimit = 10.0`), inflating `FAST(10)` on `320x240` **20.3x** from `201` to **`4,084` corners/frame** and pushing
  live OpenVINS lag on the Nano to `p90 = 853.5 ms` / `max = 1,552.1 ms` (`18` jumps `> 0.25 m`, max `5.40 m`).
  `ToneMapper` now applies a gain-scaled read-noise quadratic toe (`knee_dn = 1.0..4.2 DN`) plus mild `CLAHE(2.2)` once
  in `rs_ir_pub.py`, and `vio_bench.sh` sets `histogram_method: "NONE"` unless `--no-tone-map` is passed (`FAST(10)`
  `4,084 -> 676` on `rec_20261202_121922` shiny stretch, 2-step FM-RANSAC KLT survival `88.0 % -> 92.0 %`).
- **Kakute H7 IMU noise config (`real/openvins_bench/imu_kakute_20261204.yaml`, `--px4` default):** `/fmu_imu` on the
  Kakute H7 runs at `245-247 Hz` with still `|acc| = 9.806-9.809 m/s^2`, airborne filtered `acc_std = 0.14-0.23 m/s^2`
  (`acc_nd = 0.015`), and tight BMI088 bias walk (`acc_rw = 0.00025` vs the bench Omnibus F4 Pro's `0.0012`). With
  `grid 5x4`, `num_pts 180`, `min_px_dist 10`, and `imu_kakute_20261204.yaml` (`gravity_mag: 9.81`):
  - `rec_20261202_121922` (137 m fast shiny-hall walk that previously diverged to `26.3-39.4 m` / `5.67 m/s`): end drift
    dropped to **`6.49-6.84 m`** (`xy 5.15-5.44 m`, max speed `2.84-2.94 m/s`) on raw + CLAHE, and **`6.15-7.42 m`**
    (`4.5-5.4 %`) on `ToneMapper v2` + `NONE` (`2` runs each).
  - `rec_20261202_111348` (26.6 m drone loop): **`0.61 / 0.61 m`** (`2.3 %`, `z -0.01 m`, yaw `-3.9 deg`, `2` runs).
  - `rec_20261204_131232` (572 s real flight bag): **`0 / 0` jumps `> 0.25 m`** (`max_step = 0.104-0.110 m`, airborne
    `z` span `0.87-0.92 m` vs `10.91 m` live on the starved Nano, `2` runs).
- **Visual relocalisation (`real/loopclose/lc.py`, `real/loopclose/fuse.py`, updated 2026-12-05):** `cmd_map` saves
  `kalibr_path` in `map.json` (hardened `_resolve_kalibr`), `cmd_query` inherits `--tone-map`/`--no-tone-map` from `map.json`,
  `cmd_close` uses wrapped-yaw + linear `C(t)` interpolation (`max_dt = max(0.2, 0.55 * dt_kf)`), and `fuse.py` adds
  `--q-gap 0.4`, `--gap-cap 8.0`, decoupled `--z-rate 0.3 m/s`, and `--jump 1.0` (`4.9x` lower peak held-out error than `0.0`).
- **2026-12-05 R&D results (`estimator_config.yaml` `num_pts=200` + glare soft-clamp `ToneMapper`, 2 runs each):**
  - `rec_20261202_121922` (137 m shiny hall): closed-loop (`lc.py` + `fuse.py` `q_prior`/`q_twin`) **`0.03 m` (`0.0 %`)** end drift,
    `179/179` (`100 %`) queries fixed, `0` resets, `max_dz = 0.0799 m` (held-out `med 0.15 m / p90 0.56 m` for `p+t`).
    Pure open-loop plateaus at `6.37 / 6.94 m` (`4.6 % / 4.9 %`, `z +4.46 / +4.26 m` across the bag's `2.015 s` `/fmu_imu` dropout).
  - `rec_20261204_131232` (572 s flight): `3.52 / 3.48 m`, `max_step = 0.1591 / 0.1609 m`, **`0 / 0` jumps `> 0.20 m`** (open-loop and `lc.py`/`fuse.py`, `max_dz = 0.0482 m`).
  - `rec_20261202_111348` (26.6 m drone loop): **`0.24 / 0.08 m` (`0.9 % / 0.3 %`)**, `max_step = 0.0897 / 0.0900 m`, **`0 / 0` jumps `> 0.20 m`**.
- **Diagnostics (`real/laptop/vio_diag_plot.py`, Jazzy sourced):**
  ```bash
  python3 real/laptop/vio_diag_plot.py --ir --bag data_bench/rec_20261202_121922 --out diag_plots/ir_tm.png
  python3 real/laptop/vio_diag_plot.py --tracks --bag data_bench/rec_20261202_121922 --apply-tm --out diag_plots/klt.png
  python3 real/laptop/vio_diag_plot.py --traj --runs <dir1> <dir2> --labels run1 run2 --out diag_plots/traj.png
  python3 real/laptop/vio_diag_plot.py --lc --lc-mode all --ov-est <est.txt> --close-dir <dir> --fuse-dir <dir> --out-dir diag_plots/
  ```
  Not yet verified live on the Jetson Nano hardware after merge (`--stereo-sgbm` is opt-in and not timed on ARM64).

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
