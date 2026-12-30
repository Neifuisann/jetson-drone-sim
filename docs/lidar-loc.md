# Lidar as a loop closer, and lidar + depth as one obstacle map

The YDLIDAR S2 Pro ([lidar.md](lidar.md)) used for two things beyond the viewer. State: built and tested
in PX4 SITL, offline on sim recordings (2026-12-02), and on real airborne Kakute H7 scans from
`rec_20261204_131232` / `log85_20000101_070920.ulg` (2026-12-04, [journal](journal/2026-12_sensor-fusion.md)).

## Hall map and lock rule (2026-12-23, on the Jetson, not flown)

**Map in use: `hall_merged_20261220.npz`** (4,892 wall cells). It went back in on 2026-12-23 after flight #14, in place of `hall_ba_20261222.npz` (3,366 cells):
with maps built without the flight tested it locks longer on all 3 runs of flight #14 (453 / 864 / 432 right half-second steps against 422 / 805 / 389).
Pre-flight fails if it is missing or if `hall_ba_20261222.npz` lies beside it. A new hall map: `real/laptop/hall_map_build.py`.

**How `AutoMap` picks a place** (`_best_place` and `AutoMap` in `real/jetson/pos_supervisor.py`):

1. After take-off it joins the probe scans into two windows and searches each map (the 5 newest, the largest always among them) over all headings.
2. A place counts if its fit is >= 0.35, it leads every other place (> 1 m or > 20 deg away) by >= 0.09, 60 % of the points lie on walls (40 % if at most 15 % of
   the directions disagree) and at most 50 % of the directions disagree with the map.
3. **Earlier scans must fit too.** The hall repeats itself: beyond the mapped part, scan after scan fits a look-alike 5-14 m along the hall, and two that agree
   prove nothing. So the supervisor keeps up to 6 joined scans from spots at least 1.5 m apart in the same flight, always the one from take-off. The winner must also
   be the best over all of them, and both their mean fit and the take-off scan's fit must be >= 0.10. The place held now is scored in the same way. These scans are dropped when
   the EKF frame changes (landing, position or heading reset).
4. Both windows must give the same place within 0.8 m and 0.15 rad.
   On a map from one flight only, a place within 1.2 m of that flight's take-off spot needs a fit of 0.25 (2026-12-24, not flown, journal section 33): 209 instead of 176 right locks in 366 tries, 17 instead of 16 wrong.
5. The lock is checked again every 5 s until one check agrees at least 1.5 m from where it locked. Until then nothing is written into the saved map. Every second check
   searches a much fuller map than the one in use, if there is one, and a match there replaces it.

6. **A lock that is lost and found again elsewhere** normally moves the position. It moves the map instead when the jump is over 0.5 m, further than the drone can have drifted since the last fix
   (at most 10 s ago), and the belly speed of the last 15 s says the position was right (`--lidar-relock-keep-m`, 2026-12-24, not flown, journal section 42).

7. **The take-off must fit** (2026-12-25, not flown, journal section 44): if the map file names take-off spots (`real/laptop/map_start.py`), a place counts only if this flight would have started at one of them.
   The hall repeats every 14 m; this removed 6 of 6 wrong locks on 9 new bags. A flight from any other spot gets no map position.

15 flights, `hall_merged_20261220.npz`, two start times, steps of 0.5 s: right place 4,088 -> 4,524, wrong place 490 -> 66, wrong locks 3 of 36 -> 0 of 29. Still weak: a first
lock with a wrong heading. **Hover still for 15 s after take-off, without yawing.** The far end of flight #14, about 14 m out, is outside every map: there VIO and belly
velocity carry the position (lidar odometry is off by default, below). Evidence: [journal, sections 2 and 12](journal/2026-12-22_map-lock-and-vio.md).

Try another map or rule offline: `scripts/ros.sh python3 real/laptop/analysis/maplock_sim.py --help` (about 10 s for 2 flights).

## 1. Map-relative position fixes (`real/loopclose/scan_loc.py`, live: `real/jetson/lidar_loc.py`)

Why: OpenVINS drifts 1-3 % of the path. The image relocaliser ([reloc-twin.md](reloc-twin.md)) fixes that
at 1 Hz with 5-9 s gaps, needs light and a GPU or the wfb link. The lidar can fix every scan (6 Hz), in
the dark, on blank walls, in ~1-3 ms of CPU on the laptop and 22 ms median on the Nano (below), and walls also give the heading.

How:
- **Map**: walk or fly the hall once. `scan_loc.py extract` pulls `/scan`, OpenVINS poses, and (on PX4
  drone bags without ground truth) `/fmu/out/vehicle_local_position(_v1)` + `/fmu/out/vehicle_attitude`
  converted to FLU. `scan_loc.py map` builds a 5 cm occupancy grid from the scans (`--poses slam|ekf|vio`),
  with optional 2D pose-graph loop closure (`--close-loop`). It stores a distance field, the nearest
  occupied cell, each cell's mean hit point and its local line direction. The Jetson only reads these
  tables (numpy, Python 3.6).
- **Fix**: VIO or EKF pose at the scan's stamp as the prior, beams levelled with roll/pitch (floor hits
  dropped, `rmin = 0.35 m` on the real drone), then dimensionally scaled point-to-line ICP on
  `u = [dx, dy, l_char * dyaw]` (`l_char = 2.0 m`, annealed Cauchy width `max(0.10, 0.4 * gate)`, adaptive
  eigenvalue threshold `max(5.0, 0.10 * w_sum)`). Why the scaling mattered: in the real large hall
  (`rec_20261204_131232`, median `42` wall beams/scan vs `~330` in Gazebo), the old unscaled `[m, m, rad]`
  `H` with fixed `lam_min = 40` could never satisfy `min(lam_x, lam_y) >= 40` (`lam_x + lam_y <= 42`),
  rejecting **98.8 %** of real airborne scans (`1.2 % -> 99.2 %` rank-3 after scaling) and returning `None`
  on 2-wall corridors. In a parallel-wall corridor (`rank = 2`), `icp()` also returns the unit wall normal
  `u_perp` so `pos_supervisor.py` constrains cross-track + yaw while keeping VIO/EKF along the corridor.
- **Fusion**: the same idea as `fuse.py` for the image fixes. A filter tracks only the slowly drifting
  map <- VIO transform (x, y, yaw), and the output is that transform x the VIO pose. Height is not
  touched.
- **Live**: `lidar_loc.py --map <npz>` re-publishes the VIO pose with the drift taken out on
  `/lidar_loc/poseimu`; `vio_px4.py --pose-topic /lidar_loc/poseimu` sends that to EKF2.

```bash
source /opt/ros/jazzy/setup.bash
python3 real/loopclose/scan_loc.py extract <bag dir> run1.npz [--vio-est est.txt]   # real bags: VIO from a replay
python3 real/loopclose/scan_loc.py map run1.npz map1.npz --poses slam
python3 real/loopclose/scan_loc.py loc run2.npz map1.npz [--emulate-real] [--drift-scale 0.03 --drift-yaw 2 --drift-rw 0.06]
```

### Offline results (sim room, 20 x 14 m, two 77 m loops flown on VIO, 2026-12-02)

Loop 2 localised on a map from loop 1. "Emulated S2 Pro" = 6 Hz, 8 % of beams dropped, each beam moved to
where a clockwise 167 ms turn stamped at its start would have seen it, de-skewed with VIO. "Real-like
drift" = 3 % scale, 2 deg/min yaw, 0.06 m/sqrt(s) random walk on VIO in both loops (the sim's own OpenVINS
drifts ~0.2 %). Error vs truth over the whole loop:

| Map | VIO | Lidar | fused median / p90 / max | VIO alone median / max |
|---|---|---|---|---|
| loop 1, VIO + scan-to-map | sim's own | sim 10 Hz | 0.072 / 0.108 / 0.152 m | 0.084 / 0.184 m |
| same | sim's own | emulated S2 Pro | 0.070 / 0.106 / 0.149 m | 0.086 / 0.184 m |
| same | sim's own | emulated, no de-skew | 0.080 / 0.132 / 0.176 m | |
| same | real-like drift | emulated S2 Pro | **0.076 / 0.121 / 0.180 m** | 0.495 / 0.871 m |
| same, no fixes for 40 s (40-80 s) | real-like drift | emulated | 0.088 / 0.262 / 0.547 m (max in the gap) | |
| loop 1 mapped with real-like drift, + scan-to-map | real-like drift | emulated | 0.140 / 0.219 / 0.329 m | 0.536 / 0.876 m |
| loop 1 mapped with real-like drift, VIO poses only | real-like drift | emulated | 0.292 / 0.546 / 0.660 m | 0.718 / 1.140 m |

- **Real airborne hall flight (`rec_20261204_131232` / `log85`, 2026-12-04, `3,430` total scans, `2,585`
  airborne at `0.92 m` median HAGL, T810 mount `--mount -0.01 0 0.07` from [drone-layout.md](drone-layout.md)):**
  - Zero airframe/prop self-echoes `< 0.65 m` (`0 / 2,585` scans at `hagl > 0.70 m`).
  - `scan_loc.py map --poses ekf --mount -0.01 0 0.07 --close-loop`: `340 x 378` cells (`0.05 m`), `2,844`
    occupied, `2,951` loop edges, map poses vs EKF median `0.074 m` / max `0.348 m`.
  - `scan_loc.py loc --use-ekf`: `2,585 / 2,585` fixes accepted (`0` rejected, `0` resets), **rank 3 in
    `99 %`** (vs `1.2 %` before dimensional scaling), ICP `0.8 ms` median / `1.6 ms` p90 / `3.1 ms` max on
    the laptop.
  - Parallel-wall corridor test (`1.8 m` half-width, `-0.220 m` cross-track + `+4.58 deg` yaw): `rank = 2`,
    `y = -0.2200 m`, `yaw = +4.58 deg`, `u_perp = [0, 1]`; `pos_supervisor.py` preserves EKF/VIO along-track
    `x = 2.000 m` while applying `y = +0.180 m` NED cross-track correction.
  - Replay of `rec_20261204_131232` through `pos_supervisor.py`: `hover_hold` active **`57.7 %`** of flight
    (vs `0.0 %` with `hover_min_pts = 50`), walking bystanders in front of the hovering drone cleanly gated
    by the gyro-consistent yaw-slip rate check (`--lidar-max-dyaw 3.0 --lidar-max-dyaw-rate 4.0`).
  - Post-hardening `scan_loc.py` regression (2026-12-05, `0` warnings): `room2.npz` on `map1_slam.npz`
    (`--emulate-real --drift-scale 0.03 --drift-yaw 2.0 --drift-rw 0.06`) used `613/613` fixes (`0` rej, `0` resets,
    `99 %` rank-3, ICP `2 ms` median, fused `median 0.057 m, p90 0.121 m, max 0.176 m, final 0.045 m`);
    `hall_flight_map_20261204.npz` pose `2584` `0.0179 m` (zero pert) / `0.0442 m` (pert), `20/20` `rank=3` sparse `45-pt` (`0.0210 m` med).
  - **Cross-day hall map (`rmax = 11.5 m`, 2026-12-05 post-`log86`)**: `scan_loc.py` now defaults to `rmax = 11.5 m`
    (keeping crisp `10.26-10.45 m` hall walls that `7.5 m` clipped — `36 %` of airborne `log86` beams), saves `rmax` in
    `GridMap.save()`, and auto-matches older `7.5 m` maps via `map_rmax()`. Built `data_bench/hall_flight_map_20261205_r11.npz`
    from `rec_20261204_131232` (`2,585` scans, `2,000` loop edges, `552 x 536` cells, `7,689` occ); cross-day `scan_loc.py loc`
    of `rec_20261205_091851` (`log86`) reached **`100 %` rank-3** (`1.3 ms` med ICP), and `pos_supervisor.py` replay jumped from
    `50.3 %` lidar lock / `594` searches (`hall_flight_map_20261204.npz`, old code) to **`97.0 %`** lidar lock / **`8`** searches
    (`1,232/1,232` consecutive `ok`, `0` `relock_sparse`). `icp()` Jacobian accumulation optimized (`4.44e-16` pose equivalence,
    `1.11x` faster); `room2.npz` on `map1_slam.npz` regression: `613/613` fixes, `99 %` rank-3, fused `0.054 m` med / `0.157 m` max.
- Fixes from every 6th scan (1 Hz, emulated S2 Pro, milder drift: 2 % scale, 1 deg/min) still gave
  0.078 m median and 0.217 m max (VIO alone: 0.105 m median, 0.347 m max).

### Closed loop in SITL

The 68 m room loop flown on VIO made to drift like the real one (`scripts/vio_drift.py` 3 % / 2 deg/min /
0.06 m/sqrt(s)), PX4 EKF2 with EV, two runs each:

| | EKF error RMSE / max (2D fit) | start-aligned RMSE / max | landed from take-off |
|---|---|---|---|
| drifting VIO -> EKF2 | 0.285 / 1.031, 0.258 / 0.647 m | 0.712 / 1.539, 0.713 / 1.357 m | 0.54, 0.81 m |
| drifting VIO -> `lidar_loc.py` -> EKF2 | **0.138 / 0.368, 0.120 / 0.286 m** | 0.376 / 0.714, 0.372 / 0.709 m | 0.44, 0.31 m |

```bash
scripts/vio_px4_test.sh --ev vio --route room --mag-type 6 --ev-ctrl 13 --drift "0.03 2.0 0.06" \
    --lidar-map data_bench/sim_lidar/map1_slam.npz
```

### No map beforehand (2026-12-11)

`pos_supervisor.py --self-map` (on by default when no `--lidar-map` is given) builds the map in flight from the first
`20 s` of steady hover and grows it from confident fixes. On `log140` it gave `0.05 m` median fixes through a
360 deg yaw turn. Details: `docs/vio-px4.md` "In-flight lidar map". `GridMap.build` falls back to OpenCV, then numpy,
when `scipy` is missing (Jetson: OpenCV, `0.7-1.4 s` per build on the Nano, 2026-12-12).

### Lidar odometry for long legs without a map (2026-12-23, off by default)

`real/loopclose/gauss_odom.py` measures the way against walls seen earlier in the same flight, and takes the slow drift out of VIO.
In `pos_supervisor.py` it is `--lidar-drift`, **off by default because it has not flown**. Evidence and limits:
[journal section 5](journal/2026-12-22_map-lock-and-vio.md). It needs a speed from the belly camera or VIO.

```bash
ssh jetson 'touch ~/drone_ws/data/.lidar_drift'    # on (rm = off), then restart VIO
python3 real/laptop/lidar_odom_eval.py <truth.npz>... --prior ekf --max-kf 50   # drift per distance on flown bags
```

The 5 s line in `vio_live.log` then has `drift ok:30 err=0.09 moved=0.52`: scans used, metres between lidar and VIO, metres taken
out so far. `nospeed` = no speed source, `nomatch` = too few wall points, `far` = more than 3 m apart, `idle` = VIO not in use.

### Belly speed against VIO's drift (2026-12-30, off by default, not flown)

`--belly-drift` (Jetson: `touch ~/drone_ws/data/.belly_drift`): while VIO is the position source, 0.6 of the belly camera's speed goes into the position. Replays of five flights without lidar: 95th percentile 1.92 -> 1.63 m
([journal](journal/2026-12-30_vio-first.md)).

### Way home in a place without a map: pictures of the way out (2026-12-24, off by default)

`trail_anchor.py`, `pos_supervisor.py --trail-anchor`. Gives RTH the drift of the EKF anywhere within 1.8 m of the way out, not only over home. Used only if no saved lidar map has been the
position source since arming (a map built in the same flight and lidar odometry do not count). **Not flown.** Evidence: [journal section 30](journal/2026-12-22_map-lock-and-vio.md).

```bash
ssh jetson 'touch ~/drone_ws/data/.trail_anchor'    # on (rm = off), then restart VIO
```

State: `trail_anchor` in `.vio_px4.json` (`ok`, `err_n`, `err_e`, `n_kf`, `n_fix`). First check on the Nano: `pos_timing_*.csv`, the lidar thread must keep up with the scans.

## 2. Lidar + depth -> PX4 collision prevention (`real/jetson/obstacle_px4.py`)

- **Lidar**: one horizontal slice, 360 deg, no echo = clear to 8 m. Beams that would meet the floor
  after levelling with the FC attitude are dropped.
- **FC attitude / height** come from `px4_cdr.PolledSubs` (`--poll-hz 25`, newest message per drain) instead of
  100 executor wake-ups a second: 30 % -> 22 % of a Nano core, publish rate unchanged at ~8 Hz (2026-12-12).
- **Depth**: `depth_obstacle.Obstacles` via `raw=True` CDR parsing (`depth_obstacle.parse_image`),
  throttled to `--depth-rate` (`10 Hz`, ~7.5 Hz at 15 fps). Forward cone, 3D band from 0.5 m above the camera
  down to `--floor-margin 0.25 m` above the floor (`0.25 m` default since 2026-12-05; eliminates `6.22 % -> 0.0 %`
  floor-tape dips on `131232_air`), holes = unknown; defaults `--depth-rmin 0.35` (`--sim 0.2`, clears
  arms/prop tips at r ~ 0.28 m), `--depth-kth 10`, `--depth-min-pts 12`, `near_guard` `< rmin` point guard
  (blocks `601 CLEAR` blind-spot leaks), and 2-frame persistence `--depth-persist 2` (`persist_depth`, returning
  `UNKNOWN` on `prev == CLEAR` / `None` / `clr_after_obs`) to reject 1-frame passive-stereo speckle drops.
  Since 2026-12-19 the two frames must also agree on the range (+-max(30 cm, 25 %)), else `UNKNOWN` and the
  lidar decides (sess257: depth flickering 83 / 152 / 283 cm in one bin facing a sunlit doorway, lidar 10 m).
  The camera side of the same fix is in `rs_ir_pub.py`: ASIC second-peak threshold 645 (`--depth-second-peak`,
  was the Default 325; repeating-texture aliasing gave stable 81 / 105 / 152 / 283 cm) and depth zeroed where the
  dotted IR is saturated (`--depth-sat-thr 250`). Journal 2026-12_kakute-h7-px4.md, 2026-12-19 16:21.
  `rebin_depth` uses `min_sub = 1 if inc_deg >= INC - 1e-6 else max(2, int(INC // inc_deg))` to prevent 1-sub-bin
  `+-40 deg` `CLEAR` leaks. Passive stereo SGBM fallback (`depth_obstacle.passive_stereo_depth`,
  `Half_3WAY_ZM15_g8_sp245`, opt-in `--stereo-sgbm` in `rs_ir_pub.py`, OFF by default): across `131232_air` (`1,289`
  frames) `Live P/R/FC = 99.96 / 97.28 / 0.0 %`, `Scan FC = 0.0 %`, `med |err| = 0.13 m`, `spike = 0.0 %`,
  `dip = 0.0 %` at `9.68 ms/fr` on laptop CPU (`0.0 %` FC/spike/dip across all 4 `rec_*` datasets; run
  `python3 real/laptop/vio_diag_plot.py --depth-bench --out-dir diag_plots/`). Not yet timed on Nano ARM64.
- **Temporal filter & publish rate (`opt_v2`)**: `--lidar-kth 3` (median beam per bin), dual-source `--rate 12 Hz`
  publish on both scans and depth (halves PX4 `data_age` sawtooth without adding depth CPU), and yaw-stabilized
  `ObstacleFilter` (`--obs-alpha 0.45`, `--obs-hold 0.6 s` through braking-tilt dropouts, `--obs-release 2.5 m/s`;
  fast attack on approaching obstacles, never latches `801 CLEAR` on `UNKNOWN` or release).
  Since 2026-12-24 (not flown) an unmeasured bin keeps its last value for 0.6 s (0.35 s when clear) and is then unknown; it used to count up to 8 m. A lidar silent for 0.5 s
  makes its bins unknown at once. `--lidar-pair 0.15`: two neighbouring beams within 0.15 m are an object, so a 5 cm post 1.5 m away is seen in 91 % of directions (was 0 %),
  8 cm at 2 m in 100 % (was 18 %). A depth picture with under 2 % of its pixels filled counts as no picture.
- **Merge**: per 5 deg bin, the nearer of the known values, into one `/fmu/in/obstacle_distance`
  (BODY_FRD, 72 bins). PX4 keeps one obstacle map, and two senders on that topic would overwrite each
  other's bins.
- **Why both**: the 0.8 m table that the Kakute sim flew into at 1.0 m height is below the lidar's scan
  plane. Only the depth camera sees it coming.
- **Mounting** (drone, defaults since 2026-12-02): `--lidar-z 0.17` (scan plane above the PB04, which is
  what `dist_bottom` measures from: plane 74.5 mm over the arm axis, PB04 98.5 mm under it),
  `--cam-pitch 8.6` (the D430's tilt, Kalibr) and `--cam-z 0.06`; `--sim` keeps 0.07 / 0 / 0. Without the
  camera pitch the floor read as a wall where the optical axis meets it: 1.03 m ahead with the camera
  0.25 m up (synthetic), and the front bins read 1.38-1.46 m on the drone.
- **State (2026-12-02 late, after `log67_flight.ulg`)**: runs by default with `vio_bench.sh --px4`
  (`--no-obstacles` to drop it). In `log67_flight.ulg` (6.0 Hz into the FC, `CP_DIST 0.8`,
  `CP_GUIDE_ANG 30`), CP deflected sticks `> 15 deg` on `55 %` of moving samples and reversed on `1.9 %`
  from `CP_GUIDE_ANG 30` side-steering plus `168` single-frame `20-34 cm` right-side depth spikes.
  `obstacle_px4.py` now carries the CDR fast path, 2-frame depth filter, `ObstacleFilter` + 12 Hz publish,
  and `--sim` `off_us` PX4 clock sync fix (not yet synced to Jetson), and `real/params/kakuteh7_px4_smooth_move.params`
  prepares `CP_GUIDE_ANG 0.0`, `CP_DIST 0.7`, `CP_DELAY 0.20`, `MPC_JERK_MAX 3.5`, `MPC_XY_VEL_P_ACC 1.8`,
  `MPC_MAN_Y_MAX 50.0`, `MPC_MAN_Y_TAU 0.20` (not yet applied to the FC; across 4 closed-loop
  `t810_loaded_full` SITL scenarios, `opt_v2` cut speckle frames to `0.0 %`, `> 20 deg / 100 ms` jumps
  to `0.0-6.8 %`, and moving tilt jerk p90 to `13.1-23.4 deg/s` vs `55.8-58.2 deg/s` baseline with safe
  obstacle stops `0.73-1.35 m`).
  - Pre-flight checks (`2026-12-02` evening):
    - direction: the scan turns against the gyro in 35 of 35 turning scan pairs (REP 103 right) and the
      carrier sat at 150-240 deg while walking (0 deg = nose); a hand on the left read 0.32 m at 270 deg;
      a chair 1.40-1.51 m at +10..+18 deg in depth, confirmed by the user.
    - tilt, synthetic (floor only, 1.0 m, roll/pitch up to 15 deg and 12 + 12): no bin under 8 m from the
      lidar, no depth bin; with the attitude left out or its sign flipped the floor shows at 4.5-5.6 m
      (lidar) and 0.99-1.36 m (depth), so the test can fail.
    - tilt, by hand (props off, ~1.2 m, `preflight_tilt.csv`): 30-39 deg nose down left every front
      sector clear (8.0 m); near returns while rolled 35-43 deg were 0.5-0.6 m above the floor after
      levelling (the user, the chair), not the floor.
    - `log67_flight.ulg`: `obstacle_distance_fused` and `collision_constraints` logged; PX4 CP slows/stops
      only while sticks are deflected (no active fly-back while hovering).

## On the Jetson Nano (2026-12-02)

`scan_loc.py loc room2.npz map1_slam.npz --emulate-real --drift-scale 0.03 --drift-yaw 2 --drift-rw 0.06`
in `drone-ros:vio` (numpy 1.19.5), Jetson otherwise idle; same fixes and errors as the laptop (fused
median 0.076 m):

| | laptop | Nano |
|---|---|---|
| ICP per scan, median / p90 / max | 2.3 / 2.8 / 5.4 ms | 22.4 / 26.1 / 55.7 ms |
| correlative search (first fix, after a loss) | 72 ms | 868 ms |

At 6 Hz the ICP uses ~13 % of one core. The search held up the re-published VIO pose for ~0.9 s while
it ran in the ROS callback, so `lidar_loc.py` now matches in a worker thread on the newest scan only.
Replay on the Nano (sim room run, 60 s, VIO poses 10 Hz + scans 10 Hz into `lidar_loc.py`): 600 poses
in, 600 out, largest output gap 148 ms against 139 ms in the input, ~50 fixes per 5 s, 0 lost,
ICP + levelling 18-28 ms median. Not yet measured next to a running OpenVINS.

