# Lidar as a loop closer, and lidar + depth as one obstacle map

The YDLIDAR S2 Pro ([lidar.md](lidar.md)) used for two things beyond the viewer. State: built and tested
in PX4 SITL and offline on sim recordings, 2026-12-02 ([journal](journal/2026-12_sensor-fusion.md)). Not
run on real lidar data yet: no bench recording has `/scan` in it (`vio_bench.sh --record N --lidar` now
records it).

## 1. Map-relative position fixes (`real/loopclose/scan_loc.py`, live: `real/jetson/lidar_loc.py`)

Why: OpenVINS drifts 1-3 % of the path. The image relocaliser ([reloc-twin.md](reloc-twin.md)) fixes that
at 1 Hz with 5-9 s gaps, needs light and a GPU or the wfb link. The lidar can fix every scan (6 Hz), in
the dark, on blank walls, in ~1-3 ms of CPU on the laptop and 22 ms median on the Nano (below), and walls also give the heading.

How:
- **Map**: walk or fly the hall once. `scan_loc.py map` builds a 5 cm occupancy grid from the scans,
  placed by VIO poses refined scan-to-map as it goes (`--poses slam`). It stores a distance field, the
  nearest occupied cell, each cell's mean hit point and its local line direction. The Jetson only reads
  these tables (numpy, Python 3.6).
- **Fix**: VIO pose at the scan's stamp as the prior, beams levelled with VIO roll/pitch (floor hits
  dropped), then point-to-line ICP. Only the directions the scan constrains are corrected, so a long
  corridor gives no along-axis fix and VIO carries that axis. The first fix, and any fix after 5
  rejections, searches +-0.6 m / +-6 deg first.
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

- Every fix had rank 3 here: the room always shows two non-parallel walls or a pillar. A long corridor
  will give rank 2; not tested yet.
- **The map is the limit**: fused error tracks the map's own error (map poses vs truth: median 0.071 m
  clean, 0.146 m mapped with drift). Map building has no loop closure yet. Close the mapping loop (pose
  graph, or the image relocaliser's loop-closed map) before trusting a hall-sized map.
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

## 2. Lidar + depth -> PX4 collision prevention (`real/jetson/obstacle_px4.py`)

- **Lidar**: one horizontal slice, 360 deg, no echo = clear to 8 m. Beams that would meet the floor
  after levelling with the FC attitude are dropped.
- **Depth**: `depth_obstacle.Obstacles` via `raw=True` CDR parsing (`depth_obstacle.parse_image`),
  throttled to `--depth-rate` (`10 Hz`, ~7.5 Hz at 15 fps). Forward cone, 3D band from 0.5 m above the camera
  down to 0.15 m above the floor, holes = unknown; defaults `--depth-rmin 0.35` (`--sim 0.2`, clears
  arms/prop tips at r ~ 0.28 m), `--depth-kth 10`, `--depth-min-pts 12`, and 2-frame persistence
  `--depth-persist 2` (`persist_depth`) to reject 1-frame passive-stereo speckle drops.
- **Temporal filter & publish rate (`opt_v2`)**: `--lidar-kth 3` (median beam per bin), dual-source `--rate 12 Hz`
  publish on both scans and depth (halves PX4 `data_age` sawtooth without adding depth CPU), and yaw-stabilized
  `ObstacleFilter` (`--obs-alpha 0.45`, `--obs-hold 0.6 s` through braking-tilt dropouts, `--obs-release 2.5 m/s`;
  fast attack on approaching obstacles).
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

