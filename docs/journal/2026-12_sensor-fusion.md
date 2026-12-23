# Sensor fusion: VIO into PX4, lidar as a loop closer, lidar + depth obstacles (December 2026)

Topic docs: [../vio-px4.md](../vio-px4.md), [../lidar-loc.md](../lidar-loc.md).

## 2026-12-02: brainstorm -> what was missing

Of all the drone's sensors, the 2D lidar was the only one unused on the real drone (viewer only), and it
is the only one that works in the dark and on blank walls and gives heading without the compass. Nothing
from the Jetson reached the Kakute's EKF2 at all: `vio_mavlink.py` is ArduPilot-only. Plan, in order: (1)
VIO into EKF2 on PX4; (2) the lidar as a map-relative fix, tested like the image relocaliser was (map one
run, localise another); (3) lidar + depth as one obstacle map for PX4 collision prevention. The Jetson
was off the cable all night, so everything below is PX4 SITL (x500_full, indoor room 20 x 14 m) on the
laptop.

## 2026-12-02: VIO -> EKF2 in SITL (`scripts/vio_px4_test.sh`)

New: `real/jetson/vio_px4.py` (vio_mavlink.Bridge with DDS I/O), `scripts/ekf_eval.py` (EKF2 position vs
truth, 2D yaw + offset fit), `offboard_pattern_test.py --route` (`room` = 68 m loop), the test script.
Logs in `logs/vio_px4_<tag>_*.log`, PX4 ulogs in `PX4-Autopilot/build/px4_sitl_default/rootfs/log/2026-12-01/`
(UTC).

Runs, in order (3 m square at 1.5 m, 0.7 m/s unless noted; EKF error = fit RMSE / max):

| Tag | Setup | EKF error | Notes |
|---|---|---|---|
| truth_sq (1st) | truth EV, FRD | 0.330 / 0.677 m | bridge crashed at its first log line (NaN flow quality): this was flow only |
| truth_sq (2nd) | truth EV, FRD, baro off | 0.041 / 0.130 m | flight "FAIL": never detected landing (vz reset trap below) |
| truth_sq (3rd) | truth EV, FRD, baro on | 0.652 / 1.750 m | compass switched heading -> 3D at 29 s, yaw reset, EV pos rejected (test ratio 11), 2.4 m off the path |
| truth_sq_hdg | truth EV, FRD, MAG_TYPE 1 | 0.476 / 1.481 m | EKF yaw 35 deg off the world |
| truth_sq_evyaw | truth EV, FRD, EV yaw, MAG_TYPE 6 | **0.028 / 0.091 m** | the bridge's frames are right |
| vio_sq | VIO, FRD, EV yaw, re-align 1 s | 2.665 / 4.196 m | 18 re-aligns; EKF heading 67 deg off; 3.6 m off on landing |
| vio_sq_norealign | VIO, FRD, EV yaw, no re-align | 0.272 / 1.275 m | 1 session; EV yaw restarts reset the yaw by up to 1.8 rad |
| vio_sq_ned_evyaw | VIO, **NED**, EV yaw, MAG_TYPE 6 | **0.089 / 0.242 m** | VIO alone 0.07 m RMSE; 0.34 m max off the path |
| vio_sq_ned_mag | VIO, NED, EV_CTRL 5, mag auto | 0.127 / 0.603 m | |
| none_sq | flow + rangefinder only | 0.331 / 0.730 m | landed 0.44 m from take-off |
| room_vio1 | VIO, NED, EV yaw, 68 m route | 0.101 / 0.304 m over 76 m | landed 0.15 m from take-off; recorded (data_bench/sim_lidar/room_vio1) |

Findings (details in [../vio-px4.md](../vio-px4.md) "Traps found"):
- EKF2 v1.17 + rangefinder-only height: `fuseHaglRng` never refreshes `_time_last_hgt_fuse`, so
  `isHeightResetRequired()` is always true and EV velocity resets vz on every sample (5583 resets in
  one flight; land setpoint vz 0.03-0.16 m/s instead of 0.7, `in_descend` never set). `EKF2_BARO_CTRL 1` avoids it.
- FRD + EV yaw: every EV yaw (re)start resets the yaw and clears `yaw_align`, then the compass realigns.
- OpenVINS in SITL loses its SLAM features in the pattern's in-place turns (MPC_YAWRAUTO_MAX 45 deg/s):
  quality < 50 in 44 % of samples on the 3 m square; EKF2 then runs on flow for those moments.
- Flow + compass only on the 68 m room loop (`room_none`): **failed**. The EKF heading ended 180 deg off
  (the sim's compass again), PX4 left offboard on leg 9 of 11 and the drone ended 115 m from take-off
  (240 m "flown"). The 3 m square on flow only was fine (above): the long loop is what breaks it.
- room_vio2 (second 68 m loop, recorded): EKF 0.079 / 0.181 m over 77 m, landed 0.075 m from take-off.

## 2026-12-02: lidar localisation offline (`real/loopclose/scan_loc.py`)

Recordings: `data_bench/sim_lidar/room_vio1`, `room_vio2` (ros2 bags of /scan 10 Hz, truth, OpenVINS
poseimu, EKF2 position, FC IMU); extracted to `room1.npz`, `room2.npz` (1372 / 1377 scans, 137 / 138 s).

Maps from loop 1 (`scan_loc.py map ... --poses truth|vio|slam`), 5 cm cells: truth poses 4229 occupied
cells; VIO poses 9406 (blurred: map poses vs truth median 0.076, max 0.302 m); VIO + scan-to-map
("slam") 7177 (median 0.071, max 0.141 m). All three show the 4 walls, 3 pillars, the crate and the
partition; the 0.8 m table is below the scan plane and missing, as it should be.

Synthetic checks first: wall normals right; ICP from a 0.36 m / 10 deg wrong prior with the search:
0.302 / -0.200 m / 10.00 deg for a true 0.3 / -0.2 / 10 (after storing each cell's mean hit point:
cell centres alone left a 2.3 cm bias); a two-wall corridor gives rank 1 (along-axis not corrected).
ICP 1.2 ms, search 128 ms on the laptop.

Loop 2 on the loop-1 map (all fixes rank 3; error vs truth):

| Map | Options | fixes | fused median / p90 / max | VIO only median / max |
|---|---|---|---|---|
| slam | - | 1226 | 0.072 / 0.108 / 0.152 m | 0.084 / 0.184 m |
| slam | --emulate-real | 613 | 0.070 / 0.106 / 0.149 m | 0.086 / 0.184 m |
| slam | --emulate-real --no-deskew | 598 (2 rejected) | 0.080 / 0.132 / 0.176 m | |
| slam | drift 2 % + 1 deg/min | 1226 | 0.073 / 0.122 / 0.185 m | 0.099 / 0.351 m |
| slam | emulate + drift 3 %, 2 deg/min, rw 0.06 | 613 | **0.076 / 0.121 / 0.180 m** | 0.495 / 0.871 m |
| slam | same + no fixes 40-80 s | 412 | 0.088 / 0.262 / 0.547 m | |
| slam | emulate + drift 2 % 1 deg/min, every 6th scan (1 Hz) | 102 | 0.078 / 0.147 / 0.217 m | 0.105 / 0.347 m |
| slam, mapped with the same drift | emulate + drift | 613 (1 rejected) | 0.140 / 0.219 / 0.329 m | 0.536 / 0.876 m |
| same, + no fixes 40-80 s | | 412 | 0.168 / 0.287 / 0.460 m | |
| VIO poses only, mapped with drift | emulate + drift | 613 | 0.292 / 0.546 / 0.660 m | 0.718 / 1.140 m |

The first drift setting (scale + slow yaw) barely moved "VIO only": a scale error cancels on a closed
loop; the random walk term (`--drift-rw`) was added for the real-like case. The fused error follows the
map's own error; the map has no loop closure.

## 2026-12-02: lidar fixes in closed loop (SITL)

The room loop (`--route room`) flown on VIO made to drift like the real one (`scripts/vio_drift.py`: 3 %
scale, 2 deg/min yaw, 0.06 m/sqrt(s) random walk, seed 1), EV yaw on, compass at start only.
`--lidar-map data_bench/sim_lidar/map1_slam.npz` runs `real/jetson/lidar_loc.py` between the drifting VIO
and `vio_px4.py`; the map is the one from loop 1 above (no drift in that mapping run).

| Tag | lidar | EKF error RMSE / max | max off the path | true landing point from take-off |
|---|---|---|---|---|
| room_drift_lidar | yes, 10 Hz sim scans, 2-4 ms per fix, 0-2 rejected per 5 s | 0.138 / 0.368 m over 79 m | 0.56 m | 0.436 m |
| room_drift_nolidar | no (same drift) | 0.285 / 1.031 m over 79 m | 0.63 m | 0.537 m |

Without the 2D yaw fit ("raw", start-aligned) the two are 0.376 / 0.714 m (lidar) vs 0.712 / 1.539 m:
the lidar halves the RMSE and cuts the worst error to a third. `lidar_loc.py` took out a map <- VIO
transform that grew to ~0.6 m and -4.6 deg over the loop; 0-2 of 50 fixes per 5 s were rejected, none
lost. One run each so far (a first no-lidar run was spoiled: the test script was edited while it ran,
its EKF scorer never stopped). The landing points differ less (0.44 vs 0.54 m): both EKFs end within
0.17-0.23 m of truth, the rest is the EKF's frame heading vs the world.

## 2026-12-02: OpenVINS restarted in the air from the FC's state

Patch `sim/patches/openvins-init-state.patch` (applied in `ros2_ws/src/open_vins`, so the Jetson image
gets it at the next `sync.sh --vio`): ROS 2 parameter `topic_init_state` (nav_msgs/Odometry: global frame
z up, R_ItoG quaternion, velocity in the global frame, gyro bias in twist.angular). While not initialised,
the first camera frame within 0.1 s of such a state calls `VioManager::initialize_with_gt` instead of
waiting for stillness. `vio_px4.py --init-topic /ov_msckf/init_state` publishes the FC's attitude,
position and velocity converted NED/FRD -> north-west-up/FLU. Test: `vio_px4_test.sh --vio-restart 60
[--init-from-fc]` kills OpenVINS 60 s after the flight script starts and starts a fresh one in the air.

First attempt, both broken, but they measured two other things:
- `room_restart_stock`: OpenVINS was killed at 60 s and, by a script bug (`set -e` + a `kill` of the
  already dead group ended the restart subshell), never restarted. So: VIO for the first ~45 s of the
  loop, then flow + gyro heading (compass at start only). EKF 0.198 / 0.610 m over 78 m, 0.28 m max
  off the path, landed 0.47 m from take-off.
- `room_restart_fcinit`: the patched OpenVINS aborted at start ("parameter 'topic_init_state' has
  already been declared": run_subscribe_msckf declares every -p override itself). So: no VIO at all,
  flow + gyro heading. EKF 0.596 / 1.277 m over 93 m flown, 1.92 m off the path, 1.18 m height error.
Both fixed (has_parameter instead of declare; `|| true` on the kills).

Fixed runs (`room_restart2_*`, OpenVINS killed 60 s into the flight script, i.e. ~45 s into the loop):

| Tag | fresh OpenVINS | EKF error RMSE / max | max off the path | landed from take-off |
|---|---|---|---|---|
| room_restart2_stock | "failed static init: platform moving too much" 672 times in the air; the rest of the loop on flow + gyro heading | 0.347 / 0.684 m | 0.34 m | 0.492 m |
| room_restart2_fcinit | started from the FC's state at the first frame (v = 0.86 m/s); new bridge session aligned at once | **0.118 / 0.253 m** | 0.43 m | **0.067 m** |
| (no restart: room_vio1 / room_vio2) | | 0.101 / 0.304, 0.079 / 0.181 m | 0.26 m | 0.152 / 0.075 m |

In the fcinit run the hook started OpenVINS 4 times within 0.4 s: `VioManager::initialized()` is true
only after the first filter update, a few frames later, and the first state matched the frame time
exactly ("No IMU measurements to propagate with"). Now it starts once, from the newest FC state at least
10 ms before the frame (`external_init_done`); rerun below.

Repeat batch (`logs/overnight_batch7.log`), with the start-once fix:

| Tag | EKF error RMSE / max | max off the path | landed from take-off | notes |
|---|---|---|---|---|
| room_restart3_fcinit | 0.218 / 0.444 m | 0.24 m | 0.179 m | started once, from the state 28 ms before the frame, v 0.65 m/s |
| room_restart3_stock | 0.194 / 0.541 m | 0.32 m | 0.614 m | 668 failed static inits; started only after landing |
| room_drift_lidar2 | 0.120 / 0.286 m | 0.43 m | 0.309 m | |
| room_drift_nolidar2 | 0.258 / 0.647 m | 0.58 m | 0.813 m | 0.53 m height error |

Two runs each:
- lidar vs no lidar on drifting VIO: RMSE 0.138 / 0.120 vs 0.285 / 0.258 m, max 0.368 / 0.286 vs
  1.031 / 0.647 m, start-aligned RMSE 0.376 / 0.372 vs 0.712 / 0.713 m, landing 0.44 / 0.31 vs
  0.54 / 0.81 m. The lidar halves the error, every measure, both runs.
- OpenVINS restarted in the air, from the FC's state vs stock: landing 0.067 / 0.179 vs 0.492 / 0.614 m,
  max 0.253 / 0.444 vs 0.684 / 0.541 m; RMSE 0.118 / 0.218 vs 0.347 / 0.194 m overlaps (flow alone holds
  this small, well-textured room well). The stock OpenVINS never came back in the air in either run.

## 2026-12-02 evening: first hand-carried loop with the drone (`rec_20261202_111348`)

Drone (Kakute H7, PX4 v1.17) with the Jetson, FC over uXRCE-DDS on TEL1 (CP2102 adapter, 921600),
`real/laptop/record_loop.sh --seconds 180 --still 10 --vio "--px4 --lidar"`; the Jetson on Wi-Fi
(Mikudayo 5 GHz) so both cables could come out. New in the bag: the FC's own `vehicle_attitude`,
`vehicle_local_position_v1`, `vehicle_odometry` and `/scan`. Lit hall at night (exposure at its 12 ms cap,
gain 248). Carried **near the mark** (user): turned and moved about, never more than ~1.3 m away.

Recording: 176.4 s, 1.67 GB, IMU 247 Hz, IR 15 Hz; still 0-11 s and 133-176 s; first and last views
match (same floor lines and lamps). `cam_imu_check.py`: median 399 KLT corners; camera vs gyro with the
`fwd_down12` rotation: correlation +1.00 / +1.00 / +0.97, scale 1.01 / 1.06 / 0.87 (x, y, z), time shift
**+10.8 ms** (config 14.8 ms, the bench FC's). The rotation is right.

Replays on the laptop (`replay_laptop.sh`, configs in `data_bench/cfg_drone_20261202/`, runs in
`data_bench/runs_drone_20261202/`, `ov_loop_score.py`):

| config | drift end-start, run a / b | xy | yaw | VIO path | % of path |
|---|---|---|---|---|---|
| REC: as recorded (ZUPT whenever still, 14.8 ms) | 0.56 / 0.66 m | 0.53 / 0.65 | +8.2 / +11.8 deg | 29.0 / 28.0 m | 1.9 / 2.4 |
| TS11: 10.8 ms | 0.79 / 0.82 m | 0.77 / 0.81 | +9.5 / +10.0 deg | 28.2 / 28.1 m | 2.8 / 2.9 |
| FC_TS11: ZUPT at start only (drone), 10.8 ms | 0.66 / 0.33 m | 0.63 / 0.25 | +9.5 / +2.5 deg | 29.0 / 29.7 m | 2.3 / 1.1 |
| FC's EKF (flow + rangefinder + compass, in the bag) | 4.51 m | | 39 deg | 54-63 m | |

All three configs tie within the run-to-run spread (0.33-0.82 m); 10.8 ms is not better than 14.8 ms
here. VIO stayed within 1.15-1.28 m of the start, as the user carried it; the FC's EKF wandered up to
6.8 m and logged 54-63 m: hand-carried at 0.6 m (`dist_bottom` median 0.60 m), the flow turns tilt and
rotation into travel. VIO's xy error is in the bench's range (1-3 % of path), its yaw error (+2.5 to
+11.8 deg in 3 min) is the weak part. This loop tested rotation more than translation.

## 2026-12-02 night: Kalibr on the drone (`rec_20261202_115024`)

`real/laptop/record_calib.sh --seconds 90 --still 4 --vio "--px4" --rs` (new: spoken cues, control over
the wfb radio 10.5.0.2, copy once the cable is back in). The whole drone moved in front of a 4x6 AprilGrid
(32 mm tags, `real/kalibr/aprilgrid_32mm.yaml`), props off. The first take was stopped and deleted (user).
Converted with `rec_to_kalibr.py --clahe 4` (the target was grey ~48 at 12 ms / gain 248; 0 corners
without CLAHE), IMU model `real/kalibr/imu_kakute.yaml`. Result `real/kalibr/work/drone1c-*`:

- fx/fy 372.9 / 374.4 (factory 385, bench Kalibr 2026-11-20 394), k1 -0.025, baseline 48.8 mm (factory
  49.9), reprojection 0.57 / 0.58 px.
- Camera 8.6 deg down from the FC (design 12), left IR camera 71 mm forward, 15 mm left, 19 mm below the
  FC IMU; time shift 9.8 ms.
- Gyro-only cross-check (`cam_imu_check.py --solve-rotation`, factory intrinsics): pitch 12.0 deg / shift
  9.3 ms on this recording (rms 0.088 rad/s), 7.2 deg / 11.1 ms on the loop `rec_20261202_111348` (rms
  0.036 rad/s). The time shift agrees; the pitch is not pinned by gyro alone.

Replays of `rec_20261202_111348` (configs `data_bench/cfg_drone_20261202/`, `ov_loop_score.py`):

| config | drift xy, runs a-d | z | yaw | VIO path |
|---|---|---|---|---|
| FC_TS11: factory + `fwd_down12`, 10.8 ms | 0.63 / 0.25 / 0.63 / 0.50 m | -0.21 to -0.23 m | +9.5 / +2.5 / +9.5 / -0.2 deg | 29.0-29.7 m |
| KAL: the drone Kalibr set, 9.8 ms | 0.18 / 0.46 / 0.44 / 0.44 m | -0.05 to +0.09 m | +3.2 / -3.0 / -2.8 / -2.8 deg | 26.3-27.6 m |
| KROT: factory intrinsics + Kalibr extrinsics, 9.8 ms | 0.68 / 0.56 m | +0.02 / -0.15 m | -1.2 / +9.9 deg | 26.7-27.1 m |

KAL is modestly better in xy (median 0.44 vs 0.57 m, ranges overlap), clearly better in z (every run) and
holds yaw to ~3 deg. KROT is no better than factory: the set works whole, as on the bench. Now the
`vio_bench.sh --px4` default (`real/openvins_bench/imucam_kalibr_drone_20261202.yaml`, shift 0.0098).
Open: scale. The loop stayed within 1.5 m of the mark; KAL logs ~8 % less path than factory and nothing
here says which is right. A walked loop that goes several metres out (Next 1) or a tape-measured
straight line would settle it.

## 2026-12-02 night: walked loop with the drone across the hall (`rec_20261202_121922`)

`real/laptop/record_loop.sh --seconds 180 --still 10 --back 45 --wait 30 --vio "--px4 --lidar"`, USB cable
out for the walk: control over the wfb radio (10.5.0.2; new fallback in `record_loop.sh`, and `--wait`
says "unplug the cable" first so pulling it does not shake the still start). Recording 176 s, 1.6 GB, still
0-11.2 s and the last 24 s, first/last frames match (ORB median shift 3.6 px). `cam_imu_check.py`: median
398 KLT corners, time shift +10.2 ms (Kalibr 9.8).

Replays (`data_bench/runs_drone_121922/`), both calibrations diverge:

| config | drift end-start a / b | yaw | VIO path | first 85 s: path / farthest / z range |
|---|---|---|---|---|
| KAL (drone Kalibr) | 39.4 / 26.3 m | +38.5 / +36.0 deg | 190 / 178 m | 79.6 m / 20.5 m / 1.48 m (both runs) |
| FC_TS11 (factory + `fwd_down12`) | 58.0 / 13.2 m | +3.2 / +8.8 deg | 235 / 157 m | 83.6-84.4 m / 21.7-22.6 m / 2.71-2.85 m |

All four runs walk at ~1 m/s and agree up to ~85 s after OpenVINS starts, then jump to 3-5 m/s between 90
and 110 s. Images there: the camera (12 deg down, carried low) sees open shiny floor with lamp reflections
and far tables; Shi-Tomasi corners median 42-53 (min 24) vs 80-124 before; motion blur on the lamps at
100-105 s (exposure at its 12 ms cap, grey 55-65). Not a calibration effect. Over the good first 85 s KAL
holds height within 1.48 m against 2.7-2.85 m for factory (carried height changes by ~0.3 m), and its path
is 5 % shorter; which scale is right is still unknown (no ground truth: the user could say how far from the
mark the far end of the walk was, VIO says 20.5-22.6 m).

Lidar as a scale reference does not work on carried data: during the walk the median return is 0.3-0.4 m
(the carrier); dropping returns under 1 m leaves a median of 44 beams per scan in the hall, and scan-to-scan
ICP chains gave VIO/lidar ratios from 1.1 to 5 (tried and dropped). It should work in flight.

## 2026-12-02 late: pre-flight checks for the first VIO flights

User: check that lidar + depth give obstacle avoidance, that VIO drift cannot break the drone, that the
logs are useful, that closed-loop VIO runs, and that tilting does not fake obstacles and the PB04 flow
works on BAMU. Results (details in docs/vio-px4.md "First real flights", docs/lidar-loc.md section 2,
docs/kakute-h7.md):

- VIO runaway: replaying `rec_20261202_121922` through `vio_px4.py`, 71 % of the poses in the 88-112 s
  divergence (median 3.3 m/s) had quality >= 50. Added `--speed-max 2.5` (26 % left, good stretches
  unchanged at 94 %) and `vio_view.py --reset-speed 2.5` for `--px4`. A VIO-vs-FC-velocity check was
  not usable on carried data (flow at hand height disagreed by 1.4-2.1 m/s even when VIO was right).
- Depth floor phantom: `depth_obstacle.Obstacles` ignored the D430's 8.6 deg tilt, so the floor read
  as a wall (1.03 m ahead in a synthetic test, 1.38-1.46 m front bins on the drone). Fixed with
  `mount_pitch_deg`; lidar height offset 0.07 -> 0.17 m. Synthetic tilt tests pass and fail when the
  attitude is removed; the props-off tilt test showed no floor phantom at 30-43 deg.
- Lidar direction looked mirrored (hand at 270 deg) but was right: the user's hand was on the left; the
  scan turns against the gyro (35/35) and the carrier sits at 150-240 deg.
- PB04 on BAMU: `SENS_FLOW_ROT 4` (right for its MAVLink mode) doubled rotation (flow = -1.0 x gyro,
  1.44 m/s rms fake velocity, EKF jumped 1.8 m with VIO out). Set 0: +1.17 / +1.08 x gyro, 0.31 m/s.
- FC: `EKF2_EV_CTRL` 13, `EKF2_EV_QMIN` 50, `CP_DIST` 0.8 applied with the user's OK; 7 topics added to
  the SD logger list; `--obstacles` now on by default with `--px4`.
- FC log download over USB with a small LOG_REQUEST_DATA script (28 MB in ~4 min); logs in
  `data_bench/fclog/`.

## 2026-12-02 night: first flight with VIO fused, lost a motor after 3 min (FC log 67)

FC log `data_bench/fclog/log67_flight.ulg` (log id 67, downloaded over USB). Armed 1253.9 s, Position
mode, hover ~1.05 m facing the cabinets. Over 176 s: VIO into the FC 13.1 Hz, quality >= 50 on 85 %
(median 100), EKF2 fused EV position on 77 % of samples (3 % rejected), flow 90 %; obstacle map 6.0 Hz,
collision prevention active (`collision_constraints` logged). EKF x/y ranged 2.7 / 2.5 m, z 0.63-1.56 m.

At 1434.53 s motor 1 (front-right in PX4's quad-X) lost thrust: one jolt (cmd 0.76 / 0.27 on motors 1 / 2
for one sample), then the controller drove motor 1 to 1.00 by 1434.73 and the others towards 0, while
the battery current fell 18.1 -> 7.5 -> 0.7 A at a steady ~15 V. Full command with no current = no
load on motor 1 (prop off or slipping) or a motor/ESC that stopped. Rolled right to 55 deg by 1435.6,
hit the floor upside down ~1436. Vibration before was steady (accel sd 0.2-0.4 m/s2 per axis, last 0.6 s
too) and the motor commands balanced (0.44-0.51), so no warning. Kill switch (ch8, SD) went to 2000 at
1435.90, 1.3 s after the failure (disarmed by kill-switch 1440.92), and was back off afterwards: not the
cause. VIO and obstacle messages stopped at 1435.2 while falling; the Jetson did not answer over wfb
after the crash. `DSHOT_TEL_CFG 0`: no ESC telemetry, so RPM per motor is not in the log.

## 2026-12-02 night: log67 impact g, first fall on the EVA foot pads

Same log, times from log start (as above). The user asked how hard the fall was and whether the new
EVA foot pads worked. Correction to the entry above: the drone did not land upside down first. It
touched down level on its feet, and the motors then flipped it before the kill switch cut them.

- Touchdown at 1435.21 s: roll -0.8 deg, pitch 0.2 deg, legs first, 3.4 m/s down and 0.3 m/s sideways
  (accel integrated from the steady hover at 1434.55 s; rangefinder slope 3.1-3.7 m/s; EKF vz 3.0 m/s
  60 ms earlier). It fell from a 1.14 m range reading (standing reading 0.197 m, so ~0.94 m) with the
  other 3 motors still giving 0.3-0.4 g. That equals a ~0.58 m free-fall drop.
- `sensor_combined` (BMI088 accel, 400 Hz raw, 10 ms means), along body -Z: 0.4, 6.3, **16.7**, 13.7,
  5.8, 2.9 g. The BMI088 clipped at its +-24 g range on 2 samples (~5 ms). The ICM-42688P clipped at
  +-16 g on 131 z samples (~17 ms at 7.9 kHz). So the true peak at the FC was above 24 g, and the
  log cannot show how far above. Most of the stop took ~40 ms. At ~3.1 kg on 4 level feet, that is
  ~130 N per foot for the 16.7 g mean and more than ~180 N per foot at the peak.
- The motors then flipped it. Outputs stayed up to 1999 us until 1436.11 s (kill switch). There was a
  side hit of 6.7 g (body -Y) at 1435.80 s and an upside-down hit of 7.3 g (+Z, 15 more ICM clips) at
  1436.02 s. These hits landed on the arms and the top, not the pads.
- Against the pad model (drone-layout.md "Leg foot pad" and "Crash loads on the Jetson", 30 x 30 x 30
  EVA 80): a 0.5 m drop gives 46 g at the tray, a 17 ms pulse and 42 % odds of a cracked T-joint.
  Bare legs at 0.5 m give 149 g, 7 ms and 100 %. A 46 g, 17 ms half sine would hold the BMI088 at
  24 g for ~11 ms (4-5 samples). This hit held it for only 2 samples, so the force was probably lower
  than that model. The per-foot load stayed under the ~300 N break estimate.
- Against the sess144 kill drop (2026-11-30, before the pads as far as these notes go): 2.6 m/s, side
  then legs, 8.6 g then 10.9 g (10 ms means), BMI088 clipped on 1 sample, ICM on 147. That is about
  the same g per m/s, and that pulse was also spread over ~40 ms. With 10 ms means and both IMUs
  clipping, the log cannot tell the pads apart from bare legs. Checking the T-joints, arm clamps and
  pads for cracks is the real test.

## 2026-12-02 late: log67 moving/yaw stutter and obstacle avoidance fixes

Analysis of `data_bench/fclog/log67_flight.ulg` (176 s flight in Position mode, `1255-1434.5 s`) for the
moving stutter, rotating-in-place stutter, and obstacle avoidance behaviour:

- **Moving stutter — PX4 Collision Prevention + D430 1-frame spikes (primary)**:
  - `collision_constraints` modified `344/435` (`79 %`) of moving samples. On steady sticks (`< 5 deg`
    change per 100 ms, `n=388`), CP deflected stick direction `> 15 deg` on `55.0 %`, `> 30 deg` on
    `33.5 %`, and reversed (`> 90 deg`, max `129 deg`) on `1.7 %`; frame-to-frame direction jumped
    `> 20 deg` on `23.5 %` (`> 45 deg` on `13.7 %`), and magnitude jumped `> 1.0 m/s2` on `8.2 %`.
    Median tilt-setpoint jerk `|d(tilt_sp)/dt|` was `34.5 deg/s` (`47.4 deg/s` when CP diff `> 1.0 m/s2`)
    vs `19.6 deg/s` on clean moves and `5.4 deg/s` in hover.
  - Causes: (a) `CP_GUIDE_ANG 30` steers `+-30 deg` toward the farthest bin even at 1.5-2.5 m distance,
    flipping left/right every 166 ms; (b) `168` single-frame `20-34 cm` passive-stereo noise hits on
    the right cone (`10-40 deg`, `0` on `320-355 deg`; also present props-off in
    `sess152_log100_preflight.ulg` at up to `10.8 %` in bin 7 at 35 deg) drove PX4 `_getScale(d)`
    negative (`d - CP_DIST = -0.60`), reversing acceleration; (c) `CP_DIST 0.8` scaled stick acceleration
    down from `0.8 + 1.0/0.8 = 2.05 m` out in an indoor room.
- **Moving & hover lag/outage — Nano CPU overload (secondary)**:
  - `1265-1309 s`: VIO lag `440-821 ms` (`100 %` over `EKF2_DELAY_MAX 200 ms`), then a `21.5 s` VIO
    outage (`1309.0-1330.5 s`, OpenVINS restarted -> `reset_counter` 1 -> 2). After restart, lag was still
    `100-164 ms` median, `237-390 ms` max (`10-22 % > 200 ms`), coinciding with mid-move EKF resets
    (`1345.6 s` `6.6 deg` pitch swing; `1417.5 s` `13.7 deg` pitch swing).
  - Code: `obstacle_px4.py` omitted `raw=True` on `/camera/depth/image_rect_raw` and ran depth on all
    15 Hz frames while `publish()` emitted at 6.0 Hz on lidar scans; `vio_px4.py` built/published
    `/ov_msckf/init_state` on every `vehicle_local_position` callback even while OpenVINS was running.
- **Rotating-in-place stutter — EKF2 hard velocity resets + yaw rate (primary + secondary)**:
  - In `TURN1` (`1390-1396 s`), `TURN2` (`1405-1410 s`), `TURN3` (`1432-1434.4 s`), OpenVINS held
    position (`5.1-7.5 cm` median vs EKF) and yaw (`< 0.8 deg` spread), but quality dropped `< 50` on
    `70-78 %` of samples. Every flicker back `>= 50` (`10` re-entries over `1335-1434.5 s`) restarted
    `ev_yaw` -> `yaw_alignment_changed = true` (`ev_vel_control.cpp:50`) -> hard `reset_vel_to_vision`
    (`10` vxy resets, `16` xy resets), overwriting EKF velocity (`0.02 m/s`) with `vio_px4.py`'s `deriv3`
    pose velocity spikes (`0.18-0.22 m/s`, max `1.491 m/s` in turns).
  - Pure position resets (`v_rst=0`) moved attitude `0.2-1.2 deg`; velocity resets (`v_rst=1`) kicked
    attitude `6.6 deg` at `1396.09 s` (`TURN1` end, `dv +0.216 m/s`, `139 deg/s` tilt jerk) and up to
    `-8.1..+7.7 deg` roll / `-5.4..+6.0 deg` pitch in `TURN2` (`158 deg/s` jerk).
  - Secondary: `TURN3` (`+88 deg/s`, full stick) had `d(yr)_std 3.85 deg/s` per 10 ms (`3.6x` `TURN1`'s
    `1.07 deg/s` at `-40 deg/s`) and `0.24-0.69` motor swing (`0.38-0.57` in `TURN1`) right before motor 1
    failed.
- **Obstacle avoidance / no fly-back**:
  - Sensors saw approaches in hover (`1318-1323 s`: `74 cm @ 245-250 deg`; `1386-1387 s`: `69 cm @ 175 deg`;
    `1398-1400 s`: `74 cm @ 350-355 deg`), and CP braked when sticks pushed into real obstacles
    (`3.0 -> 0.08-0.39 m/s2`, `-0.21 m/s2` at `77 cm`, `1414.0 s`).
  - `CollisionPrevention.cpp:190` only constrains when `is_stick_deflected` is true (no active fly-back
    when hovering, intentional for indoor rooms/gates).

Offline CP replay on `log67_flight.ulg` (`n=418` moving samples, `|orig| > 0.2 m/s2`):

| Config | med defl | > 15 deg | > 90 deg (rev) | > 20 deg / 100 ms jump | > 50 % mag cut |
|---|---|---|---|---|---|
| Log67 baseline (`0.8 / 0.4 / guide 30`, raw) | 17.7 deg | 55.3 % | 1.9 % | 22.6 % | 26.1 % |
| `guide 0` only (`0.8 / 0.4`, raw) | 2.3 deg | 38.8 % | 1.9 % | 18.3 % | 32.8 % |
| `guide 0` + `persist_depth` (`rmin 0.35`, `0.8 / 0.4`) | 0.1 deg | 21.3 % | 0.0 % | 7.9 % | 20.8 % |
| Prepared FC (`0.7 / 0.25 / guide 0`) + `persist_depth` | **0.0 deg** | **14.4 %** | **0.0 %** | **5.1 %** | **11.7 %** |

Jetson fixes + unit-test/replay results (not yet synced to Jetson):
- `real/jetson/obstacle_px4.py`: `raw=True` CDR subscription (`depth_obstacle.parse_image`), rate throttle
  to `--rate` (`10 Hz`, ~7.5 Hz at 15 fps), `--depth-rmin 0.35`, `--depth-kth 10`, `--depth-min-pts 12`,
  `--depth-persist 2` (`persist_depth`). Synthetic floor/noise/wall and CDR `16UC1`/`32FC1` tests pass.
- `real/jetson/vio_px4.py`: `Px4Bridge` quality hysteresis (`--q-recover 65 --q-hold 0.5`), 2-step secant
  velocity to PX4 (`deriv3` kept for speed/jump divergence check), `--vel-std 0.25`, and on-demand
  `/ov_msckf/init_state` publishing (20 Hz only when `poseimu` silent `> 0.3 s`). Replaying `log67`
  through `Px4Bridge` cut quality re-entries `10 -> 2` (`78.7 %` vs `81.8 %` fused) and peak turn speed
  `1.491 -> 0.585 m/s`.
- Prepared (NOT applied to FC): `real/params/kakuteh7_px4_smooth_move.params` (`CP_GUIDE_ANG 0.0`,
  `CP_DIST 0.7`, `CP_DELAY 0.25`, `EKF2_EV_CTRL 9`, `MPC_MAN_Y_MAX 50.0`).

### Closed-loop SITL verification (`t810_loaded_full`, 2026-12-02 late)

To check the real-log fixes closed-loop against PX4 v1.17 + Gazebo + OpenVINS + `obstacle_px4.py` +
`vio_px4.py` in Position mode (`MANUAL_CONTROL`):

- Built full-sensor loaded model `sim/models/t810_loaded_full/` (`t810_loaded_frame` 3.087 kg, hover
  0.44, `-0.20 m` PB04 flow/rangefinder, 6 Hz `lidar_2d_ros` on `lidar_2d_link` so PX4's `gz_bridge`
  does not bypass `obstacle_px4.py`, D430 at `(0.14, 0, 0.10)`, `/sim/ground_truth/odom`), spawned at
  `8.1,3.5,0.15,0,0,-0.15` in `indoor` facing `wall_east` (`~1.8 m` ahead).
- Found and fixed a bug in `real/jetson/obstacle_px4.py --sim`: `ObstacleDistance.timestamp` omitted the
  PX4-to-`/clock` offset (`off_us` from `/fmu/out/vehicle_attitude`), so PX4 `CollisionPrevention`
  would drop `--sim` obstacle messages as stale (`UXRCE_DDS_SYNCT 0`). Also eliminated `nan_to_num`
  `-inf` cast warnings on Gazebo depth. Added test-only `--vel-deriv3` and `--points-prefix` flags
  to `vio_px4.py` (defaults unchanged).
- Created `scripts/log67_degrade.py` (right-cone `21-34 cm` passive depth patches + `40-65 cm` small
  patches, `~110 ms` VIO lag, XY jitter + turn relock steps, seeded turn feature-drop flickers),
  `scripts/log67_sim_flight.py` (`HOVER`, `MOVE1`, `WALL_PUSH`, `MOVE2`, `TURN1..3`, `LAND`),
  `scripts/log67_sim_score.py` (heading-aligned EKF RMSE, 10 Hz subsampled `j>20%`), and
  `scripts/log67_sim_test.sh --mode baseline|fixed --seed N`. Both modes fed identical seeded faults.

`python3 scripts/log67_sim_score.py data_bench/fclog/log67_flight.ulg logs/log67_sim_base1.ulg logs/log67_sim_base2.ulg logs/log67_sim_fix1.ulg logs/log67_sim_fix2.ulg`:

| Run | CP `>15°` / `>90°` | `>20°/100ms` jump | move `|d(tilt)/dt|` p50 / p90 | turn re-ent / `vxy` (`tot`) | turn tilt pk / `|d(tilt)/dt|` max | speckle frames | min `fused` / wall | EKF XY RMSE / max |
|---|---|---|---|---|---|---|---|---|
| `log67_flight.ulg` (real) | 54.9 / 1.7 % | 23.2 % | 26.8 / 57.9 °/s | 8 / 5 (10) | 10.1° / 211.6 °/s | 12.1 % | 20 cm / - | - |
| `base1` (seed 1) | 30.8 / 7.2 % | 17.5 % | 12.6 / 57.4 °/s | 3 / 2 (6) | 12.2° / 65.0 °/s | 15.5 % | 21 cm / 1.46 m | 0.11 / 0.38 m |
| `base2` (seed 2) | 42.4 / 7.3 % | 14.9 % | 9.4 / 56.1 °/s | 3 / 2 (3) | 6.7° / 68.6 °/s | 15.5 % | 21 cm / 1.31 m | 0.26 / 0.79 m |
| `fix1` (seed 1) | 19.8 / **0.7 %** | **7.2 %** | **2.2 / 36.7 °/s** | **0 / 0 (0)** | **0.9° / 2.9 °/s** | **0.0 %** | 85 cm / 1.09 m | **0.08 / 0.24 m** |
| `fix2` (seed 2) | 20.5 / **0.9 %** | **5.2 %** | **1.9 / 40.7 °/s** | **0 / 0 (0)** | **0.9° / 2.7 °/s** | **0.0 %** | 86 cm / 1.10 m | **0.13 / 0.67 m** |

- Note on residual `0.7-0.9 %` (`>90°`) in `fix1`/`fix2`: 9 samples (`0.19 s`) during `MOVE2_R` where
  CP held `-0.09 m/s2` against the real `crate_tall` (`99-106 cm @ 85-90 deg`); `WALL_PUSH` against
  `wall_east` had `0.0 %` reversals (vs `30.0 %` in `base1`) and stopped cleanly at `1.09-1.10 m`.
- **Not verified here**: real flight on the Kakute H7, Jetson Nano CPU load with the fixes, and real
  yaw-rate step authority (`t810_loaded_frame` omits prop spin-up reaction torque in Gazebo).

### Deeper optimization + 4-scenario stress test (`opt_v2`, 2026-12-03 early)

Inspecting `fix1`/`fix2` revealed three remaining bottlenecks:
1. **Braking-tilt limit cycle + 6 Hz sawtooth (`obstacle_px4.py`)**: while braking past `crate_tall` in `M2_R`,
   the 2D lidar pitched up over the crate and snapped `106 -> 801 cm` and back (`63.3 deg/s` p90, `76.4 deg/s` max
   tilt jerk in `fix1`), and `±2 cm` lidar noise at 6 Hz flipped PX4 `_closest_dist_dir` across adjacent bins.
   Added yaw-stabilized `ObstacleFilter` (`--obs-alpha 0.45`, `--obs-hold 0.6 s`, `--obs-release 2.5 m/s`),
   `--lidar-kth 3` (median), and dual-source `--rate 12 Hz` publishing on both lidar scans and depth (`--depth-rate 10`).
2. **Blind-spot session alignment (`vio_px4.py`)**: mid-air OpenVINS jumps during 0-feature turns started
   new sessions (`ses = 4, 2` in `fix1`/`fix2`) and locked drifted offsets (`0.67 m` peak error in `fix2`).
   Added deferred alignment (`--no-defer-align` to turn off) so new sessions wait until `features >= --feat-min`.
3. **PX4 trajectory & CP params (`real/params/kakuteh7_px4_smooth_move.params`)**: added `MPC_JERK_MAX 3.5`
   (was `8.0`), `MPC_XY_VEL_P_ACC 1.8` (`2.4`), `MPC_MAN_Y_TAU 0.20` (`0.08`), and lowered `CP_DELAY` `0.25 -> 0.20`
   since 11-12 Hz dual publishing halves `data_age` sawtooth.

Tested across `log67` plus 3 new `t810_loaded_full` SITL scenarios (`scripts/log67_sim_test.sh --mode opt_v2`,
all runs `flight rc=0` and clean landing):
- On `log67` (`opt1`/`opt2`): `M2_R` `|d(tilt)/dt|` p90 dropped `63.3 -> 23.5 deg/s`, overall moving `p90` dropped
  `36.7-40.7` (`fix1/2`) -> `21.8-22.4 deg/s` (`opt1/2`), `ses` dropped `4, 2 -> 1, 2`, `emax` fell to `0.27-0.28 m`.

| Scenario / Run | `defM` / `r>90%` | `>20°/100ms` jump | Move `|d(tilt)/dt|` p50 / p90 | Turn `re` / `vxy` (`tot`) | Turn tilt pk / max jerk | `spk%` / min `obs` | EKF XY RMSE / max |
|---|---|---|---|---|---|---|---|---|
| `log67` `opt1` / `opt2` | `0.0°` / `0.0-0.9 %` | `5.3 / 6.8 %` | `2.0 / 22.4`, `2.4 / 21.8 °/s` | `1, 0` / `0, 0` (`0, 1*`) | `3.7° / 26.2`, `3.8° / 32.8 °/s` | `0.0 %` / `0.73, 0.85 m` | `0.11 / 0.27, 0.11 / 0.28 m` |
| `table_low` `tbl_base1` (`0.88 m`, depth-only table) | `48.9°` / `10.5 %` | `17.3 %` | `7.9 / 56.1 °/s` | `-` (`0` / `1`) | `-` | `12.1 %` / `1.71 m` | `0.04 / 0.08 m` |
| `table_low` `tbl_opt1` / `tbl_opt2` | **`0.0°` / `0.0 %`** | **`0.0 / 0.0 %`** | **`1.4 / 15.5`, `1.5 / 13.1 °/s`** | `-` (`0` / `0, 0`) | `-` | **`0.0 %` / `1.35, 1.33 m`** | **`0.02 / 0.06, 0.03 / 0.07 m`** |
| `pillar_slalom` `pil_base1` (`1.0 m/s` rush + move+yaw) | `15.6°` / `14.1 %` | `30.1 %` | `25.7 / 58.2 °/s` | `2` / `2` (`7`) | `9.1° / 63.3 °/s` | `13.2 %` / `1.08 m` | `0.08 / 0.38 m` |
| `pillar_slalom` `pil_opt1` / `pil_opt2` | `24.6-29.7°†` / **`0.0 %`** | **`3.1 / 1.5 %`** | **`4.3 / 23.4`, `3.3 / 23.0 °/s`** | `2, 2` / **`0, 0`** (`1*, 1`) | `8.6° / 32.3`, `7.8° / 32.1 °/s` | **`0.0 %` / `0.91, 0.88 m`** | `0.10 / 0.27`, **`0.07 / 0.19 m`** |
| `vio_outage` `out_base1` (30 % spk, 10 s VIO off + 1.2 m jump) | `5.0°` / `4.3 %` | `19.6 %` | `13.1 / 55.8 °/s` | `1` / `0` (`3`) | `9.8° / 65.4 °/s` | `22.4 %` / `1.32 m` | `0.12 / 0.33 m` |
| `vio_outage` `out_opt1` / `out_opt2` | **`0.0°` / `0.0 %`** | **`1.1 / 1.1 %`** | **`1.6 / 23.1`, `1.6 / 23.2 °/s`** | `0, 1` / **`0, 0`** (`0, 0`) | `8.5° / 31.7`, `8.1° / 28.1 °/s` | **`0.0 %` / `1.13, 1.13 m`** | `0.11 / 0.45`, **`0.09 / 0.22 m`** |

`*` `tvx=1` in `opt2` (`t=47.88 s`) and `pil_opt1` (`t=50.02 s`) occurred on takeoff lift-off (`dv <= 0.018 m/s`), zero EV velocity resets in flight.
`†` `pillar_slalom` drives obliquely along `crate_tall`/`pillar_1` where PX4 CP bends acceleration cleanly tangentially (`3.1 / 1.5 %` jumps vs `30.1 %` baseline).
Not verified: real Kakute H7 flight, live Jetson Nano CPU load, real yaw authority (`t810_loaded_frame` omits prop spin-up torque).

## 2026-12-03: log67 motor-1 loss is not mechanical; Gemini's opt_v2 checked; flight console

Times here are ULog absolute (log start 1.09 s, so subtract 1.09 for the times in the entries above).

**Verdict: a stopped motor 1 (BLHeli_S desync, most likely), triggered by an EKF2 velocity reset, not a
lost or slipping prop.**
- Trigger, 1435.61 s, full-stick yaw at 88 deg/s, sticks otherwise centred: VIO quality came back over
  `EKF2_EV_QMIN` (41 -> 75 -> 83), EV fusion restarted and reset the EKF velocity (vxy reset counter
  72 -> 73: vx -0.007 -> -0.169, vy -0.049 -> +0.172 m/s) and position (+0.115 m). The velocity loop
  (`MPC_XY_VEL_P_ACC 2.4`) turned that into a roll/pitch setpoint step of -4.0 / +1.5 deg in one tick,
  rate setpoint -65 / +33 deg/s, roll torque -0.22 -> motor 1 0.49 -> 0.76 -> 0.56 and motor 2
  0.52 -> 0.27 within 20 ms. That +0.27 / -0.20 is the largest motor-command step of the whole flight
  (1.6x the previous max 0.167 at 1396.07 s); the 2nd and 3rd largest (1396.09, 1261.09 s) were also EV
  velocity resets. 11 vxy resets in flight in all.
- Then motor 1 gave no thrust: roll rate went -17 (the commanded torque) -> +81 deg/s while the controller
  raised motor 1 to 1.00 by 1435.81 s; a per-motor thrust fit to roll and pitch acceleration puts motor 1
  at ~0.3 of its modelled thrust by 1435.80 and 0.1-0.2 after, falling smoothly over ~200 ms (a rotor
  spinning down, not a prop leaving at once).
- Battery current, against `I = 17.3 x sum(cmd^1.5) - 2.2` fitted on the flight (no lag between current
  and commands): 1435.91 s measured **0.67 A** with motor 1 at 1.00 and the others at 0.00 / 0.13 / 0.27;
  predicted 1.0 A if motor 1 draws nothing, 18.4 A if it pushes a prop. 1436.52 s: 2.03 vs 1.8 dead /
  19.1 loaded. Baseline with motors off 0.55-0.59 A. A prop-less 3115 at full throttle draws ~1.5-3 A
  no-load, a slipping prop more, so motor 1 was not turning: ESC desync / stop (BLHeli_S on 10" props, a
  20 ms 0.27 step while yawing at full stick is the classic trigger), or an open phase / ESC channel that
  failed at that instant. Firmware DShot is unlikely: motor 1 is output 4 (TIM2 CH3) and output 3 (TIM2
  CH2, motor 3) on the same timer DMA burst kept working.
- Motor 1 trend before: within +-0.013 of the mean of the four over every 10 s of the flight
  (no slow loss of thrust); accel vibration metric steady 1.6-1.8 m/s2 until 1435.74.
- What the log cannot tell: RPM (`DSHOT_BIDIR_EN 0`, no ESC telemetry). Check on the drone: prop 1 and
  its nut, motor 1 turns freely, phase solder joints on the (soft-mounted) ESC, then the console's motor
  test (props off) and a hover log.
- Fixes in place: `EKF2_EV_CTRL 9` (no EV velocity, so no velocity reset on re-entry; in the profile),
  `vio_px4.py` quality hysteresis (log67 replay re-entries 10 -> 2). Not done: ESC side (Bluejay with
  higher rampup power / demag compensation, or bidirectional DShot for RPM); `CA_R*_SLEW` stays 0.

**Gemini's opt_v2 (2026-12-03 early) checked.** `log67_sim_score.py` on the saved ULogs reproduces its
table exactly. Limits: one baseline run per stress scenario (rule: two), SITL logs `actuator_motors` at
10 Hz and has no ESC model, so the failure mode was not simulated. On the real Nano (drone on the desk,
flight mode, 2026-12-03): obstacle_px4 gets depth at 6-15 Hz, processes 1.5-8.7 Hz with OpenVINS at load
4-8, and sent 6.0-7.5 Hz with `--rate 12` (the gate dropped lidar scans that followed a depth result);
`--rate 20` gives 6.6-9.3 Hz. Not the sim's 11-12 Hz, so `CP_DELAY` in the profile is 0.25, not 0.20.

**Live findings while building the console** (FC on laptop USB, no battery, transmitter off):
- One flight-mode start sat 150 s with no uXRCE-DDS session while the FC's client sent create_client
  (92 B in 4 s seen on the adapter); a lone agent and the next start connected at once. vio_bench.sh now
  restarts the agent if there is no session after 15 s.
- OpenVINS with the init-state patch prints "started from the external state", not "successful
  initialization": bench_ctl's init flag now knows both.
- The flight bag test (`rec_20261202_120752`, 23 s) has all 12 topics, but `/fmu_imu` at 76 Hz vs 139 Hz in
  the bench-topic bag before it: watch IMU drops in the first flight bag.
- On a featureless desk view: VIO lag 50-490 ms, quality 1, 8 sessions in 6 min.

Console, checks, logging: docs/flight-console.md.

## 2026-12-03: D430 projector alternation (rs_ir_pub.py --alternate)

The D430 now sits on USB 3 (5000M), so 30 fps with `emitter_on_off` fits. Probes on the drone (desk view,
`/tmp/rs_alt_probe*.py` on the Jetson, host pyrealsense2 / librealsense 2.55.1, fw 5.17.0.10):
- 30.0 fps, 0 frame gaps, projector strictly every other frame. Exposure 3000 us / gain 80: depth fill 64.8 %
  on clean vs 78.1 % on dotted frames (passive 65.1 %); 6000 us: 59.6 vs 76.4 %; 1500 us: 61.4 vs 81.4 %.
- Per-frame `frame_emitter_mode` matches the fill when `emitter_on_off` is switched on while streaming; set
  before `pipeline.start` the labels came out inverted (the frames called "on" filled 60 %, "off" 76 %).
- Exposure/gain write with `emitter_on_off` on: `set_xu(id=3) failed! Input/output error`. Off -> write -> on:
  OK, 134 ms. With the projector enabled, "off" = dots on every frame for that time.
- Camera AE + alternation, `auto_exposure_limit` 6000 + `auto_gain_limit` 248: steady 5977 us / gain 16 /
  grey 72, fill 74 vs 87 %. Uncapped it chose 13.9 ms.

First A/B (own exposure controller, toggling around each write): the controller wrote 5-7 times/s in this
scene (lamp in view: it also does in passive mode, 37 writes / 5 s at 150-600 us, grey 38): 104 dotted vs 44
clean per 5 s, clean IR 8.7 Hz, 6-16 drops, labels' fill equal at 150-700 us. Hence the camera's capped AE in
alternate mode (`--alt-ae camera`, default).

Second A/B, 2 runs each, flight mode, drone still on the desk (FC unplugged by then, so no DDS session and
OpenVINS idle in all four: the VIO side is NOT measured):

| run | IR / depth published | clean / dotted per 5 s | drops | exposure | depth preview fill | depth in / processed | obstacles to PX4 | load |
|---|---|---|---|---|---|---|---|---|
| passive 1 | 15.0 / 15.0 Hz | - | 0 | own AE 258-284 us, gain 80 | 54 % | 9.3 / 5.7 Hz | 7.5 Hz | 1.2 |
| alternate 1 | 15.0 / 15.0 Hz | 75 / 75 | 0 | camera AE 5977 us, gain 16 | 86 % | 13.7 / 6.6 Hz | 9.1 Hz | 1.9 |
| passive 2 | 15.0 / 15.0 Hz | - | 0 | own AE 497-605 us, gain 80 | 47 % | 10.8 / 5.5 Hz | 7.5 Hz | 2.0 |
| alternate 2 | 15.0 / 15.0 Hz | 75 / 75 | 0 | camera AE 5977 us, gain 16 | 86 % | 13.7 / 7.5 Hz | 9.4 Hz | 1.3 |

Label fill in alternate: 71-72 % (clean) vs 86 % (dotted), never flipped. Console "dots" stays off by default
until OpenVINS is run with it (FC powered): rate, lag and quality on the still drone, then a walked loop
(the exposure policy differs: 6 ms camera AE vs the own controller), and outdoors.

## 2026-12-03 night: alternation checked with OpenVINS running; AE setpoint; on by default

Drone still on the desk, FC on USB (DDS session up, battery off), evening room lights only, Jetson over Wi-Fi.
`vio_bench.sh --px4 --lidar`, 30-40 s probes of the published topics (rclpy in the container):

| run | exposure | clean IR grey | depth fill (dotted frames) | clean / dotted per 5 s | OpenVINS |
|---|---|---|---|---|---|
| passive (run up 36 min) | own AE ~12 ms x 248 | 49 | 30 % | - | 10.7 Hz, q 25, lag 800 ms |
| alternate, camera AE, factory target | 5977 us x 16 | **17 (black level)** | 57-58 % | 75 / 75 | 15 Hz, q 100 |
| alternate, own AE (2 s gap) 12 ms | 12000 us x 248 | 49 | 36 % | 75 / 75 | - |
| alternate, own AE 6 ms cap (2 s, then 4 s gap) | 6000 us x 150-225 | 29-102 (hunting) | 42-51 % | 57-63 / 88 with writes | 10-12.5 Hz IR, 2 resets |
| **alternate, camera AE, setpoint 2000 (new default)** | 5977 us x 217 | 30 | 44-47 % | 75 / 75, 0 writes | **15 Hz, q 100, lag 84-114 ms, no reset** |

(The passive run's 800 ms lag and q 25 came from a session up 36 min; after any restart lag was ~100-250 ms, so
the OpenVINS column is not a fair A/B. A walked loop is still needed.)

Findings:
- The camera's AE meters on the dotted frames: at setpoints 400 / 1000 / 1500 / 2000 / 2500 the dotted frames
  read grey 26 / 58 / 86 / 114 / 122 and the clean ones 16 / 20 / 24 / 30 / 32 (gain 16 / 65 / 127 / 209 / 246).
  The max at 6 ms in this room is grey ~32. More gain costs dotted fill (55 % at gain 65, 42 % at 246).
- The advanced-mode setpoint stays in the camera until a reset. Factory 1536.
- With alternation switched on at the first frame (as before) the camera AE stayed at gain 16 whatever the
  setpoint; switched on after 1 s of frames it follows the setpoint. That was why the first night run was dark.
- Two starts labelled every frame "dotted" (no IR to OpenVINS, rs_ir_pub printed no status). Fallback added:
  metadata label stuck 30 frames -> frame-number parity + the fill check. It fired after camera restarts.
- Own controller in alternate mode: each write costs ~13 frames (~430 ms), and frames around a write can carry
  the wrong label, so it read dotted frames as clean and hunted. Kept as `--alt-ae own` (4 s gap, frames
  around a write dropped) but not the default.
- Projector 300 / 360 mW: fill unchanged (~45 %), and at 360 mW the AE lowered gain (clean frames brighter:
  likely spill). 150 mW stays.
- Stopping the container (`docker stop`) dropped ssh over the Jetson's Wi-Fi 3 times out of 3; a `docker run`
  client left in a dropped ssh session was killed with it. Start VIO in a fresh ssh after a stop.

Console "dots" is now on by default (`preflight.VIO_ALTERNATE`, also used by the checklist's "Start VIO" fix,
which until 20:10 posted its own request without `alternate` and so started passive depth with the box ticked).

VIO -> FC lag FAIL in the console (20:08, lag 1013 ms; 600-900 ms sustained over a minute, load 8.9) while
OpenVINS itself was 40-80 ms behind its images: vio_px4.py (Python 3.6 rclpy) sat at 74 % of a core taking
~200 callbacks/s (attitude 86 Hz, local position 47 Hz, RC 23 Hz, OpenVINS pose and 2 point clouds 9.5 Hz each)
and its 20-deep pose queue handed EKF2 poses up to ~1 s old. Fix: pose queue depth 2, point clouds subscribed
raw (only width x height read from the CDR bytes, `cloud_count`). After: lag 140-380 ms (median of each
state-file window), vio_px4 63 %. Still above EKF2_DELAY_MAX 200 at times: the next cut is the 86 Hz attitude
and 47 Hz local position decoding (throttle on the FC side, uXRCE-DDS topic rates).

## 2026-12-03 evening: ESCs to Bluejay against the log67 desync

All four ESC channels read `J-H-30`, BLHeli_S 16.7, demag compensation **Low**, timing Medium: the
weakest desync protection BLHeli_S has, on 10" props. Flashed Bluejay 0.21.0 at 24 kHz through
ArduCopter 4.7.3's passthrough (temporarily on the Kakute, PX4 reflashed after) with demag High and
timing 22.5 deg; full table and the procedure in docs/journal/2026-11_kakute-h7-bring-up.md "ESCs: Bluejay". Times: ArduCopter
flash 17:14, Bluejay flash 17:25 (10.9 s per ESC), PX4 back 17:36, params 931/931 unchanged.
RPM telemetry stays off: PX4's bidirectional DShot uses one timer, the motors are on two.
Not done yet: props-off motor test (spin up, direction) and a hover log; then compare motor-command
steps against log67's 0.27 in 20 ms.

## 2026-12-03 night: Slow absolute position supervisor (`pos_supervisor.py`) — SITL + log79/log80 replay

Built `real/jetson/pos_supervisor.py` (Python 3.6-safe, synced by `real/jetson/sync.sh`, enabled via
`vio_bench.sh --px4 --supervisor`) as the single publisher of `/fmu/in/vehicle_visual_odometry` to PX4,
replacing direct `lidar_loc.py` + `vio_px4.py` fusion while keeping `obstacle_px4.py` running untouched.

**Design verified against PX4 v1.17 EKF2 source (`ev_control.cpp`, `ev_pos_control.cpp`, `ev_yaw_control.cpp`, `EKF2.cpp`)**:
- Position + yaw only (`EKF2_EV_CTRL 9` or `1`, no velocity bit, no height bit). `velocity` is `[NaN, NaN, NaN]`
  with `VELOCITY_FRAME_BODY_FRD` (required by `ev_control.cpp:69` so it does not return before position fusion);
  `position[2]` echoes EKF `z` with variance `100.0 m^2` (required by `EKF2.cpp:2282` `ev_odom_pos.isAllFinite()`).
- Priority `lidar (rank-3) > VIO > none`. Lidar scan-to-map ICP runs in a worker thread using EKF pose as prior
  (independent of VIO), requiring 2 consecutive agreeing rank-3 fixes on initial lock and after loss.
- 8 Hz publish rate (125 ms, safely below `EV_MAX_INTERVAL = 200 ms` in `common.h:71`), `v_nudge = 0.05 m/s`
  (`6.25 mm/tick`), `yaw_nudge = 3.0 deg/s`, `max_lead = 0.25 m` (keeps innovation test ratio `< 0.2`, avoiding
  `no_aid_timeout_max` resets), `reset_counter = 0` constant (never incremented).
- Hover-hold mode: sticks centred, speed `< 0.10 m/s`, tilt `< 5 deg`, rank-3 lidar (`>= 50` pts, `inl >= 0.60`,
  held `>= 0.5 s`) tightens `pos_std` to `0.20 m` (`yaw_std 0.10 rad`); moving/tilted falls back to `0.35 m`
  (lidar) or `0.45 m` (VIO).
- Re-anchoring: single-frame VIO jump `> 0.25 m`, speed `> 2.5 m/s`, 1 s VIO-vs-EKF discrepancy `> max(0.35 m, 45 %)`,
  quality drop `< 50` (with 65 / 0.5 s hysteresis), or source switch re-anchors internally with zero step; lidar
  relocks keep the map anchor and slew the offset out at `<= 0.05 m/s`.

**1. Offline replay of real `log79_20000101_000158.ulg` (116.0 s) and `log80_20000101_000226.ulg` (22.9 s)**
(`real/laptop/replay_pos_supervisor.py --csv-dir logs/replay7980`, room `GridMap` built from the first 15 s of
`log79`'s 72-bin `obstacle_distance` scans, `v_nudge = 0.050 m/s` at `8.0 Hz` = `0.0063 m/tick`):

| Log & mode | Raw VIO n (q>=50) | Raw max step / speed / innov(q>=50) | Sup pub (lidar / vio / hover) | Reanchors / reset_cnt | Sup max innov | Sup max rel step (rate) |
|---|---|---|---|---|---|---|
| `log79` VIO-only | 1308 (1079) | 3.764 m / 5.57 m/s / 0.969 m | 405 (0 / 405 / 0) | 37 / 0 | 0.059 m | 0.0063 m (0.050 m/s) |
| `log79` Lidar+VIO | 1308 (1079) | 3.764 m / 5.57 m/s / 0.969 m | 635 (635 / 0 / 377) | 11 / 0 | 0.071 m | 0.0063 m (0.050 m/s) |
| `log80` VIO-only | 272 (76) | 0.404 m / 14.39 m/s / 1.222 m | 25 (0 / 25 / 0) | 15 / 0 | 0.109 m | 0.0063 m (0.050 m/s) |
| `log80` Lidar+VIO | 272 (76) | 0.404 m / 14.39 m/s / 1.222 m | 25 (0 / 25 / 0) | 15 / 0 | 0.109 m | 0.0063 m (0.050 m/s) |

On `log80`, the second arming shifted outside `log79`'s +-0.6 m / +-6 deg initial search window, so lidar produced
0 false locks and fell back cleanly to VIO (25 healthy samples) and flow. Zero steps exceeded the `0.050 m/s`
rate limit across all 4 replays.

**2. PX4 SITL fault suite (2 runs per config, `scripts/vio_px4_test.sh --profile faults`, `SDLOG_PROFILE 139`
for 250 Hz `actuator_motors`, `logs/vio_px4_*_faults_r{1,2}.ulg`)**:
110 s airborne at 1.5 m (`x500_full`, `indoor` world, map `data_bench/sim_lidar/map1_slam.npz`, `obstacle_px4.py`
running at 17.8-18.5 Hz / max gap 0.11 s): lidar drops 10-18 s and 88-94 s, VIO jumps 0.8 m (22 s), 1.2 m (58 s,
mid-turn), 1.5 m (71 s, in corridor), Gazebo pushes East (32 s) and North (41 s, 2.5 m/s^2 for 0.8 s), 360 deg
yaw (50-62 s), parallel-wall featureless corridor (65-77 s), mid-air OpenVINS kill + FC-state restart (95 s),
VIO drift 3 % / 2 deg/min / 0.06 m/sqrt(s) (seeds 1, 2).

| Run | EKF err p50 / p95 (m) | Hover hold p50 / p95 (m) | Yaw err max (deg) | Max EKF step (m) | Max motor step 20 ms | Airborne resets xy (max d) / vxy / hdg |
|---|---|---|---|---|---|---|
| `evoff_faults_r1` | 0.202 / 0.297 | 0.270 / 0.413 | 1.73 | 0.008 (exc 0.001) | 0.011 | 0 / 0 / 0 |
| `evoff_faults_r2` | 0.168 / 0.271 | 0.237 / 0.354 | 4.51 | 0.008 (exc 0.001) | 0.013 | 0 / 0 / 0 |
| `oldvio_faults_r1` | 0.746 / 1.020 | 0.867 / 0.980 | 3.19 | 0.096 (exc 0.095) | 0.093 | 1 (0.095 m) / 1 / 0 |
| `oldvio_faults_r2` | 1.000 / 1.118 | 1.079 / 1.146 | 1.56 | 0.150 (exc 0.150) | 0.045 | 1 (0.151 m) / 1 / 0 |
| `sup1_faults_r1` | 0.087 / 0.186 | 0.103 / 0.331 | 1.05 | 0.008 (exc 0.007) | 0.011 | 2 (0.007 m) / 0 / 0 |
| `sup1_faults_r2` | 0.094 / 0.178 | 0.117 / 0.413 | 2.33 | 0.008 (exc 0.007) | 0.011 | 2 (0.007 m) / 0 / 0 |
| `sup9_faults_r1` | 0.111 / 0.184 | 0.142 / 0.304 | 0.62 | 0.008 (exc 0.006) | 0.013 | 2 (0.006 m) / 0 / 0 |
| `sup9_faults_r2` | 0.107 / 0.234 | 0.135 / 0.384 | 0.34 | 0.008 (exc 0.005) | 0.011 | 2 (0.005 m) / 0 / 0 |

The 2 `xy` counter increments in `sup1`/`sup9` occurred only when PX4's `startEvPosFusion` resumed EV after the
two complete dual outages (corridor + 0-feature VIO, and lidar drop + killed OpenVINS), with `max |delta_xy| = 5-7 mm`
and zero motor kick (identical `0.011-0.013` 20 ms motor step to `EV off`, vs `0.045-0.093` for old `vio_px4`).

**3. PX4 SITL 3-minute hover drift (2 runs per config, `--profile hover3m`, 180 s hover, `logs/vio_px4_*_h3m_r{1,2}.ulg`)**:
Realistic VIO drift (3 % / 2 deg/min / 0.06 m/sqrt(s), seeds 1, 2), `obstacle_px4.py` 17.7-18.4 Hz / max gap 0.11 s.

| Run | EKF err p50 / p95 (m) | True hover drift final / max (m) | Yaw err max (deg) | Max EKF step (m) | Max motor step 20 ms | Airborne resets xy / vxy / hdg |
|---|---|---|---|---|---|---|
| `evoff_h3m_r1` | 0.005 / 0.006 | 0.027 / 0.040 | 0.28 | 0.000 | 0.002 | 0 / 0 / 0 |
| `evoff_h3m_r2` | 0.011 / 0.015 | 0.032 / 0.036 | 0.11 | 0.000 | 0.001 | 0 / 0 / 0 |
| `oldvio_h3m_r1` | 0.931 / 1.397 | 1.123 / 1.545 | 5.33 | 0.042 | 0.017 | 2 (0.045 m) / 1 / 0 |
| `oldvio_h3m_r2` | 1.252 / 1.678 | 1.718 / 1.788 | 5.78 | 0.002 | 0.002 | 0 / 0 / 0 |
| `sup1_h3m_r1` | 0.052 / 0.065 | 0.074 / 0.078 | 0.39 | 0.000 | 0.002 | 0 / 0 / 0 |
| `sup1_h3m_r2` | 0.076 / 0.124 | 0.131 / 0.133 | 0.13 | 0.000 | 0.002 | 0 / 0 / 0 |
| `sup9_h3m_r1` | 0.011 / 0.016 | 0.027 / 0.039 | 0.15 | 0.000 | 0.002 | 0 / 0 / 0 |
| `sup9_h3m_r2` | 0.013 / 0.020 | 0.025 / 0.036 | 0.10 | 0.000 | 0.002 | 0 / 0 / 0 |

Note: Gazebo's clean stationary floor gives near-zero optical-flow drift (`0.027-0.032 m` for `evoff_h3m`),
whereas under pushes and turns (`faults`) `evoff` drifted `0.271-0.291 m` while `sup9` held `0.107-0.111 m` p50
and landed `0.031-0.037 m` from take-off. `EKF2_EV_CTRL 9` beat `1` on both 3-min hover error (`0.011-0.013 m`
vs `0.052-0.076 m`) and fault-suite yaw drift (`0.34-0.62 deg` vs `1.05-2.33 deg`) with 0 heading resets, so
`real/params/kakuteh7_px4_pos_supervisor.params` prepares `EKF2_EV_CTRL 9` (not applied).

Not verified yet: Jetson Nano CPU/latency of `pos_supervisor.py` next to OpenVINS + `obstacle_px4.py`, real
hall lidar map + real flight (blocked on motor 1 hardware fault and `SENS_IMU_MODE 1` save).

## Next

1. Real data: a walked loop with the drone that goes several metres out (2026-12-02's stayed near the
   mark; it has `/scan` too). It also checks the drone Kalibr's scale (path 8 % shorter than factory's). 2026-12-02 night `rec_20261202_121922` went ~20 m out but VIO diverged at ~90 s in all configs (few corners on open shiny floor, motion blur): redo along a route with things in view, slower across open floor; the hall's lights limit exposure. `vio_bench.sh --record 120 --lidar`, two hall loops from the taped mark; `scan_loc.py extract
   --vio-est` (from `replay_laptop.sh`), map one, localise the other. Needs the lidar on the bench and the
   lidar's position relative to the FC IMU (`--mount`).
2. A corridor: the room always gave rank-3 fixes. The hall's straight runs will give rank 2; check the
   fix covariance keeps VIO in charge along the corridor.
3. Map building with loop closure (pose graph over the scan-to-map fixes, or seed it with the image
   relocaliser's closed map): the fused error follows the map's error.
4. ~~Jetson: time ICP + search on the Nano~~ done 2026-12-02 without OpenVINS: ICP 22 ms, search 868 ms;
   `lidar_loc.py` now matches in a worker thread (docs/lidar-loc.md). Still: next to a running OpenVINS.
5. `obstacle_px4.py` against PX4 collision prevention (in SITL the gz lidar already feeds
   obstacle_distance; needs that path off, or the Kakute stage with a depth camera) and the 0.8 m table.
6. ~~Kakute DDS link + image~~ done 2026-12-02: uXRCE-DDS on TEL1 via a USB-TTL adapter (FC flashed + params,
   docs/kakute-h7.md), `UXRCE_DDS_PTCFG 1` for the localhost-only nodes, `vio_bench.sh --px4`, `drone-ros:vio`
   rebuilt with the OpenVINS init-state patch (subscribes `/ov_msckf/init_state`). Still: wire the adapter.

## 2026-12-04: D430 blur budget, fw 5.17.0.10 AE freeze under `emitter_on_off`, clean-write & photometric Log LUT

Why: in the 2026-12-03 alternate-emitter flight (`data_bench/fclog/log82_20000101_070514.ulg`, console session
`data_bench/flight_sessions/20261203_200511/console.jsonl`), VIO quality `q >= 50` dropped from `76.3 %` (passive,
12 ms) to `33.3 %` (`--alternate`, 6 ms cap; `88` zero-feature frames; `log82` `41.3 %` at `< 5 deg/s`, `12.9 %` at
`5-25 deg/s`, `0.0 %` at `25-60 deg/s`).

**1. Blur vs noise physics at 1-2 m/s (calibrated D430 `fx = 372.9 px` @ 640x480 -> `186.5 px` @ OpenVINS 320x240, pitch 8.6 deg down):**
- Real flight kinematics (`log67`, `log82`): `v_horiz` p99 `0.60-1.68 m/s`, `|yaw rate|` p99 `42.9-49.7 deg/s`
  (`MPC_MAN_Y_MAX 50 deg/s`), vibration `> 10 Hz` over 10 ms `p95 = 0.009-0.029 deg` (`0.03-0.10 px` @ 320x240).
- At 12-16 ms, translational blur @ 320x240 is `0.67-0.89 px` (fwd 2 m/s, Z=3 m, r=80 px), `1.06-1.41 px` (floor h=1.5 m),
  `1.49-1.99 px` (sideways 2 m/s, Z=3 m); 50 deg/s yaw is `1.95-2.60 px`.
- Synthetic shutter blur on sharp outdoor frames (`rec_20261121_101232`, OpenVINS KLT `win=15`, `pyr=5`, `FM_RANSAC 2 px`):
  up to `3.0 px` blur @ 320x240, KLT survival stays `95.7 %` (vs `95.8 %` sharp) and error is `0.06 px` med / `0.26 px` p90
  (asymmetric turn-start blur: `98.6 %`, `0.07 / 0.26 px`); `4.0 px`: `0.09-0.12 px` med / `0.39-0.41 px` p90.
- Dim hall trade-off (`rec_20261120_112708` noise-modelled to the 2026-11-21 hall sweep, 50 deg/s yaw):
  `6 ms / g248` (`0.98 px` blur) gave `77.2 %` surv / `0.49 px` err vs `12 ms / g248` (`1.96 px` blur) `84.3 %` / `0.33 px`
  and `16 ms / g186` (`2.61 px` blur) `85.5 %` / `0.30 px`. Capping at 6 ms hurt VIO far more via noise than blur saved.

**2. Live D430 fw `5.17.0.10` probes on the Jetson (`real/jetson/rs_alt_ae_probe.py`, USB 3.2, 640x480 @ 30 fps):**
- Exposure limit sweep (camera AE + `emitter_on_off=1`, setpoint 2000, laser 150 mW, 0 drops):
  - `6 ms` (old): `5977 us / g246`, clean ROI `p50 35.0` / spread `22.0 DN`, dotted fill `76.1 %` (clean `31.4 %`).
  - `10 ms` + ROI: `9947 us / g246`, clean `p50 48.0` / spread `36.1 DN`, dotted fill `79.5 %`.
  - `14 ms` + ROI: `13912 us / g246`, clean `p50 61.2` / spread `51.0 DN` (`2.3x`), dotted fill **`81.0 %`** (`+4.9 pp`).
  - `16 ms` + ROI: `15949 us / g246`, clean `p50 68.0` / spread `58.5 DN`, dotted fill `81.3 %`.
- **Firmware bugs discovered live on fw `5.17.0.10`**:
  - `emitter_on_off=1` **freezes hardware AE permanently** at its startup `(exposure, gain)`: writing `meanIntensitySetPoint`
    (`600/1200/2600`), `auto_exposure_limit` (`6000`), or `auto_gain_limit` (`64`) while `emitter_on_off=1` had zero effect;
    turning `emitter_on_off=0` immediately made `sp=600` drop grey `77 -> 36`.
  - Writing `laser_power` while `emitter_on_off=1` succeeded in 1 ms with no error, **silently killed alternation**, and put
    dots on every frame (`clean fill 76.9 % == dot fill 77.1 %`).
  - Fast `emitter_on_off 0 -> exposure -> 1` (`59 ms`) left `emitter_on_off` stuck at `1` (dots on every frame forever).
- **Verified clean-write fix**: `emitter_on_off 0 -> emitter_enabled 0 -> exp/gain -> emitter_enabled 1 -> emitter_on_off 1`
  (`209-283 ms`): frames during the write stay clean (`fill 32-38 %`, 0 dots), 3 frames after `em1` carry `em=1` (routed to
  depth), then clean 15/15 Hz alternation resumes. **10/10 stress writes** (exp-only, gain-only, `3 ms/g16 <-> 14 ms/g248`):
  **0 dot leaks, 0 stuck alternations, 0 frame drops**, `14 ms / g100` fill `81.6 %`.
- Nano CPU for `2x cv2.LUT(640x480)`: **`0.42 ms/pair`** (`0.6 %` of 1 core @ 15 Hz; numpy indexing `4.74 ms`).

**3. Photometric Log LUT (`ToneMapper`) + updated `rs_ir_pub.py` / `vio_bench.sh`:**
- KLT front-end benchmark across a `0.5x` sudden AE drop (`raw -> pyrDown -> CLAHE10` vs `LUT(640) -> pyrDown -> CLAHE10`):
  `rec_20261121_124946` dark stretch `35.4 % -> 86.4 %`, `rec_20261202_121922` shiny `66.6 % -> 96.9 %`,
  `rec_20261121_101232` outdoor HDR `48.5 % -> 96.8 %`.
- Full OpenVINS laptop replays (`replay_laptop.sh`, 2 runs each, `rec_20261121_120344` 70 m loop, recording's own config):
  - Steady: raw `1.58 / 0.58 m` (`2.3 / 0.9 %`, yaw `+9.1 / +2.5 deg`) vs LUT **`1.28 / 1.28 m`** (`1.8 %`, yaw `-0.2 / -0.2 deg`).
  - With injected `0.5x / 1.8x` AE steps every 4 s: raw `1.55 / 1.55 m` (`2.3 %`) vs LUT **`1.15 / 1.15 m`** (`1.6 %`, `-26 %` drift).
- Live 28 s run of updated `rs_ir_pub.py --exposure 0 --alternate` inside `drone-ros:vio` on the Jetson (2026-12-04):
  settled in 1 write (`12387 us / gain 248`, raw grey 49), **15.0 Hz** clean IR + **15.0 Hz** dotted depth (`75 / 75`),
  depth fill **80 %** (vs 36 % passive), 0 drops / 0 splits / 0 stalls, published tone-mapped `p05/p50/p95 = 48 / 93 / 134`
  (`86 DN` spread), `rs_ir_pub.py` **24.5 %** of 1 Nano core (`vio_bench.sh` now passes `--raw` to `ir_tap.py`, saving ~8 % core).
- Not verified yet: walked closed loop, indoor-to-outdoor doorway walk, and flight with the new defaults.

## 2026-12-04 night: `log85` (`7.13 min` hover) — D430 / BMI088 / `loaded_soft` clean; 3 Jetson-side fixes

Flight: `data_bench/fclog/log85_20000101_070920.ulg` (`sess164/log101.ulg`, `428.0 s` airborne hover at `0.92 m`
median HAGL, clean landing, 0 motor dropouts; console `data_bench/flight_sessions/20261204_201002/console.jsonl`,
Jetson bag `rec_20261204_131232`, `5.0 GB`).
- **Verified wins:** single EKF on BMI088 accel (`6953225`) + ICM gyro (`2490402`), `vz` bias `-0.012 m/s` (fixed from
  `log82`'s `-0.10..-0.41 m/s`), `0` airborne `vxy/z/vz/hdg` resets; `3-8 Hz` gyro RMS `0.0161 / 0.0118 rad/s` (down
  from `0.073` in `log77`); optical flow `99.6 %` fused; `rs_ir_pub.py` default mode `15.0 / 15.0 Hz`, `2` AE writes in
  `825 s`, `79 %` dotted depth fill, `0` splits/stalls; C++ `px4_imu_to_ros` kept OpenVINS at `19.4 Hz` / `7.8 ms`
  behind; when `pos_supervisor.py` published (`732` msgs), `ev_pos` was `88.2 %` fused (`0.0 %` rej, p50 `1.4 cm`),
  `ev_yaw` `89.3 %` fused (`0.0 %` rej, p50 `0.22 deg`). Yaw motor split was `-0.111` (M3/M4 ~0.50 vs M1/M2 ~0.40).
- **3 issues found & fixed (`real/jetson/pos_supervisor.py`, `real/jetson/bench_ctl.py`, `real/laptop/flight_console.py`):**
  1. **37.4 s obstacle blackouts during 5.0 GB bag recording:** 11× `[CollisionPrevention] No obstacle data` at exact
     `37.4 s` intervals (`vm.dirty_background_ratio=10` ~355 MB / `9.5 MB/s` = `37.4 s`); `obstacle_px4 < 3 Hz` was
     `16.6 %` during rec vs `1.3 %` after rec stopped, EV lag `184 -> 132 ms`. Fix: `FLIGHT_TOPICS` in `bench_ctl.py`
     now excludes the 2 raw `9.2 MB/s` stereo IR streams by default (`~120 KB/s`, keeping IMU, exposure, VIO, EKF,
     obstacles, `/scan`; `Recorder.watch` threshold `150 KB`), with opt-in **+IR** checkbox in `flight_console.py`.
  2. **Hover `feat 8` gating + stale dashboard `q=100`:** stationary hover held ~8 SLAM features (`feat_min=3, feat_good=15`
     mapped `n=8` to `q=41 < 50` and `q_recover=65` required `n>=11`, locking VIO out `67 %` of flight / `220 s` max gap),
     while `write_state()` checked `if lo is not None:` and falsely displayed `q=100` when `src=none`. Fix: `feat_good`
     `15 -> 10` (`n=8 -> q=71 >= 65`, `n<=6 -> q<=42 < 50`), feature freshness `0.5 -> 1.0 s`, `write_state()` gated on
     `src != "none" and lo is not None`.
  3. **EV lag > `EKF2_DELAY_MAX` (`200 ms`) on `60.9 %` of msgs (`p50 230.9 ms`):** caused by async `8 Hz` timer beat
     (`0..125 ms`), queue `depth=2`, non-raw Python status subscriptions, plus bag writeback. Fix: event-driven immediate
     publish in `on_vio()` (rate-limited to `>= 0.85/rate` ~7.5 Hz on 15 Hz VIO; timer kept for lidar / watchdog), `depth=1`
     on pose & point clouds, and `raw=True` + `0.4 s` throttle on console status topics.
- Synced to Jetson (`in sync (18 files)`), `bench-ctl` restarted, unit + `log79`/`log80` replay regression passed.
  Not verified yet: live flight / still-drone lag test with the restarted container.

## 2026-12-05: Deep bag root-cause audit (`rec_20261204_131232`, `121922`, `111348`) — double-contrast OpenVINS fix, Kakute IMU model, `/dev/shm` I/O, scaled real-hall lidar ICP + rank-2 corridors, and EV holdover

Unpacking the ROS 2 SQLite bags (`data_bench/rec_20261204_131232` from `log85`, `rec_20261202_121922`, and
`rec_20261202_111348`) exposed five deeper root causes behind `log85`'s `18` OpenVINS divergences, `57` obstacle
blackouts, `22` airborne EKF `xy` resets, and why `scan_loc.py` failed on real hall flights:

**1. Double-contrast front-end CPU & noise explosion (`vio_bench.sh`, `rs_ir_pub.py`):**
- In `rec_20261204_131232` (`8,516` clean stereo IR pairs, `8,521` dotted depth frames at `14.88 / 14.89 Hz`, `0` gaps
  `> 0.3 s`), `vio_bench.sh` passed `--raw` to `ir_tap.py` so the video stream skipped double-CLAHE, **but left
  `histogram_method: "CLAHE"` (`clipLimit = 10.0`) on in OpenVINS**. On `gain = 248` `ToneMapper` frames downsampled to
  `320 x 240`, `FAST(10)` exploded **20.3x** from `201` corners/frame (`NONE`) to **`4,084` corners/frame** (`CLAHE 10`),
  choking the Nano (`bag_rx - stamp` lag `p50 = 192.5 ms`, `p90 = 853.5 ms`, `max = 1,552.1 ms`; `7,895` poses output =
  `621` dropped frames; `18` steps `> 0.25 m` up to `5.399 m`; `z = [-8.77, +2.14] m`; `vio_sessions` `1 -> 59`).
- Fix: upgraded `ToneMapper` in `real/jetson/rs_ir_pub.py` with a gain-scaled read-noise quadratic toe
  (`knee_dn = 1.0 + 3.2 * clamp((gain - 16)/232, 0, 1)`) + mild `CLAHE(2.2, 8x8)` (`--tm-clahe 2.2`), and updated
  `real/jetson/vio_bench.sh` to set `histogram_method: "NONE"` unless `--no-tone-map` is in `RS_ARGS`. On
  `rec_20261202_121922`'s shiny hall stretch, `FAST(10)` dropped **4.7x** (`3,189 -> 676`) while 2-step FM-RANSAC KLT
  survival rose from `88.0 %` (`p10 72.7 %`) to **`92.0 %` (`p10 78.7 %`)**.
- Also checked `real/loopclose/lc.py` (`SuperPoint + LightGlue` stereo triangulation, `10` pairs/bag): unlike `FAST`,
  `SuperPoint` benefits from `CLAHE(10)` (`ToneMapper v2 + CLAHE 10` gave **`290` median 3D pts**, `p10 = 204`, vs `269`,
  `p10 = 174` on raw + `CLAHE 10` on `121922`), while `lc.py` previously hardcoded the level bench Kalibr file
  (`imucam_kalibr_20261120.yaml`). Added `--kalibr` and `--clahe` (saved in `map.json`).

**2. Kakute H7 IMU noise model (`real/openvins_bench/imu_kakute_20261204.yaml`) + laptop OpenVINS ablations (2 runs each):**
- `vio_bench.sh --px4` previously kept the bench Omnibus F4 Pro's `kalibr_imu_chain.yaml` (`200 Hz`, `acc_nd = 0.008`,
  `acc_rw = 0.0012`, `gravity_mag = 9.80`). Measured across `111348`, `121922`, and `131232`: `/fmu_imu` runs at
  `245.2-247.2 Hz`, still `|mean(acc)| = 9.8058-9.8090 m/s^2` (`gravity_mag: 9.81`), airborne filtered `acc_std =
  [0.142, 0.209, 0.229] m/s^2` (`acc_nd = 0.015`), and BMI088 bias walk `acc_rw = 0.00025` (`gyr_nd = 0.0011`,
  `gyr_rw = 0.00003`), plus `grid_x: 5, grid_y: 4, num_pts: 180, min_px_dist: 10` (`KAK_STRICT` tightening
  `fi_max_baseline` `200 -> 90` and `sigma_px` `1.5 -> 1.2` diverged to `959.7 m` on run `a` and was rejected):

| Recording | Config (2 runs each) | Run a end drift / max spd | Run b end drift / max spd | Notes |
|---|---|---|---|---|
| `rec_20261202_121922` (137 m shiny hall) | Old baseline (`Omnibus IMU + CLAHE 10`) | `39.4 m` (`190 m` path, `5.67 m/s`) | `26.3 m` (`190 m` path) | Diverged on open shiny floor |
| `rec_20261202_121922` | `imu_kakute_20261204` (`raw + CLAHE 10`) | **`6.84 m`** (`xy 5.44`, `2.94 m/s`) | **`6.49 m`** (`xy 5.15`, `2.84 m/s`) | **4.8x lower drift**, 0 divergences |
| `rec_20261202_121922` | `imu_kakute_20261204 + ToneMapper v2 + NONE` | **`7.42 m`** (`5.4 %`, `138.3 m` path) | **`6.15 m`** (`4.5 %`, `137.1 m` path) | Matches raw + `CLAHE 10` at 4.7x fewer FAST pts |
| `rec_20261202_111348` (26.6 m drone loop) | `imu_kakute_20261204` | **`0.61 m`** (`2.3 %`, `z -0.01 m`, `-3.9 deg`) | **`0.61 m`** (`2.3 %`, `z -0.01 m`, `-3.9 deg`) | Zero spread (was `0.62-0.77 m`) |
| `rec_20261204_131232` (572 s flight `log85`) | Live on starved Nano (`Omnibus + CLAHE 10`) | `18` jumps `> 0.25 m` (max `5.399 m`), `z` span `10.91 m`, `621` drops | — | CPU + SD writeback starvation |
| `rec_20261204_131232` (572 s flight `log85`) | `imu_kakute_20261204 + NONE` (`OPT_a/b`) | **`0` jumps `> 0.25 m`** (max `0.110 m`), `z` span **`0.92 m`**, `n=8,281` | **`0` jumps `> 0.25 m`** (max `0.104 m`), `z` span **`0.87 m`**, `n=8,081` | Initialised `14.4 s` earlier; KLT `p90` `2.82 -> 2.29 ms` |

**3. Synchronous SD I/O decoupled via `/dev/shm` + `AsyncLogWriter` (`vio_bench.sh`, `obstacle_px4.py`, `pos_supervisor.py`, `bench_ctl.py`):**
- In `rec_20261204_131232`, `/scan` (`n = 3,430`, max gap `0.335 s`) and `/camera/infra1` (max gap `0.271 s`) had **0**
  stalls `> 1 s`, whereas `/fmu/in/obstacle_distance` had **`57` gaps `> 1 s`** (max `2.05 s`) because `obstacle_px4.py`
  called `write_state("/data/.obstacles.json")` synchronously inside its ROS callback during ext4 dirty-page writeback,
  and `bench_ctl.py` read up to `2 MB` of `xrce_agent.log` + spawned `lsusb` / `docker images` / `systemctl` on every
  `/checks` poll.
- Live `.obstacles.json` and `.vio_px4.json` now live in `/dev/shm/drone_vio/` (`tmpfs` RAM, fallback `/data/`),
  `pos_supervisor.py` writes CSVs via non-blocking `AsyncLogWriter`, and `bench_ctl.py` caches static checks for `10 s`
  and caps `xrce_agent.log` reads to `16 KB`.
- Also verified D430 airborne depth geometry on `rec_20261204_131232`: floor-plane RANSAC measured **`8.53 deg`** camera
  tilt (matching Kalibr's `8.6 deg` within `0.07 deg`), and IR inspection confirmed the `167-195 cm` forward obstacle
  readings in `log85` were two operators & chairs standing `1.85 m` ahead (not floor hits).

**4. Scaled real-hall 2D lidar ICP, rank-2 corridor projection, T810 mount & bystander yaw gate (`scan_loc.py`, `pos_supervisor.py`):**
- `rec_20261204_131232` has `2,585` airborne scans (`0` self-echoes `< 0.65 m` at `hagl > 0.70 m`), with median **`42`**
  wall beams/scan (`p10 = 33, p90 = 49`). Unscaled `[m, m, rad]` `icp()` with `lam_min = 40` passed rank-3 on only
  **`1.2 %` (`26 / 2,200`)** of airborne scans (since `lam_x + lam_y <= 42`) and returned `None` on a 2-wall corridor.
- Scaling `u = [dx, dy, l_char * dyaw]` (`l_char = 2.0 m`), annealing Cauchy `max(0.10, 0.4 * gate)`, and adaptive `thr`
  raised airborne rank-3 rate from **`1.2 %` to `99.2 %`** (`scan_loc.py map --poses ekf --mount -0.01 0 0.07 --close-loop`:
  `340 x 378` cells, `2,951` loop edges, median `0.074 m` vs EKF; `scan_loc.py loc --use-ekf`: `2,585 / 2,585` used,
  `99 %` rank-3, ICP `0.8 ms` med / `1.6 ms` p90).
- Added rank-2 corridor normal `u_perp` projection (`lidar_r2`), T810 `--lidar-mount -0.01 0 0.07` default in
  `vio_bench.sh --px4`, `hover_min_pts = 28` / `lidar_min_pts = 24`, gyro-consistent yaw-slip gate (`3.0 deg` /
  `4.0 deg/s`), and `--holdover-s 2.5` EKF-propagated continuity (`pos_std = 1.50 m`, `q = 55`):
  - Real `rec_20261204_131232` (`log85`) replay through `pos_supervisor.py`: VIO sessions **`59 -> 1`** (even on the
    broken live VIO, `59 -> 3`), `hover_hold` **`0.0 % -> 57.7 %`**, `2,626` lidar + `1,110` VIO + `6` holdover
    publishes, max innovation `0.250 m`, bystander yaw drag rejected (`max_yaw_lead = 10.6 deg`).
  - `log79` / `log80` replay regression: `log79` `pub = 685`, `max_innov = 0.081 m`, `max_rel_step = 0.0063 m`
    (`0.050 m/s`); `log80` `max_innov = 0.079-0.080 m`, `reset_cnt = 0`.
  - Closed-loop PX4 SITL (`scripts/vio_px4_test.sh --ev supervisor --profile faults --ev-ctrl 9`, 2 runs
    `sup9_v2_faults_r1/r2`): **PASS / PASS**, EKF err `p50 = 0.101 / 0.040 m`, `p95 = 0.198 / 0.200 m` (fit RMSE
    `0.086 / 0.089 m`), yaw off `1.1 / 0.4 deg`, max EKF step `0.008 m`, max 20 ms motor step `0.013`, EV fused
    **`99 % / 99 %`** (`764 / 760` samples), landing error **`0.035 / 0.029 m`**.

Not verified yet: live Nano load and flight with the updated files (Jetson offline at `10.118.80.181`; sync with
`real/jetson/sync.sh` before next flight).

## 2026-12-05 (M1, Cycles 1-3): ToneMapper glare soft-clamp, OpenVINS `num_pts=200`, `lc.py`/`fuse.py` `0.03 m` closure, and passive stereo SGBM obstacles

Three hypothesis -> code -> benchmark -> `.png` visual-critique cycles on `data_bench/rec_20261202_121922`,
`data_bench/rec_20261204_131232`, and `data_bench/rec_20261202_111348`, using the new diagnostic plotter
`real/laptop/vio_diag_plot.py` (`--ir`, `--tracks`, `--traj`, `--lc`, `--depth-bench`):

**1. `ToneMapper` & OpenVINS (`real/jetson/rs_ir_pub.py`, `real/openvins_bench/estimator_config.yaml`, `real/jetson/vio_bench.sh`):**
- `ToneMapper` defaults promoted to `c=8.0, headroom=16.0, clahe_clip=1.2, glare_thr=230.0` with a `7x7` dilated
  `15x15` `boxFilter` specular glare soft-clamp (`<= 200 DN`, bypassed if `glare.mean() >= 0.25`), finite/`> 0`
  guards, and `--tm-*` CLI flags. Cycle 2's aggressive filter changes (`max_clones: 11`, `up_msckf_sigma_px: 2.0`,
  `fi_max_cond_number: 10000`) caused a `0.2207 m` post-spin jump on `131232` and were reverted; `estimator_config.yaml`
  keeps `max_clones: 8, max_slam_in_update: 15, max_msckf_in_update: 30, fi_max_cond_number: 20000, up_msckf_sigma_px: 1.5`
  and raises `num_pts: 180 -> 200` (with `96.0 %` KLT survival on `121922` at `clahe_clip=1.2`).
- Open-loop OpenVINS results (2 runs each):
  - `rec_20261204_131232` (572 s flight): `3.52 / 3.48 m` end drift, `max_step = 0.1591 / 0.1609 m`, **`0 / 0` jumps `> 0.20 m`** (target `0` PASS).
  - `rec_20261202_111348` (26.6 m loop): **`0.24 / 0.08 m`** (`0.9 % / 0.3 %`), `max_step = 0.0897 / 0.0900 m`, **`0 / 0` jumps `> 0.20 m`**.
  - `rec_20261202_121922` (137 m shiny hall): pure open-loop plateaus at `6.37 / 6.94 m` (`4.6 % / 4.9 %`, `xy 4.55 / 5.48 m`,
    `z +4.46 / +4.26 m` across the bag's `2.015 s` `/fmu_imu` dropout, `6 / 5` steps `> 0.20 m`).

**2. Loop closure & causal fusion (`real/loopclose/lc.py`, `real/loopclose/fuse.py`):**
- `lc.py`: added SQLite `iter_frames`, `kalibr_path` persistence in `map.json` + hardened `_resolve_kalibr`, `--tone-map`
  / `--no-tone-map` inheritance in `cmd_query`, wrapped-yaw + linear `C(t)` interpolation in `cmd_close`
  (`max_dt = max(0.2, 0.55 * dt_kf)`, carry sigma `0.05 + 0.02 * carry_dist`), empty-map guard, and `#`/blank filtering.
- `fuse.py`: added `--q-gap 0.4` + `--gap-cap 8.0` (`dt_q = min(dt, gap_cap + 2.0)` rejecting 60 s outliers while allowing
  `121922` recovery), decoupled `--z-rate 0.3 m/s` (enforced across `--jump` resets and `--rate 0 --jump > 0`), `pend.clear()`
  on init/update/reset, and restored `--jump 1.0` default (`4.9x` lower peak held-out error than `0.0`).
- Closed-loop results:
  - `rec_20261202_121922`: **`0.03 m` (`0.0 %`)** end drift on both `lc.py` and `fuse.py` (`q_prior` & `q_twin`),
    `179/179` (`100 %`) queries fixed, `0` resets, `max_dz = 0.0799 m`, held-out error `med 0.17 m / p90 0.58 m`
    (`q_prior + q_twin`: `med 0.15 m / p90 0.56 m`) — **PASS** (`< 5.0 m` target).
  - `rec_20261204_131232`: `0` jumps `> 0.20 m` across `lc_131232_c3` `closed` / `fused_j1` / `fused_j0`, `max_dz = 0.0482 m`.

**3. Stereo depth & obstacle safety (`real/jetson/depth_obstacle.py`, `real/jetson/obstacle_px4.py`, `real/jetson/rs_ir_pub.py`):**
- Fixed 3 Cycle 1 false-clear bugs in `obstacle_px4.py` (`ObstacleFilter.update` never latches `801 CLEAR` on `UNKNOWN` or
  release; `persist_depth` returns `UNKNOWN` on `prev == CLEAR`, `prev is None`, or `clr_after_obs`; `rebin_depth` uses
  `min_sub = 1 if inc_deg >= INC - 1e-6 else max(2, int(INC // inc_deg))` blocking `+-40 deg` 1-sub-bin `CLEAR` leaks).
- Aligned `depth_obstacle.Obstacles` defaults (`rmin=0.35 m, floor_margin=0.25 m, kth=10, min_pts=12`, preserving
  `mount_pitch_deg=0.0, cam_dz=0.0` for `--to-fc`), added `near_guard = 1` counting `< rmin` points in `cnt_guard`,
  and added shared Python 3.6 `passive_stereo_depth()` (`Half_3WAY_ZM15_g8_sp245`, opt-in `--stereo-sgbm` in `rs_ir_pub.py`,
  OFF by default so live flight keeps D430 ASIC `rs.stream.depth`).
- Benchmark across 4 datasets (`131232_air` `1,289` frames, `121922_full`, `121922_shiny`, `111348_full`):
  raising `floor_margin` `0.15 -> 0.25 m` (with true `cam_pitch=8.6 deg`) eliminated `131232_air` floor-tape dips
  (`6.22 % -> 0.0 %`) while achieving **`Live P/R/FC = 99.96 / 97.28 / 0.0 %`**, **`Scan FC = 0.0 %`**,
  **`med |err| = 0.13 m`**, **`spike_pct = 0.0 %`**, **`dip_pct = 0.0 %`** at **`9.68 ms/frame`** on laptop CPU, and
  `0.0 %` `FC_l`, `FC_o`, `spike_pct`, and `dip_pct` across all 4 datasets.
- **Not verified:** live Jetson Nano ARM64 / D430 hardware execution after merge (including `--stereo-sgbm` Nano runtime).

## 2026-12-05 (M2, Cycles 1-4): PX4 SITL harder stress suite (`--suite`), supervisor hardening, and `sim/` plateau

Four hypothesis -> code -> SITL benchmark -> `.png` visual-critique cycles (`scripts/vio_px4_test.sh --suite`)
with isolated ROS/Gazebo/DDS domains (`ROS_DOMAIN_ID=11, ROS_LOCALHOST_ONLY=1, GZ_PARTITION=px4_sitl_11, UXRCE_PORT=8899`)
and `scripts/supervisor_plot.py` (`*_ekf_traj.png`, `*_lidar_icp.png`).

**1. Hardening (`real/jetson/pos_supervisor.py`, `real/loopclose/scan_loc.py`, `scripts/ev_fault_inject.py`, `scripts/supervisor_flight.py`, `scripts/supervisor_score.py`):**
- `scripts/sim.sh`: added domain/partition/UXRCE port isolation and `<&0` pipe retention (stopping `1.1-3.0 GB` `pxh>` EOF spin).
- `scripts/vio_px4_test.sh`: added 5-scenario `--suite` gate (`<= 0.15 m` `ekf_p95`), `MAGT==6` `-2.57 deg` Zurich declination
  + `MAGT!=6` reset, `setsid` timer cleanup, and `$EVPID` flush before plotting.
- `scripts/ev_fault_inject.py` & `supervisor_flight.py`: added harder `vio_jumps`, `vio_yaw_ramps`, 3D tilt-compensated
  world-fixed `corridor_scan`, `pts_drop`, `lidar_drop`, `vio_drop`, yaw-turns, waypoints, and raised-cosine `--wind-ramp 0.8`
  / `--gust-ramp 0.6` with differential `(dfx, dfy)` `set_wrench()` (`8.10-8.69 deg` sustained wind tilt, `15.47-15.70 deg` gusts).
- `pos_supervisor.py` & `scan_loc.py` (Python 3.6 compatible, `NO scipy` in runtime path, `NO pymavlink`, 22-col `LOG_HEADER` intact):
  eliminated supervisor-controllable spikes from Cycles 1-3 (`s2` `[52, 68 s)` `0.266 -> < 0.08 m`; `s5` `t=80.1 s` outlier
  & `t=97.6 s` `0.251 m` wrong-side pull eliminated).

**2. Four-cycle SITL suite progression (`OMP_NUM_THREADS=2 ROS_DOMAIN_ID=11 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=px4_sitl_11 UXRCE_PORT=8899 DIAG_CYCLE=4 bash scripts/vio_px4_test.sh --suite`):**

| Scenario | Cycle 1 `ekf_p95` (m) | Cycle 2 `ekf_p95` (m) | Cycle 3 `ekf_p95` (m) | Cycle 4 `ekf_p95` (m) | Cycle 4 `p50 / max / fin / fit_p95` (m) | Cycle 4 `d0_bias / yaw_max / step / mot20ms / rst(xy/vxy/hdg)` | Gate |
|---|---|---|---|---|---|---|---|
| `s1_long_blackout` | `0.285` | `0.132` **PASS** | `0.114` **PASS** | **`0.083`** | `0.014 / 0.126 / 0.015 / 0.086` | `+0.02° / 0.18° / 0.010 m / 0.019 / 1,0,0` | **PASS** |
| `s2_yaw_slips` | `0.249` | `0.250` | `0.248` | **`0.204`** | `0.034 / 0.309 / 0.029 / 0.208` | `-0.06° / 0.68° / 0.032 m / 0.010 / 1,0,0` | FAIL (plateau) |
| `s3_world_corridor` | `0.616` | `0.215` | `0.195` (`0.146` @ `r2=0.45`) | **`0.227`** | `0.040 / 0.280 / 0.010 / 0.179` | `-0.01° / 0.46° / 0.008 m / 0.018 / 1,0,0` | FAIL (plateau) |
| `s4_wind_gusts` | `0.175` | `0.202` | `0.113` **PASS** | **`0.082`** | `0.025 / 0.143 / 0.016 / 0.079` | `-0.02° / 0.52° / 0.015 m / 0.006 / 0,0,0` | **PASS** |
| `s5_combined_chaos` | `0.539` | `0.381` | `0.425` | **`0.275`** | `0.051 / 0.361 / 0.024 / 0.244` | `-0.03° / 0.48° / 0.013 m / 0.007 / 1,0,0` | FAIL (plateau) |

- Across Cycles 1-4: **`5/5 flight=PASS`**, **`0` `vxy_rst`**, **`0` `hdg_rst`**, `mot20ms <= 0.019` (`<< 0.05`), `ekf_step_exc <= 0.033 m`,
  `|d0_bias_deg| <= 0.06 deg`, `ev_fused = 99.8-100.0 %`.
- **Documented `sim/` plateau (`s2`, `s3`, `s5` `< 0.15 m` ceiling):** remaining exceedances come from two external `sim/` effects
  (outside M2 edits): (1) `sim/models/x500_full/model.sdf:27,32` has `<include>` (`-0.10 0 -0.1`) vs `<joint>` (`0 0 -0.1`) mismatch,
  causing `+0.0444 m/s` at `+30 deg/s` and `-0.0647 m/s` at `-30 deg/s` optical-flow velocity bias (`0.186 m` peak in `s2` even
  with `100 %` rank-3 lidar); (2) `sim/openvins/estimator_config.yaml` drops to `feat <= 4` (or diverges `27.311 m` in `s3`)
  during hover `360 deg` yaw turns at `30 deg/s`, leaving PX4 to integrate biased optical flow unchecked (`0.280-0.361 m`)
  during `--lidar-drop` (`s2`) or `rank=2` corridor (`s3` `92.5 %`, `s5` `90.4 %` along unconstrained East axis).

**3. Offline replay & map regressions (post-Cycle 4, `0` warnings):**
- `data_bench/fclog/log85_20000101_070920.ulg --mode vio`: `pub=934 (lidar=0, vio=698, hover=0), reanchors=28, reset_cnt=0 | max_innov=0.127m, max_rel_step=0.0063m (0.050m/s), max_abs_step=0.097m`.
- `data_bench/fclog/log79_20000101_000158.ulg data_bench/fclog/log80_20000101_000226.ulg --mode lidar_vio`:
  `log79` `pub=690, reanchors=5, reset_cnt=0 | max_innov=0.099m`; `log80` `pub=146, reanchors=10, reset_cnt=0 | max_innov=0.073m`.
- `scan_loc.py loc data_bench/sim_lidar/room2.npz data_bench/sim_lidar/map1_slam.npz --emulate-real --drift-scale 0.03 --drift-yaw 2.0 --drift-rw 0.06`:
  `613/613` fixes used (`0` rej, `0` resets), `rank 3 in 99 %`, ICP `2 ms` median | fused `median 0.057 m, p90 0.121 m, max 0.176 m, final 0.045 m`.
- `hall_flight_map_20261204.npz`: pose `2584` `0.0179 m` (zero pert) / `0.0442 m` (pert), `20/20` `rank=3` sparse `45-pt` (`0.0210 m` med).
- **Not verified:** real flight with updated `pos_supervisor.py` / `scan_loc.py` after merge.

## 2026-12-05 afternoon: Live Jetson Nano `drone-ros:vio` rebuild (`ae81b3877b1a`), 5 GHz `DroneLink5G` AP, and 5 Hz HUD hardware test

With both the Jetson Nano (`192.168.55.1` USB + `10.42.0.134` Wi-Fi) and Kakute H7 (`PX4 1.17.0 d6f12ad`) connected:
- **Storage & Docker rebuild**: backed up `rec_20261202_{110710,120441,120752}` (`559 MB`) to `data_bench/`, pushed
  `hall_flight_map_20261204.npz` (`365 KB`) to `~/drone_ws/data/`, cleaned old bags/containers (`13.4 -> 41.8 GB` free,
  `+28.4 GB`), and rebuilt `drone-ros:vio` (`ae81b3877b1a`) with `openvins-low-latency.patch`,
  `openvins-init-state.patch`, and C++ `/usr/local/bin/px4_imu_to_ros`.
- **1-hop 5 GHz Laptop AP (`DroneLink5G`) & 5 Hz HUD (`real/laptop/wifi_ap.sh`, `wifi_mode.sh join`, `bench_ctl.py`, `flight_console.py`)**:
  - Replaced 2-hop phone hotspot (`Mikudayo`) with laptop `wlp1s0` 5 GHz AP `DroneLink5G` (ch `149` `5745 MHz`,
    `10.42.0.1/24`, `Power save: off`, `priority 100`) and Jetson `wlan0` (`10.42.0.134/24`, `156.0 / 117.0 Mbit/s`
    VHT 2x2, `-29 dBm`, `5 s` `wifi-watchdog.service` endless retry): wireless ICMP RTT **`0.82 ms` min / `1.74 ms` avg /
    `4.14 ms` max (`0 %` loss)**.
  - Upgraded `bench_ctl.py` to `HTTP/1.1` Keep-Alive + `TCP_NODELAY`, `0.20 s` (`5 Hz`) `/dev/shm` state timers in
    `pos_supervisor.py` / `vio_px4.py` / `obstacle_px4.py`, live Battery (`V`, `V/cell`, `A`, `%`) + FC/RC pills in
    `flight_console.py`, and automatic `belly_relay()` (`:5600`) + `ir_encoder()` (`:5601`) to the active client when
    `wfb-tun` is absent; silenced GNOME 45 s popup on unused RNDIS `enx7e76ff4e7d42` (`nmcli dev set ... managed no`).
- **Live 24 s full flight-stack run on the Nano over wireless `10.42.0.134` (`vio_bench.sh --px4 --lidar --supervisor` + Belly + IR H.264)**:
  - Nano 1-min load dropped from **`6.4–7.0`** (`log85`) to **`1.10`** (`27.5 %` of 4 cores).
  - C++ `px4_imu_to_ros` CPU dropped from **`68.0 %`** (Python) to **`2.6 %`** of 1 core (**26x** cut).
  - OpenVINS (`run_subscribe_msckf`) CPU **`14.8 %`**, `4.8–12.8 ms/frame`, lag **`1.52–3.60 ms`** (vs `853–1,552 ms` in
    `log85`), `68` features in ZUPT lock.
  - Wireless `/flight` Keep-Alive polling: **`4.84 Hz`**, **`3.80 ms` min / `4.92 ms` p50 / `13.05 ms` p95** RTT on 1
    socket, live `fc` telemetry (`dist_bottom = 0.231 m`, `7.0 Hz` obstacles) + Belly Cam **`2,885.3 kbps` (`283.1 pkt/s`)**
    on `:5600` + Left IR **`176.3 kbps` (`20.6 pkt/s`)** on `:5601`.
- **Not verified yet**: in-air hover / closed-loop flight with today's merged build (`props OFF` motor check + flight log next).


## 2026-12-05 evening: Afternoon flight `log86` / `rec_20261205_091851` forensic audit & full-stack optimization

Full audit of the 2026-12-05 afternoon flight (`data_bench/fclog/log86_20000101_070604.ulg`, `211 s` airborne `140.70-351.60 s`, `data_bench/rec_20261205_091851`, `data_bench/jetson_20261205_091851/`, `data_bench/flight_sessions/20261205_161652/console.jsonl`; `t_unix = t_fc + 1796462209.102752`):

**1. Verified wins from the Dec 4–5 build in `log86` (clean airborne `142-350 s`):**
- Attitude rate err RMS **`0.0395 / 0.0388 rad/s`** (3-8 Hz `0.0186 / 0.0145`, matching `log85` `0.036 / 0.033`, >2x cleaner than `log67`/`log82`).
- Obstacles & Collision Prevention: `obstacle_distance` `7.72 Hz`, **`0` gaps `> 0.5 s`** (max `377.8 ms` vs `57` gaps `> 1 s` in `log85`), `0 / 1,611` airborne bins `< 80 cm` (min `86 cm`), CP reversals `> 90 deg` **`0.0 %`**, `j>20%` **`0.6 %`**, moving tilt jerk p50/p90 **`3.9 / 9.9 deg/s`**.
- Optical flow (`142-350 s`): **`95.96 %`** fused (`obs_var` med `0.0339`, innov std `0.195 / 0.215 rad/s`); PB04 rangefinder `49.5 Hz`, `0` jumps `> 0.10 m`, `signal_quality = 100`.
- OpenVINS: `[TIME]` proc p50 `30.5 ms` / p90 `58.7 ms`, `behind_ms` p50 `6.45 ms` / p90 `10.89 ms` / max `29.47 ms`, **`0`** mid-air `VIO RESET`s (`RESET 1-4` were all post-crash `t_fc >= 377.9 s`).
- `pos_supervisor.py`: `0` airborne `vxy` resets, `1` `hdg` reset (`-0.09 deg` at initial EV lock `144.64 s`).

**2. Root causes found in `log86` & fixes implemented (Python 3.6-safe, zero `scipy` in Jetson runtime):**
- **20 airborne `xy_reset_counter` resets (up to `0.138 m`) & 12 `cs_ev_pos`/`cs_ev_yaw` dropouts (`real/jetson/pos_supervisor.py`)**:
  - `vio` stamped `timestamp_sample = vs["stamp"]` (`127 ms` p50 / `193 ms` p90 / `316 ms` max lag, `43` msgs `> EKF2_DELAY_MAX 200 ms`), while `lidar`/`holdover` stamped `now` (`0 ms`), and `tick()` skipped ticks `< 1.25 / rate` (`156 ms`), producing `237-264 ms` wall gaps and `+444..+461 ms` `timestamp_sample` jumps on `vio -> holdover` (`> 2 * EV_MAX_INTERVAL = 400 ms` in `ev_control.cpp:102`).
  - Fix: propagate `vio` and `lidar_r2` via `_vio_prop_delta()` (EKF delta to `now`, subtracting propagation delta in `_align_vio` handoffs), stamp `t_sample = max(now, last_pub_stamp + 0.05)` uniformly across all sources, default `--rate 10.0 Hz`, remove the `1.25 / rate` skip race, and report true OpenVINS latency separately as `vio_age_ms`.
- **Nano load `1.10 -> 7.9-9.0` (`real/jetson/px4_cdr.py`, `pos_supervisor.py`, `rs_ir_pub.py`, `vio_bench.sh`)**:
  - Added self-verifying `OdometryParser` (`px4_cdr.py`, checked on `1,000` real `rec_20261205_091851` msgs: `0.0` err, `0.85 us/msg`, `17.3x` faster than `rclpy`); `pos_supervisor.py` now subscribes to `/fmu/out/vehicle_odometry` (`98 Hz` bias-corrected attitude + gyro, with `1.5 s` auto-fallback to legacy subs), replacing `vehicle_attitude` (`98 Hz`) + `vehicle_angular_velocity` (`245 Hz`) = `343 Hz` Python WaitSet wakeups.
  - Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` default in `vio_bench.sh` (`OMP_NUM_THREADS=2` for OpenVINS only).
- **438 `relock_sparse` + 115 `bad_fix` lidar rejections & 594 grid searches (`real/loopclose/scan_loc.py`, `pos_supervisor.py`)**:
  - `level_scan(..., rmax=7.5)` threw away `36 %` of airborne hall beams (`10.26-10.45 m` walls, `std 0.13-0.17 m`), leaving median `29` beams (`88 % < 36`), while `lidar_relock_min_pts = 36` rejected `96.8 %` of good hall fixes.
  - Fix: raised `scan_loc.py` default `rmax = 11.5 m`, saved `rmax` in `GridMap.save()`, added `map_rmax()` auto-detection (old `7.5 m` maps stay `7.5 m`), lowered default `lidar_relock_min_pts` to `max(lidar_min_pts, 26)` (keeping `rank=3, inl>=0.65, lxy[0]>=1.5*thr`, 2-scan `0.15 m / 2.5 deg` consistency for both `init` and `relock`), added fast-local-ICP-first (`inl >= 0.90` on init, `>= 0.80` on relock) + wide global acquisition (`2.0 m / 25 deg` when taking off away from `map_init`, fixing a `14 deg` initial yaw misalignment in `log86`) + throttled search (`0.40 s` normal, `1.50 s` wide), and optimized `icp()` Jacobian accumulation (`4.44e-16` pose equivalence, `1.11x` faster on laptop).
  - Built `data_bench/hall_flight_map_20261205_r11.npz` from `rec_20261204_131232` (`log85`, `--poses ekf --mount -0.01 0 0.07 --close-loop --rmax 11.5`: `2,585` scans, `2,000` loop edges, `552 x 536` cells, `7,689` occ — `2.7x` more wall coverage). Cross-day `scan_loc.py loc` of `log86` on `hall_flight_map_20261205_r11.npz`: **`100 %` rank-3**, ICP `1.3 ms` med; `sim_lidar/room2.npz` regression: `613/613` fixes (`0` rej, `99 %` rank-3, fused med `0.054 m`, max `0.157 m`).
- **164 false `yramp` VIO lockouts in steady hover (`pos_supervisor.py`)**:
  - Real `log86` hover `|d(vio_yaw) - d(gyro_yaw)|` never exceeded `0.86 deg` over `1 s` (`0.0 %` real ramps), yet `cum_err > 0.8 deg` locked out VIO on lidar wiggle. Raised `yramp_hit` to `dt >= 0.8 s, yaw_err > 1.2 deg, > max(1.3 deg/s * dt, 0.15*|dgyaw|)`, gentle `yalign` to `1.8 deg` (no lockout while lidar is primary), and separated `"ydrift"` from `"yramp"`.
- **3,476 dropped camera frames, `334 ms` AE stalls, mid-turn AE hunting, and false label flips (`real/jetson/rs_ir_pub.py`)**:
  - Non-blocking `Camera.ensure_settings()` (`acquire(blocking=False)` + skipped during `in_write`), BBox-cropped glare soft-clamp (`0` pixel diff, `2.14x` faster on indoor lamp frames), decoupled 1-slot clean-IR worker thread (keeps `wait_for_frames()` `< 2 ms` so dotted depth frames never drop), widened `--alternate` normal AE deadband to `[0.45, 2.20]` + 3-frame debounce (`urgent` unchanged), and tightened `dotted()` label flip (`>= 15` samples/label, `>= 20 %` fill, `> 8 pp` hysteresis).
- **Vectorized `obstacle_px4.py`** (`rebin_depth` and `ObstacleFilter.update`): bit-for-bit identical over `2,000` randomized fuzz steps (`rebin_depth` `1.26x` faster on laptop).

**3. Full-fidelity before/after replay of `rec_20261205_091851` (`log86`, airborne `141-351 s`):**

| Metric | Real Flight (old + 7.5 m map) | New Code + OLD 7.5 m map (`auto 7.5 m`) | New Code + NEW 11.5 m map (`auto 11.5 m`) |
|---|---|---|---|
| Lidar lock share / `hover_hold` ticks | `50.3 %` / `249` | `82.2 %` / `564` | **`97.0 %`** / **`1,550`** |
| VIO / Holdover / None share | `31.9 / 9.9 / 7.9 %` | `11.3 / 5.5 / 1.0 %` | **`1.8 / 0.3 / 1.0 %`** |
| PX4 EV `lag > 200 ms` / `dts > 400 ms` / `dt_wall > 200 ms` | `43` / `9` / `35` | **`0` / `0` / `0`** | **`0` / `0` / `0`** |
| False VIO `yramp` lockouts | `164` | **`0`** | **`0`** |
| Lidar `ok` / `relock_sparse` / `bad_fix` | `590` / `438` / `115` | `997` / `31` / `180` | **`1,232`** / **`0`** / **`0`** |
| Lidar grid searches (`total` / `wide`) | `594` / `27` | `94` / `7` (**6.3x** fewer) | **`8` / `6`** (**74x** fewer, `2` post-init) |
| Reanchors | `~40+` | `48` | **`4`** |

- ULog regression (`replay_pos_supervisor.py` on `log79`, `log80`, `log85`, `log86`): `0` `reset_cnt` on all 4, exact `0.0063 m/tick` (`0.050 m/s`) slew limit (`log79` `max_innov 0.099 m`, `log80` `0.068 m`, `log85` `0.131 m`, `log86` `0.206 m`).

**4. Closed-loop PX4 SITL verification (`scripts/vio_px4_test.sh --suite --no-plot`, `x500_full` with `model.sdf:32` joint aligned to `-0.10 0 -0.1`):**
- All 5/5 scenarios (`task-334`): **`flight=PASS`**, **`0` `vxy_rst`**, **`0` `hdg_rst`**, **`ev_fused = 99.6-100.0 %`**, **`lag med 0 ms`**, **`icp 2 ms`**, vectorized **`obs = 18.0-18.2 Hz` (`max gap 0.112 s`)**, **`mot20ms = 0.0055-0.0147`**.
- `s1_long_blackout`: **PASS** (`ekf_p95 0.092 m`, `p50 0.025 m`, `max 0.131 m`, `fin 0.023 m`, `yaw 0.40 deg`).
- `s4_wind_gusts`: **PASS (2/2)** (`ekf_p95 0.104 / 0.102 m`, `xy/vxy/hdg rst 0/0/0`, `mot20ms 0.0058 / 0.0055`).
- `s2` / `s3` / `s5` (2 runs each, remaining spread is sim OpenVINS dropping features on 360 deg hover turns): `s2` `ekf_p95 0.170 / 0.296 m` (`p50 0.019 / 0.018 m`, `fin 0.008 / 0.009 m`), `s3` `0.213 / 0.350 m` (`p50 0.036 / 0.034 m`), `s5` **`0.152 / 0.263 m`** (`p50 0.047 / 0.044 m`, down from Cycle 4 `0.275 m`).
- **Not verified yet**: live Jetson Nano ARM64 CPU/load/frame-drop rates (`rs_ir_pub.py` worker + `OdometryParser` + `OPENBLAS_NUM_THREADS=1`) and real in-air flight after `real/jetson/sync.sh` + copying `hall_flight_map_20261205_r11.npz` to `~/drone_ws/data/`.

## 2026-12-08 night: why VIO dropped out and re-anchored in the 19:27 flight (`flight_sessions/20261208_192420`)

Data: the flight console's 1 Hz log only. The Jetson (`rec_20261208_122709`, `pos_supervisor_*.csv`, `vio_live.log`)
and the FC log were not reachable from the laptop that night.

- **No lidar localisation in this flight.** VIO was not running 19:24-19:26; at 19:26:23 it started with
  `lidar_map: ""` (`.vio_args.json` before: `hall_flight_map_20261205_r11.npz`, applied 18:18:53). No console
  "Start VIO" action is logged, so it was `vio_autostart.py` at boot (built-in default had no map). The supervisor
  status carried no `lidar_rank` all flight and the source was `vio` 194 / `holdover` 29 / `none` 25 of 248
  airborne samples. On 2026-12-07 the same map was the source on 96 % (`log94`) and 87 % (`log95`) of airborne
  console samples, so VIO's drop-outs were hidden behind lidar. The 20:40 start (`20261208_205935`) had no map either. Fixed in
  `vio_autostart.py` (boot keeps the last applied map), `bench_ctl.py` (check "Lidar map: none loaded" warns)
  and `flight_console.py` (the map box shows the running VIO's map, `none` included, instead of the default).
- **VIO itself was no worse than on 2026-12-07.** Airborne `vio_q < 50`: 22 % of samples (`hyst` 26, `feat` 25,
  `drift` 2) vs 26.7 % in `log95` (moving + 360 deg yaw) and 4.2 % in `log94` (hover only). VIO pose age
  median / p90 175 / 265 ms vs 152 / 244 (`log94`) and 213 / 373 ms (`log95`); Jetson load 3.2-4.5. Nothing
  points at CPU starvation from the RT-priority agent, autostart or the px4_msgs 1.18 layer.
- **Long drop-outs = yaw spins.** 19:28:31-48 (17 s) and 19:31:18-27 (9 s) came with yaw at 30-55 deg/s and
  0-4 SLAM features; a 6 deg/s turn (19:29:40-46) kept `q 100`. Laptop replay of `rec_20261204_131232`
  (log85 flight, current drone config, 2 runs, identical): VIO vs EKF velocity error median / p90
  0.015 / 0.034 m/s below 15 deg/s yaw, 0.14 / 0.52 m/s at 15 deg/s and more.
- **Feature count live vs replay.** In that replay OpenVINS held 22-25 SLAM features (the `max_slam 25` cap) on the
  ground and in the air; the supervisor's quality (`feat_min 3`, `feat_good 10`) fell below 50 on 0.4 % of
  airborne time. Live on the drone it sits at 5-10 in hover and 0-6 on the ground (18:20 and after landing at
  19:33), with the camera at its caps in the evening hall (`exp 14000 us gain 248 grey 39-44`, `vio_live.log`
  2026-12-07). Not explained yet: needs a drone recording with the IR pair to replay against the live run.

## 2026-12-11: belly camera as a second optical flow (simulated, no video recorded yet)

No belly video has ever been saved (the console only streams it), so `real/laptop/belly_flow_sim.py` renders the
150 deg icSpring fisheye (equidistant, 640x360, tracked at 320x180) over a synthetic floor like the hall's. It flies
`log140` 250-300 s (includes the 360 deg turn at 18 deg/s) and tracks with KLT + a levelled 2D rigid RANSAC fit.
Each run scores the per-frame velocity against the rendered motion:

| Errors added | median / p95 (m/s) | integrated alone 50 s, end |
|---|---|---|
| none | `0.029 / 0.080` | `0.27 m` |
| rolling shutter 25 ms (not corrected) | `0.029 / 0.079` | `0.24 m` |
| height `+5 %` | `0.027 / 0.076` | `0.21 m` |
| attitude bias `0.5 deg` | `0.027 / 0.074` | `0.25 m` |
| attitude `20 ms` late | `0.034 / 0.087` | `0.24 m` |
| attitude white noise `0.05 deg` per frame | `0.074 / 0.147` | `0.30 m` |
| attitude white noise `0.2 deg` per frame | `0.220 / 0.431` | `1.03 m` |

Only frame-to-frame attitude noise hurts. Over a `33 ms` frame the FC's gyro-integrated attitude changes far less
than `0.05 deg`, so the tracker should level with the gyro-integrated attitude change between the two frames, not
two separate attitude estimates. The `1.03 m` partly comes from the model: it draws new noise for the same frame in
each pair, so errors don't cancel.

PB04 on the same segment (`data_bench/belly_sim/pb04_compare.py`, vs the FC velocity, 10 Hz): `0.049 / 0.149 m/s`,
`1.07 m` integrated. Best-fit axis scale `0.59-0.67`: PB04 reads about 35 % low against the FC velocity, or the
VIO-driven velocity reads high; check against lidar on the next flight. The comparison favours the sim, which is
scored against perfect motion on a synthetic floor.

Next: record real belly video on the next flight (the console doesn't record it now) and run the tracker on it.

## 2026-12-12: belly video recorded on the Jetson, lidar self-map on the Nano

Applied on the drone (FC backup `real/params/fc_backup/kakuteh7_px4_1180_20261212_1301_pre_lidar_belly.params`,
988/988, no FC params changed; Jetson scripts backup `data_bench/jetson_backup/drone_ws_cfg_20261212_1302_pre_lidar_belly.tgz`).

- **Belly video**: `belly_cam.sh` tees the camera's MJPEG frames, before any decode, into 60 s Matroska segments in
  `~/drone_ws/data/belly/` (30-file ring). Bench: `89.8 MB` per 60 s (`1.5 MB/s`), 30 fps 1280x720 frames read back
  with OpenCV on the laptop, `gst-launch` CPU unchanged at ~11 % of one core. Two traps: `jpegparse` cannot parse this
  camera's JPEG header ("need more than N bytes"), drops width/height and `matroskamux` then fails `not-negotiated`,
  so the tee sits before `jpegparse`; and `gst-launch -e` hangs after an error waiting for EOS, so the loop never
  restarted (removed).
- **Lidar self-map**: `pos_supervisor.py` + `scan_loc.py` synced; the console pick set to no map, so the boot VIO
  runs `--self-map`. The Jetson container is Python 3.6.9 with no `scipy`; the numpy `GridMap.build` took
  `4.9-5.7 s` per build on the Nano with VIO live, too slow for a rebuild every 15 s. New `_Cv2Ndimage`
  (`cv2.distanceTransformWithLabels`, 5x5 mask, distance recomputed exactly to the labelled cell; `cv2.boxFilter`):
  `0.7-1.4 s`. Against scipy on log140 maps: distances within `0.26` cells (`1.3 cm`) inside the 0.6 m ICP range,
  p99 0. Replay of log140 through the 360 deg turn: fixes `0.05` (scipy) / `0.07` (OpenCV) / `0.12 m` (numpy)
  median, EKF `0.26 m`. Bench lidar: 6.1 Hz, 70-87 points per turn (log140 had ~210; things close around the
  bench block much of the view).

## 2026-12-12 evening: Jetson load 6.8-8.5 with the flight stack on the bench

Drone on the bench, disarmed, VIO stack from boot autostart (lidar, `pos_supervisor.py` self-map, belly flow on),
laptop console connected over the `DroneJetson5G` AP (cable out). CPU per process from `/proc/<pid>/stat` over
30-60 s windows (`/tmp/cpu_by_cmd.sh` on the Jetson), load from `/proc/loadavg`.

- **Before**: 348 % of 400 % in use, load 6.8-12.8 (higher while OpenVINS initialised). `rs_ir_pub.py` 81 %,
  `pos_supervisor.py` 55 %, `vio_view.py` 36-40 %, OpenVINS 33 %, `belly_flow.py` 30 %, `obstacle_px4.py` 30 %,
  belly `gst-launch` 19 %, `bench_ctl.py` 14 %, MicroXRCEAgent 13 %.
- **Why the Python nodes cost that much**: an empty raw subscriber to `vehicle_attitude` + `vehicle_local_position_v1`
  (95 msgs/s) in the container used 17.2 % = **1.82 ms per message** of executor overhead. `pos_supervisor.py`
  (FC odometry/attitude, local position, RC, 5 status topics, VIO pose, 2 feature clouds: ~150 wake-ups/s) and
  `obstacle_px4.py` (attitude + local position, 100/s) paid that even where their callbacks returned at once.
  Drained by one timer from an unspun node instead: 6.9 % at 25 Hz, 3.4 % at 10 Hz, 1464 vs 1417 messages in 15 s.
  CycloneDDS (Humble) gives `received_timestamp = 0` but a valid `source_timestamp` (writer's send time, 20 ms
  apart at 50 Hz), used as each drained message's "now".
- **`vio_view.py`**: `bench_gui.py` on Wi-Fi without H.264 video fetches `/ir.jpg` once a second; `bench_ctl.py`
  takes it off `vio_view`'s MJPEG stream, which kept a viewer "active": `vio_view` deserialized and JPEG-encoded
  7 fps of 1.8 MB track images and OpenVINS drew them at 15 Hz, to deliver 1 frame/s.
- **Changes** (`px4_cdr.PolledSubs`; `pos_supervisor.py` / `obstacle_px4.py --poll-hz 25`; `vio_view.py` encodes only
  when a client takes a frame, CDR fast-path decode, track image only for streams open > 4 s; `pos_supervisor.py`
  retries the belly UDP bind):
  `pos_supervisor.py` 55 -> 24-26 %, `obstacle_px4.py` 30 -> 22 %, `vio_view.py` 36-40 -> 17-27 %;
  total 348 -> 286-292 %. `belly_flow.py` took part of the freed CPU (27 -> 35 %, processing p95 90 -> 66 ms at
  14.9 fps). Load average stayed 7-9: all of it runnable threads (0 in D state), bursts on every camera frame,
  28-44 k context switches/s, 18-40 % idle in `vmstat`.
- **Checks after the change**: FC still fusing EV position + yaw and flow (`estimator_status_flags`); supervisor
  "sent 50 in 5 s, lag med 0 ms"; obstacle publish 36-42 msgs / 5 s (as before); console status ages 0.0-0.9 s;
  feature counts read independently (msckf 0, slam 9 per message while still) match the supervisor's; belly
  frames received again (405 in the first minute, held back at 0.24 m height as designed). One EKF xy reset
  counted when EV fusion restarted after a VIO feature drop on the still bench (PX4 EV-start behaviour, not new).
- Trap hit while restarting by hand: `docker exec ... kill <host pid>` does nothing (container PID namespace), so
  old and new `pos_supervisor.py` ran together for ~37 s (two EV publishers, drone disarmed) and the new one
  never got UDP 14670 for belly frames.
- Not changed: `rs_ir_pub.py` (already tuned: LUT + CLAHE + glare bbox, decoupled publish thread) and
  `belly_flow.py`'s 15 fps / 640x360 (its calibration was fitted at that size).

## 2026-12-12 evening: depth lost between rs_ir_pub and obstacle_px4 = UDP receive buffer cap

Bench, flight mode (`--px4 --lidar --supervisor`, dots on, no map), Jetson load 5.7-7.9.

- Seen in the flight console: the depth preview and the depth half of the obstacle circle lagged.
  `rs_ir_pub` reported depth published 15.0 Hz; `obstacle_px4` `depth_in_hz` 4.5-5.0 (17:39), then 0.0 (19:03).
- `/proc/net/snmp` UDP `RcvbufErrors` +799 in 10 s. Per socket (`/proc/net/udp` drops): port 7419 =
  `obstacle_px4` +510 / 10 s, port 7411 = OpenVINS `run_subscribe_msckf` +152 / 10 s.
- `net.core.rmem_max` was the stock 212992. Cyclone 0.10.3 fragments at 14.7 KB, so one 614 KB depth frame is
  42 datagrams; one dropped datagram loses the best-effort frame. A fresh idle raw subscriber got depth 9.5-9.6 Hz,
  infra1 (307 KB) 15.0 Hz.
- Cyclone config: `<Internal><SocketReceiveBufferSize max="8MB"/></Internal>` is accepted and soft. `min="4MB"`
  under the 212992 cap makes node creation fail (`rmw handle is invalid`): never use `min`.
- After `net.core.rmem_max=8388608` (`/etc/sysctl.d/60-dds-rmem.conf`): the idle subscriber got 15.0-15.1 Hz with
  either config (Cyclone's own default request is enough). After a VIO restart with the new `vio_bench.sh`:
  `depth_in_hz` 15.0, `depth_hz` 7.5 (`--depth-rate 10`), obstacles 8.5-9.0 Hz (was 6.0-7.5), RcvbufErrors +0 in 20 s.
- Not checked yet: whether OpenVINS' own 15 drops/s were costing it anything (reliable IR = retransmits).
  VIO quality after the restart was 42 ("feat 6"), the same dim bench scene as before (grey 46 at 14 ms / gain 248).

## 2026-12-13 - D430 rate, FC sample time and continuous XY during losses

Laptop only. The Jetson link was unavailable. No FC parameters, clocks or flight defaults changed.
The latest full-stack CPU sample is the disarmed 60 s run on 2026-12-12 in [jetson.md](../jetson.md).
It measured 82 % of one CPU core for rs_ir_pub, 35 % for OpenVINS and about 290 % total out of 400 %.
This doesn't measure GPU load or moving-scene headroom.

### Timing in log145 and log146-148

```bash
source /opt/ros/jazzy/setup.bash
python3 real/laptop/vio_timing.py data_bench/flight_20261212_{1831,2000}
```

Both bags start airborne. Read the recorded messages and accepted scan CSVs only. These bags
cannot test a fresh OpenVINS start, a taped loop or 30 Hz IR. Age is bag time minus header time
or PX4 timestamp_sample. Rates use the first and last recorded message on each topic.

| Stream | rec_20261212_113120 rate, median / p95 age | rec_20261212_130020 rate, median / p95 age |
|---|---|---|
| Exposure message for published clean IR | 11.86 Hz, 126 / 219 ms | 12.43 Hz, 109 / 207 ms |
| OpenVINS pose | 11.49 Hz, 195 / 342 ms | 12.02 Hz, 167 / 342 ms |
| S2 Pro | 6.06 Hz, 166 / 180 ms | 6.06 Hz, 166 / 179 ms |
| FC local position | 49.95 Hz, 1.27 / 9.34 ms | 49.73 Hz, 1.13 / 10.15 ms |
| FC odometry | 98.84 Hz, -4.93 / 3.82 ms | 98.41 Hz, -5.09 / 4.01 ms |
| FC attitude | 49.95 Hz, 1.17 / 9.27 ms | 49.73 Hz, 1.01 / 10.08 ms |

PX4 [uXRCE-DDS synchronises clocks](https://docs.px4.io/main/en/ros2/user_guide).
Negative ages show residual timing uncertainty. Bag delivery includes recorder scheduling.
The 166 ms includes the turn before publishing. Subtracting 166 ms again would double count it.
The S2 Pro has no FC clock. ydlidar_s2 stamps the first packet on the Jetson after publishing
the previous scan. The clockwise measurements are then binned counterclockwise, time_increment 0 s.

Compared accepted rank-3 map yaw transformed to NED with interpolated FC attitude at the scan
header and at header + half the measured scan_time. For turns above 8 deg/s, median absolute
disagreement grew from 2.86 to 4.52 deg (15 scans, log145) and 1.07 to 1.98 deg (122 scans,
log146-148). Gate selection, heading bias, variable serial latency and map error confound this.
Keep the header. To calibrate deskew, log raw packet angles and reception times before binning,
then check both turn directions against gyro and a fixed scene on a separate recording.

### Camera decision

The full log142 session (including ground time) in
`data_bench/flight_20261212_jetson/vio_live.log` ended at 541 IR worker queue overruns
versus 3 camera frame-counter drops and 0 stalls. In 231 complete 5 s reports with numeric
depth fill and lag, the median fill was 74 % on clean frames and 86 % on dotted frames
(12 percentage points median paired gain, 0 label flips). This compares interleaved frames,
not two separate camera runs. The overruns count queued images replaced before processing.
They point to publisher throughput and scheduling as the first place to look.

At 20 deg/s and 186 px focal length after downsampling, centre motion is about 4.3 px per frame
at 15 Hz and 2.2 px at 30 Hz. Blur stays about 0.91 px at 14 ms exposure. The 30 Hz budget
is 33.3 ms per frame. Earlier Nano measurements were 32 ms per frame moving and 36 ms p90
(real/openvins_bench/estimator_config.yaml). The flight bags already show missing clean frames
and lag before VIO. First profile the publisher during motion. Increasing the frame rate alone
cannot recover features that leave the view, or create texture. Keep alternating for flight.
The 2026-12-03 desk probe gave about 60 % depth fill passive versus 76-81 % active. That is
scene specific. The horizontal lidar can miss objects below its scan plane.

For a disarmed A/B run, use the same lighting and yaw motion, belly tracking, viewer, lidar, depth
consumer and logging. Repeat each mode at least twice. Compare actual clean IR and pose Hz, p95
age, queue overruns, feature losses, reacquisition time, depth holes on blank surfaces, and
obstacle delivery rate. Do not infer a 30 Hz result from the camera configuration. A useful
change must sustain the requested rate and improve tracking beyond repeat spread without
worsening latency or depth coverage. A 60 Hz alternating input would need about 73.7 MB/s
of raw IR pair plus depth, twice the current traffic. Profile support and load remain untested.

### Shadow filter and recorded simulation

```bash
python3 -m unittest real.laptop.test_xy_fusion
source /opt/ros/jazzy/setup.bash
cd data_bench/sim_lidar
python3 ../../real/loopclose/scan_loc.py loc room2.npz map1_slam.npz --emulate-real --drift-scale 0.03 --drift-yaw 2 --drift-rw 0.06 --csv /tmp/room.csv
python3 ../../real/laptop/xy_replay.py /tmp/room.csv
```

Two deterministic repeats gave identical scores. room2 starts still for 2 s and covers 77 m.
The metric is time-matched XY error against simulator truth, not end-to-start displacement.
The original FC track stays fixed. Both paths see the same 5 Hz drifted VIO and rank-3 matches
in arrival order with 180 ms and 300 ms delays. The CSV has no heading or match confidence,
so yaw is fixed at 0 deg and matches use 90 % inliers and 60 points. Outages remove inputs
after matching from 40 to 60 s. Restarted VIO gets a 5 m origin shift. Existing supervisor
gates still decide which fixes and increments enter the shadow. This isolates XY continuity.
It does not test a fresh map search, heading recovery, true loop closure or how PX4 responds.

| Missing input | Selected target with common limits, median / p95 | Continuous XY with common limits, median / p95 | Ticks missing of 1,214, supervisor / shadow |
|---|---|---|---|
| None | 0.193 / 0.381 m | 0.191 / 0.378 m | 0 / 0 |
| VIO | 0.193 / 0.381 m | 0.191 / 0.381 m | 0 / 0 |
| Lidar | 0.244 / 0.438 m | 0.208 / 0.373 m | 0 / 0 |
| Both | 0.217 / 0.395 m | 0.216 / 0.385 m | 174 / 182 |

Common limits are 0.25 m lead and 0.08-0.36 m/s slew applied identically offline. Compare
only ticks present on both sides. The actual supervisor including its transition logic gave
0.197 / 0.377 m with both inputs and 0.246 / 0.451 m through lidar loss. Without output
limits the two raw targets gave 0.058 / 0.139 m and 0.060 / 0.135 m with both inputs.
The lead limit matters because this is open loop. Keep it unchanged. Both-input loss leaves
18.2 s without a shadow estimate versus 17.4 s for the supervisor. The shadow expires 2.5 s
from the last measurement, while the supervisor starts holdover after freshness runs out.
The real test still needed is a repeated, marked return with a separately surveyed reference
and deliberately interrupted sensor streams in replay. Score false locks as well as recovery time.

## 2026-12-13: T810 speed, low table clearance and 30 Hz stereo

Logs 145–148 from 2026-12-12 record CP_DIST 0.70 m, CP_DELAY 0.25 s and
1.00 m/s manual, cruise and XY caps. The horizontal scanner in the model runs
at 6 Hz. Both the model and obstacle_px4.py limit its usable range to 8 m.
A nominal 12 m sensor range cannot cover a table below the scan plane.
[PX4 collision prevention](https://docs.px4.io/main/en/computer_vision/collision_prevention)
uses CP_DIST as the minimum distance. Braking starts earlier.

The [UZH-FPV paper](https://rpg.ifi.uzh.ch/docs/ICRA19_Delmerico.pdf) describes
640×480 stereo and a separate pilot video. Keep 640×480 on the D430 for the
first comparison. The simulator uses 424×240 and a synthetic depth corruption
model. It cannot establish passive depth completeness or Jetson throughput.

For local PX4 v1.17 SITL, use scripts/log67_sim_test.sh --mode opt_v2 with
--scenario table_low or pillar_slalom. Select a --profile from the table below.
The profiles copy selected motion and clearance settings only. The simulator
uses EKF2_EV_CTRL 9 versus 13 in the real logs. Run one instance at a time.
The script now uses a fresh PX4 working directory under logs and checks
that the process selected it before setting parameters. It refuses to run
alongside an existing PX4 process. Failed runs retain their working files.

| Profile | Cap (m/s) | CP_DIST (m) |
|---|---:|---:|
| log148 | 1.0 | 0.7 |
| clearance | 1.0 | 1.2 |
| faster | 1.5 | 1.2 |
| margin | 1.5 | 1.5 |

--ir-hz 30 changes the private Gazebo stereo pair and sets OpenVINS tracking
limit to 32 Hz. During table_low with faster, ROS header stamps yielded
29.45 Hz on each IR image, 14.71 Hz depth, 6.00 Hz scans and 29.97 Hz pose
over 313 poses. The 3-point derivative amplifies independent position jitter
as sample intervals shrink. --pace-ev skips noisy poses less than 55 ms after
the last forwarded sample, preserving the full tracking and feature rates.

Score the saved logs/log67_sim_*.ulg with scripts/log67_sim_score.py.
tableXY is the minimum horizontal centre-to-table footprint distance in metres,
including approaches above the top. It excludes rotor radius. airQ50 counts
the percentage of logged airborne external vision samples with quality >= 50.
It cannot establish fusion or continuity on its own.

**Independent PR checks.** The detached 43510e7 worktree (PR 4 on ce524e5,
PR 3) passed 49/49 laptop unit tests. An archive of the same Python sources
with this simulator clock change passed 50/50. The 39 handoff cases reproduced
the five recorded starts' worst first steps of 14.25, 0 and 4.39 cm for current,
carry and bounded. The continuation is synthetic. OpenCV 4.6.0 reproduced both
saved maps in all 16 builds (2 repeats per mode per map). During concurrent
SITL the worst local heartbeat gaps in ms were cold 255.865, imports 6.832,
tiny 6.125 and spawn 10.772. These measurements describe this laptop under
load. A process heartbeat does not establish delivery to the flight controller.

**Simulation caveats.** The first paced table run logged 0 ms median EV age
despite injected latency. Its maximum-based bridge offset was +252 ms versus
−4 ms on the IMU bridge. Exclude that run. The SITL bridge now uses a median
over the first 100 attitude observations, starting after 20. Hardware uses its
existing DDS synchronisation. The baseline flight landed normally, then the
shell wrapper failed during log collection when edited mid-run. Its ULog was
recovered from the instance and scored separately.

[RealSense projector guidance](https://dev.realsenseai.com/docs/projectors/)
explains why sparse features on the edges of a wall can support tracking while
the surface lacks enough texture for dense passive depth. Check passive depth
on blank walls and the low table before changing the emitter default. All 7
local rec_* bags with infra1 images averaged 14.98–15.02 Hz. None provides a
30 Hz Nano comparison.

**Seed 1, opt_v2.** One run per row, local PX4 v1.17 and Gazebo. The rates
below are configured camera rates. The EV bridge sees fewer samples than
the tracker when paced. Position RMSE uses heading-aligned EKF XY against
SITL ground truth. All speeds are horizontal ground truth peaks over the
whole airborne run. The peak may occur while backing away.

| Scenario | Profile | IR Hz | Paced | Peak m/s | Table XY m | Air Q≥50 % | XY RMSE m | EV age median ms |
|---|---|---:|---|---:|---:|---:|---:|---:|
| table_low | log148 | 15 | no | 0.49 | 1.07 | 100.0 | 0.02 | 117.6 |
| table_low | faster | 30 | no | 0.69 | 1.59 | 0.0 | 0.03 | 118.3 |
| table_low (tag table_clockfix) | faster | 30 | yes | 0.69 | 1.58 | 52.6 | 0.03 | 116.3 |
| pillar_slalom | faster | 30 | no | 1.30 | — | 8.6 | 0.08 | 117.7 |
| pillar_slalom | faster | 30 | yes | 1.31 | — | 43.4 | 0.14 | 118.0 |
| pillar_slalom | faster | 15 | no | 1.32 | — | 92.6 | 0.07 | 116.6 |

At the same faster settings, 15 Hz had the best observed quality and XY
error on the pillar route. The 30 Hz cases each had one airborne horizontal
velocity reset versus zero at 15 Hz. Keep the live defaults. Neither route
established a 1.5 m/s approach or a safe maximum. Repeat with measured Nano
delay and noise, representative passive-depth holes, and measured deceleration
before selecting a speed. Separate cap and distance effects using the
clearance profile. Do not weaken quality gates to improve the reported count.

### PR 4 supervisor and longer approaches, 2026-12-13

The console defaults to pos_supervisor.py. The earlier comparison used the
legacy vio_px4.py bridge. To run the flight supervisor in simulation, set
SUPERVISOR_ROOT to the checkout containing the desired supervisor and
real/loopclose (tested with 43510e7). Add --supervisor to log67_sim_test.sh.
This uses EKF2_EV_CTRL 13 and adds a 25 s hover before the scenario for the
20 s self-map. --saved-map FILE instead loads a previous simulation map
from the same spawn and omits that extra hover. Use unique --tag names.
The simulator does not run the Jetson watchdog or the separate belly camera.

--bench-tracker uses the Jetson feature settings at the simulated 424×240
resolution (200 points, FAST 10, grid 5×4, spacing 10 px, CLAHE, tracker
limit 16 Hz at 15 Hz input). The physical D430 images are 640×480 before
downsampling to 320×240. Simulated camera calibration and filter noise
remain unchanged. With the older bridge at 30 Hz and paced EV, these
settings gave 54.3% airborne Q≥50 and 0.61 m peak XY error on pillar_slalom.
On table_low the reported Q≥50 fraction was 0% and VIO diverged.

The following supervisor tests use opt_v2, faster, seed 1, full-rate pose
input and synthetic depth speckles. All first maps used 121 scans over 20 s.
Use python3 scripts/log67_supervisor_score.py logs/log67_sim_TAG.ulg to
read the associated flight log, supervisor CSV and controller messages.
Startup is from the first hover through the last hover before movement.
Route covers the first movement command until landing is requested.
Gaps include start and end silence. Finite XY includes holdover. VIO q≥50
is a fraction of supervisor ticks, so it can include repeated quality values.
A successful simulated landing alone is insufficient evidence of localization.

| Tag | Startup max XY gap s | Route max XY gap s | Route VIO q≥50 % | Peak m/s |
|---|---:|---:|---:|---:|
| pr4_faster_pillar_slalom_15 | 14.300 | 0.800 | 42.6 | 1.32 |
| pr4_faster_pillar_slalom_30 | 16.900 | 19.996 | 0.0 | 1.33 |
| native4_faster_pillar_slalom_30 | 17.704 | 4.100 | 55.8 | 1.29 |
| native4_faster_table_approach_30 | 18.904 | 11.096 | 0.0 | 1.51 |
| saved4_faster_table_approach_15 | 0.104 | 0.100 | 88.9 | 1.50 |
| saved4_faster_table_approach_30 | 0.104 | 0.104 | 72.2 | 1.51 |
| repeat4_faster_table_approach_30 | 0.100 | 0.100 | 71.7 | 1.52 |
| repeat4_faster_pillar_slalom_30 | 0.104 | 5.500 | 52.1 | 1.30 |

pr4 uses --bench-tracker. native4, saved4 and repeat4 use the simulator
tracker. saved4 and repeat4 reuse the corresponding native4 map from the
same spawn. Startup hover is 5 s with a saved map and 30 s otherwise.
The long table approach starts 7.75 m from the near edge at a commanded
height of 0.88 m. Closest horizontal centre distances were 1.23 m for
native4, 1.23 m for both saved4 runs, and 1.21 m for repeat4. The saved
30 Hz runs had 5 and 10 holdover ticks in 180 route samples. At 15 Hz
all 180 ticks used lidar or VIO. The pillar repeat had 54 ticks without
a source and 35 in holdover. Do not infer uninterrupted localization from
the 100% quality of the messages that reached the FC.

In the pr4 30 Hz pillar run the PR timing reader measured a 17.877 s
local publish gap overlapping the 174 ms first build. It started well
before the build. The supervisor logged no source for 168 of 300 startup
ticks. These are different clocks (wall and simulation time). The slow
map build alone cannot explain the gap.

Use scripts/log67_supervisor_score.py --airborne on the physical ULogs.
From takeoff through landing the maximum finite-XY message gaps for
logs 145–148 were 25.993, 1.816, 3.104 and 2.416 s, respectively. Maximum
obstacle message intervals were 230, 267, 224 and 231 ms. For log 145
between 329.458 and 355.450 s boot time, 159 EV messages had finite XY
velocity and quality 100 but no XY position. All 33 estimator status
samples showed optical flow active and EV position fusion inactive.
Local XY stayed valid. All 238 obstacle messages advertised 800 cm max.
These observations do not establish a 26 s loss of navigation.

Operational notes. Several OpenVINS processes reported a publisher cleanup
error and segfault after the flight ended during ROS shutdown. The first
margin launch used the default camera model because PX4 selected its build
directory. Exclude margin4 from comparisons. The launcher now passes -w
and checks the working directory. The archived 2026-12-03 out_opt2 ULog
is still readable. The temporary backup of the previous instance 0 state
was unavailable after the workspace restarted.

### Clearance sensitivity with the saved maps, 2026-12-13

The margin profile keeps the 1.50 m/s cap and raises CP_DIST to 1.50 m.
The early profile changes only the assumed delay from 0.25 to 0.45 s.
These are experimental inputs, not measured delays. Both use 30 Hz IR,
the standard simulator tracker, the PR 4 supervisor and the native4 map
for each spawn. The scorer reports the nearest height-filtered obstacle
and the horizontal table distance independently. All distances reference
the simulated vehicle centre. The pillar route also passes a rotated crate.

| Tag | Peak m/s | Nearest object | Closest m | Max route XY gap s | Holdover ticks | No-source ticks |
|---|---:|---|---:|---:|---:|---:|
| margin5_margin_table_approach_30 | 1.51 | table | 1.51 | 3.000 | 30 | 29 |
| margin5_margin_pillar_slalom_30 | 1.27 | crate | 1.31 | 1.500 | 59 | 14 |
| margin5_early_pillar_slalom_30 | 1.24 | pillar 1 | 1.34 | 4.400 | 45 | 43 |

The margin pillar run reached 1.307 m from the crate at boot time 63.916 s
and 1.36 m from pillar 1. Neither delay setting held 1.50 m across that
route. A 3 cm difference from single runs with different nearest objects
does not establish an improvement. Reject both for deployment. These tests
do not measure passive depth holes, loaded-airframe braking on the real FC,
or CPU pressure on the Nano. Capture the disarmed --clean30 comparison
before deciding on an emitter or tracking rate change.

### Fixed-target depth monitor, 2026-12-13

On laptop ROS 2 Jazzy, an isolated 5 s synthetic run through the obstacle
state writer and vio_depth_check.py produced 150 exposure messages, 150
poses, 30 scans and 50 distinct previews. The fixture rewrote the preview
state at 30 Hz and advanced the image timestamp at 10 Hz. For a repeating
pattern of 2 m, empty, 2 m and 1 m, the measured 2 m match fraction was
50% and zero-depth fraction 25%. With no publishers the monitor returned
exit 2 and no depth percentiles. The synthetic run validates the measurement
path only. The disarmed Nano comparison remains open.

## 2026-12-14 Nano bench and first-map warmup

The D430 negotiated USB 3 at 5,000 Mbit/s. The Kakute H7 reported PX4
v1.18.0 at `0cda9a859`, disarmed, with serial uXRCE-DDS connected and time
sync converged. PX4's USB-only boot left SD logging off with `SDLOG_MODE=1`
and `SDLOG_BOOT_BAT=1`. The temporary `logger on` and `logger off` commands
captured a disarmed ULog with its normal topic list and zero dropouts.

The deployed alternating-camera stack yielded 10.00 Hz finite XY and
9.13 Hz obstacle messages in the 22.79 s window from 1279.589 to 1302.378 s
on the PX4 boot clock. The maximum recorded gaps were 121 ms for finite XY
and 214 ms for obstacles. The separate 30.1 s CPU sample averaged 311.4%
busy over 4 cores, with 71.8% in `rs_ir_pub.py` and 33.5% in OpenVINS.
Local artifacts are in `logs/bench_2026-12-14/`, including
`log149_20000101_072144.ulg`, `deployed_baseline_fc.txt` and
`deployed_baseline_cpu.txt`. Replay the selected ULog window with
`python3 scripts/log67_supervisor_score.py --boot-window 1279.589 1302.378 logs/bench_2026-12-14/log149_20000101_072144.ulg`.
The scorer counts messages with finite horizontal velocity during the longest
finite-XY gap. The selected interval stays inside the logged FC interval.

Ran `real/laptop/bench_map_heartbeat.py --backend opencv --repeat 4` on the
Nano, using OpenCV 4.5.0 and the two archived 2026-12-12 first-map grids from
flights 145 and 146. The offline benchmark ran at nice level 5 in a separate
container while the deployed camera stack remained live. The 5 ms heartbeat
measures the benchmark process's scheduling under that load. All 32 builds
matched the saved map fields and produced one hash per fixture across modes.

| Mode | Median of peak gaps (ms) | Worst gap (ms) | Median warmup (ms) | Median map ready (ms) |
|---|---:|---:|---:|---:|
| Cold | 659.6 | 742.4 | 0.0 | 1293.6 |
| Import warmup | 15.1 | 19.0 | 599.5 | 649.8 |
| Tiny-grid warmup | 13.6 | 36.1 | 591.4 | 627.7 |
| Spawn per build | 28.9 | 34.4 | 0.0 | 2863.3 |

Ran a further 16 trials with actual scan ranges placed using the saved map
poses and a flat roll and pitch assumption. The flight 145 fixture matched
all 86 stamps and used 5,556 points. The flight 146 bag started after map
collection began and matched 60 of 123 stamps, yielding 1,650 points.
The cold peak reached 679.4 ms. Import-only warming reduced the worst peak
to 16.6 ms, with identical output hashes across modes for each fixture.
The two CSVs are `nano_map_heartbeat.csv` and `nano_rawscan_heartbeat.csv`.

`vio_bench.sh --px4 --supervisor --lidar --warm-map-backend` moves the
production backend import ahead of the supervisor's ROS callbacks when it
will build a map. This test option uses the same fallback order as map
construction. Compare the
first build's `pos_timing_*.csv` and PX4 receipt against a cold run in the
same scene. The offline trials isolate an import cost on the Nano. The first
live map build under flight load still needs a matching FC log and
supervisor trace to establish the contribution to the recorded flight gap.

One PX4 v1.17 SITL run per mode used the same pillar route, 15 Hz input and
bench tracker settings. Both had a 100 ms maximum logged route XY gap.
The measured first-build spans were 111.8 ms cold and 45.4 ms warm, with
71 ms spent importing before the warm run began publishing. Local publishes
continued at about 100 ms during both builds. The vehicle centre passed
1.16 m from the crate in both runs, below the 1.20 m clearance target. These
runs verify the opt-in startup path in SITL. Physical-aircraft timing and
clearance require flight measurements. The run tags are `bench20261214_cold15`
and `bench20261214_warm15` in `logs/log67_sim_*.ulg`.

### Stationary D430 box comparison

The user placed a box about 0.50 m in front of the camera and removed the
propellers. The 640×480 camera viewed the same box from the table through
four 60 s samples in alternating, passive, passive, alternating order.
Two later 60 s samples used passive IR with post-LUT CLAHE disabled. For
all samples the depth monitor checked a 22×13 rectangle of the 80×60
preview against the 0.40–0.60 m range. All six logged zero preview read
errors and zero frames with no target matches. Samples and CPU totals are
in `A1_*`, `A2_*`, `B1_*`, `B2_*`, `C1_*` and `C2_*` under
`logs/bench_2026-12-14/`.

| Mode | Delivered IR (Hz) | IR age p95 (ms) | Preview age p95 (ms) | Median matching pixels (%) | CPU busy (% of 400) |
|---|---:|---:|---:|---:|---:|
| Alternating IR with active depth | 14.93–14.97 | 84–90 | 154–171 | 42.3–43.7 | 298.6–305.0 |
| Passive 30 Hz with CLAHE | 23.65–24.05 | 116–121 | 253–257 | 53.1–53.5 | 369.8–371.0 |
| Passive 30 Hz with LUT and glare clamp | 28.83–29.00 | 91–94 | 213–222 | 31.1–40.2 | 330.9–336.8 |

The fixed-exposure check used 12,000 µs and gain 85 for one 40 s sample per
passive mode. Removing CLAHE reduced the median of the 5 s tone-stage
medians from 28.8 to 16.2 ms and increased delivered IR from 22.85 to 27.10 Hz.
Matching-pixel medians were 24.5% and 22.4%, respectively, in this follow-up.
Auto exposure used different gains across the earlier runs, so the auto
comparison combines processing load and exposure differences. The manual
check establishes a throughput cost for CLAHE on this Nano. Coverage remains
specific to this box, placement and exposure history. Use
`vio_bench.sh --clean30-lut-only --profile-ir` for the experimental faster
IR path and retain alternating IR and active depth for flight.

The eight restarts produced an 8.2–11.6 s interval from the FC window start
to the first logged obstacle packet. Between first and last obstacle packets
the FC recorded 8.85–9.36 Hz, with 184–230 ms maximum internal gaps. All
eight windows logged velocity-only EV. No finite XY was available in the
stationary restart runs, where OpenVINS emitted zero poses. Log IDs
150 to 152 record these disarmed runs with zero logger dropouts. Use a
separate motion capture for pose quality, pose age and position receipt.

In the staged container a watchdog reset removed the original OpenVINS
process after 1.015 s and started one replacement by 2.250 s. The new
process stayed up for the rest of the 9.016 s observation. The camera
process kept the same PID. `watchdog_native.json` contains the process
timeline. This verifies process recovery on the Nano while disarmed.

### Disarmed tracking with hand turns

The user rotated the aircraft by hand on the table and returned it to the
starting mark on spoken cues. Passes M1 and M4 used alternating IR and active
depth. M2 and M3 used passive IR with post-LUT CLAHE disabled. Each 32 s
measurement included a still start and right and left turns. These passes
measure tracking and timing during motion.

| Pass | Delivered IR (Hz) | Pose rate including still start (Hz) | Pose age p95 (ms) | Preview age p95 (ms) | CPU busy (% of 400) |
|---|---:|---:|---:|---:|---:|
| M1 | 14.56 | 11.28 | 233 | 177 | 345.1 |
| M2 | 25.19 | 19.16 | 215 | 268 | 377.4 |
| M3 | 25.56 | 20.06 | 203 | 247 | 379.3 |
| M4 | 14.84 | 12.37 | 202 | 171 | 342.3 |

The passive LUT mode delivered more poses while increasing preview age and
leaving about 21–23 percentage points of CPU headroom on the four-core Nano.
Pose age values overlap across the two modes. The 5.2–6.9 s pose silences
include the still start and timing of the first turn. The `M1_*` through
`M4_*` files record the monitor results and CPU profiles.

PX4 log `log153_20000101_074650.ulg` recorded four disarmed passes, zero
logger dropouts and zero on all four motor controls. The first finite XY
arrived 1.49–2.74 s after the first hand turn exceeded 5° from its initial
heading on the FC clock. Thereafter the longest internal gaps between
finite XY messages were 151–182 ms. Obstacle message gaps within the
steady stream were 197–217 ms. The manual yaw sweeps spanned 55–90° peak
to peak across the four passes. See `motion_receipt.txt` for each window.

Each pass also produced a self-map from 123 scans collected over 20 s.
Backend warmup took 539–855 ms at process startup. The first map builds
took 388–515 ms and ran with zero skipped callbacks during the build phase.
The largest intervals between local EV publishes during the builds were
106–117 ms. The timing traces include velocity-only output in these
intervals. This checks the warmed path with real Nano input traffic and
disarmed hand motion. The timing and maps are in `staged_jetson/vio_px4/`.
Matching the local and FC finite-XY sequences aligned 97.7–99.1% of samples
within 30 ms across the four runs. In that alignment the largest intervals
between FC EV messages that crossed a first-map build were 105–107 ms.
`motion_map_receipt.txt` records the clock alignment and gaps. Flight
timing still requires a trace under airborne load.

The stationary cold/warm pair `E1` and `E2` used alternating IR and active
depth in the same scene, with a fresh supervisor per run. The cold build
took 1.432 s and had a 1.200 s local EV publish interval overlapping it.
The warmed build took 254 ms and its longest overlapping interval was
120 ms. Maximum callback-start intervals during the two builds were
1.043 s and 102 ms. The warm run spent 578 ms loading the backend at
startup. CPU busy was 323% cold and 319% warm across the 35 s samples.
`map_pair_timing.json` records the disarmed A/B. The similar CPU load and
the repeatable archive results support preloading the backend as the next
flight timing candidate.

The FC ULog for `sess222/log105.ulg` recorded zero dropouts and stayed
disarmed. The local and FC finite-XY sequences, which followed the build,
matched 99.4% cold and 99.6% warm within 30 ms. In that alignment, the
longest FC EV intervals crossing the build were 1,199.6 ms cold and
106.5 ms warm. Both gaps were bounded by velocity-only packets. The
controller evidence is in `map_pair_receipt.txt` and `map_pair_fc/`.

### PX4 v1.18 clearance replay

Built an isolated PX4 v1.18 SITL executable and Gazebo plugins from the local
Kakute port tree at `0cda9a8` with its working-tree changes. A separate ROS
workspace generated `px4_msgs` from that source. The first attempt with
the cached test executable stopped at preflight with a missing optical-flow
plugin and mismatched message sizes. The rebuilt version used the stock
v1.18 Gazebo bridge, the project's T810 model and the compatible subset of
the existing simulated tuning. The driver sent a regular GCS heartbeat
to satisfy the normal v1.18 preflight check.

The pillar runs use the 15 Hz bench tracker and supervisor, seed 1, and
simulated depth noise. The longer injected pose lag of 220 ms approximates
the 202–233 ms p95 ages from the hand turns as a stress input. It is a
fixed test setting alongside the simulator's jitter, with its own clocks
and load. `CP_DELAY` was 0.25 s. Clearances are from the vehicle centre.

| Run tag | Speed cap (m/s) | Injected lag (ms) | Peak (m/s) | Closest object and distance | Max route XY gap (s) |
|---|---:|---:|---:|---|---:|
| `bench20261214_v118_pillar_lag110` | 1.50 | 110 | 1.42 | crate 1.01 m | 0.100 |
| `bench20261214_v118_pillar_lag220` | 1.50 | 220 | 1.43 | crate 1.15 m | 7.100 |
| `bench20261214_v118_pillar_clearance220` | 1.00 | 220 | 1.10 | pillar 1.15 m | 0.100 |

All three finished the route, landed and passed below the configured 1.20 m
clearance. The faster run with 220 ms injected lag had a 14.5 s finite-XY
gap before the route. Callback starts around the map build remained about
100 ms apart, with an already missing position source. Reducing the cap to
1.00 m/s at the same injected lag produced a 100 ms route gap in that run.
The 110 ms case also held a 100 ms gap and passed closer to the crate.
One run per setting and different trajectory responses support a stress
comparison. A real flight log with surveyed clearance is needed to measure
braking on the physical aircraft.

## 2026-12-16: Dec 14–15 EV freeze (`SelfMap` GIL stall), lidar re-anchor churn, `belly_vel` weak-tracking, and `ObstacleFilter` clock-jump fixes

Forensic audit of `log0` (`20261214_171519`), `sess229` (`20261214_203256`), and `log13` (`20261215_183633`), plus real
`log145` belly-flow CSVs (`data_bench/flight_20261212_1831/`), identified four Jetson-side bottlenecks and fixed all four
(Python 3.6-safe, verified in `real/laptop/test_flight_stack_opt.py` — `13/13` pass across `2/2` runs):

**1. `SelfMap` Build #1 `967–2,014 ms` EV freeze (3/3 flights) -> off-GIL `_SelfMapWorker` subprocess (`real/jetson/pos_supervisor.py`):**
- Every Dec 14–15 flight had a ~1–2 s EV blackout on SelfMap Build #1 that immediately caused a PX4 EKF `xy_reset`:
  - `log0`: Build #1 (`1.9 s`) -> EV gap `1,120 ms` (`97.4–98.5 s`) -> `xy_reset` at `98.79 s`.
  - `sess229`: Build #1 (`2.8 s`) -> EV gap `2,014 ms` (`96.9–98.9 s`) -> `xy_reset` at `99.22 s`.
  - `log13`: Build #1 (`1.6 s`) -> EV gap `967 ms` (`117.3–118.3 s`) -> `xy_reset` (`0.018 m`, the ONLY airborne reset in `log13`) at `118.51 s`.
  - Subsequent grow builds (`8–17` per flight) caused `203–250 ms` EV gaps.
- Root cause: `scan_loc.py:170` (`_Cv2Ndimage.__init__`) executed the first `import cv2` inside a Python worker thread (holding
  the GIL for `1–2 s`), followed by `np.add.at` GIL contention and synchronous `g.save()` to the SD card.
- Fix: added `_SelfMapWorker` (low-priority `nice 10` subprocess forked at startup **before** `import rclpy` / `rclpy.init()`
  so zero CycloneDDS threads exist at fork; pre-imports `cv2` and `scan_loc` at boot; runs `GridMap.build`, `_thick_wall_tables`,
  and `g.save()` completely off-GIL; `--no-self-map-proc` restores legacy thread fallback).
- Laptop benchmark (`test_off_gil_build_no_main_loop_stall`, 200 synthetic 360-ray scans, `282 x 322` cells + `_thick_wall_tables` + `.npz` save,
  concurrent 50 Hz / `20.0 ms` main loop, 2 runs): Run 1 `build = 0.100 s`, `max_gap = 20.1 ms` (`0.1 ms` jitter);
  Run 2 `build = 0.104 s`, `max_gap = 20.1 ms` (`0.1 ms` jitter).

**2. Sub-1 Hz `lidar <-> vio` re-anchor churn (`73–119` re-anchors/flight, ~22/min) -> `--lidar-stale-s 1.2` + `--lidar-drop-grace-s 0.35` (`real/jetson/pos_supervisor.py`):**
- In `log0` (`73` re-anchors, `49` source switches), `sess229` (`116`, `47`), and `log13` (`119`, `45`), over half of source
  switches were brief sub-1 Hz lidar dips that immediately bounced back to lidar, re-anchoring VIO each time.
- Fix: raised default `--lidar-stale-s` `0.9 -> 1.2 s` and added `--lidar-drop-grace-s 0.35 s` (carries `active_source == "lidar"`
  via EKF delta with inflated `pos_std >= 0.35 m` and `hover_hold = False` before switching to VIO; drops immediately if EKF
  resets or drifts `> 0.8 m`). Unit test (`test_lidar_drop_grace_prevents_reanchor_churn`): `0` re-anchors and `0` switches
  across periodic `1.4 s` lidar drops, while sustained `2.0 s` drops still switch cleanly to `vio`.
- Also switched `s_hist`/`s_t0` publish-rate windows to `time.monotonic()` (immune to Jetson clock sync jumps) and added
  `eval_land_state` tipped-over crash latch (`airborne + h < 0.25 m + tilt >= 28 deg -> hold + zero-vel`, fixing `log0`'s
  `324.5–330.2 s` post-impact floor slide).

**3. `belly_vel.py` `tracking weak` on `22.5–42.7 %` of moving armed samples + sync SD CSV flushes (`real/jetson/belly_vel.py`):**
- Measured actual `belly_vel` velocity error vs EKF by inlier count on real `log145` CSVs (`flight_20261212_1831/belly_flow` &
  `belly_vel_frames`):
  - `nin 12–17`: `0.332 m/s` median error (`p95 > 1.0 m/s`)
  - `nin 18–24`: `0.200 m/s` median error (`0.829 m/s` p95) -> **kept `min_nin = 25`** (lowering to 18 rejected by data)
  - `nin 25–40`: `0.112 m/s` median error -> accepted with `1.25x` std inflation for `25 <= nin < 35`
  - `nin 41+`: `0.066 m/s` median error
- Real root causes of false `tracking weak` in `log145`: frame `dt` p50/p95/p99 = `0.0675 / 0.1181 / 0.1983 s` (`273` valid
  frames dropped by `dt_max = 0.15 s`), and `101` `tracking weak` ticks had `nin_med >= 25` but failed `good < 0.6` or had a
  single `nin = 0` keyframe-reset frame drag the median down. Also `belly_vel.py` called synchronous `write()` + `flush()` every
  16 ticks inside `pos_supervisor.tick()`.
- Fix: added `_AsyncTextWriter` daemon thread + `BellyVel.close()`, raised `dt_max` `0.15 -> 0.22 s`, `avg_s` `0.20 -> 0.25 s`,
  `min_good` `0.60 -> 0.50` (`len(g) >= 2`), computed `nin_med` over valid frames `g` while keeping `min_nin = 25` (`1.25x` std
  for `25 <= nin < 35`), and used `time.monotonic()` for `_check_flag`.

**4. `ObstacleFilter` backward clock-jump immunity & metrics (`real/jetson/obstacle_px4.py`):**
- In `sess229`, the Jetson clock was `-442,595 s` behind laptop time; syncing wall time mid-run would make `t_val - self.ts < 0`
  and freeze held obstacles permanently in `ObstacleFilter.update()`.
- Fix: rebase `self.ts[:] = t_val` when `t_val < self.last_t - 0.5`, switch rate deques to `time.monotonic()`, and add
  `min_cm`, `min_deg`, and `max_gap_ms` (10 s window) to `.obstacles.json`.

- **Not verified yet**: Jetson Nano ARM64 timing of `_SelfMapWorker` next to live OpenVINS, live flight with the updated
  `pos_supervisor.py` / `belly_vel.py` / `obstacle_px4.py`.

**5. Off-GIL Auto-Map (`--lidar-map auto` default, 2026-12-16 `pos_supervisor.py`, `bench_ctl.py`, `flight_console.py`):**
- Added `AutoMap` + `_SelfMapWorker.{match_candidates,extend_grid}` + `_atomic_save_grid` + `discover_candidate_maps`
  so the drone automatically picks the right saved `*.npz` map (newest `<= 8` candidates in `/data`), adopts & extends it
  online when exploring new areas, or falls back to building & saving `auto_map_<UTC>.npz` in a brand-new room so the next
  flight locks onto it automatically — with zero manual map selection needed (`auto` default in `flight_console.py` /
  `bench_ctl.py`; manual `.npz` and `none` remain selectable).
- Matching runs 100 % off-GIL in `_SelfMapWorker`: 360-deg coarse-to-fine search over up to 4 anchors -> full ICP -> strict
  multi-scan EKF-motion consensus (`rank == 3`, `inl >= 0.78`, `med_res <= 0.06 m`, `<= 0.25 m / 6 deg` EKF agreement across
  `>= 3/4` scans). Online extension gates fixes strictly (`rank == 3`, `inl >= 0.78`, `dxy <= 0.30 m`, `dyaw <= 6 deg`,
  `tilt <= 10 deg`, `speed <= 0.8 m/s`), requires `>= 80` novel wall points (`> 0.15 m`), preserves `100 %` of prior occupied
  cells, checks cell-count & `<= 2400x2400` bounds, and writes atomically via `.tmp_*.npz` + `os.replace`.
- Offline regression (`TestAutoMapOffGil` in `test_flight_stack_opt.py`, 2 runs): matched 135-deg rotated Room A out of 3
  candidates (+ skipped corrupt file) with `pos_err = 0.002 m`, `score = 1.000`, 50 Hz loop `max_gap = 20.1 / 20.1 ms`;
  rejected all 3 maps in brand-new Room D -> built `auto_map_*.npz` -> matched `-70 deg` next flight; extended Room A with
  a 3 m East wing (`occ 465 -> 711`, `100.0 %` original cells preserved) while rejecting bad poses and `+500 m` outliers
  without touching the original file on disk. Not verified on physical Jetson Nano hardware yet.

**6. Jetson Nano CPU optimizations for `rs_ir_pub.py` and `belly_flow.py` (2026-12-16):**
- Live Jetson Nano profile (`2026-12-16 13:17`, total `~244 % / 400 %` CPU, `796 / 3964 MB` RAM) showed `#1`
  `rs_ir_pub.py` (`70.4 %` CPU, `141 MB` RSS) and `#2` `belly_flow.py` (`31.8 %` CPU, `72 MB` RSS) dominating over
  OpenVINS C++ (`23.7 %`).
- **`real/jetson/rs_ir_pub.py`**: default `--cv-threads 1` (`cv2.setNumThreads(1)` eliminates 4-core spin-wait
  oversubscription); pre-allocated `_ImageBuf` (reused `sensor_msgs/Image` + `array('B')` + NumPy view) and 3-slot
  `main -> ir_worker` frame pool eliminate ~12 per-cycle `> 128 KB` `mmap`/`munmap` page-fault allocations;
  `ToneMapper.process(..., dst=...)` writes directly into `Image.data` using pre-allocated LUT/glare scratch buffers
  and SIMD `cv2.threshold` / `cv2.countNonZero` / `cv2.boundingRect` / `cv2.THRESH_TRUNC`; `roi_stats()` uses
  `np.bincount` + `cv2.mean`; `dotted()` uses `np.count_nonzero`. Laptop full 15 Hz stereo+depth cycle benchmark
  (`150` cycles, bit-for-bit `max_abs_diff = 0`): no-glare CPU `10.938 -> 2.716 ms/cycle` (**`4.03x`** less CPU;
  `1.10x` single-threaded), indoor-lamp glare CPU `13.485 -> 2.716 ms/cycle` (**`4.96x`** less CPU; `1.33x`
  single-threaded).
- **`real/jetson/belly_flow.py`**: default `--cv-threads 1`; precomputed keyframe rays (`self.key_rays`, `self.key_ok`)
  in `_new_key()`; trig-free `rays_xy` (`< 1e-12` vs `atan2/cos/sin`); closed-form SE(2) step inverse (no
  `np.linalg.inv` / `vstack` per frame); monotonic `dt` / stats clock + backward-jump keyframe renewal guard. Laptop
  real-video benchmark on `belly_20261212_183141_0002.mkv` & `belly_20261212_200535_0002.mkv` (`240` frames each @
  15 fps, exact `rms_xy = 0.000000`, `rms_yaw = 0.0000 deg`, `tr = 239/239` & `234/234`, `nin = 52/52` & `68/68`):
  CPU `10.705 -> 2.429 ms/fr` (**`4.41x`**) and `10.436 -> 2.216 ms/fr` (**`4.71x`**).
- **Not verified yet**: post-optimization `%CPU` and RSS measured live on the physical Jetson Nano ARM64 hardware.
