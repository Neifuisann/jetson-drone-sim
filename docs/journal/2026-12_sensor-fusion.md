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
timing 22.5 deg; full table and the procedure in docs/kakute-h7.md "ESCs: Bluejay". Times: ArduCopter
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