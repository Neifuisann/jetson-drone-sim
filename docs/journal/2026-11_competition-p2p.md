# Contest course in the sim, point to point (2026-11-21 / 22)

Task, course and scores: [../competition-p2p.md](../competition-p2p.md). Runner `sim/ap/p2p_test.py`,
world `sim/ap/course.py`, model `sim/models/ap_drone3kg`, cases `sim/ap/cases_p2p.txt` (batch 1)
and `sim/ap/cases_p2p_fix.txt` (batch 2). Logs: `logs/p2p/<tag>/` (summary.json, track.csv,
fixes.csv, snapshots of the IR and belly images every 20 s). All runs: 3.0 kg drone, 16 N per
motor, ArduCopter 4.8 SITL + EKF3 (VIO + flow + rangefinder), real OpenVINS (`sim/openvins_fc`
unless stated), 0.5 N gusts, 1 m/s, cruise 2 m, one run per line unless stated.

## Sim bugs found on the way (fixed)

1. **Rotors never spun up** (first T1): the iris rotor joints have 0.004 N m s damping. With the
   speed-loop gain lowered for a 40 ms motor lag (0.0042), the motor could not overcome it at
   any speed. Damping now 0.0001 and the gain = inertia / 40 ms - damping, with the multiplier
   raised by the small static loss.
2. **Ground and trees rendered black in the IR images.** Gazebo treats albedo maps as sRGB, and
   the dark green turf (luminance ~95) came out at ~15 DN; OpenVINS found 0 features on the
   ground. Vegetation is bright at 850 nm anyway: textures are now grey, 110-245.
3. **ArUco anchor loop oscillated** (T1 with VIO fused at 1.3 m): gain 0.5 per fix at 10 Hz
   moves the FC's target fast enough to form an outer loop around its position controller. The
   drone swung with a growing ~4 s period, VIO then lost track, and it hit the ground 7 m from
   the pad. Now gain 0.15 (yaw 0.05), at most 0.05 m and 0.2 deg per fix (0.5 m/s, 2 deg/s).
   T1 after the change: landing 0.11 m with ArUco and without (`dbg_t1a`, `dbg_t1n`).
4. **VIO aligned before the EKF origin was set** (first T4): outdoors OpenVINS initialises on
   the ground at once, and `vio_mavlink` aligned the session to the EKF heading of 77 deg; setting
   the origin then applied the 13 deg declination. Every metre flown went 13 deg sideways (1.4 m
   off at the box, 5-7 m at the end). OpenVINS now starts after the origin is set (aligned at
   92.5 deg in the next runs); the real drone should do the same (set the origin at boot).

## Batch 1 (2026-11-22, `cases_p2p.txt`)

"elements" = building gaps, gates and the tunnel passed inside the pass marks; "est err" = world
estimate vs truth over the flight; "VIO %" = share of the flight with VIO quality >= 50 (fused).

| Case | Elements | Gate dy max m | Min clearance m (at) | Landing m | Est err max / mean m | VIO % | Result |
|---|---|---|---|---|---|---|---|
| t1_aruco_s1 (hover) | - | - | - | 0.05 | 0.19 / 0.03 | 31 | ok |
| t2_aruco_s1 (box hop) | - | - | - | 3.36 | 3.49 / 2.22 | 67 | VIO jump, see below |
| t3_none_s1 (straight 91 m) | - | - | 3.96 | 8.03 | 8.03 / 4.02 | 0 | ok, wrong place |
| t3_aruco_s1 | - | - | 2.51 | 3.64 | 3.78 / 1.57 | 12 | pad marker never seen |
| t4_none_s1 / s2 | 2/2, 1/1 | - | -0.36 (building 2) | - | 2.08 / 0.78, 1.90 / 0.70 | 35, 33 | **crashed** into building 2 |
| t4_aruco_s1 / s2 | 3/3, 1/1 | - | -0.36 (building 4, 2) | - | 1.42 / 0.46, 1.39 / 0.49 | 23, 31 | **crashed** |
| t4_aruco_mid_s1 | 3/3 | - | -0.24 (building 4) | - | 1.54 / 0.55 | 18 | **crashed** (mid markers are past the buildings) |
| t4_both_s1 | 6/6 | 0.05 | 0.45 (gate 2 post) | 0.21 | 0.75 / 0.14 | 13 | ok |
| t4_both_s2 | 6/6 | 0.18 | 0.38 (gate 1 post) | 0.11 | 1.16 / 0.15 | 15 | ok |
| t4_both_wind_s1 (3 m/s + fans 6 m/s) | 6/6 | 0.25 | 0.34 | 0.16 | 0.77 / 0.13 | 12 | ok |
| t4_both_vib_s1 (0.5 m/s2, 0.05 rad/s) | 6/6 | 0.19 | 0.39 | 0.15 | 0.60 / 0.14 | 0 | ok, OpenVINS never usable |
| t4_both_dt15_s1 (15 ms cam-IMU) | 6/6 | 0.13 | 0.39 | 0.13 | 0.86 / 0.13 | 12 | ok |
| t4_both_4kg_s1 | 6/6 | 0.11 | 0.46 | 0.18 | 0.51 / 0.10 | 12 | ok |
| t4_both_v2_s1 (2 m/s) | 4/5 | 0.82 | -0.23 (gate 2 post) | - | 0.49 / 0.10 | 18 | **crashed** into gate 2 |
| t4_both_v2_e2_s1 (2 m/s, 2 ms) | 5/6 | 0.62 | -0.11 (gate 2 post) | 1.22 | 1.43 / 0.40 | 0 | clipped gate 2 |
| t5_both_s1 (round trip) | 11/11 | 0.31 | 0.17 (gate 2 post) | 0.13 | 1.23 / 0.18 | 6 | ok, 283 s |
| t4_down_e8_s1 / s2 (D430 down, 8 ms) | 6/6, 6/6 | 0.11, 0.24 | 0.43, 0.31 | 0.21, 0.17 | 0.72 / 0.11, 1.31 / 0.16 | 5, 14 | ok |
| t4_down_e2_s1 / s2 (down, 2 ms) | 6/6, 6/6 | 0.20, 0.16 | 0.29, 0.40 | 0.15, 0.15 | 0.65 / 0.13, 1.22 / 0.16 | 0, 7 | ok |
| t4_down_e2_v2_s1 (down, 2 ms, 2 m/s) | 4/7 | 0.90 | -0.30 (gate 2 post) | 7.00 | 7.12 / 2.42 | 8 | clipped gate 2, lost |
| t4_down_e2_v2_30fps_s1 | 5/5 | 0.04 | -0.32 (gate 2 post) | 1.90 | 2.04 / 0.58 | 11 | clipped gate 2 |

Debug runs before the batch, same code: `dbg_t4` (forward, `sim/openvins_fc`) 6/6, landing
0.17 m, est err 0.97 / 0.22 m, VIO 12 %; `dbg_t4_p20` (the drone's OpenVINS config
`sim/openvins_fc_bench`, D430 pitched 20 deg down) 6/6, landing 0.16 m, 0.89 / 0.16 m, VIO 20 %.

Where the estimate drifts (`dbg_t4`, max est err per 10 m of x): 0.46 / 0.88 / 0.96 m over the
open 0-30 m, 0.14-0.25 m among the buildings, gates and tunnel (lidar fixes at ~2.5 Hz), 0.40 /
0.65 / 0.51 m over the open 70-100 m. About 4 % of the distance flown without an anchor, which is
the flow sensor's scale error in the sim (1.04 / 0.97, `FLOW_FXSCALER` not calibrated).

What batch 1 showed:

- **Lidar anchors are what gets the drone through.** Without them the estimate was 1.4-2 m off
  by the slalom and every run hit a building. With them: 6/6 in all 11 forward runs at 1 m/s,
  gate offsets 0.05-0.31 m (pass mark 0.6 m), landing 0.11-0.21 m.
- **VIO is fused only 0-20 % of the flight outdoors**, almost all rejected as "sigma":
  `vio_mavlink.py` caps quality at 30 when OpenVINS's position sigma passes 0.3 m, and that
  sigma only grows (global position is unobservable). Indoors on the 12 m square it stayed
  under; on this course it passes after ~15-20 m and the FC flies on flow for the rest. So the
  numbers above are really flow + rangefinder + anchors.
- **VIO comes back with a stale offset** (`t2_aruco_s1`): at 50.9 s VIO jumped ~3.4 m and was
  rejected; at 58.6 s its quality recovered and EKF3 reset its position to VIO's ("initial pos
  NED = 2.4, -0.6"). The world estimate jumped 3.4 m, the ArUco gate (1.5 m) then rejected every
  box-marker fix, and the drone landed 3.4 m from the start pad.
- **2 m/s fails at the gate pair**, forward or down camera: gate 2 is 1.8 m to the side of gate 1
  and 4.7 m on; the S-turn overshoots 0.6-0.9 m into gate 2's post. Path tracking, not the
  estimate (est err mean 0.10 m in `t4_both_v2_s1`).
- **Straight 91 m with markers only at the ends** (T3): 3.6 m (ArUco) / 8 m (none) off at the
  pad; the 0.5 m marker was never in the belly camera's view, so the landing used the
  dead-reckoned position.
- **Downward D430** (side-session request): at 1 m/s no better and no worse than forward (6/6 in
  4 runs, landing 0.15-0.21 m), and VIO was fused even less (0-14 %); at 2 m/s it got lost
  (7 m off with 15 fps, 1.9 m with 30 fps). Daylight render only: the 850 nm flood and the light
  falling off with height are not modelled.
- Wind 3 m/s + 6 m/s fans, 0.5 m/s2 + 0.05 rad/s vibration, a 15 ms camera-IMU offset and the
  4 kg take-off mass changed nothing measurable (single runs, inside the s1/s2 spread). The
  vibration run had VIO at 0 % (OpenVINS never reached quality 50) and flew on flow.

## Batch 2 (2026-11-22, `cases_p2p_fix.txt`)

Changes: `vio_mavlink.Bridge(sigma_rate=0.1, realign_after=1.0)` (`--vio-fix`; new options, off by
default on the drone), ArUco re-lock when >= 8 rejected fixes in 2 s agree within 0.3 m, a search
pattern at 2.5 m when the pad's marker is not in view, and 1 m/s through the gates and tunnel
(`course.SLOW_ZONES`) whatever `--speed` says.

The first try of `realign_after` re-aligned forever: a new session's 1.5 s settling counted as
"unusable" and triggered the next re-align (VIO fused 0 %). Fixed (settling excluded) and rerun.

| Case | Elements | Gate dy max m | Min clearance m (at) | Landing m | Est err max / mean m | VIO % | Result |
|---|---|---|---|---|---|---|---|
| f_t2_aruco_s1 / s2 | - | - | - | 0.11, 0.06 | 0.07 / 0.02, 0.14 / 0.03 | 76, 73 | ok (batch 1: 3.36 m) |
| f_t3_aruco_s1 | 0/3 | 3.61 | **0.11 (tunnel wall)** | 0.22 | 2.88 / 1.22 | 49 | pad found on the 5th search point; the straight line drifted 2.9 m into the tunnel's side |
| f_t3_aruco_novf_s1 (no --vio-fix) | - | - | 2.19 | - | 5.68 / 1.93 | 11 | 18 search points (+-5 m), pad not found |
| f_t4_aruco_s1 (no lidar) | 2/2 | - | -0.36 (building 3) | - | 1.50 / 0.54 | 53 | **crashed**, VIO fused but not enough |
| f_t4_both_s1 / s2 | 6/6, 6/6 | 0.08, 0.08 | 0.41, 0.45 | 0.30, 0.26 | 0.37 / 0.07, 0.86 / 0.16 | 50, 44 | ok |
| f_t4_both_wind_s1 | 5/6 | **2.38** | **-0.30 (gate 1 post)** | 0.12 | 2.40 / 0.37 | 15 | hit gate 1 (batch 1 without --vio-fix: 6/6) |
| f_t4_both_v2_s1 (2 m/s) | 0/1 | - | -0.36 (building 2) | - | 1.43 / 0.50 | 61 | **crashed** in the slalom (37 lidar fixes) |
| f_t4_both_v2_novf_s1 (2 m/s, no --vio-fix) | 6/6 | 0.17 | 0.29 | 0.15 | 1.00 / 0.14 | 18 | ok: the slow zone fixed the gates, 125 s |
| f_t4_down_e2_s1 (down, 2 ms) | 6/6 | 0.20 | 0.35 | 0.30 | 1.08 / 0.15 | 67 | ok |
| f_t4_down_e2_v2_s1 (down, 2 ms, 2 m/s) | 6/6 | 0.39 | 0.12 | 0.21 | 1.47 / 0.26 | 38 | ok, 125 s (batch 1: lost) |
| f_t5_both_s1 | 11/11 | 0.26 | **-0.11 (gate 1 post)** | 0.20 | 2.46 / 0.25 | 66 | touched gate 1 on the way back |

What batch 2 showed:

- **Re-align fixes the stale-offset jump**: T2 0.06-0.11 m (was 3.36 m), est err <= 0.14 m.
- **With `sigma_rate` VIO is used 44-76 % of the flight instead of 0-20 %, and on the long course
  that made it worse**: in the wind run the estimate slid 1.1 m sideways in 3 s between the last
  building and gate 1 while VIO was fused (quality 50-100, 6 m/s fan gusts) and the drone hit gate
  1's post; at 2 m/s it crashed in the slalom; the round trip touched gate 1. Forward-looking VIO
  over this open field is not trustworthy enough to be fused more; flow + rangefinder + anchors
  is the more robust estimate here.
- **Downward D430 with VIO fused passes** at 1 and 2 m/s (6/6 each, one run each), the one place
  where more VIO did not hurt. The 2 m/s run also had the new gate slow zone, so which change
  saved it (batch 1: lost) is not separated.
- **The 1 m/s slow zone fixed 2 m/s at the gates** (6/6, 125 s against 159 s at 1 m/s).
- **Pad search works when the error is under ~3 m** (T3 found the pad on the 5th point); at 5.7 m
  the +-5 m pattern missed it.
- **Without lidar the slalom is still a crash** even with VIO fused 53 %.

## Batch 3 (2026-11-22, `cases_p2p_realign.txt`): re-align only

`vio_mavlink.Bridge(realign_after=1.0)` with the absolute 0.3 m sigma rule kept (`--vio-realign`).

| Case | Elements | Gate dy max m | Min clearance m (at) | Landing m | Est err max / mean m | VIO % | Flight s |
|---|---|---|---|---|---|---|---|
| r_t2_aruco_s1 | - | - | - | 0.14 | 0.10 / 0.03 | 75 | 48 |
| r_t4_both_s1 | 6/6 | 0.34 | 0.22 (gate 2 post) | 0.19 | 0.65 / 0.14 | 0 | 157 |
| r_t4_both_s2 | 6/6 | 0.31 | 0.28 (gate 1 post) | 0.42 | 1.66 / 0.24 | 15 | 160 |
| r_t4_both_wind_s1 (3 m/s + fans) | 6/6 | 0.15 | 0.43 | 0.17 | 0.52 / 0.12 | 9 | 157 |
| r_t4_both_v2_s1 (2 m/s, 1 m/s at gates/tunnel) | 6/6 | 0.14 | 0.36 | 0.17 | 1.30 / 0.20 | 13 | 125 |
| r_t5_both_s1 (round trip) | 11/11 | 0.18 | 0.42 | 0.11 | 1.26 / 0.16 | 5 | 285 |

All six passed with no contact. VIO is used where it is good (the short T2 hop: 75 %, near the
start of every flight) and shut out on the long legs, as before; re-align keeps it from coming
back with a stale offset. This is the combination recommended in the topic doc.

## Summary

- Recommended setup in the sim: lidar + ArUco anchors, `vio_mavlink --realign-after 1`, 1 m/s
  through the gates and tunnel. Over 9 forward T4 runs at 1 m/s with lidar + ArUco and no
  `sigma_rate` (batch 1 s1/s2/wind/vib/dt15/4kg, batch 3 s1/s2/wind): 6/6 elements every time,
  gate offsets 0.05-0.34 m (pass 0.6 m), minimum clearance 0.22-0.46 m, landing 0.11-0.42 m,
  158 +- 2 s from take-off to landed for the 91 m course.
- Without lidar anchors every T4 run hit a building (6 runs, 3 configurations).
- The estimate drifts ~4 % of the distance over open ground (the uncalibrated flow scale);
  calibrating `FLOW_FXSCALER/FYSCALER` is the cheapest gain for the open stretches.

## Downward D430, mono VIO at 30 fps (2026-11-22, single T2 runs)

The user's proposal: D430 looking down, VIO on one IR camera at 30 fps, depth at 30 fps with the
emitter interleaved (VIO frames without dots). Also found: in batches 1-2 the downward D430 sat on
top of the frame (z +0.10 m) and saw the drone's own legs and body in the bottom ~20 % of the image
(features that never move); `p2p_test.py` now mounts it under the frame (z -0.09 m) when it looks
down.

- `dbg_mono30` (first try): OpenVINS never initialised. On the start pad the camera, 0.1 m above
  the white pad, sees almost no features; in a hover static init refuses because the image moves
  more than `init_max_disparity` 4 px ("platform moving too much", 607 times).
- With `init_max_disparity 15` (`dbg_mono30`) or dynamic init (`dbg_mono30_dyn`): it initialises,
  but every VIO pose fails the 5 m/s speed check (VIO fused 0 %): mono OpenVINS diverges at once.
  The flight itself was fine on flow + ArUco (landing 0.16 / 0.15 m).

The user then chose the forward D430 with depth for localisation (docs/competition-p2p.md).

## Batch 4 (2026-11-22, `cases_p2p_vel.txt`): VIO velocity only

`EK3_SRC1_POSXY 0`, `VELXY 6`, Bridge with `sigma_rate 0.1` + `realign_after 1` (`--vio-vel-only`).

| Case | Elements | Gate dy max m | Min clearance m (at) | Landing m | Est err max / mean m | VIO % |
|---|---|---|---|---|---|---|
| v_t4_vel_s1 / s2 | 6/6, 6/6 | 0.19, 0.13 | 0.32, 0.36 | 0.97, 0.09 | 1.50 / 0.31, 0.42 / 0.11 | 46, 44 |
| v_t4_vel_wind_s1 | 6/6 | 0.07 | 0.37 | 0.04 | 0.77 / 0.13 | 45 |
| v_t4_vel_v2_s1 (2 m/s) | 6/6 | 0.50 | **0.00 (gate 1 post)** | 0.11 | 0.67 / 0.12 | 54 |
| v_t5_vel_s1 | 11/11 | 0.25 | **-0.15 (building 4)** | 0.24 | 2.86 / 0.35 | 64 |

VIO is used ~45-65 % of the flight without position jumps, but the runs are not better than
re-align only (batch 3: no contact in 6 runs); two of five touched something. Not adopted.

## Batch 5 (2026-11-22, `cases_p2p_depth.txt`): depth matched to the course, position only

New `--depth-anchor`: every 0.2 s the D430 depth image (212 x 120, every 2nd pixel, <= 6 m, noise
0.0077 Z^2 m added: D4xx 0.08 px disparity at 424 px / 50 mm) is placed in the world with the EKF
pose at the frame and matched to the course's boxes (3D point-to-face ICP, faces culled, x/y
only, directions the points constrain). Correction 30 % per frame, <= 0.1 m. Each depth fix ended
6 cm from the truth (median).

| Case | Elements | Gate dy max m | Min clearance m (at) | Landing m | Est err max / mean m |
|---|---|---|---|---|---|
| dbg_depth_both (depth + lidar + ArUco) | 6/6 | 0.11 | 0.47 | 0.13 | 0.57 / 0.11 |
| dp_t4_all_s2 / s3 | 6/6, 6/6 | 0.12, 0.18 | 0.45, 0.38 | 0.16, 0.02 | 0.55 / 0.14, 0.34 / 0.10 |
| dp_t4_all_wind_s1 | 6/6 | 0.24 | 0.34 | 0.16 | 0.74 / 0.14 |
| dp_t4_all_v2_s1 | 6/6 | 0.13 | 0.47 | 0.14 | 1.08 / 0.14 |
| dp_t5_all_s1 | 3/3 | - | **-0.30 (gate 1 post)** | - | stuck at gate 1 |
| dbg_depth_only (depth + ArUco, no lidar) | 6/6 | 0.07 | 0.38 | 0.28 | 2.38 / 0.49 |
| dp_t4_depth_s2 / s3 | 6/6, 6/6 | 0.14, 0.22 | 0.42, 0.35 | 0.18, 0.10 | 1.32 / 0.35, 1.59 / 0.30 |
| dp_t4_depth_wind_s1 | 6/6 | 0.12 | 0.47 | 0.18 | 1.62 / 0.41 |
| dp_t4_depth_v2_s1 | 5/6 | 0.04 | **-0.14 (tunnel wall)** | 0.15 | 3.27 / 0.75 |
| dp_t5_depth_s1 | 11/11 | 0.43 | 0.16 | 0.14 | 1.66 / 0.37 |

- Depth without the lidar got through the slalom for the first time (5 of 6 runs clean); no
  no-lidar setup had before.
- `dp_t5_all_s1` hit gate 1: the drone was really yawed -5 deg against the world estimate, the depth
  points 3-5 m ahead were placed 0.3-0.4 m sideways, and position-only matching "corrected" the
  estimate 0.5-1 m the wrong way. Next: the matchers solve heading too, when the points separate a
  turn from a shift (batch 6).

## Batch 6 (2026-11-22, `cases_p2p_depth2.txt`): matching corrects heading too

`solve_xy_yaw`: the lidar and depth matchers solve (dx, dy, dyaw about the sensor) when the points
separate a turn from a shift (weakest / strongest information >= 0.012: a lone building corner
3-6 m away is 0.007, the gate frame from 2-5 m 0.014-0.053), else x/y only as before. Heading
correction 20 % per scan / frame, at most 0.3 deg. All runs with `--vio-realign`. Unit tests: a
0.36 m shift comes back exactly with 0 deg; a 4 deg turn seen between two buildings comes back as
-4.00 deg.

| Case | Elements | Gate dy max m | Min clearance m (at) | Landing m | Est err max / mean m | Flight s |
|---|---|---|---|---|---|---|
| y_t4_all_s1 / s2 / s3 (depth + lidar + ArUco) | 6/6 x3 | 0.09, 0.15, 0.12 | 0.46, 0.44, 0.46 | 0.01, 0.13, 0.10 | 4.15* / 0.19, 0.58 / 0.13, 0.49 / 0.10 | 162, 159, 157 |
| y_t4_all_wind_s1 | 6/6 | 0.14 | 0.45 | 0.18 | 0.50 / 0.11 | 157 |
| y_t4_all_v2_s1 (2 m/s) | 6/6 | 0.09 | 0.45 | 0.18 | 0.95 / 0.14 | 125 |
| y_t5_all_s1 | 11/11 | 0.15 | 0.40 | 0.12 | 1.13 / 0.14 | 281 |
| y_t4_depth_s1 / s2 / s3 (depth + ArUco, no lidar) | 6/6 x3 | 0.08, 0.10, 0.15 | 0.38, 0.50, 0.44 | 0.13, 0.13, 0.97 | 2.68 / 0.47, 1.95 / 0.50, 1.45 / 0.35 | 166, 165, 157 |
| y_t4_depth_wind_s1 | 6/6 | 0.17 | 0.42 | 0.07 | 1.99 / 0.48 | 166 |
| y_t4_depth_v2_s1 | 6/6 | 0.07 | 0.51 | 0.19 | 1.03 / 0.30 | 125 |
| y_t5_depth_s1 | 11/11 | 0.29 | 0.28 | 0.19 | 1.91 / 0.35 | 285 |
| y_t4_lidar_s1 / s2 (lidar + ArUco, no depth) | 6/6 x2 | 0.08, 0.04 | 0.42, 0.46 | 0.15, 0.19 | 0.54 / 0.12, 0.58 / 0.13 | 158, 157 |

All 14 passed, none touched anything (closest 0.28 m; batch 3 without heading: 0.22-0.43 m).
Heading error during the flight (true yaw vs the target, at the lidar / depth fixes): depth +
lidar 0.23 deg mean / 1.3 deg max (`y_t4_all_s1`), lidar without heading correction 0.79 / 2.1 deg
(`r_t4_both_s1`).

\* `y_t4_all_s1`: a VIO divergence over the box (quality -1 for 0.3 s), then one sample at quality
58 while the re-align timer was still waiting (the session was < 1.5 s old); EKF3 switched to
ExtNav and reset its velocity to VIO's (-1.2, 1.5) m/s, and the drone flew 5 m off in 3 s while
the estimate stayed over the box. ArUco and depth fixes recovered it. `vio_mavlink` now re-aligns
at the very next pose after a divergence (`force_realign`), batch 7.

## Batch 7 (2026-11-22, `cases_p2p_y2.txt`): re-align at once after a divergence

| Case | Elements | Gate dy max m | Min clearance m | Landing m | Est err max / mean m | Forced re-aligns |
|---|---|---|---|---|---|---|
| y2_t4_all_s1 | 6/6 | 0.12 | 0.45 | 0.12 | 0.47 / 0.11 (batch 6: 4.15) | 1 |
| y2_t4_all_s2 | 6/6 | 0.09 | 0.49 | 0.20 | 0.61 / 0.12 | 10 |
| y2_t4_depth_s1 | 6/6 | 0.14 | 0.34 | 0.22 | 1.37 / 0.36 | 0 |
| y2_t5_all_s1 | 11/11 | 0.11 | 0.47 | 0.10 | 1.07 / 0.14 | 3 |

## Summary after batch 7

- Best setup: forward D430 depth + lidar matched to the course (heading included), ArUco on the
  pads, `vio_mavlink --realign-after 1` (with the forced re-align). 10 runs (T4 x3 seeds, wind,
  2 m/s, T5, and batch 7): all passed, gate offsets <= 0.15 m, closest approach 0.40-0.49 m,
  landing 0.01-0.20 m, estimate error mean 0.10-0.19 m.
- Depth instead of the lidar (no lidar): 7 runs, all passed, closest 0.28-0.51 m, landing
  0.07-0.97 m, estimate error mean 0.30-0.50 m. The lidar alone with heading: 2 runs, closest
  0.42-0.46 m.
- Without depth or lidar matching every T4 run hit a building (6 runs).

## Batch 8 (2026-11-22, `cases_p2p_fast.txt`): the contest pace, 3 deliveries in under 5 min

Goal: the contest's timed round, 3 x (pick up at the start, course, put down on the pad, back),
in under 300 s at 3 m/s. A round trip is ~228 m (111 m each way + the box hop), so the average has
to be ~2.3 m/s including every hover. New `--fast` mode and task `t6` (docstring of
`sim/ap/p2p_test.py`). All runs: depth + lidar + ArUco anchors, `--vio-realign`, no wind unless
stated, 3 kg.

What `--fast` is, in the order it was needed:

| Change | Why (run) |
|---|---|
| Path: every corner an arc (`course.fast_wps`, R 2.7 m in the slalom, lines at y 9.3 +- 4.2 m so each arc ends at the building faces); speed profile from `--speed`, `--speed-open` on the open fields, v^2/r <= `--a-lat`, `--acc` 2 m/s^2 | the square slalom stops at 6 corners; one way is 37-39 s nominal at 3 m/s instead of ~80 s |
| Position + velocity + acceleration sent to the FC at 20 Hz; WP_ACC a-lat + 1.5, PSC_JERK_NE 12 | velocity alone lags in every arc |
| No 0.3x / stop steps when the drone is behind, no depth freeze (counted only) | 8a: each step was an acceleration spike; the FC, at its 30 deg lean limit, overshot 2.5 m into building 2 (both runs) |
| Acceleration taken 0.25 s ahead on the path (`--ff-lead`) | 8b: the FC's actual acceleration trails its command by 0.26 s (log: A vs TA); 0.4-0.6 m wide out of every turn, both runs touched gate 2's post. With the lead: velocity error rms 0.59 -> 0.33 m/s |
| `PLND_ENABLED 0` | SITL's gazebo-iris defaults have precision landing on: LAND hovered 7 s in "PrecLand: Failsafe Measures" and drifted 1 m. The real FC has it off |
| ArUco snap: 5 fixes of one marker in 1 s that agree within 0.1 m and say > 0.25 m off -> move the estimate there at once | 8c: the 20 m open leg to the pad at 3 m/s drifts 1.3 m on flow; the 0.05 m/fix correction had not removed it by touchdown (landing 1.5-1.7 m off) |
| One straight line through both gate centres (21 deg to the gate planes; nominal post clearance 0.52 m instead of 0.59 m) | 8d: the S-bend between the gates was tracked 0.3-0.5 m wide; return leg 1 came within 0.015-0.03 m of gate 1's post |
| Pick-up / put-down hovers end only when the estimate has been within 0.15 m for 1 s (max hover + 5 s) | holds were 0.24-0.72 m off the spot at 3 s |
| Bend from gate 2 to the tunnel 3.5 m past gate 2, r 3 m (was 2.0 m, r 5) | 8f: the bend ended 0.2 m from gate 2; on every return the drone crossed it still swinging, 0.14-0.16 m from the post |
| ArUco corrections only when calm (EKF speed < 1 m/s, tilt < 15 deg) | 8g s2: a snap and per-fix corrections while braking from 4 m/s at 20-26 deg pitch; the drone swung +-1.5 m round the pad for 13 s |
| Path end: no acceleration feed-forward once the carrot is at the end; along-path part over +-0.25 m, clipped to `--acc` | 8i: a one-sample difference of the last 5 cm of the profile commanded -4 m/s^2 with the drone at rest (GUIP aX 4.0): the FC held 0.5-0.7 m short of every path end, and the last 5 m hop waited 32 s (8c-8i all had it) |
| Pick / put-down hovers wait for their marker before going down: pad at 2.0 m, box at 1.3 m, until 3 calm fixes in 1.5 s; pad unseen -> 2.6 m and the landing's search pattern after 3 s | 8j s2: at 1.0 m the belly camera sees +-0.6 m along x, the estimate was 0.9 m off, the marker never came into view, the drone left the pad 1.1 m off and hit gate 2's post on the way back; 8k s3: at 2.1 m (+-1.1 m) and 1.0 m off the marker sat at the frame edge for 10 s |

Tried and dropped: `--turn-back` (turn 180 deg over the pad so the D430 faces the way back). During
the 60 deg/s turn the flow read +-2 rad/s of garbage (it measures translation; the turning ground
image is not one) and OpenVINS diverged; the EKF velocity was ~1 m/s wrong for 2-3 s, the drone
drifted 2 m off the pad with the estimate still on it, and 2 m is outside what the lidar / depth
matcher accepts (gate 0.7 / 1.0 m): 8e, 3 runs, 26/31, 5/7 (hit building 4), 23/26 (hit the
tunnel wall). Turning in an arc while flying gives the same yaw rate, so the heading stays +x.

`EK3_FLOW_MAX` (default 2.5 rad/s): at 3 m/s and 2 m the raw flow (rotation included) was above
2.5 rad/s in 8 % of the straight and 24 % of the slalom samples, which EKF3 drops. 4.0 (top of its
range) in every run from 8d on; no A/B with the same seed that shows a difference
(f_t4_v3_lead_s1 / _fm4_s1: closest 0.37 / 0.40 m, est err mean 0.35 / 0.29 m).

| Run | Setup | Elements | Closest m (at) | Gate dy max m | Landing m | Flight s |
|---|---|---|---|---|---|---|
| f_t4_v3_s1, f_t4_v3o4_s1 (8a) | T4, a-lat 3, lag stops on | 2/2, 4/4 | -0.36, -0.31 (building 2) | - | - | crashed |
| f_t4_v3_al2_s1, _al25_s1 (8b) | T4, a-lat 2 / 2.5 | 6/6, 5/6 | -0.33, -0.11 (gate 2 post) | 0.09, 0.61 | 1.39, 1.10 | 96, 81 |
| f_t4_v3_lead_s1, _fm4_s1 (8c) | T4 + 0.25 s lead | 6/6, 6/6 | 0.37, 0.40 | 0.16, 0.15 | 1.68, 1.51 | 77, 77 |
| f_t4_v3o5_al3_s1 (8d) | T4, 5 m/s open, a-lat 3 | 6/6 | 0.34 | 0.17 | 0.23 | 65 |
| f6_v3o4_s1 / s2 (8d) | T6, 4 m/s open, S-bend gates | 31/31, 31/31 | 0.03, 0.015 (gate 1 post, return) | 0.56, 0.56 | 0.12, 0.16 | 272, 266 |
| f6tb_* (8e) | + `--turn-back` | 26/31, 5/7, 23/26 | -0.24, -0.36, -0.36 | 2.8, 3.3, 1.5 | 0.13, -, - | 289, crashed, crashed |
| f6c_v3o4_s1 / s2, f6c_v3o5_al3_s1 (8f) | straight gate line, precise holds | 31/31 x3 | 0.16, 0.14, 0.14 (gate 2 post, return) | 0.41, 0.44, 0.43 | 0.13, 0.18, 0.16 | 283, 280, 265 |
| f6d_v3o4_s1 / s2, f6d_v3o4g25_s1 (8g) | bend 3.5 m past gate 2; g25: 2.5 m/s between the gates | 31/31 x3 | 0.14, 0.25, 0.20 | 0.33, 0.22, 0.25 | 0.12, 0.07, 0.14 | 283, 298, 285 |
| f6e_s1 / s2 / s3, f6e_wind_s1 (8h) | ArUco only when calm; wind 3 m/s + fans | 31/31 x4 | 0.14, 0.10, 0.29, 0.09 | 0.33, 0.38, 0.23, 0.48 | 0.22, 0.13, 0.16, 0.25 | 280, 278, 284, 286 |
| f6f_cal_s1 / s2, _cal_wind_s1, _cal_v35o5_s1 (8i) | calibrated flow (`--flow-scale 1 1`); v35o5: 3.5 m/s, 5 open, a-lat 3 | 31/31 x4 | 0.22, 0.19, 0.25, 0.18 | 0.26, 0.28, 0.22, 0.39 | 0.03, 0.10, 0.17, 0.07 | 286, 286, 278, 283* |
| f6g_s1 / s2, _cal_s1, _cal_v35o5_s1 (8j) | path-end fix | 31/31, **5/7**, 31/31, 31/31 | 0.13, **-0.12 (gate 2 post)**, 0.26, 0.18 | 0.33, 0.61, 0.28, 0.39 | 0.29, -, 0.15, 0.12 | 285, crashed, 274, 258 |
| f6h_s1 / s2 / s3, _cal_v35o5_s2 (8k) | hovers wait for the marker | 31/31 x4 | 0.19, 0.21, 0.26, 0.20 | 0.28, 0.22, 0.20, 0.32 | 0.15, 0.28, 0.18, 0.10 | 278, 279, 286, 251 |
| f6i_s3 / s4, _wind_s2, _cal_v35o5_s3 (8l) | + 2.6 m and search while the pad marker is unseen | 31/31 x4 | 0.21, 0.15, 0.27, 0.18 | 0.26, 0.32, 0.29, 0.30 | 0.18, 0.24, 0.16, 0.10 | 286, 283, 276, 249 |

\* the last 5 m hop waited 32 s for the path-end bug; 251 s once fixed (8j-8l: 258, 251, 249 s).

Pick-up / put-down hovers in 8k-8l: 47 of 48 ended 0.03-0.17 m from the spot (truth, last second
before leaving); the other, 8k s3's third put-down (0.79 m after a 10 s time-out, marker at the
frame edge), is what 8l fixed.
The remaining weak spot from 8f on is gate 2 on the return legs (closest 0.14-0.30 m, dy up to
-0.43 m): the estimate is 0.3-0.6 m off there, almost all along x (the 20 m open leg from the pad
on flow, scale errors 1.04 / 0.97 in the sim; the tunnel corrects only y), and on the diagonal gate
line an x error of 0.5 m becomes ~0.2 m sideways. Going out the D430 sees the gates ahead and the
error at gate 2 is 0.02-0.19 m.

## Summary after batch 8

- **3 deliveries in 276-286 s** with the recommended setup (`--task t6 --fast --speed 3
  --speed-open 4 --a-lat 2.5 --flow-max 4`, depth + lidar + ArUco, `--vio-realign`): 6 runs in
  8k-8l (seeds 1-4, one with 3 m/s wind + 6 m/s fans), every gate, gap and tunnel pass clean,
  closest approach 0.15-0.27 m (always gate 2's post on a return leg), gate offset <= 0.32 m (pass
  mark 0.6 m), landing 0.15-0.28 m, pick-up / put-down 0.04-0.17 m from the spot (one 0.79 m in 8k,
  fixed in 8l). Batch 7 at 1 m/s:
  one round trip in 281 s.
- **With the flow scale calibrated** (sim: scale error 1.04 / 0.97 -> 1 / 1): 3.5 m/s, 5 m/s on the
  open fields, a-lat 3 m/s^2: 249-258 s in 3 runs, closest 0.18-0.20 m, estimate error mean
  0.11-0.12 m (uncalibrated 0.20-0.25 m), landing 0.10-0.12 m.
- Where the time goes (f6i_s4, 283 s): 6 course legs of 37.2 s each (223 s), 6 hovers of 4.7-7.1 s
  (36 s), take-off + start hover + box hop 11 s, last hop + landing 13 s.
- Weak spot: gate 2 on the way back. The estimate is 0.3-0.8 m off along x there (20 m of open
  field on flow before the tunnel, which corrects only y), and the gate line is diagonal (21 deg),
  so 0.5 m along x is 0.2 m sideways. Calibrating the flow scale halves it.

## Batch 9: is VIO worth it? (2026-11-22/23, `cases_p2p_novio.txt`, `cases_p2p_novio_ekf.txt`)

Question (user): the D430 makes depth in its own ASIC; is VIO worth a Nano core, most of the
USB 2 bandwidth and a projector kept off for clean IR? Recommended T6 setup (`--fast --speed 3
--speed-open 4 --a-lat 2.5 --flow-max 4 --anchors both --depth-anchor`), seeds 1-8 + 3 m/s wind
with fans seeds 1-2, three ways. New option `p2p_test.py --no-vio`: OpenVINS not started, EKF on
flow + rangefinder (`EK3_SRC1_POSXY 0`, `VELXY 5`, `SRC_OPTIONS 0`, as `run_test.py --no-vio`).
Out: `logs/p2p_novio/`.

| Set | Runs | Clean (31/31, no contact) | Contact / crash | Closest m | Gate offset max m | Estimate error mean m |
|---|---|---|---|---|---|---|
| vio_*: with VIO (`--vio-realign`) | 10 | **10** | 0 | 0.12-0.28 | 0.18-0.37 | 0.19-0.21 |
| nv_*: `--no-vio` | 10 | 5 | 5 (s3 fell on return 1, s5/s6/wind_s1 touched gate 1, s7 stuck after gate 2) | -0.36 to 0.19 | 0.28-1.42 | 0.19-0.89 |
| nvk_*: `--no-vio` but the VIO runs' EKF sources (`POSXY 6`, `VELXY 6`, `SRC_OPTIONS 3`) | 10 | 5 | 5 (s4/s5/wind_s2 gate 2, s7 gate 1, s8 fell at building 3) | -0.36 to 0.19 | 0.29-1.36 | 0.19-0.36 |

- **Removing VIO doubles the failures** (0/10 vs 5/10 and 5/10), and the control shows it is the
  VIO data, not the EKF source set.
- Yet VIO is fused (quality >= 50, `VISO_QUAL_MIN`; ArduPilot gates position and velocity on it)
  only 2-5 % of each flight, all in the first ~10 s after take-off (to_box, pick1, start of
  course1); after that the absolute 0.3 m sigma rule rejects it to the end.
- Everything else is the same in all three sets: tracking error 0.24 m mean, ArUco snaps 5-9,
  lidar matches ~900, depth matches ~540 of ~710 frames, EKF flags 0x16f (relative) for the rest
  of the flight, sim speed ~0.5x real time. The no-VIO failures are bigger estimate errors on
  single return legs at the gates (0.85, 1.22, 1.63 m sideways vs <= 0.5 m with VIO).
- Not explained yet: how 10 s of VIO at take-off makes the next 270 s better. Suspects: the EKF's
  IMU bias / velocity states settling with VIO at take-off, or something in the early anchor
  init.

### Batch 9c: VIO for the first 30 s only (2026-11-23, `cases_p2p_viocut.txt`)

New `p2p_test.py --vio-cut 30`: poses stop reaching the FC 30 s after take-off; OpenVINS keeps
running (same CPU load). 30 s, not 15, because batch 9's vio_* runs fused VIO at 13-24 s after
take-off. Same seeds and setup as batch 9.

| Set | Runs | Clean | Touched | Crashed | Closest m |
|---|---|---|---|---|---|
| VIO all flight (vio_*, batch 9) | 10 | 10 | 0 | 0 | 0.12-0.28 |
| **VIO first 30 s (vc30_*)** | 10 | 7 | 2 (s2 -0.01 m, wind_s2 -0.04 m, gate 2 post) | 1 (wind_s1) | -0.36 to 0.26 |
| no VIO (nv_* + nvk_*, batch 9) | 20 | 10 | 6 | 4 | -0.36 to 0.19 |

- The take-off window explains part of the gap, not all: in between both other sets, and the two
  touches are 1-4 cm scrapes.
- vc30_wind_s1 crashed from VIO itself: 19 s after take-off, at the start of course 1 in the fan
  gusts, VIO sent a bad pose with quality 83, the EKF took it and the estimate went 5.7 m off in
  5 s; it hit the tunnel wall at 85 s. vio_wind_s1 (same seed, same first 30 s) was clean in batch 9,
  so a seed does not repeat: Gazebo + SITL + OpenVINS timing differs run to run. Read 10-run sets as
  +-2 failures.
- vc30_s3 first failed to start (SITL TCP reset at 28 s, infrastructure) and was rerun alone: clean, 0.26 m.
- Conclusion for the drone: keep VIO running all flight with the current rules
  (`--vio-realign`, absolute 0.3 m sigma). Removing it costs ~5 failures in 10; no cheaper subset
  (take-off only) matched it.
- Not modelled: the projector-on depth a drone without VIO could use (the sim's depth has no
  blank-wall holes either way), so the no-VIO side gets no credit for better depth.

## Batch 10: D430 tilted 12 deg, and the straight return (2026-11-29, `cases_p2p_tilt.txt`)

Question (user, via the T810 layout): the build tilts the D430 12 deg nose-down to keep the props
out of its image (docs/drone-layout.md "D430 tilt"); the sim's 10/10 had it level. Batch 9's vio_*
T6 setup, seeds 1-8 + wind/fans seeds 1-2, level (lv_*, a fresh control: batch 9's logs are gone
and the code changed since) and `--cam-pitch 12` (t12_*). Camera kept at the sim's spot (0.14 m
ahead, 0.10 m up). Out: `logs/p2p_tilt/`, 20 runs at --parallel 3 in 41 min.

| Set | Runs | Clean T6 | return1 drift > 2 m | Course 1 error mean / max m | Course 1 closest m (min / mean) | Depth matches in course 1 |
|---|---|---|---|---|---|---|
| lv_* level | 10 | 3 (s5, s7, wind_s2) | 7 (3.3-4.7 m) | 0.20 / 0.92 +- 0.09 | 0.33 / 0.41 | 95-98 |
| t12_* 12 deg down | 10 | 1 (s4) | 9 (3.0-5.0 m) | 0.21 / 0.96 +- 0.15 | 0.32 / 0.40 | 88-99 |

- **The straight return is the problem, not the camera.** Every failure: return1 (pad -> box,
  open field, flow only) ends 3-5 m off; at pick2 the box marker is not found from there, so
  no snap; course2 starts ~4 m off and hits building 1 (-0.36 m). Passing runs drifted 1.1-1.5 m
  on return1 and snapped at pick2 (error 0.1 m after).
- Batch 8/9's 10/10 flew back through the course (before 2026-11-24), where lidar and depth
  matching kept the estimate within 0.5 m. No T6 batch had flown the straight return before this.
- Tilt: course 1 is the same both ways (all 20 runs flew it). 1 vs 3 clean is the return1 chain
  in both and inside the +-2 spread of 10-run sets (batch 9c). VIO fused 7-12 % of each flight in
  both (sigma rule rejects it after take-off, as batch 9).
- Next: the mission needs a recovery for the box after the straight leg (search pattern at the
  box as T3 has at the pad, or snap from the pad's marker on the way out + a building in lidar
  range on the way back).
