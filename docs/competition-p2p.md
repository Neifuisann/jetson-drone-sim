# Competition point-to-point task in the sim (UAV 2026, Bảng C)

How well can the ArduPilot drone (Jetson + D430 + MTF-01P + YDLIDAR S2 Pro) fly the course of the
2026 HCMC UAV contest on its own, with ArUco markers at known positions as anchors? This doc is the
task definition; results go in the "Results" section and the dated runs in
`journal/2026-11_competition-p2p.md`. The sim is the closed loop of [sim-ap.md](sim-ap.md)
(ArduCopter 4.8 SITL + EKF3, real OpenVINS on rendered IR images, flow from rendered floor images),
with the airframe, sensors and world changed for this task.

## What the rules ask (Thể lệ, Chương III, Điều 7-9)

- Each final round: deliver 3 boxes (0.25 / 0.5 / 1 kg, 150 x 120 x 100 mm, ArUco on the box).
  Per box: scan the box's ArUco at the start zone, pick it up, fly the corridor through the
  **high-rise buildings**, the **two control gates** and the **tunnel**, find the delivery pad by
  its ArUco, put the box down (no free drop), fly back to the start. Fastest complete run wins.
- Field elements (page 10-11): start / pick-up zone 5 x 3 m with an "H" circle of radius 1 m;
  delivery pads 5 x 3 m, circle radius 1 m; buildings >= 4 m tall, 4 in a row, 3 m apart; gates
  2 m wide x 2 m tall, bottom edge 1 m above the ground, the two gates not in line; tunnel
  3 x 3 x 3 m. Gates and tunnel may have simulated weather (fans, spray). Height limit 50 m.
- Drone: take-off mass <= 4 kg with the box, <= 800 mm including prop guards, electric.
  Autonomous control is allowed if the pilot can take over or stop it.
- The real layout and dimensions are published before the final. Until then the sim uses the
  page-10 drawing (below).

This doc covers **moving point to point only**: no gripper, no box mass (one case adds the 1 kg as
fixed mass to see the heavier drone).

## Sim course (from the page-10 drawing, ~10 px per metre)

The drawing's own legend sizes (pads 5 x 3 m, buildings 3 m apart, tunnel 3 m) match a scale of
about 10 px/m, which makes the corridor ~24 m wide and ~99 m long. World frame: origin at the start
pad's H, +x down the corridor (start -> delivery pads), +y to the left of that direction, z up.
The drone takes off facing +x and keeps that heading.

| Element | Centre (x, y) m | Size | ArUco (DICT_4X4_50) |
|---|---|---|---|
| Start pad (H circle) | (0, 0) | 5 x 3 m pad | id 0, 0.50 m, on the ground |
| Box to "pick up" | (0, 5.4) | 0.15 x 0.12 x 0.10 m | id 2, 0.10 m, on its top |
| Buildings 1-4 | (26.4, 9.3), (32.0, 9.3), (37.7, 9.3), (43.1, 9.3) | 3 x 3 x 6 m, gaps 2.6 m | none |
| Gate 1 | (52.6, 9.6) | opening 2 x 2 m, 1-3 m above ground, plane facing x | none (optional id 20) |
| Gate 2 | (57.3, 7.8) | same, 1.8 m to the side of gate 1 | none (optional id 21) |
| Tunnel | (67.3, 8.7), axis along x | 3 x 3 x 3 m inside | none (optional id 22 at the entrance) |
| Delivery pad (target) | (90.6, 4.4) | 5 x 3 m | id 10, 0.50 m |
| Other pads | (90.3, 12.8), (95.0, -0.8), (95.0, 8.0), (95.0, 17.8) | 5 x 3 m | ids 11-14 |

Every marker's position and heading are "measured" (given to the drone exactly). The surface is
artificial turf (outdoor field), with grass and trees outside the corridor, open sky, sun.

## The drone in the sim

| Part | Real | Sim |
|---|---|---|
| Mass | 3.0 kg (user, 2026-11-21) | 3.0 kg; 4.0 kg for the "with 1 kg box" case |
| Motors / props / battery | XRotor 3115 900KV, 10" props, 4S 6200 mAh | max 16.0 N per motor (from the real hover throttle 0.41-0.45 at 2.8 kg, [sim.md](sim.md)), thrust ~ speed^2, hover at ~46 % thrust (58 % at 4 kg) |
| Frame | 30 cm motor square | motors at (+-0.15, +-0.15) m, inertia 0.0126 / 0.0163 / 0.0271 kg m^2 (estimate scaled from 2.8 kg) |
| FC | MicoAir743v2, ArduCopter 4.8 + flow averaging patch | same SITL build and param files as sim-ap.md |
| VIO | OpenVINS on the Jetson, D430 IR pair, 424x240, 15 Hz | same, 80 ms pose lag to the FC |
| Flow + height | MTF-01P, 100 Hz, ToF 0.02-8 m | same model (`mtf01_sim.py`) |
| Depth | D430 depth, 424x240, 15 Hz | Gazebo depth camera, 15 Hz, 0.3-10 m; nearest obstacle ahead |
| Lidar | YDLIDAR S2 Pro, 6 Hz, ~330 points/turn, 2D, horizontal | 360 beams, 6 Hz, 0.1-8 m, 2 cm noise, rotation skew (a point's time = its angle / 360 x 167 ms) |
| Belly camera (ArUco) | 1280x720 @ 30, downward | 640x360 @ 15 Hz, 90 deg horizontal, downward; detection with OpenCV ArUco, result 60 ms late |

Disturbances and time errors, each on or off per run:

- **Wind**: mean wind of `--wind` m/s plus random gusts (0.5 N 1-sigma, 1.5 s correlation) and
  body drag 0.03 N/(m/s)^2 against the air (frontal area ~0.05 m^2, Cd ~1). **Fans** at the gates
  and the tunnel add 6 m/s of cross-wind inside their zone (`--fans`).
- **Vibration**: what the FC's filters leave on the IMU the Jetson gets, `--vib-acc` m/s^2 and
  `--vib-gyr` rad/s (the PX4 drone's logs: ~0.5 m/s^2 in 10-40 Hz after filtering).
- **Time offsets**: camera-IMU offset `--imu-delay` s (OpenVINS estimates it online), VIO lag to
  the FC (80 ms, `VISO_DELAY_MS` set to match), lidar skew over the 167 ms turn, ArUco result
  latency 60 ms (the fix is applied at the image's time, from a pose history).

## How the drone navigates

1. **The FC flies on its EKF**: VIO position + flow velocity + rangefinder height, as in
   [vio-flow-fusion.md](vio-flow-fusion.md). Its frame starts where the drone booted and drifts.
2. **The mission node holds a world <- EKF transform** (x, y, yaw). Targets are in world
   coordinates (the table above) and sent to the FC in EKF coordinates through that transform.
   Nothing is injected into the EKF, so a correction never makes the FC jump; it only moves the
   target.
3. **ArUco anchors** correct the transform. A detection gives the camera's pose from the marker
   (solvePnP on the four corners), hence the drone's world pose, at the image's time; the EKF pose
   at that time comes from a 4 s history. The transform moves 15 % of the way per fix (heading
   5 %), at most 0.05 m and 0.2 deg per fix (0.5 m/s, 2 deg/s at 10 Hz): the correction moves the
   FC's target, so a faster one becomes an outer loop around the FC's position controller (gain
   0.5 made the drone swing until it crashed). A fix more than 1.5 m off is rejected (3.5 m for
   the first fix of each marker); 8 rejected fixes within 2 s that agree within 0.3 m re-lock the
   transform onto them (the estimate jumped, not the marker). At boot the transform comes from
   where the team put the drone (start H, facing +x, within 5 cm / 2 deg); the start marker
   refines it at 2 m.
4. **Lidar anchors**: each 6 Hz scan is placed in the world point by point with the EKF pose at
   that point's time (de-skew over the 167 ms turn) and matched (point-to-line ICP, 2D) against
   the known outlines of the buildings, gate posts and tunnel walls, back faces culled so a point
   cannot snap to the far side of a 0.1 m wall. Correction 30 % per scan, at most 0.1 m.
5. **Depth anchors** (`--depth-anchor`): every 0.2 s the D430 depth image (<= 6 m, D4xx noise
   0.0077 Z^2 m) is placed in the world and matched to the course's boxes in 3D (posts, both gate
   bars, tunnel walls and roof, building faces). Where it beats the lidar: it sees the gate's whole
   frame, not two thin posts in one plane. Correction 30 % per frame, at most 0.1 m.
   Both matchers correct only the directions the points constrain (in the tunnel: sideways only)
   and **the heading too** when the points tell a turn from a shift (`solve_xy_yaw`; a gate frame
   from 2-5 m does, a lone building corner does not), 20 % per update, at most 0.3 deg. Position
   only was not enough: a 5 deg heading error placed the depth points 0.3-0.4 m sideways and the
   "correction" steered the drone into a gate post.
6. **VIO re-align** (`vio_mavlink.py --realign-after 1`, new, off by default on the drone): once
   VIO has been unusable for 1 s, its next session is aligned to the EKF; after a divergence
   (quality -1) at once. Without it VIO came back with a stale offset or a bad velocity and the
   EKF jumped to it (3.4 m; 5 m in 3 s).
7. **Path**: a polyline through the course (below), flown by streaming position + velocity
   targets (GUIDED, `SET_POSITION_TARGET_LOCAL_NED`) at `--speed` m/s, slowing for corners and to
   1 m/s through the gate pair and the tunnel (`course.SLOW_ZONES`); the carrot slows when the
   drone is more than 0.6 m behind and stops at 1 m.
8. **Landing**: over the pad's world position, descend to 1.2 m while its marker refines the
   target, LAND when within 0.15 m with >= 3 fixes in 1.5 s (or after 12 s). If the marker is not
   seen for 3 s: search at 2.5 m (the belly camera sees ~5 x 2.8 m) on a +-2.5 m then +-5 m pattern.
9. **Safety**: depth straight ahead closer than 0.6 m freezes the path (never triggered); Gazebo
   has the real collision geometry, so a crash is a crash.

Cruise height 2.0 m (gate openings span 1-3 m, tunnel 0-3 m).

## Task series

| Task | Route | What it shows |
|---|---|---|
| T1 hover | take off at start, hold 20 s, land on the start pad | baseline hold, landing on a marker |
| T2 pick-up hop | start -> box (hover 1.5 m over it, 3 s) -> back to start, land | short hops, small marker |
| T3 straight | start -> box -> delivery pad (open field, 91 m), land | drift over distance with markers only at the ends |
| T4 full course | start -> box -> building slalom -> gate 1 -> gate 2 -> tunnel -> delivery pad, land | the contest run, one way |
| T5 round trip | T4, then straight back to the start pad, land (`--return-course`: back through the course, as every run before 2026-11-24) | a full delivery cycle (x3 in the contest) |
| T6 contest round | 3 x (pick-up hover over the box, course, put-down hover over the pad, back), land on the start H | the timed round; target < 300 s |

The way back is a straight line pad -> start (T6: pad -> box): the rules ask for the buildings,
gates and tunnel on the way out only, and the line passes >= 2.4 m from the buildings and gate 2.
Results below from before 2026-11-24 flew back through the course (now `--return-course`).

Building slalom: right of building 1, through gap 1, left of building 2, gap 2, right of 3, gap 3,
left of 4 (passes 3 m from each building centre, 1.5 m clear of its wall).

Variants for T3-T5: anchors (none / ArUco / ArUco + lidar), wind (0 / 3 m/s / 3 m/s + fans),
vibration (0 / 0.5 m/s^2 + 0.05 rad/s), time offsets (0 / 15 ms camera-IMU), speed (1 / 2 m/s),
4 kg. Each case run at least twice; differences smaller than the run-to-run spread don't count.

## Scores (all from Gazebo's true pose)

| Score | Pass mark | Why |
|---|---|---|
| gate cross-track (y, z) at each gate plane | < 0.6 m | 2 m opening - 0.8 m drone = 0.6 m each side |
| tunnel cross-track (y, z), max inside | < 1.1 m | 3 m - 0.8 m |
| building gap cross-track | < 0.9 m | 2.6 m gap - 0.8 m |
| min clearance: distance to the nearest obstacle minus the drone's 0.4 m radius | > 0 m | below 0 = contact |
| landing error (true, from pad centre) | < 1.0 m (circle), aim 0.3 m | rules: circle radius 1 m |
| box hover error | < 0.3 m | a gripper would need about that |
| estimate error |world-from-EKF - truth|, max and at each element | | what the anchors buy |
| time from take-off to landed | | the contest ranks on time |

## Run it

```bash
source scripts/env.sh
```

```bash
python3 sim/ap/p2p_test.py --task t4 --anchors aruco
```

The recommended setup (depth + lidar + ArUco anchors, VIO re-align):

```bash
python3 sim/ap/p2p_test.py --task t4 --anchors both --depth-anchor --vio-realign
```

The contest pace, 3 deliveries (T6, 276-286 s, see "Contest pace" below):

```bash
python3 sim/ap/p2p_test.py --task t6 --fast --speed 3 --speed-open 4 --a-lat 2.5 --flow-max 4 --anchors both --depth-anchor --vio-realign
```

Other options (full list at the top of `sim/ap/p2p_test.py`): `--speed`, `--wind/--wind-dir/--fans`,
`--vib-acc/--vib-gyr`, `--imu-delay`, `--mass`, `--mid-markers`, `--cam-pitch` (90 = D430 looking
down, adds translational blur), `--exposure`, `--ir-fps`, `--ov-config`, `--vio-fix` (re-align +
sigma growth rule, not recommended). One T4 run takes ~4.5 min wall with two in parallel.

Many cases (four at a time ran fine, ~0.5x real time):

```bash
python3 sim/ap/batch.py sim/ap/cases_p2p_depth2.txt --p2p --parallel 4
```

Case files: `cases_p2p.txt` (batch 1), `cases_p2p_fix.txt` (2), `cases_p2p_realign.txt` (3),
`cases_p2p_vel.txt` (4), `cases_p2p_depth.txt` (5), `cases_p2p_depth2.txt` (6), `cases_p2p_y2.txt` (7),
`cases_p2p_fast.txt` (8a-8l, the contest pace; earlier sub-batches commented out). One T6 run takes
~8 min wall with four in parallel. `python3 sim/ap/batch.py --p2p --table` re-prints `logs/p2p/results.md`.

## Results (2026-11-22, 87 runs, [journal](journal/2026-11_competition-p2p.md))

**How good is it?** With the forward D430's depth and the lidar both matched to the known course
(heading included), ArUco on the pads and VIO re-align, the 3 kg drone flew every run clean:

| Score | Depth + lidar + ArUco, 10 runs | Depth + ArUco, no lidar, 7 runs | Pass mark |
|---|---|---|---|
| elements passed (gaps, gates, tunnel) | all, every run | all, every run | - |
| gate offset at the gate plane | 0.09-0.15 m | 0.07-0.29 m | 0.6 m |
| closest approach to any obstacle (minus drone radius) | 0.40-0.49 m | 0.28-0.51 m | > 0 |
| landing error on the pad | 0.01-0.20 m | 0.07-0.97 m | 1.0 m circle |
| estimate error, mean over the flight | 0.10-0.19 m | 0.30-0.50 m | |
| take-off to landed, 91 m | 157-162 s at 1 m/s, 125 s at 2 m/s | 157-166 s, 125 s | |
| round trip T5 | 11/11, landing 0.10-0.12 m, 281 s | 11/11, 0.19 m, 285 s | |

The 10 runs: T4 with 3 seeds, wind 3 m/s + 6 m/s fans, 2 m/s, T5 (batch 6), and 4 reruns with the
forced re-align (batch 7). Short tasks: hover (T1) held 0.06-0.12 m and landed 0.05-0.11 m from the
marker; the box hop (T2) held 0.05-0.14 m over the 0.10 m marker and landed 0.06-0.14 m away.

How it got there:

| Setup | T4 / T5 runs | Result |
|---|---|---|
| ArUco only, or none, or + markers before the gates | 6 | **all hit a building**: 4 % drift over open ground, 1.4-2 m off by the slalom |
| lidar + ArUco, position only | 12 | all passed; closest approach 0.17-0.46 m, always a gate post (plus 2 at 2 m/s before the gate slow zone: both hit gate 2) |
| lidar + ArUco + VIO fused more (`--vio-fix`, `--vio-vel-only`) | 12 | 5 touched or crashed: VIO errors in gusts and at 2 m/s |
| depth + lidar, position only | 6 | 5 clean, 1 hit gate 1 (5 deg heading error read as an offset) |
| lidar + ArUco with heading | 2 | closest 0.42-0.46 m |
| **depth + lidar + ArUco with heading, re-align** | 10 | **all clean, closest 0.40-0.49 m** |
| depth + ArUco, position only, no lidar | 6 | 5 clean, 1 clipped the tunnel wall at 2 m/s |
| depth + ArUco with heading, no lidar | 7 | all clean, closest 0.28-0.51 m |

Other findings:

| Finding | Numbers |
|---|---|
| VIO is fused only 0-20 % of a long outdoor flight | `vio_mavlink.py` caps quality when OpenVINS's position sigma passes 0.3 m, which only grows; past ~15-20 m flown it is always above. On short hops 73-76 %. |
| VIO came back with a stale offset / bad velocity and the EKF jumped to it | T2: 3.4 m jump; over the box: 5 m in 3 s. Fixed by re-align, at once after a divergence. |
| 2 m/s needs 1 m/s at the gate pair | S-turn overshoot 0.6-0.9 m into gate 2's post otherwise; with the slow zone 125 s instead of 158 s |
| Wind, vibration (0.5 m/s2, 0.05 rad/s), 15 ms camera-IMU offset, 4 kg | no measurable effect with lidar + ArUco (single runs) |
| D430 looking down (stereo) | same as forward at 1 m/s (6/6 in 5 runs), lost at 2 m/s; it had also been seeing its own legs (mounted on top) |
| D430 looking down, mono VIO at 30 fps | never initialised on the pad (no features 0.1 m above it); with a looser init it diverged at once (VIO fused 0 %) |
| No VIO at all (`--no-vio`, batch 9, 10 T6 runs each) | 5/10 clean vs 10/10 with VIO; also 5/10 with the VIO EKF sources kept. VIO is fused only in the first ~10 s after take-off; VIO for the first 30 s only (`--vio-cut 30`) gave 7/10 (2 scrapes of 1-4 cm, 1 crash from a bad VIO pose). The mechanism is still open |
| Straight 91 m leg with markers only at the ends | 3.6 m (ArUco) / 8 m (none) off at the pad; the search pattern finds the pad up to ~3 m off |

## Contest pace: 3 deliveries in under 5 min (2026-11-22, batch 8, [journal](journal/2026-11_competition-p2p.md))

One round trip is ~228 m, so 3 in 300 s is 2.3 m/s on average including every hover. At 1 m/s
(above) one round trip took 281 s. `--fast` changes how the path is flown, not the anchors:

| What | Setting | Why |
|---|---|---|
| Path | every corner an arc (`course.fast_wps`): R 2.7 m in the slalom (lines at y 9.3 +- 4.2 m, so each gap is crossed straight), one straight line through both gate centres, the bend to the tunnel 3.5 m past gate 2 | the square slalom stops at 6 corners; the S between the gates was flown 0.3-0.5 m wide |
| Speed | 3 m/s, 4 m/s on the open fields (x < 21 m, > 73 m), v^2/r <= 2.5 m/s^2, 2 m/s^2 along the path; no slow zones | one leg 37.2 s |
| To the FC | position + velocity + acceleration at 20 Hz, the acceleration taken 0.25 s ahead on the path; WP_ACC 4.0, PSC_JERK_NE 12 | the FC's actual acceleration trails its command by 0.26 s: without the lead 0.4-0.6 m wide out of every turn |
| Heading | fixed at +x both ways | turning 180 deg over the pad (so the D430 faces the way back) broke the flow (+-2 rad/s garbage) and VIO, and the EKF drifted 2 m: 3 runs, 2 crashes |
| ArUco | only while calm (< 1 m/s, < 15 deg tilt); snap the estimate when 5 fixes in 1 s agree and say > 0.25 m off | the 20 m open leg drifts 1.3 m on flow; corrections while braking from 4 m/s made the drone swing round the pad |
| Pick-up / put-down | hover over the marker at 2.0 m (pad) / 1.3 m (box) until 3 fixes, then 1.0 m; leave after 1 s within 0.15 m (3 s minimum); pad marker unseen: 2.6 m, then the search pattern | at 1.0 m the belly camera sees +-0.6 m along x |
| EKF | EK3_FLOW_MAX 4.0 (default 2.5) | at 3 m/s and 2 m, 8 % (straight) to 24 % (slalom) of the raw flow samples were above 2.5 rad/s and dropped |

Results, all T6 with depth + lidar + ArUco, `--vio-realign` (batches 8j-8l; 8l added only the
pad-marker search):

| Setup | Runs | Elements | Closest m | Gate offset max m | Landing m | Pick / drop m | 3 deliveries s |
|---|---|---|---|---|---|---|---|
| 3 m/s, 4 open, a-lat 2.5 (seeds 1-4, one with 3 m/s wind + 6 m/s fans) | 6 | 31/31 every run | 0.15-0.27 | 0.20-0.32 | 0.15-0.28 | 0.04-0.17 (one 0.79, fixed in 8l) | **276-286** |
| same + flow scale calibrated, 3.5 m/s, 5 open, a-lat 3 | 3 (8j-8l) | 31/31 every run | 0.18-0.20 | 0.30-0.39 | 0.10-0.12 | 0.04-0.15 | **249-258** |

The closest approach is always gate 2's post on a return leg: there the estimate is 0.3-0.8 m off
along x (20 m of open field on flow, then the tunnel corrects only y) and the gate line is diagonal,
so 0.5 m along x is 0.2 m sideways. Going out the D430 sees the gates ahead and gate 2 is passed
0.02-0.19 m from its centre. Calibrated flow halves the estimate error (mean 0.11 vs 0.21 m).
Where the 283 s go (f6i_s4): 6 legs x 37.2 s = 223 s, 6 hovers 36 s, take-off and the box hop 11 s,
the last hop and landing 13 s. The hovers stand in for the gripper (3 s minimum each); the real
pick-up and put-down time is unknown.

What this needs on the real drone, beyond the list below: the mission node (`p2p_test.py`'s
`Trajectory`, anchors and hover logic) ported to the Jetson; WP_ACC, PSC_JERK_NE and EK3_FLOW_MAX
as above (flight-controller parameters, change only after a slower test); a check that the real
MTF-01P handles 4 rad/s; the 0.26 s acceleration lag measured on the real drone (it sets
`--ff-lead`); and the flow scale calibrated (recommendation 5). The real drone's lean limit is
30 deg like the sim's; arcs at 2.5 m/s^2 need ~15 deg.

### Recommendations for the real drone

1. **D430 forward**, depth and left IR at 30 fps (more than 15 fps needs USB 3; with the emitter
   interleaved for depth, the sensor runs at 60 fps). **Match the depth to the course layout** at
   ~5 Hz (gate frames, tunnel walls, buildings), and the lidar too: together they held every run
   within 0.15 m at the gates. Measure the real layout once it is published.
2. **Correct heading from the matching**, not only position, and only when the geometry separates
   a turn from a shift.
3. **Set the EKF origin before OpenVINS starts** (at boot), or the VIO session aligns to the
   pre-declination heading (13 deg at SITL's site; it sent every metre 13 deg sideways).
4. **`vio_mavlink.py --realign-after 1`** (new, re-aligns at once after a divergence). Keep the
   absolute sigma rule; `--sigma-rate` and velocity-only fusion made the long course worse here.
   VIO is a short-range helper (take-off, hover, short hops).
   Keep it: without OpenVINS 5 of 10 contest runs touched a gate or crashed, 0 of 10 with it (batch 9).
5. **Calibrate `FLOW_FXSCALER/FYSCALER`**: the open stretches are flown on flow; 4 % drift is
   0.9 m over 20 m.
6. For the contest pace, fly the smooth path of "Contest pace" above (3 m/s, arcs, acceleration
   feed-forward 0.25 s ahead). With the square path, 1 m/s through the gate pair and tunnel.
7. ArUco on the pads: 0.5 m markers are seen from 2.5 m with a 90 deg 1280x720 belly camera; the
   0.10 m box marker needs <= 1.3 m above it.
8. Endurance (estimate, not measured): 3 round trips at 1-2 m/s are 12-15 min of flight, about
   one 4S 6200 mAh pack at 3 kg; at the contest pace under 5 min. Check the hover current on the
   bench.

Limits of this sim: daylight render with no shadows (the tunnel is not darker inside, the depth
projector and an 850 nm flood are not modelled), depth is Gazebo's perfect depth plus Z^2 noise
(no holes on blank surfaces, no sun washout), one run per case for most variants, the field
layout is the page-10 drawing at an assumed 10 px/m, belly camera FOV assumed 90 deg, no GPS.

## Straight return breaks T6 (2026-11-29, batch 10, [journal](journal/2026-11_competition-p2p.md))

The batch 8-9 numbers (10/10 clean) flew back through the course. With the straight return (the
rule since 2026-11-24, now the default) the same T6 setup passed **3 of 10** runs with the level
D430 (`logs/p2p_tilt`, lv_*). Every failure is the same chain:

1. return1, pad -> box straight over the open field (no buildings in lidar or depth range): flow
   only, the estimate drifts 3.3-4.7 m (1.1-1.5 m in the runs that passed);
2. pick2: the box's ArUco is not seen from 3-5 m off, so nothing snaps the estimate back (the T3
   search pattern does not run at the box);
3. course2 starts ~4 m off and the drone hits building 1 (clearance -0.36 m, "fell / landed").

Course 1 itself is fine in all 20 runs: estimate error mean 0.20 m, max 0.9-1.2 m, closest 0.32 m.
Fix needed in the mission (search for the box marker when the estimate may be off, or keep a
building in lidar range on the way back); not done yet.

D430 tilted 12 deg down (the T810 build, `--cam-pitch 12`, t12_*): course 1 the same as level
(error mean 0.21 vs 0.20 m, closest 0.40 vs 0.41 m mean, depth matches 98 vs 97 per course);
1/10 passed, the 9 failures the same return1 chain, within the +-2 run-to-run spread.

## Open questions

- The real layout, marker sizes and positions (published before the final).
- Whether the field is outdoors (the drawing shows grass and a 50 m height limit). Outdoors the
  D430 IR images get sunlight (fine for VIO, hard for the depth projector) and GPS would exist;
  this sim does not use GPS.
- The belly camera's real field of view (assumed 90 deg).
- Whether the real course has markers or other references between the start and the pads.
