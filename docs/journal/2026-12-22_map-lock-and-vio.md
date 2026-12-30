# Map lock, hall map, VIO features and RTH on belly velocity (2026-12-22 and 23)

Offline and simulator work after flight #13. **Nothing here has been synced to the Jetson or flown.**

## 1. The saved hall map was blurred, and the lock could be wrong

Data: the 12 flight bags of 2026-12-19 to 2026-12-21 in `data_bench/flight_sessions/`.

- `hall_merged_20261220.npz` has walls 0.5-1 m thick, because its flights were joined with small errors in each.
- With commit `46e05c5` and that map, flight #12 bag `rec_*_092257` locks onto the hall **178 deg turned and 2.6 m off**, and then
  writes its scans into the map.
- Extending a map in flight confirms its own errors, so a map made from 2 or more flights is now read-only (`frozen`).

New map: `real/laptop/hall_map_build.py` solves all 12 flights together (scan matches between and inside flights).
Output `hall_ba_20261222.npz`: 3,366 cells, walls 0.59 m (median) and 0.93 m (90th percentile) thick. That figure counts clutter
such as chairs and people as wall, so it says little about wall sharpness. The reference tracks are good to about 0.2 m.

## 2. New lock rule (`pos_supervisor.py`)

Two halves of the probe scans must give the same place (0.8 m, 0.15 rad). Each half needs score >= 0.35, a lead of 0.09 over
every other place, 60 % of points on walls (40 % if at most 15 % of directions disagree) and at most 50 % of directions
disagreeing with the map. The lock is checked again after take-off.

| Matching tries | Right | Wrong |
|---|---|---|
| Old rule, old map | 501 | 113 |
| New rule, old map (665 tries) | 376 | 1 |
| New rule, maps built without the flight tested | 228 | 0 |

The inlier and conflict limits come from the tests: without them, made-up wrong rooms were accepted.

Whole flights through the real node (`replay_bag_supervisor.py`), 12 bags, mean values. The new maps each leave out the flight being
tested. A wrong fix is more than 0.35 m off the reference, which itself is good to about 0.2 m.

| | Wrong fixes | Position error, median | 95th percentile | Last 5 s |
|---|---|---|---|---|
| Commit `46e05c5`, old map (1 run) | 85 % | 0.68 m | 1.22 m | 0.96 m |
| Commit `46e05c5`, new maps (1 run) | 41 % | 0.49 m | 0.92 m | 0.62 m |
| New rule, new maps (2 runs) | 24, 20 % | 0.54, 0.44 m | 0.99, 0.86 m | 0.97, 0.55 m |

So the new map brings most of the gain in position, and the new rule halves the wrong fixes that remain. Still bad: on
`rec_20261220_092105` only 18 % of scans match, and 66-82 % of those are wrong. `rec_20261221_122849` locked after 15 s in
one run and after 134 s in the other.

## 3. VIO: why there were so few features

Tool: `real/laptop/vio_offline.py` feeds a bag to OpenVINS frame by frame, so two runs give the same score. It needs
`sim/patches/openvins-offline-runner.patch`. Recordings: `rec_20261204_131232` (flight), `rec_20261202_111348` (walk),
`rec_20261202_121922` (fast walk). Reference: `real/laptop/lidar_truth.py`, except for the fast walk, where that track fails
and only the start-to-end error is used.

- **Light is not the cause.** Images darkened to 25 % light keep the median feature count (24 in the flight, 20-22 walking).
- **Frames are not lost.** Flights #12 and #13 dropped 0.0-0.5 % of them.
- **Triangulation throws the points away.** Hovering towards the open hall, about 65 points per camera are tracked, but nearly
  all are refused by the condition-number limit because they are far away and the drone hardly moves.

Change in `real/openvins_bench/estimator_config.yaml`: `fi_max_baseline` 200 -> 1000, `fi_max_cond_number` 20000 -> 1000000.

| | Old limits | New limits |
|---|---|---|
| Features, 10th percentile, walk | 5 | 17 |
| Features, 10th percentile, fast walk | 9 | 18 |
| Start-to-end error, fast walk, 4 seeds | 5.6-16.8 m | 3.7-8.4 m (better in 4 of 4) |
| Error over 1-10 s, flight and walk | - | same within run-to-run spread |
| Time per frame on the laptop | - | 6-8 % more |

So VIO keeps its features more often, but is not more accurate on normal flights. In turns above 30 deg/s the count still
falls to 4 (10th percentile). No clear gain from: 40 SLAM features (about 20 % slower), 300 points, 11 clones, a FAST threshold of 5.
Full-resolution tracking was worse (30 m error on the fast walk).

## 4. RTH on belly velocity in PX4 v1.18 SITL

The open question of [2026-12-22_handoff.md](2026-12-22_handoff.md). Simulator built from `~/src/px4_v118_test` (our patches), Gazebo
`indoor` world, `pos_supervisor.py` as on the drone. 4.5 m out on VIO, then 25 s without VIO, lidar or valid flow on the way back at
0.30 m/s, with only the belly camera's velocity.

| Case | Runs | EKF drift at the end of the outage | Landed |
|---|---|---|---|
| No outage (VIO all the way) | 1 | 0.22 m | yes |
| Belly velocity as calibrated, 0.5 px noise | 2 | 0.18, 0.17 m | yes |
| 7 % scale error, 3 deg mount error, 1.5 px noise, 15 ms jitter | 3 | 0.34, 0.50, 0.41 m (max 0.59) | yes |
| Belly velocity lost too, after 11 s | 2 | 0.65, 0.59 m | **PX4 left offboard and went to Descend** (nav_state 12) |

So RTH on belly velocity holds, and is off by about 0.2-0.6 m after 25 s. With no source at all the drone comes down where it is.

The first runs did not arm: v1.18 wants a system power reading (`CBRK_SUPPLY_CHK 894281` in the simulator only), and
`scripts/offboard_pattern_test.py` listened to `vehicle_status_v1` while v1.18 sends `_v4` (fixed).

## 5. Flying 100 m and more without a saved map (2026-12-23)

**Problem.** VIO alone is off by 2.5 m after 40 m (median of 12 flights, 3.4 m at the 90th percentile). The older bridge,
`LocalSubmapOdom`, does not help over a distance: it only adds to its map when a scan matches, so it stops for good a few metres on
(`rec_20261219_114213`: 1,519 of 2,138 scans without a match), and it is put back onto VIO at every scan.

**Idea** (`real/loopclose/gauss_odom.py`): build a small wall map all the time and measure the way against it.

- The room is cut into 0.4 m cells. Each keeps the mean and spread of its wall points, so 43 points per scan are enough.
- Scans are joined until there are 300 points. Belly camera and VIO give the speed between scans, the FC gives the turn rate.
- Its position moves VIO's anchor by 0.10 m/s at most, only while VIO is in use. More than 3 m apart: ignored.
- When VIO drops out, it carries the position itself. Without any speed for 1.5 s it says nothing, because lidar and gyro alone
  ran away by hundreds of metres in the replays.

**Mistakes on the way, both mine:**

- Every scan was used in up to 12 matches and counted in full each time, so noise built up. On the recorded 150 m simulator flight
  the error went from about 1 m to 0.02-0.05 m once each scan only counted for its share (true turn rate, speed 7 % and 3 deg off).
- `--lidar-drift` without a saved map never subscribed to `/scan`. A first round of 9 replays and 2 simulator flights ran without
  the correction and is not used below. The 5 s status line now shows what the correction is doing.

**Faults found by testing it harder, all fixed** (`real/laptop/test_gauss_odom.py`):

- *Silent beyond 80 m.* The wall map was a fixed square around take-off. In a made-up 110 m hall the answers stopped for good at 86 m.
  The map now moves along with the drone.
- *People walking along drag it with them:* 10-12 m off over 110 m with 6 people, worse than no lidar. A wall patch must now have
  been there for 2 s before it is used (a walker is in a 0.4 m cell for 1.3 s): 0.7-1.6 m over 140 m.
- That filter would never have switched on in flight, because its start value was below the Jetson's clock (1.8e9 s).

**Result on flown bags**, real `pos_supervisor.py`, no saved map, 9 flights (the other 3 are too short), 2 rounds each. These rounds
used the version before the people and 80 m fixes; those change the offline error of the same flights by less than its spread
between settings. The settings were chosen on these same flights.

| Mean of 9 flights | Without | With `--lidar-drift` |
|---|---|---|
| Error, median | 0.81, 0.81 m | 0.65, 0.67 m |
| Error, 95th percentile | 1.45, 1.46 m | 1.00, 1.04 m |
| Error in the last 5 s | 1.28, 1.28 m | 0.84, 0.82 m |

Final code, with the options the drone flies with (`--online-cal --fusion-ekf`), 1 round: median 0.83 -> 0.47 m, 95th percentile
1.47 -> 1.01 m, last 5 s 1.30 -> 0.86 m (worse on 2 of 9: 0.12 -> 0.41 m and 1.37 -> 1.47 m).

In the first two rounds not every flight gained: the error at the end was worse on 3 of 9 (by 0.2-0.4 m), and the median on `rec_20261221_122849` goes
from 0.45 to 0.8-1.0 m (0.46 -> 0.50 m with the final code).

**Result in PX4 v1.18 SITL, room, two laps = 148 m**, no saved map, VIO with 3 % scale and 2 deg/min drift, belly camera 7 % and 3 deg off:

| | Finished | Largest EKF error | Landed from take-off |
|---|---|---|---|
| Without lidar correction, 5 flights | 0 of 5 (hit something or left the route after 52-83 m) | - | - |
| With `--lidar-drift`, 3 flights | 3 of 3 | 0.28, 0.31, 0.35 m | 0.03, 0.10, 0.09 m |

The room is 20 m wide and flown twice, so the second lap sees walls it knows. For new ground see the next table.

**Result one way, 110 m through new ground** (`sim/worlds/indoor_long.sdf`: hall, 40 m corridor with 20 m of it bare, bend, 30 m corridor,
second hall; corridors 5 m wide; same faults):

| | Reached B | Distance from B on arrival | Largest EKF error on the way |
|---|---|---|---|
| Without lidar correction, seeds 1-3 | 0 of 3, down after 63, 47 and 59 m (EKF 2.2-2.7 m off) | - | - |
| With `--lidar-drift`, seeds 1-3 | 3 of 3 | 0.69, 1.32, 0.78 m | 1.30, 1.74, 1.42 m |

- Across the corridor the error stays near 0.1 m (1.1-1.2 m without). What is left is along it, about 2 %, because the belly camera
  and VIO both read too fast in this test.
- With corridors 3 m wide **both** kinds hit a wall, with the correction at the first bend, 1 m too early. At bends and doors the
  drone has to steer by the walls it sees, not by coordinates.
- These runs fly back to the start through the building after reaching B, which ends in a wall. `--route "...;stay"` now lands at B.

**Limits**

- A bare corridor hides movement along it. With a belly scale 6 % off, 140 m of bare corridor ends 5-6 m off *along* it (0.1 m
  across); 50 m of it in a hall costs 3 m.
- Learning the belly camera's scale while flying (`GaussOdom(cal=0.05, flat=6)`) took a made-up 140 m hall from 2 m to 0.3 m. It is
  off: the real flights did not improve, and with 6 people alongside it went from 2 m to 11 m.
- About 2 ms per scan on the laptop. Not timed on the Nano.

## 6. Missions over 20 m steer by the walls (2026-12-23)

The crashes in the 3 m corridor above were blind waypoints (`offboard_pattern_test.py`). The planner the drone uses,
`mission_nav.py`, does look at the lidar, but had two faults on long routes, found with the real `MissionNav` in a kinematic
copy of the 110 m building:

- **Its obstacle grid stayed at take-off** and ended 20 m out. Beyond that it remembered no wall and every line looked clear;
  only the last-moment brake was left.
- **A waypoint that drift had put in a wall ended the mission** with "waypoint unreachable (blocked > 3.5 s)".

Now, on missions that go more than 20 m out, the grid (24 x 24 m) moves with the drone. A waypoint inside a wall moves to the
nearest free spot the drone can see, by at most 3 % of the way flown and never more than 1.5 m. Shorter missions keep the old fixed grid.

90 simulated flights of 110 m, position scale error 2 % and yaw drift 1.5 deg per 100 m (both 1 sigma), same seeds:

| Corridor width | Before: reached B | Now: reached B | Now: closest to a wall |
|---|---|---|---|
| 3 m | 4 of 30 | 29 of 30 | 0.64 m |
| 3.5 m | 6 of 30 | 30 of 30 | 0.60 m |
| 5 m | 21 of 30 | 29 of 30 | 0.67 m |

No flight touched a wall, before or now; before, they gave up. The 2 that still give up had drifted 2.8 and 3.7 m at the bend, more than
the 1.5 m limit allows for. Median distance from B on arrival 0.9-1.1 m: this gets the drone there, it does not make its position better.

**PX4 v1.18 SITL, corridors 3 m wide** (`make_long_route.py 3`, same faults and `--lidar-drift` as in section 5, seeds 1-3 each):

| | Reached B | Distance from B on arrival | Drone's centre to the nearest wall, closest |
|---|---|---|---|
| Blind waypoints | 1 of 3; the others crashed at the bend after 78 and 84 m | 0.73 m | 0.25 m on the one that arrived |
| `--flight-args "--nav"` (`mission_nav.py` + simulated lidar) | 3 of 3 | 1.16, 0.18, 0.44 m | 0.96, 0.96, 0.92 m |

The real drone has a radius of 0.40 m, so the blind flight that arrived would have hit too. The largest EKF error on the planner
flights was 0.85-1.33 m: the position is no better, the walls are what keep it safe.

**The way back.** The same building with the whole `OffboardExecutive` (mission to B, then RTH along the breadcrumbs, about 215 m in all),
scale error 1.5 % and yaw drift 1 deg per 100 m (1 sigma), 21 flights. All reached B, but before the fixes only 6 got home; the rest
stopped and hovered with "route blocked". Causes in `rth.py`, all fixed:

- Progress was the straight-line distance to home. The way from B first leads 17 m *away* from home, so after 36 s it was taken for a dead
  end. Now it is the way left along the breadcrumbs.
- After 100 m of drift the breadcrumb line lies up to 1.2 m beside the drone, often in a wall, and the drone kept steering sideways at the
  crumb next to it. Now it looks which crumb it is level with and aims further along the line, by 2 % of the way flown since that crumb was
  laid (1.6 m at most). On ways shorter than 9 m nothing changes.
- A breadcrumb too close to a wall could not be planned to. Now the drone aims for the nearest free spot beside it.

| Corridor width | Home before | Home now | Distance from home, median / worst |
|---|---|---|---|
| 3 m | 0 of 7 | 7 of 7 | 1.02 / 3.30 m |
| 3.5 m | 1 of 7 | 7 of 7 | 0.62 / 1.46 m |
| 5 m | 5 of 7 | 7 of 7 | 0.82 / 2.57 m |

24 more in the 3 m corridor: 24 of 24 home. No wall contact in any. The distances are the drift of this model, which has no lidar correction,
no pad camera and no home snapshot. Two earlier attempts were not enough: a larger reach radius (up to 1.2 m) got 19 of 21 home and 2 of 3 in
SITL; planning with a smaller radius on the remembered map changed nothing and was dropped.

**Round trips in PX4 v1.18 SITL** (3 m corridors, `--flight-args "--nav --rth"`, same faults, `--lidar-drift` on, seeds 1-5):

| Seed | Flown | Landed from take-off (truth) | Largest EKF error on the way | Centre to nearest wall, closest |
|---|---|---|---|---|
| 1 | 220 m | 0.12 m | 1.65 m | 1.02 m |
| 2 | 221 m | 0.08 m | 1.58 m | 0.99 m |
| 3 | 220 m | 0.20 m | 1.56 m | 0.96 m |
| 4 | 222 m | 0.29 m | 1.21 m | 1.01 m |
| 5 | 223 m | 0.19 m | 1.56 m | 0.89 m |

The landing is much better than the error on the way because `--lidar-drift` sees the first hall again on the way back.

Before these five, seed 1 stopped at the bend with the same code. That was the simulator: Gazebo draws the 360 deg scan as four pictures,
and on the seams (beams 45, 135, 225) it reports lone obstacles that are not there in 7-19 % of scans, always at the same angle to the drone.
One of them sealed the corridor. Real S2 recordings have no such fixed beams. `offboard_pattern_test.py` now replaces the seam beams;
other simulator scripts that read `/scan` still get them.

Not covered: the script calls `mission_nav.py` and `rth.py` directly, without `offboard_node.py`, and with lidar only. Section 8 does both.

## 7. Why most fixes on `rec_20261220_092105` are wrong (2026-12-23)

No code change came out of this. The S2 sees 8 m, and on that flight a median of 6 % of its beams (22 of 360) hit anything, against
9-21 % on the other flights checked. What was tried on 5213 accepted fixes of 12 flights (21 % wrong, i.e. more than 0.35 m from the reference):

- **No single number tells right from wrong**: points, inliers, rank strength and jump size all overlap. Few points is not it either
  (under 14 points: 8 % wrong; 25-41 points: 47 %).
- **Wrong fixes come in runs**, up to 163 in a row. The match keeps agreeing with itself.
- **Joining 4 s of scans and trying other spots within 2 m does not find it**: the wrong spot fits as well as the reference (0.69 against
  0.66 of points on a wall). An alarm at 0.06 catches 14 % of the wrong ones and 0.8 % of the right ones, and the spot it
  prefers is right 8 % of the time.

So from there the hall looks the same from several places, or the reference or the map (made without this flight) is off by that much;
this data cannot tell which. More map of that part, or a second cue such as a visual marker, would help. A stricter matcher would not.

## 8. The same trip through `offboard_node.py`, and people in the way (2026-12-23)

Section 6 called the planners directly, with lidar only. `vio_px4_test.sh --exec` now lets the real `offboard_node.py` fly the mission: sent over
HTTP, obstacle bins from the real `obstacle_px4.py` (lidar + depth), battery check off, geofence 100 m. The script only plays the pilot. A flight that
turns back before B counts as FAIL. That showed four faults the direct test had hidden:

| Fault | Evidence | Change |
|---|---|---|
| Mission aborted in an open 3 m corridor, "waypoint unreachable (blocked > 3.5 s)" | seeds 1 and 2, both 48 m out | With no way at 0.95 m from the marks, `mission_nav.py` tries 0.80 and 0.70 m for 2 m of flight (`squeeze_margins_m`). The live guard stays at 0.95 m |
| RTH held for good at the bend, "route blocked (no clear detour)", 57 m from home | seeds 1 and 2; replaying the bag, the same planner finds a way a few seconds later | `rth.py` waits 34 s (`dead_end_patience_s`, was 2 s), looks 50 deg to both sides and plans again |
| Somebody in the corridor ended the delivery after 3.5 s | kinematic, below | `patience_s` 30 s, and the same look to both sides |
| After more than 5 s without a position source a mission hovered until the pilot or the battery ended it | read in `offboard_exec.py`; RTH already resumed | It goes on after 3 s on a healthy source, never after a pilot takeover or an EKF reset |

Why far walls close a corridor: a bin is 5 deg wide, so a wall seen at a shallow angle 3-5 m ahead is marked up to 0.5 m inside the corridor.
Why looking around helps: only the camera's +-35 deg may erase marks, because the lidar cannot see low things. A drone that stares at the goal
never clears the place beside its path where somebody stood.

**People, kinematic** (`mission_nav.py`, 110 m, corridors of 3 and 5 m, 12 runs each of: coming towards the drone, crossing, standing in the way,
walking slowly ahead, coming round the corner; 120 runs per row, the old 3 m rows from 6 runs each):

| Person | Before | Now |
|---|---|---|
| Walks on as if the drone were not there | crossing a 3 m corridor: 3 of 6 pushed the drone **into the wall** | no wall contact in 120, body edge at least 0.38 m from a wall; 117 of 120 delivered |
| Stops 1.3 m from the drone | 105 of 120 delivered | 111 of 120 delivered, no touch, at least 0.37 m between drone and person, 0.28 m between drone body and wall |

The wall hits came from `nav_primitives.py`: with a moving person in view, walls and person were relaxed alike. Giving way now never costs
more wall distance than 0.62 m from the centre (`wall_floor_m`). `rth.py` uses the same filter.
A person who walks blindly at the drone in a 3 m corridor can still touch it (15 of 120): there is no room to get out of the way.
What is still not delivered is mostly a stand-off, with a person who has stopped in the middle and a drone that waits.

**PX4 v1.18 SITL, all of it together** (3 m corridors, drift and faults as in section 6, 0.7 m/s, seeds 1-3):

| Flight | Flown | Nearest to B (truth) | Landed from take-off (truth) | Largest EKF error | Centre to nearest wall | Body to person |
|---|---|---|---|---|---|---|
| empty, 1 | 223 m | 0.46 m | 0.08 m | 1.60 m | 0.99 m | |
| empty, 2 | 225 m | 0.29 m | 0.09 m | 1.14 m | 0.73 m | |
| empty, 3 | 224 m | 0.74 m | 0.06 m | 1.63 m | 0.95 m | |
| people, 1 | 223 m | 0.38 m | 0.12 m | 1.35 m | 0.85 m | 0.54 m |
| people, 2 | 227 m | 0.30 m | 0.18 m | 1.43 m | 0.97 m | 0.44 m |
| people, 3 | 226 m | 0.53 m | 0.09 m | 1.44 m | 0.91 m | 0.59 m |

Before the fixes 0 of 2 reached B; with only the mission planner fixed 2 of 2 reached B and 0 of 2 came home. One more early flight held 2 m after
take-off on a position drop-out while the laptop was busy with other simulations, so its cause is the test setup.
The two people walk towards the drone, one in each corridor (1.0 and 0.7 m/s), close to a wall, and stop 1.3 m from it (`scripts/sim_people.py`).
They exist only in the lidar scan; the simulated camera does not see them.

Not covered: drop-outs (section 9). No Nano timing. No flight. Real people are less tidy than these.

## 9. Position lost on the way (2026-12-23)

The same trip with the sources cut in the air (`ev_fault_inject.py`: OpenVINS poses and features, `/scan`; `sim_belly_flow.py --dropout`: belly camera).

**What is lost, and what happens**

| Cut | Result |
|---|---|
| OpenVINS, 20 s | nothing: lidar odometry takes over in 0.6 s and the drone flies on (225 m, landed 0.04 m off) |
| OpenVINS + lidar, belly camera kept | the mission holds after 5 s and goes on 3 s after a source is back |
| All three, 8 s | PX4 leaves Offboard for Altitude about 7 s in; the node cancels. On purpose it does not take control back: the pilot has it. The log now says "FC failsafe", not "pilot_override" |

Real logs, 2026-12-21: PX4's own position stayed valid all day, with up to 36 s of "none", because the belly camera kept sending velocity. So the
second row is the case that matters.

**Fault 1: the lidar odometry locked itself out.** SITL seed 1 stood on `src=none` for 57 s after an 8 s cut, with good scans coming in. After an
outage the first position we send makes PX4 reset its position onto it (`startEvPosFusion`). That reset shut two locks:
- the supervisor took any reset as "every reference is void" and forgot that the odometry had been anchored. With VIO blind (1-2 features on plain
  walls) nothing could anchor it again;
- `LocalSubmapOdom` (the odometry in use unless `--lidar-drift` is on) threw its local map away.

Now a reset that lands within 0.5 m of the position just sent keeps both (`_carry_lidar_odom`, `lo_void_n`, `LocalSubmapOdom.step(frame=)`). Any other
reset clears them as before.

**Flight #13 had this fault.** In the air it stood on `none` for 21 s with 2-4 features, and the reset count went up as it began. Replay of `rec_20261221_123258`
with the real node, 34 s window, 2 runs each:

| Version | Time on `none` |
|---|---|
| Before | 14.7 and 20.0 s |
| First lock open only | 13.6 and 13.7 s |
| Both open | 0 and 0 s |

The position it carries stays 0.15-0.23 m from the position flown, without a step at the reset (that is a comparison with the EKF of the flight, not with a reference).
The first version of the fix was tested with `--lidar-drift` only and would have done nothing for the drone's default setup; the replay showed it.

**Fault 1b: a time limit made for the other odometry.** Seed 3, 25 s cut: on the slow way back VIO had 0-2 features for over 45 s, and `--odom-bridge-max-s 45`
ended the lidar odometry for good, 65 m from home. That limit is for `LocalSubmapOdom`, which is lost within metres. `LidarDrift` was 0.7 m off at that moment. It now brings
its own limits, 600 s and 150 m (about 4.5 m of error at 3 %, what RTH allows beside its breadcrumbs).

**Fault 2: a new heading after each lidar outage.** `LidarDrift` started again from PX4's pose. PX4's heading follows VIO's drift (3.9 deg off after
60 s here), so the rest of the route was turned by that: 3.1 m off, landed 2.0 m from take-off. It now carries its own heading across with the gyro
(up to 120 s) and takes only x and y from PX4: largest error 1.6 m, landed 0.14 m off with the same seed.

**Fault 3: RTH and a breadcrumb line that lies in a wall.** Two holds, 28 m and 57 m from home:
- 2.8 m beside the line RTH turned round for a crumb behind it. The allowance was 2.5 m; now 3 % of the way flown, 2.5 to 5 m.
- 5 deg of heading error turned the line through the corridor's wall, and A* planned 13 m round the outside, through places never seen. When the plan
  fails or is a long way round, RTH now takes the point in direct view nearest to the crumb (`_in_sight_beside`), then margins of 0.80 and 0.70 m
  (`squeeze_margins_m`). The first 2 m must keep 0.92 m and the 20 Hz shield is unchanged. In a replay of that bag, over the 50 s at the bend, ticks without a plan went from 124
  to 9 and long ways round from 26 to 6.

**Fault 4: one sensor took three down.** Seed 3 again: the simulated rangefinder saw nothing for 25 s at the last bend. No height -> no belly velocity ->
no speed for the lidar odometry -> no position (OpenVINS was already gone) -> PX4 left Offboard. The real rangefinder has not done this: bad readings are
0 % in nearly every flight (at most 5.5 %, log139; about 2.5 h in the air). The belly velocity now goes on for up to 30 s with the last floor level and PX4's own height
(`FloorHold`). Landing and crash logic still see "no range". Height error with the range hidden, 503 windows of 44 real flights, median / 90th percentile:

| After | PX4 height as flown (it still had the range) | Barometer alone |
|---|---|---|
| 10 s | 0.6 / 3.6 % | 4 / 11 % |
| 29 s | 0.8 / 5.7 % | 8 / 22 % |

The speed is off by the same share.

**Fault 5: RTH kept a bad plan.** Seed 1, position 0.9 m off at most: at the last bend one plan led the long way round the outside. A replay finds the direct way
in nearly every plan there, but a new plan in another direction was refused while the old leg was clear. The drone turned its back on the way home for 25 s, then
flew off and gave up. A way a third shorter now replaces the old one (`_swap_plan`); the two sides of a box still do not. The decision log (`offboard_*.jsonl`) now has
`crumb`, `detour` and `no_way_s`: without them this took a replay to find.

**Results**, 220 m round trips through the real node, OpenVINS and lidar cut together, belly camera kept. The code changed between the rows:

| Cut (s after the start) | With | Flights | Landed off | EKF error, largest |
|---|---|---|---|---|
| 60-68 and 230-238 | faults 1, 2 fixed | 2 of 3 (seed 2: fault 3) | 0.09, 0.14 m | 1.06-1.59 m |
| 60-68 and 230-238, 2 people | + fault 3 | 1 of 1 | 0.20 m | 1.45 m |
| 100-110 and 230-250 | + fault 3 | 1 of 1 | 0.09 m | 1.14 m |
| 100-110 and 230-250, 2 people | + fault 3 | 1 of 1 | 0.07 m | 1.79 m |
| 60-85 | + fault 3 | 0 of 1 (fault 1b) | - | - |
| 60-85 | + fault 1b, limit 60 m | 0 of 2 (faults 4, 5) | - | - |
| 60-85 | all | **3 of 3** | 0.21-0.28 m | 1.12-1.59 m |
| 60-85, 2 people | all | **1 of 1** | 0.25 m | 1.48 m |
| none; none with 2 people | all but faults 4, 5 | 2 of 2 | 0.07, 0.14 m | 1.12-1.55 m |

Only the last fix level counts for the drone: 4 flights. The nearest wall was never closer than 0.78 m to the centre (0.38 m to the body), that one while passing a person.

**Tried, not built: letting the lidar odometry steer PX4's heading.** Heading drift against `lidar_truth.py` on 4 flown bags (median / 90th percentile):

| Over | Lidar odometry | Gyro alone | OpenVINS |
|---|---|---|---|
| 20 s | 1.2 / 4.7 deg | 1.5 / 4.5 deg | 2.2 / 5.2 deg |
| 60 s | 2.9 / 5.7 deg | 3.0 / 6.5 deg | 5.1 / 8.9 deg |
| 120 s | 3.6 / 6.1 deg | 4.2 / 7.8 deg | 5.8 / 12.3 deg |

Better than OpenVINS, no better than the gyro, and in 091929 much worse than it (6.4 against 2.0 deg over 60 s).

A mission can also go on slowly (0.35 m/s, up to 30 s) on belly velocity, as RTH does: `offboard_node.py --vel-aid-mission`. Off by default: unit-tested
only, and RTH has not flown it either.

## 10. Position error left by the first map lock (2026-12-23): two ideas that failed

Six flown bags through the real node, hall map `hall_ba_20261222.npz` (it contains these flights, so the numbers are on the kind side). "Navigation error"
is the way from take-off against `lidar_truth.py`:

| | Runs per flight | Navigation error, median | Last 5 s | Wrong fixes |
|---|---|---|---|---|
| Commit `46e05c5` | 2 | 0.52 m | 0.56 m | 17 % |
| Working tree | 4-6 | 0.57 m | 0.53 m | 16 % |
| Working tree + map shift (below) | 3 | 0.55 m | 0.55 m | 12 % |

The same code run twice gave 0.54 and 0.58 m, so **these three are equal**. With the same map, the lock rule of section 2 does not make navigation better on these flights; what it
does is refuse wrong rooms. By flight it goes both ways: `122849` 1.10 -> 0.81 m, `092257` 0.33 -> 0.87 m. The change to `LocalSubmapOdom` (section 9) is not the
reason: without it `092257` gave 0.92 and 1.82 m.

Why `092257` is worse: the first lock can be up to 1 m off along the hall and still pass. A better match 2 s later then counts as drift of the drone, and pulls it over.

- **Move the map instead of the drone** when that happens within 15 s of take-off. Kept only if it won by more than 0.03 m with no flight worse: it did not
  (`091929` 0.82 -> 1.12 m, `103835` 0.39 -> 0.53 m). Not in the code.
- **Find the take-off spot from the hover scans** (`home_anchor.py` keeps them) in maps built without the flight: 0.5-1.3 m off in 4 of 8 flights. The best and the second-best place
  differ by 0.01-0.05 in inliers, so more matching cannot help. A marker at take-off or a sharper map can.

## 11. Second batch in SITL, and the code on the Nano (2026-12-23)

220 m round trips, `indoor_long_w3`, final code:

| Runs | Fault | Result |
|---|---|---|
| `exq_2` | VIO and lidar out 60-68 s and 230-238 s | landed 0.19 m from take-off (truth) |
| `exq_3` | the same, 100-110 s and 230-250 s, with people | 0.14 m |
| `ext_1` | none | 0.11 m |
| `exs_1`, `exs_2` | VIO gone for good from 60 s | 0.09 m, 0.05 m; EKF error at most 1.66 m |
| `exq_1` | VIO diverged on the ground, before take-off | **stopped for good 58 m from home**, 1.1 m off |
| `exr2_1`, `exr3_1`, `exr3_2` | VIO, lidar and belly camera all out | **PX4 left Offboard after about 7 s** (below) |

- **`exq_1`** hit the 150 m limit for lidar odometry alone (`gauss_odom.py`). It is 300 m now. A mission also no longer starts on lidar odometry
  alone (`mission_start_on_odom False`): on the drone's default odometry it would end after 18 m. RTH and missions in the air may still use it.
- **All position and velocity sources lost:** PX4 drops to Altitude mode. With nobody on the sticks the drone coasts at 0.3-0.9 m/s and reaches a wall within seconds (`exr3_2`
  hit walls, 9 m/s after the impact). The pilot has to take the sticks at once. On the real drone: 0 cases of invalid position in 156 min of airtime (62 logs),
  dead reckoning 3 times, 2.0 s at most.

Time on the Nano, with live VIO running beside it:

| | Before | Now |
|---|---|---|
| `rth.py` `Return.step`, median / max | 11.3 / 89 ms | 11.6 / 80 ms |
| `LocalSubmapOdom.step`, median / p95 / max | 14.7 / 104 / 183 ms | 14.8 / 107 / 159 ms |
| `LidarDrift.step` (`--lidar-drift`), median / p95 / max | - | 22 / 34 / 45 ms (a scan comes every 165 ms) |
| OpenVINS per frame, median / p95 | about 12 / 33-48 ms | 15 / 27 ms (66 ms per frame) |

**Bright window** (bench, camera still, facing the glass front of the hall): the picture is well exposed. The old `fi_max_*` limits left 6-7 features, the new ones 14-22 on nearly the same view,
quality good 100 % of 75 s. Side by side in throwaway containers it was not clear (16 and 14 against 11 and 38), so only motion will settle it. Depth is empty
or reads "far" on the window front: do not count on it to see glass.


## 12. Flight #14 (2026-12-23 14:35): three runs, and what changed after it

Console `20261223_143440`, FC `sess265` log100 / 101 / 103, bags `rec_20261209_103703 / 103908 / 104201` (Jetson clock 14 days behind). Hall map on the Jetson `hall_ba_20261222.npz`; the console log shows all 3 runs matched the small `auto_map_20261216_113648.npz` (1,380-1,387 cells) instead.

| Run | Armed | What happened | Cause |
|---|---|---|---|
| 1, near | 95 s | RTH and landing fine, 0.15 m from the start | - |
| 2, about 14 m out | 151 s | RTH refused at the far end; worked after the pilot moved it. The landing then stopped and the pilot landed it by switch | RTH did not start outside the horizontal fence. A corrupted RC frame read SC "down" for 8 ms and cancelled the landing |
| 3, a bit further than 1 | 82 s | RTH and landing fine | - |

RTH on SC up is always live. The console's DRY-RUN only concerns its own RTH button.

**Changed after it:** RTH may start outside the horizontal fence and only fly towards home; SC must hold a new position for 0.15 s; receiver fix built, not flashed
([kakute-h7.md](../kakute-h7.md)); the map rule below; clocks and log pull ([flight-console.md](../flight-console.md)).

**Map lock.** Run 2's far end is outside every map, and the hall repeats itself: the scans there fit a look-alike 5-14 m away, and two searches that agree prove nothing.
`pos_supervisor.py` now keeps up to 6 joined scans from spots at least 1.5 m apart in the same flight. A place counts only if it also explains those scans, first of all the one from
take-off, and the held place is scored in the same way. The real `AutoMap` class on 15 flights, map `hall_merged_20261220.npz`, 30 passes with two start times, steps of 0.5 s:

| Code | Right place | No lock | Wrong place | Wrong locks |
|---|---|---|---|---|
| flown on flight #14 | 4,088 | 568 | 490 | 3 of 36 |
| now | 4,524 | 556 | 66 | 0 of 29 |
| flown, first lock turned 27 deg / -27 deg | 3,052 / 3,181 | 568 | 1,526 / 1,397 | |
| now, first lock turned 27 deg / -27 deg | 3,304 / 3,553 | 556 | 1,286 / 1,037 | |

A first lock with a wrong heading is still the weak point: hover still for 15 s after take-off, without yawing.

**Which hall map.** Runs of flight #14, maps built without them, 4 start times each, right / none / wrong:

| Map (plus the small ones) | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| `hall_ba_20261222` (on the Jetson that day, never matched) | 422 / 130 / 0 | 805 / 92 / 23 | 389 / 87 / 0 |
| 14 flights solved together | 422 / 130 / 0 | 852 / 68 / 0 | 385 / 83 / 8 |
| `hall_merged_20261220` | 453 / 99 / 0 | 864 / 56 / 0 | 432 / 44 / 0 |

So `hall_merged_20261220.npz` goes back in. It was taken out on 2026-12-22 because it could lock 178 deg wrong; with the new rule that did not happen.
Replays on the real node differ from run to run with the timing of the scans. The code of flight #14 moved the lock 5-6 m wrong in 4 of 6 replays of run 2.

## 13. Flight #15 (2026-12-23 16:46, session 20261223_164353)

Three RTH from the SC switch, three landings. The user measured every landing under 0.4 m from the start. Map `hall_merged_20261220`.

| Run | RTH from | What happened | Distance to home at touchdown, by the EKF |
|---|---|---|---|
| 1, log 16_46_28 | 4.2 m | Fine | 0.27 m |
| 2, log 16_48_33 | 18 m, outside the fence | Took over about 2 s after SC up. The user stood in front: hover from 235 to 242 s, obstacle at 2.0 m, then went on | 0.25 m |
| 3, log 16_51_08 | 16 m | Held 4 s at (5.6, -4.2) m, "no position", then went on by itself | 0.40 m |

So starting RTH outside the fence and the new map rule have now flown. SC did not flicker.

**VIO rejected by its own takeover.** 9 heading rejections ("ydrift", 16-17 deg) in run 1, 3 in run 2, 1 in run 3, with 15-26 features. At takeover `step()` aligned VIO to
the EKF heading, while the check in `on_vio_pose()` compares it with the last lidar heading carried by the gyro. With the two 6-17 deg apart VIO was thrown out about 0.4 s later and
tried again after 2.6 s. The same loop is in flights #11 and #12 after landing. Fix: take the lidar heading at takeover and slew the difference out. Test
`test_vio_takeover_keeps_lidar_heading`: 16 deg apart, 3 rejections before, 0 after. Replays, 8 flights, 3 runs each of old and new
code (48): 25 heading rejections with the old code, 0 with the new. Position error p95 against the truth is the same within the run-to-run spread on 7 flights, and 1.20 m (0.85-3.02) against
2.84 m (2.14-3.09) on #12.2. Source changes 1,088 -> 1,025: most of the switching has other causes. **In the repo, not on the Jetson yet, not flown.**

**The 4 s hold.** One suspicious velocity reading keeps `ekf_vel_suspect` on for 6 s, but RTH gives up after 5 s. The lidar matched 83-98 % of its points and the EKF velocity was at
most about 0.2 m/s from the slope of the position sent to it. Fix (`rth_suspect_lidar_s` 9 s): on a map-locked lidar position RTH goes on at the capped speed for up to 9 s. Regression test only, no replay or SITL. **In the repo, not on the Jetson yet, not flown.**

**Yaw trim: something on the frame turns between flights.** Hover medians from the FC logs:

| Flight | Motor command M1 M2 M3 M4 | Yaw torque | Roll / pitch (deg) |
|---|---|---|---|
| #13.1, 2026-12-21 | 0.425 0.425 0.447 0.447 | -0.008 | -0.2 / 0.3 |
| #14.2, 2026-12-23 14:37 | 0.340 0.351 0.516 0.510 | -0.085 | -0.1 / 1.8 |
| #15.1, 2026-12-23 16:46 | 0.478 0.482 0.334 0.340 | +0.071 | -1.4 / 0.1 |
| #15.3, 2026-12-23 16:51 | 0.516 0.521 0.365 0.371 | +0.076 | -1.3 / -0.4 |

It is steady within every flight and changed between them, once in each direction. That fits an arm turned in its clamp or a motor mount turned on its arm; about 2-3 deg in total would do
it (estimate, from an assumed propeller torque/thrust ratio of 0.018 m). Cause (user, 2026-12-23): the motors looked uneven and were twisted level by hand between flights; twisted again
after #15, not flown since. Target: hover yaw torque within +-0.02, as on #11 to #13. The health report had already warned on flight #14 ("large yaw torque trim", physics FAIL) and nobody read it.

## 14. Flight #16 (2026-12-23 18:49, session 20261223_184912): four RTH, and why they stop to turn

All four landed less than 1 m from the start (user).

| Run | RTH from | To home at the end, by the EKF | Standing still to turn | Same, flown poses replayed: old code | New code |
|---|---|---|---|---|---|
| 1, sess267/log100 | 4.4 m | 0.04 m | 10.7 s | 10.7-10.8 s | 0.2 s |
| 2, log 18_51_19 | 8.4 m | 0.59 m | 7.2 s | 6.7-7.1 s | 0.2 s |
| 3, log 18_53_02 | 6.8 m | 0.22 m | 20.1 s | 19.8 s | 0.9 s |
| 4, log 18_54_50 | 5.9 m | 0.12 m | 14.1 s | 13.7-16.0 s | 0.5-1.0 s |

Causes: RTH moved only within 8.6 deg (start) or 19.5 deg (later) of the way; yaw is capped at 14 deg/s; the nose chased waypoints 0.25-0.33 m away, whose
bearing swings; it braked for every waypoint and while the planner worked. For 48.7 of the 52.1 s the depth camera had seen the next 1.2 m before.
Change: [rth-precision-land.md](../rth-precision-land.md), "Flying while turning".

The replay is open loop: flown poses, flown obstacle bins, 3 start offsets, height set to the flown cruise height. It says what the code would command, not
where the drone would go. Closed loop, kinematic (0.35 s speed lag, 14 deg/s, 3 seeds each):

| Scene | Standing still, old -> new | RTH time, old -> new | Centre to nearest thing, old -> new |
|---|---|---|---|
| straight 5 m | 12.7 -> 0.4 s | 24.5 -> 14.9 s | 5.80 -> 5.80 m |
| corner 4 + 4 m | 10.8 -> 0.4 s | 23.8 -> 15.8 s | 1.81 -> 1.81 m |
| nose turned away | 4.9 -> 0.4 s | 16.0 -> 12.2 s | 3.41 -> 3.41 m |
| pillar on the straight way | 11.8-17.3 -> 3.1 s | 29-36 -> 20-21 s | 1.30 -> 1.26-1.29 m |
| low table only the camera sees | 6.8-7.7 -> 0.4 s | 25-26 -> 18-19 s | 1.17-1.23 -> 1.24 m |

The 3.1 s at the pillar are in front of ground nobody has looked at: wanted. On the Nano the new memory takes 1.1 ms (p99 2.0 ms), 7 times a second.

**VIO** was healthy: 17-18 features (median), and the lidar gave the position for most of the time. Speed error against the EKF, median: 0.135, 0.126, 0.114, 0.090 m/s.
Recording raw images in the bag went along with a slower VIO:

| Run | Images in the bag | VIO rate | Gaps over 150 ms | Longest gap | Lag |
|---|---|---|---|---|---|
| 1 | no | 14.8 Hz | 1 | - | 109 ms |
| 2 | yes | 13.6 Hz | 19 | 0.60 s | 148 ms |
| 3 | yes | 13.3 Hz | 25 | 0.53 s | 160 ms |
| 4 | yes | 12.4 Hz | 29 | 0.80 s | 170 ms |

One flight without images is not proof. `ir_ram_rec.py` kept JPEGs of all four flights in RAM, run 1 included, so the bag does not need the images.

**Yaw torque** 0.046-0.050 in all four (flight #15: 0.071-0.076; target within 0.02): better after the last levelling, still off. The physics check fails
for the same likely reason (motors 1 and 2 at 0.49, 3 and 4 at 0.39).

**VIO from the flight images.** Reference: `lidar_truth.py` in `hall_merged_20261220.npz` (75-92 % of keyframes good). Replays: `vio_offline.py`, flights 2-4 (images in the bag).

| | Error over 1 s, median |
|---|---|
| Flights 1-4, live | 0.126, 0.085, 0.111, 0.110 m |
| Carried by hand, `rec_20261202_111348`, offline | 0.054 m |

- Heading is good (median error at most 0.3 deg over 2 s). The travelled length is not: p10-p90 of VIO length / true length is 0.77-1.42 over 2 s. The EKF scores 0.08-0.11 m
  over 2 s against the same track, so part of the 0.14-0.29 m of VIO is the reference itself. Turning above 12 deg/s: 0.22-0.37 m live.
- Images: no clipping, about 70 points tracked per camera. Live VIO missed 1 % of the bag's frames in flight 1 and 7, 9, 13 % in flights 2-4 (raw images in the bag).
- The flat grey discs in the images are the lamp mask of `rs_ir_pub.py`. Off on two raw walks: 5 s error 0.185 against 0.172 m; fast walk start-to-end 8.9 against 7.1 m. Kept.
- 25 OpenVINS settings (time offset 0-20 ms and estimated, extrinsics estimated, points, grid, clones, SLAM features, pixel noise, chi2, IMU noise, CLAHE, FAST threshold),
  3 flights each: the default gives 0.165-0.180 m (2 s, median) from three start times, the others 0.165-0.224 m. **No clear gain, settings unchanged.** Accelerometer noise x 0.3 makes it diverge.

**PX4 SITL** (v1.17, `indoor`, route out 25 m, RTH 9.8 m, `--exec`): run 1 landed 0.15 m from take-off (truth), 3.0 s standing still. Run 2 gave up 8.6 m from home, "home blocked:
obstacle 0.72 m from home". Nothing was there: a return 7.8 m away, probably the floor seen by a tilted lidar (8 deg at 1.1 m), fell beside home. The old `rth.py` makes the same call at the same
second when it replays the log. Fix: home is judged only from within 4 m (`home_blocked_judge_m`); test `test_floor_echo_beside_home_seen_from_far_does_not_block_home`.

| Run, same route | Landed from take-off (truth) | RTH time | Standing still | Note |
|---|---|---|---|---|
| 1 | 0.15 m | 51 s | 3.0 s | |
| 2 | gave up at 8.6 m | - | 1.5 s | false "home blocked", fixed after this run |
| 3 | 0.16 m | 66 s | 15.6 s | |
| 4 | 0.13 m | 17 s | 0.7 s | RTH from 6.4 m: `mission_nav.py` (with uncommitted changes) found no way to the waypoint for 30 s; counted as FAIL |
| 5 | 0.11 m | 103 s | 18.4 s | back and forth for 60 s in front of a 2.24 m gap |
| 6 | 0.17 m (EKF) | 25 s | 0.3 s | |

Run 5: single noisy scans closed the gap for a moment, RTH took the long way round behind it, and 0.5 s later the gap was open again. Fix: a plan that turns back and is more than 1.5 times
as long (+ 1 m) must stay the only one for 1.5 s (`turn_back_wait_s`). Replaying run 5's log: flying backwards 9-17 s -> 0.9-2.5 s, reversals 9-18 -> 2-6; the flown `rth.py` hovers there and gives up.
Closed loop, kinematic, same room and route with the planner in its thread, 12 seeds at 0.02 / 0.05 m lidar noise, 130 s limit:

| | Home in time | RTH time, median | Standing still, median | Centre to wall, smallest |
|---|---|---|---|---|
| `rth.py` as flown | 0 / 5 of 12 | 130 / 128 s | 101 / 91 s | 1.08 m |
| new | 12 / 12 of 12 | 59 / 66 s | 13 / 21 s | 1.09 m |

What is left of the standing still is the shield: the walls are 1.02-1.2 m away there and it wants 1.20 m. Kept.
**SITL with the final code** (same command, tags `flythru7` to `9`):

| Run | Landed from take-off (truth) | RTH from, time | Standing still | Smallest distance | Note |
|---|---|---|---|---|---|
| 7 | 0.09 m | 6.3 m, 30 s | 9.3 s | 1.20 m | counted FAIL: heading 10 deg off in the simulator put waypoint 3 into the wall, the mission waited 30 s and went home |
| 8 | 0.09 m | 9.8 m, 49 s | 3.4 s | 1.12 m | PASS |
| 9 | 0.08 m | 9.7 m, 51 s | 2.7 s | 1.00 m | PASS |

Run 4's mission stop: the waypoint was too near a wall in the drone's map; `wp_near_wall_m` in [offboard-mission.md](../offboard-mission.md).
Mission `hall_forward_6m` (PX4 v1.18 SITL, nose 178 deg from north): 2 of 2 passed, landed 0.32 and 0.22 m off.

`rth.py`, `offboard_exec.py`, `mission_nav.py` are on the Jetson since 2026-12-23 20:25 (before: `~/drone_ws/backup_20261223_before_f17/`). **Not flown.**

## 15. Flight #17 (2026-12-23 20:32, session 20261223_203152): two RTH, the third arming refused, faster RTH

| Run | RTH from, time | Standing still | Speed, median / largest | Smallest distance | Home (EKF) at touchdown |
|---|---|---|---|---|---|
| 1 | 10.8 m, 36 s | 3.4 s | 0.54 / 0.55 m/s | 2.11 m | 0.42 m |
| 2 | 14.6 m, 62 s | 4.5 s | 0.54 / 0.55 m/s | 1.54 m | 0.17 m |

In flight #16 the four RTH stood still 7-20 s each. Now the speed cap (0.55 m/s) sets the time.

**Third arming.** `fd_motor_failure` from 0.86 s after the disarm of run 2 until the end; kill was off in the log then, and switching it later does not matter. All four BDShot channels fail from
0.32 s after disarm. The Jetson bag shows no FC data for 0.96 s there, and the FC clock 0.85 s behind afterwards (13 wraps of its 16-bit timer). Same in the 3 of 4 silent landings that have a bag;
0 of 13 good landings. Cause: PX4 erases the full parameter sector (`flashfs.c`), and the 1.63 MB image reaches into the same flash bank. AM32 2.22 resets after 0.5 s without signal (`main.c`),
its bootloader stays if the line never goes low (`checkForSignal`). The flash and AM32 part is read from the sources, not measured on the bench. Remedy for now: battery off and on.
Console warning replayed over 14 sessions: speaks in the 3 that had it (14:41, 16:53, 20:37), silent in the other 11. Firmware not changed.

**A stop that was in the flown code.** 5 of 720 simulated RTH hovered 36 s and gave up: next waypoint under 0.40 m away, nose about 19 deg beside it. RTH held the heading
(a bearing that close is noise), the error was too large for the yaw gate and below the 20 deg where flying while turning starts. Now it holds the heading only when the nose is within 8.6 deg.
Same 720 runs (room of the SITL world, 6 speed settings, 120 seeds; drone model with 0.25 s old lidar data and 0.9 m/s2 braking): 715 -> 720 landed, longest standstill 37.9 -> 2.6 s.

**Speed.** EKF against VIO/lidar position in 26 logs: 95 % within 0.24 m at 0.4-0.6 m/s, 0.23 m at 0.6-0.8, 0.22 m at 0.8-1.0; fixes rejected 0.00 / 0.13 / 0.00 %. Same simulation, fixed code:

| Way back / detour | RTH time, median | Centre to wall, smallest | Person appears 1.6 m ahead: passed at |
|---|---|---|---|
| 0.55 / 0.48 m/s | 45 s | 1.09 m | 1.20 m |
| **0.85 / 0.70 m/s** | 37 s | 1.08 m | 1.11 m |
| 1.00 / 0.70 m/s | 35 s | 1.08 m | 1.04 m |

(The person column is from the code before the fix above.) PX4 SITL, same command as section 14, tags `fast1` to `3`: 3 of 3 passed, landed 0.11 / 0.15 / 0.12 m off.
Away from the 2.1 m gap the way home took 18-22 s (25-30 s in runs 7-9). In front of the gap nothing changed (26-31 s in two runs, 23-25 s before): the 1.20 m shield sets the pace there.
Run 2 came to 0.72 m from a wall in its first second: RTH was switched on at 0.6 m/s towards that wall. **Not on the Jetson, not flown.**

## 16. VIO distance: two ideas that failed (2026-12-23)

Reference: lidar track from `lidar_truth.py` in `hall_merged_20261220.npz`. Distance flown in 2 s (0.6-0.7 m and more).

- **Plain stereo odometry on the saved IR pairs** (flight #16, 4 bags; KLT, depth from the pair, PnP, no IMU), windows of 2 s: half of the errors within 14.1 % (90 %: 45 %), 56 of 85 windows usable.
  OpenVINS on the same flights: 10.9 % (31 %), 82 of 85. The EKF: 5.2 % (14.5 %). Stereo alone is no replacement and too weak as a scale check.
- **Learn the scale of OpenVINS during the flight, use it when the lidar is lost.** The error is not constant: 18 flights, 552 windows, 11.9 % as it is, 12.6 % with the learned scale. First against second half of a
  flight, for example: 1.21 / 1.03, 0.83 / 0.96, 1.11 / 0.88.

Left for places without a map: lidar odometry (`--lidar-drift`) on real bags.

## 17. FC firmware against the freeze after a landing (2026-12-23, built, not flashed)

- PX4 v1.18 already erases the parameter sector at boot when the next save would not fit. That covers one save per boot; every landing saves, so the second or a later landing still hits the erase.
- An entry with all 990 parameters is about 20.9 KB, so 6 fit in the 128 KB sector (30 if only the 200 changed ones were stored). 4 dead landings in 26 fits the 6; which set is stored was not read from the FC.
- `param_two_sectors_v1.18.0.patch`: second sector, the unused one erased at boot, old copy retired after the new one is written. Laptop test and numbers: real/firmware/px4_kakuteh7/README.md.
- Not measured: the erase time and the extra boot time (about 1 s when a boot erases) on the board.

## 18. Lidar odometry on real flights without a saved map (2026-12-23): no clear gain

`--lidar-drift` on against off, replays started with no saved map, 14 flights (2026-12-19 to 12-23), 2 runs each:

| mean over 14 flights | off | on | difference | better / worse by over 0.05 m |
|---|---|---|---|---|
| position error, median | 0.50 m | 0.51 m | +0.02 +- 0.10 m | 8 / 6 |
| position error, 95 % | 1.10 m | 0.95 m | -0.16 +- 0.11 m | 11 / 3 |
| error at home | 0.75 m | 0.80 m | +0.06 +- 0.10 m | 7 / 5 |

The first 4 flights alone looked good (95 %: 1.37 -> 0.90 m); the other 10 did not confirm it. Stays off. Eleven settings of the odometry alone (weights, speed noise, calibration)
all end near 1 m at the 95th percentile over a flight; trusting the speed 4 times less makes it 1.5 m.

## 19. Heading (2026-12-23)

- **Bug, fixed, not on the Jetson, not flown:** a gap over 0.1 s in the FC data dropped the turn made during it from the gyro heading (`gyro_yaw_at`, which carries lidar and VIO fixes to now).
  Gaps cut into 8 flights while turning, error at the median / 95 %: 0.3 s 4.4 / 12.4 deg, 0.6 s 8.2 / 21.4 deg. With the FC's own attitude before and after the gap: 0.0 / 0.2 and 0.1 / 0.3 deg.
  Flown: flight #16 run 4 had gaps of 0.60 and 0.67 s with 8.0 and 9.3 deg of turn. Code `yaw_over_gap()`, test `test_gyro_gap.py`.
  Replay of that run with the hall map, 6 times each, old -> new: position error 0.54 -> 0.36 m (median), 1.25 -> 0.90 m (95 %); 2 of the 6 old runs were 0.85-0.93 m off at home, no new one over 0.27 m.
  Two other flights (2 runs each) show no clear change.
- **The freezes come from raw images in the bag** (section "VIO rate" above): in the 3 runs with images, camera, lidar and FC data stopped together, up to 0.8 s, and the position to the FC paused up to 0.93 s.
  In the other bags from 2026-12-09 on, camera and lidar never paused over 0.35 s. Flight #17, images kept in RAM, had none.
- **The hall map is not bent.** In calm flight the gyro and the camera agree with each other and differ from the lidar heading by 1-3 deg. A heading error per place (cells of 1, 2, 3 m), learnt on the other flights,
  explains nothing in a flight left out (-18, -10, -15 %). It is noise of the lidar heading.

## 20. Flight #17 run 2 landed 1.2-1.5 m off and did not know it (2026-12-23)

Pilot: 1.2-1.5 m beside the take-off spot after the RTH from the far, hard place. The EKF said 0.17 m. Bag rec_20261223_133433, times from arming.

- **46-142 s: no usable map fix.** The flight went where the scans no longer fit `hall_merged_20261220`. It flew about 45 m on VIO. `pos_std` sent to the EKF stayed at 0.35 m the whole time.
- **The heading was 13-19 deg off over home**: three map fixes 13-19 deg, take-off scans against landing scans 17-18 deg, wall direction 18 deg (section 22).
- **How far off, by lidar:** north and a little west for certain. The distance is not: 2.0 m by the hall map, about 2.5 m by take-off against landing scans, whose fit is nearly as good from 1.25 to
  3.25 m (walls run north-south there). The pilot's 1.2-1.5 m is the number to use. A taped landing spot would settle it.
- **Bug, fixed, not on the Jetson, not flown:** over home the map found the drone 3 times (142.6, 146.4, 148.1 s; 78-82 % inliers), 1.7 m from the EKF. The next scan was matched from a start shortened to
  0.45 m of that correction (`lidar_prior_err_cap`), found no walls, and the fix was gone. The same fault was fixed earlier only for relocks with 85 % inliers or more (test RT-03a).
  Now the full correction is tried as a second start and the scan decides (`map_prior_full()`). On the 40 scans after the first relock: 0 found the place from the shortened start, 40 from the full one.
- **RTH landed on a position known to be wrong, fixed, not flown:** the 1.7 m still owed to the EKF (`corr_m`) never reached RTH. It waited its 3 s and went down. Now it stays over home while more than
  0.30 m is owed, at most 15 s (`map_owed_max_m`, `map_owed_wait_s`), then lands as before.
- **Replay cannot judge this flight:** started in the air, the node locks into different look-alike places from run to run, old code and new.
- The home snapshot refused 19 of 19 matches (search limit 1.5 m, heading limit 12 deg). With 3 m and 22 deg it locks, at 2.7 m, and changes nothing on 13 other flights. Not changed: against the pilot's
  number it would overshoot. Decide after a taped landing.

Tests: `test_relock_follow.py`.

## 21. RTH in narrow gaps and round a person (2026-12-23), simulated only, not flown

Closed-loop room of `test_rth_fly_through.py` with a 2.24 m gap between a block and the wall.

| Case | before | now |
|---|---|---|
| 4.5 m around the gap | 14 s | 10 s |
| whole way home, 150 runs | 37 s, 1.5 s standing | 34 s, 0.3 s standing |
| way out flown 0.95 m from the wall | 0 of 8 came home | 8 of 8 |
| person standing in the gap | 0 of 40 came home | 38 of 40; 2 hold in the air |

- The 1.20 m shield also braked for wall points diagonally ahead. What lies more than 45 deg off the way may now come as near as it is, not under 1.00 m (`_side_relief()`); what lies ahead keeps 1.20 m,
  and with a moving person near nothing is relaxed. Nearest wall 1.05 m (1.08 m before), nearest to the person 1.05 m (1.13 m before).
- A breadcrumb nearer than 1.20 m to a wall counts as reached from 0.60 m.
- A blocked breadcrumb was replaced by a point 0.2 m away, which counted as a way. After 8 s of standing still RTH now aims 3 m further along, or at home if home is near.

## 22. Research on recorded flights (2026-12-23/24), nothing flown

Truth is the lidar track against the hall map, good to about 0.1-0.35 m.

| Test | Result |
|---|---|
| Dead reckoning without a map, 17 flights, median position error | VIO 0.92 m (6.2 % of the way), belly speed + VIO heading 0.57 m (4.2 %), belly speed + wall heading 0.59 m |
| Heading from wall directions | 3-4 deg per window; 15 of 17 flights with artificial drift came back to 1-5 deg; failed on flight #12 |
| VIO and belly speed within 15 % of each other | length error 5.7-7.4 %, otherwise 8.5-12.4 % |
| Lidar pictures, start 0.3-1.2 m off, wide search | 0.27 m median, 25 % over 0.5 m, no score separates good from bad. Exact start: 0.12 m, 1 % |
| Lidar pictures in order on the way back, 14 flights | home error 0.89 -> 0.54 m median, 2.09 -> 1.80 m worst |
| Taught on one flight, repeated on another, 24 pairs | end error 0.83 -> 0.54 m median, but over 1 m in 38 % (12 % without) |
| Floor pictures at home, flight #12 video, SIFT | 0 wrong in 249 frames over 2.5 m away, found in 46 of 138 within 1 m, 0-5 of 24-26 in the last 14 s of landing |
| Stereo row search, flight #16 images | near points (8 px or more) 10 % of all, KLT loses or misplaces half of them. Seeding a test OpenVINS with it: 10 s error 0.605 -> 0.613, 0.566 -> 0.660, 0.450 -> 0.500 m |
| Gyro-seeded tracking at 30-45 deg/s, 61 pairs | 70 % with and without |
| 14 real stops | 0.52 s x speed; 13 longer than the formula, at most 0.068 m |
| Tag gate | tag 1.2 m from the believed home accepted, 1.3 m refused |

Section 20's re-lock change: no measurable difference in 36 replays of 6 flights. Section 21's RTH: PX4 SITL 3 of 3 (46.7, 42.3, 42.8 m flown), landed 0.18, 0.14, 0.16 m from take-off by the simulator truth.
Nearest pass to the last waypoint 0.65, 0.79, 0.74 m (cause not checked; it may be the distance kept from the wall). Full test suite: 1026 passed.

## 23. Silent depth camera, fence, tag gate (2026-12-24), written, not flown

- **Real flights:** depth stream never lost in 1,612 airborne console samples, 6 flights (Dec 20-23), so the new rule would not have acted once.
- **SITL now reads the obstacle state file as the drone does** (it used the topic, which has no depth flag). `touch logs/vio_px4_<tag>_depth_off`
  silences the D430. Camera fine (dep1): 0 of 2,183 ticks blind, landed 0.145 m from take-off.
- **Depth silent for good from 6 m out**, mission turns home after 3.3 s at 0.30 m/s at most:

| Version | Result (simulator truth) |
|---|---|
| Look 0.8 m ahead, 0.6 m wide | stuck 0.57 m from home: it looked past home, where nobody had seen the ground |
| Look no further than home | 0.125 m; 0.137 m after standing 36.5 s, 0.1-0.2 m beside its own way out |
| Strip 0.2 m wide instead of 0.6 m | 0.050, 0.161, 0.100 m, standing 0.2-0.4 s |

  The script prints FAIL for these runs because the mission is cut short 10 m from its last waypoint, as intended.
- **Cost of the narrow strip:** the edge of the frame may pass up to about 0.2 m beside proven ground, at 0.30 m/s with the lidar shield on.
- **Not covered:** a frozen picture that keeps arriving, holes on blank walls (`depth_front` is logged to find a limit), more than 180 s since the
  ground was seen, and searching for a tag that is out of view.
- Tests: `real/laptop/test_depth_health.py`; each of the six changes was switched off once and a test failed each time.

## 24. Battery for the way home (2026-12-24), written, not flown

- Rule and numbers: docs/battery-endurance.md "Way home". The first version assumed 0.50 m/s; a return at 0.45 m/s + 45 s from 106 m would have landed
  with 4 %, below the FC's own landing at 7 %, so it is 0.45 m/s now.
- **SITL with a battery that runs down** (`BAT_REQ=" "`, `SIM_BAT_DRAIN 165`): "16 % battery left, 6 m home needs 8 % + 10 % reserve", landed 0.095 m
  from take-off. With `SIM_BAT_DRAIN 200` the mission ended first with 24 % left and the rule stayed quiet. `BAT1_V_EMPTY 3.8` is needed, or
  the older 3.60 V/cell rule fires at 39 %.
- **Seen on the way:** a waypoint 10 m out, 1.2 m from a wall, was given up as unreachable. The EKF heading was 7 deg off, which moves it about 1.3 m,
  into the wall. Refusing was right; only a reference at B cures it.
- Tests: `real/laptop/test_return_charge.py`.

## 25. A second printed sheet for B, and looking for it (2026-12-24), written, not flown

- **Sheet B:** same layout as sheet A, other codes: 104 (big, our own), 4 (middle), 36 (aft). Every code differs from every other by at least 5 of 16
  bits in any rotation. The first choice for the big code was read by mistake on 9 of 15,690 real floor pictures (53 belly video files of December,
  every 6th frame); the one used now 0 times. So the codes were picked by what our own floors look like, not only by distance.
- **Looking for it:** the belly picture reaches 1.48 m per metre of height to the sides, 0.61 m ahead and behind. One turn on the spot (200 deg at 15 deg/s,
  13 s) covers a disc, so no search flight sideways is needed.
- **Rendered pictures, the real detector and MissionNav, a simple drone model** (`python3 real/laptop/test_delivery_marker.py`), sheet 0.5 / 1.0 / 1.3 / 1.5 m from
  where the drone believes it is, 12 directions each: delivered 48 of 48, within 0.03 m, at most 20 s. The same with attitude up to 0.2 s old and
  pictures 0.05-0.10 s old. An earlier run at 1.7 m: 8 of 12, the other 4 delivered nothing.
- **PX4 v1.18 + Gazebo** (`scripts/mission_sitl_test.py --case sitl_marker_...`), distance from the sheet's centre at delivery, simulator truth:

| Sheet lies | Delivered from its centre | Landed at home |
|---|---|---|
| 0.50 m from the waypoint, 4 runs | 0.050, 0.040, 0.040, 0.041 m | 0.138-0.210 m |
| 1.06 m from the waypoint, 4 runs | 0.097, 0.084, 0.073, 0.091 m | 0.088-0.138 m |
| no sheet, 3 runs | nothing delivered | 0.060-0.157 m |

  A fourth run without a sheet, and the first runs with one, count for nothing: the script fed no attitude, so the executive refused every fix. The refusal
  was right but the message said "not seen"; it now says "seen but refused (attitude_stale)".
- **What the simulation leaves out:** blur, sun on the paper, the real camera calibration and mount, and wind under the drone lifting the paper: tape it down.
- **Limit:** more than about 1.5 m of position error at B is not covered; the box then comes home.
- Tests: `real/laptop/test_delivery_marker.py`; each of the ten changes was switched off once and a test failed each time.

## 26. How far off the position may be, and looking for sheet A at home (2026-12-24), written, not flown

- **Why:** without a lidar map fix the supervisor reports a fixed 0.35 m. On flight #17.2 that stood for 95 s and the drone landed 1.2-1.5 m off.
- **Measured** on 17 flights with a lidar reference: from any moment on, VIO and belly velocity alone against the reference, 9 times out of 10 within:

| Way flown since then | VIO | Belly | Mean of both | Fixed 0.35 m is right in | Rule below is right in |
|---|---|---|---|---|---|
| 1-2 m | 0.76 m | 0.70 m | 0.58 m | 70 % | 95 % |
| 4-7 m | 1.19 m | 1.16 m | 0.96 m | 32 % | 94 % |
| 10-15 m (15 flights) | 2.33 m | 2.19 m | 1.77 m | 14 % | 86 % |
| 20-30 m (8 flights) | 2.65 m | 1.95 m | 1.91 m | 4 % | 97 % |

  The last two columns count the mean of both. For VIO alone the rule is right in 72-90 %; the EKF, which gets both, lies between.
- **Rule:** 0.25 m + 0.40 m x sqrt(metres since the last map fix). Leaving one flight out of the fit each time: 90 % on average,
  64 % on the worst flight. A straight line fits worse (error score 0.093 against 0.085). Watching whether VIO and belly disagree helps by 12 % only, so it is left out.
- **Flight #17.2 is out of the fit:** its reference jumps 4.5 m between 24 and 27 s while VIO, belly and EKF move on smoothly (the hall repeats itself), and has no fix for 90 s.
- **In the code** (`offboard_exec.PositionError`, `safety.pos_err_m`): 0.30 m for the map fix itself is added, a fix counts only when the EKF has taken it (at most 0.3 m
  still owed), and home taken before the first fix stays doubtful until its lidar picture matches.
- **What it would have said at landing**, against what is known: #17.2 2.9 m (1.2-1.5 m), #12.1 0.39 m (0.1-0.4 m), #12.2 0.39 m (about 0.35 m), #15.1-3 0.39 m (under 0.4 m).
  **Too small on #12.3:** 0.65 m against 1.1 m. It cannot know about a map lock at the wrong place.
- **Used at home:** with pad guidance on, no sheet in view and more than 0.70 m of doubt, RTH turns once on the spot (360 deg, 24 s) before it lands without the sheet.
  The console says "Home may be N metres off. Watch the landing."
- **First version stopped and waited for the pilot:** the turn passed a heading with an unknown sector. Now it goes on turning, at cruise height, and a full circle ends
  at the heading that was clear before.
- **PX4 v1.18 + Gazebo** (`scripts/mission_sitl_test.py --case sitl_home_drift...`), the position drifts 1.2 m during the flight, no lidar map, simulator truth at landing:

| Case | Landed from the take-off spot |
|---|---|
| Sheet A in view from the side, 3 runs, no turn needed | 0.023, 0.014, 0.022 m |
| Sheet A out of view ahead, 3 runs, found by the turn | 0.017, 0.020, 0.019 m |
| No sheet, 2 runs, full turn, then landed as before | 1.47, 1.52 m |

  Two earlier runs with the sheet landed 1.16 and 0.90 m off because the script handed the fix over without its time, so it counted as stale.
- Tests: `real/laptop/test_position_error.py`.

## 27. Stopping distance (2026-12-24), written, not flown

- **How the drone answers a speed command**, fitted on 973 s of 24 automatic flights, error 0.024 m/s on parts not used for the fit: 0.10 s delay, 1.67 m/s2 per m/s,
  tilt bandwidth 6.3 rad/s. A hard stop takes **0.68 s x speed**: 0.34 m from 0.5 m/s, 0.58 m from 0.85 m/s. The code counted on 0.23 and 0.51 m.
  The 14 stops found in the logs (0.52-0.59 s at 0.2-0.5 m/s) look shorter because the command was already falling. Fastest real automatic flight so far: 0.69 m/s.
- **How old the picture is** (4 bags): the lidar turns 6.06 times a second, so a scan comes 0.166 s after its start and is 0.23 s old (median), 0.31 s (90 %), 0.34 s (99 %)
  when the obstacle message goes out. Nothing counted this.
- **Slowing with the distance alone overshoots**, because the drone is about 1 s behind. `_obstacle_limit` now uses the real speed as well (`stop_time_s` 0.68, `obs_lag_s` 0.35,
  `stop_gain` 3.0; the age of the bins is added).
- **Closest distance of the drone's centre** (propellers reach 0.40 m), worst of 30, measured response and lidar timing, this last layer alone
  (`python3 real/laptop/test_stopping_distance.py`):

| Something appears | 0.3 m/s, now / before | 0.5 m/s | 0.85 m/s |
|---|---|---|---|
| 1.8 m ahead | 0.82 / 0.60 m | 0.82 / 0.45 m | 0.78 / 0.22 m |
| 1.4 m ahead | 0.82 / 0.60 m | 0.81 / 0.45 m | 0.48 / 0.19 m |
| 1.8 m ahead and walks on towards the drone at 1 m/s | 0.35 / 0.30 m | 0.15 / 0.02 m | hit / hit |

  Before a known wall it was never that bad in flight: RTH plans with 1.2 m and slows earlier.
- **Limit:** stopping is not enough when somebody walks towards the drone from less than about 2 m. Keep people 3 m away from its path at 0.85 m/s.
- **PX4 v1.18 + Gazebo** (`--case sitl_sudden_obstacle`), RTH, something appears 1.8 m ahead: closest 0.72, 0.73, 0.73 m at 0.80-0.82 m/s and 0.75, 0.74 m at 0.62 m/s; landed 0.15-0.18 m from take-off.
- **Narrow gap (2.1 m) and full route with VIO in SITL**, 2 runs: passed in the same time as the 3 runs with the old rule, landed 0.165 and 0.133 m from take-off (before 0.144-0.177 m).
- **Old bins looked new:** when no new scan came, `obstacle_px4.py` wrote the last bins again with the time of now, for up to 1 s. They keep their own time now.
- Tests: `real/laptop/test_stopping_distance.py`.

## 28. Frozen depth picture; and why the map search stays as it is (2026-12-24)

**Frozen depth picture: written, not flown.** A camera or driver that hangs can send its last picture again and again with a new time stamp. That passed as live.

- A live D430 never repeats a picture: in 116 pairs of frames of a still desk (`data_bench/depth_cap`) at least 67 % of the pixels changed, none was the same.
- `obstacle_px4.same_picture` drops a picture equal to the one before (every 16th pixel). After 0.5 s the depth camera counts as silent, and the protection of section 20
  takes over: slow, only over ground already seen, home after 3 s. `depth_same` in the state file counts them.
- Real node, ROS, made-up camera and lidar: "lost" 0.57 s after the picture froze, back 0.16 s after it moved.
- Not covered: an empty picture (all 0), and holes on blank walls. Test: `real/laptop/test_depth_health.py`.

**Map search: three ideas, none kept.** Maps made without the flight under test. "Mirrored" = the hall turned into its mirror image, where every lock is wrong.

| Idea | Right locks | Mirrored hall | Verdict |
|---|---|---|---|
| Three searches that agree, with looser limits | 53 of 56 instead of 35 | 26 of 56 false | dangerous |
| Never stop searching (today: 8 tries or 30 s) | 10 of 49 come after 60 s | 3 of 52 false, all after 45 s | the node, replayed 6 times on the flight with the most to win, never changed maps |
| Use scans with fewer than 24 points: from 20 / 16 / 12 / 8 | 47 / 48 / 49 / 47 of 64, today 49 | 12 and 16: 4 of 52 instead of 3 | no more locks, more wrong ones 6-7 m along the hall |

- **Check every future lock rule on the mirrored hall.** The best-looking rule was the worst one.
- **The wrong lock of flight #12.3 is covered** by "must explain the earlier scans": 0 of 56 wrong on keyframes. With the node's own scans and no limit on the tries 1 of 50 locks, 97 s into flight #15 (`rec_20261223_133433` left out, its reference is wrong).
- **Few points:** 37-54 % of the scans of flights #15-17 have fewer than 24 of 360 beams. The hall is too big and open for the S2.
- **Replays scatter:** the same code on `rec_20261209_103703` ends 0.2 to 2.1 m from home. Three runs per version cannot show a difference there.
- Two mistakes on the way: the replay runs on its own clock, so the first scoring with the node's scans compared with the wrong moment (11 "wrong" locks, really 3);
  and three runs split cleanly between two versions with the same code path, by chance.

## 29. Bent routes do not help; the belly camera sits 9 deg off its calibration (2026-12-24)

**Bent routes (idea 7): do not fly them on purpose.** Measured on 17 flights with the lidar as reference, not in SITL: simulated VIO drifts about 0.2 %, the real one 4-6 %.

- At the same 10-16 m flown, the mean of VIO and belly camera ends 0.59 m off when the way folds back, 1.05 m on a straight. That is the shorter distance between the ends, not less drift:
  for a fixed A and B, 20 m apart, the fitted 90 % bound is 2.43 m straight and 2.67 m with a 40 % longer bent way.
- So a bend costs about 10 % unless something there corrects the position: a tag, a mapped corner. Tags stay the way (idea 1).
- The error estimate of section 26 stays: adding the straight distance to it fits no better (loss 0.0838 against 0.0848).

**Belly camera: turned about 9 deg on the drone since the calibration of 2026-12-12.** Calibration corrected, not on the Jetson, not flown.

| Way of measuring, 2026-12-18 to 12-23 | Angle |
|---|---|
| Raw belly way against the lidar, 16 flights | 8.9 deg, middle half 8.2-9.7 |
| Picture motion against the gyro while the drone tilts, 10 logs, no position used | 9.9 deg in the median, 5.3-15.3 |

- Two independent ways agree and every session shows it, so it is the camera and not the lidar heading. When it moved between 12-12 and 12-18 is not known.
- `belly_calib.json`: `Q` and `Ag` turned by 9 deg, lens gain and lever as before.
- Belly camera alone against the lidar (legs of 2-12 m): 0.96 -> 0.55 m (mean of the 16 flight medians), better in 16 of 16 flights.
- **In flight it wins little**, because `--online-cal` already learns the angle after each VIO start: first 20 s 0.570 -> 0.553 m (better in 12 of 15), nothing after that.
- **It matters for the printed sheets:** `pad.py` uses the same file and nothing learns there. Heading from a sheet was 9 deg off, the place 0.16 m off for a sheet 1 m to the side.
- The distance reads about 5 % long (0.952 needed, 0.86-1.03 per flight). Not changed: the gyro says the lens gain is right or even the other way, and `--online-cal` handles it.
- Check after flights: `python3 real/laptop/analysis/belly_angle.py`, or `cal_deg` on the console: it should now settle near 0, not -10. Over 5 deg = the camera moved again.
- Tests: `real/laptop/test_belly_angle.py`. Two tests looked at one picture angle only and now look at 36.
- **Found on the way:** marker 23 (aft) alone is missed in 23-28 % of the directions at 0.7 m, with the old and the new angle. And the relocaliser on floor pictures
  (`visual_reloc.py`, off in flight) takes the wrong floor tile in 2-4 of 12 single pictures at most angles; its test only passed at the old angle. Fix before switching it on.

## 30. Lidar pictures along the way out, for places without a map (2026-12-24)

Idea 8. `real/jetson/trail_anchor.py`, switch `--trail-anchor`, **off by default, not on the Jetson, not flown.**

**What it does.** One lidar picture per metre on the way out. On the way back the last 1.2 s of scans are matched to the nearest picture once a second, and half of the difference is taken over.
RTH aims at home corrected by it, until the home picture (`home_anchor.py`) matches and takes over.

Error against the lidar track over the hall map, once back within 2 m of the start (after more than 4 m away). Real scans, the real classes:

| Position the drone would have | Nothing | Home picture (today) | Home picture + way-out pictures |
|---|---|---|---|
| **No map**: belly speed + VIO heading, 13 flights, median / mean / worst | 0.91 / 0.97 / 1.91 m | 0.54 / 0.77 / 1.91 m | **0.31 / 0.51 / 1.63 m** |
| **Hall map in use**: the EKF as flown, 14 flights | 0.29 / 0.45 / 1.18 m | 0.34 / 0.44 / 1.18 m | 0.37 / 0.55 / 2.36 m |

- So it is used **only if no map has given the position since arming**. A map moves the EKF in flight, and pictures from before and after do not fit together: on `rec_20261223_094834`
  they would have put home 2.4 m wrong, where the drone landed under 0.4 m off (measured by the user). The first version only looked at the present moment and could have started when the map dropped out.
- Flight #17.1 (`133224`) shows the use best: 1.75 m off at the end, the home picture never matched, with the way-out pictures 0.16 m. It needs corrections up to 3 m; with the 1.6 m of the home picture it got none.
- **No rule to withhold matches is needed.** Votes of 3 or 5 matches (0.52 m) and unique matches only (0.80 m) are worse than taking half of every accepted match (0.41 m): they throw good ones away.
  Settings hardly matter: pictures every 0.7-1.5 m, a match every 2nd to 8th scan, gain 0.25-1 all give 0.34-0.46 m.
- **Wrong place:** with mirrored pictures 16 matches in 17 flights were accepted, with the real ones about 700. The worst flight got 0.06 m worse.
- **Left over:** `20261221_122849` stays 1.6 m off: it matches pictures it took when it had already drifted, very well, and so keeps the drift. Trying the earliest picture near first, with a wider
  search (1.2 m), gave 0.78 m there, but 15 of 17 matches it found more than 1 m away were wrong, another flight became 2 m off, and it accepted a mirrored room in the test. Rejected.
- **The reference is wrong on flight #12.3** (`rec_20261220_092257`), so it is left out above. It puts the landing 0.41 m from take-off; the scans at landing against those at take-off say 1.27 m
  (56 % of the points fit, 13 % at the reference), the pilot saw 1.1 m. The pictures were right to about 0.1 m there. Section 26 (error estimate) and 29 (belly angle) hold without that flight:
  right in 85-95 % of cases, belly camera 0.93 -> 0.55 m in 15 of 15 flights.
- **PX4 SITL**, indoor world, no map, VIO made to drift (5 %, 4 deg/min), 12 m out and back, RTH through `offboard_node.py`:

| | Runs | Off course on reaching home | Landed from the take-off point |
|---|---|---|---|
| Home picture only | 2 | about 0.6 m, corrected over home by a second leg | 0.08, 0.05 m |
| With the way-out pictures | 3 | corrected from 8 m out, no second leg in the 2 runs looked at; landing starts 4 s sooner | 0.22, 0.14, 0.19 m |

  The landing is about 0.1 m less exact: it follows the first match of the home picture instead of a refined one. All under 0.3 m, not tuned on so few runs.
  A longer route (past a bare wall) failed without the pictures too: VIO had 3 points left and nothing else carries the position without a map.
- Once the home picture has matched, a short pause of it does not bring the way-out pictures back.
- Cost on the laptop: 1 ms per match, 5-17 ms when a new picture is first used. Measure on the Nano before the first flight.
- If a map takes over later, the pictures stay in use as long as they match; when they fall silent the correction is taken back, because RTH keeps the last one and the EKF has moved.
- Found on the way: without map, self-map and `--lidar-drift` the node did not listen to the scanner, so the switch would have done nothing. Fixed, with a test.
- My first figures were wrong (a sign in the test script, up to 6.9 m of drift). They were caught because they did not reproduce section 22.
- Replay: `scripts/ros.sh python3 real/laptop/analysis/trail_anchor_replay.py data_bench/lidar_truth_20261224`. Tests: `real/laptop/test_trail_anchor.py`.

## 31. Heading without a map: walls, gyro and the FC's gyro bias (2026-12-24)

No code or parameter changed. Heading error against the lidar reference, 14-15 flights without the ones whose reference is wrong. The reference itself is only good to about 3 deg.

| Heading from | Error at the end, rms | Note |
|---|---|---|
| VIO | 5.9 deg | worst moments 15-19 deg, in turns |
| Wall directions (idea 9) | median 3.9 deg, VIO 3.5 deg | **no gain, rejected** |
| Lidar odometry | median 3.0 deg | one flight 65 deg off (`rec_20261223_133224`) |
| FC gyro, EKF bias frozen at arming | 7.9 deg | |
| FC gyro, bias measured standing still | 4.5 deg | a scale correction (-0.5 %) learnt on the other flights did not help |

**The FC's gyro bias estimate wanders in flight; the sensor does not.**
- Standing still before arming, the raw z gyro reads 0.024-0.069 deg/s (5 flights). After landing, `/fmu_imu` plus the EKF's last bias gives 0.047-0.074 deg/s on 11 flights
  (0.047-0.051 on 12-19 to 12-21, 0.062-0.074 on 12-23). No reference track is needed for this.
- In flight the EKF moves it between -0.22 and +0.27 deg/s. 0.2 deg/s is 12 deg in a minute. `/fmu_imu` has this bias already taken out, so VIO is fed a gyro whose zero point moves.
- Cause: noisy heading fixes. A two-state copy of the filter (heading, bias), fed the logged gyro and heading fixes, follows the FC's bias with a correlation of 0.8 or more on 11 of 14 flights.
- **Lower `EKF2_GYR_B_NOISE` (0.001 now): not recommended.** In that copy 0.0002 makes the bias 3 times steadier, but the heading is 0.6 deg worse while fixes arrive (1.09 -> 1.67 deg rms), and
  with the map gone for the last 60 s the gain is 1.0 deg with a 95 % range of -2.5 to +0.2 deg.
- **Bias from standing still, map gone for 60 s:** 7.4 -> 4.9 deg rms, change -1.7 deg (95 % range -3.0 to -0.5). The Jetson cannot do this today: it does not get the EKF's bias.
  It needs `estimator_sensor_bias` over uXRCE-DDS, so a new FC build. Worth adding when the FC is flashed for another reason, not on its own.
- Position by belly speed (14 flights, error at the end, mean): VIO heading 0.93 m, gyro at rest bias 0.74 m, gyro pulled to VIO over 150 s 0.71 m (change -0.21 m, 95 % range -0.44 to -0.02).
  The gain is on long stretches (`rec_20261221_122849` 1.73 -> 1.02 m); on the 5 flights with a complete reference it is 0.12 m worse. Over 100-150 s the headings are equal (VIO 4.5, gyro 5.2 deg, 5 flights).

**Floor picture at home (idea 10): not built.** It finds home in 46 of 138 frames within 1 m and in almost none while landing. The printed sheet does the same job.

**Trail anchor after the change of section 30** (off for good once a map was used), 2 SITL runs without a map: PASS, 0.13 and 0.24 m from take-off.

## 32. Reading all changes since `6aa2a7e` together (2026-12-24)

Three faults between changes that had each been tested alone. All fixed, not on the Jetson, not flown.

- **Lidar odometry counted as a map** (`offboard_node.py`, `startswith("lidar")`): one moment of `lidar_odom`, which steps in when VIO drops out, would have switched the way-out pictures off for the flight.
  Now only `lidar` and `lidar_r2` count, and not a map built in this flight (`map_self` in `.vio_px4.json`): that one is drawn in the EKF's own frame.
- **D430 silent on the way home with a corrected home:** "look no further than home" used the uncorrected home, so RTH could stop short of the real one, or skip the look over the wrong place.
- **The backup command in the flight #18 checklist** left out `vio_bench.sh`, which `sync.sh` overwrites.

SITL without a saved map, the drone's own in-flight map as set up by default, take-off to landing: pictures on 0.120, 0.131 m (correcting from 8 m out); off 0.105 m and one stop 8 m from home.
The stop: VIO had 1 feature in front of the bare far wall, no position source for 5 s, so the drone held. The simulator has no belly camera; the real RTH goes on with belly speed.

All 13 scenarios of `scripts/mission_sitl_test.py` (PX4 v1.18 + Gazebo), 1 run each, with every change in: 13 passed, 0 contacts. Landings 0.02-0.20 m from take-off. Exceptions: 1.13 m in the case with
a position 1.2 m wrong and no sheet (expected, the console warns), and the pilot take-over case, which does not measure a landing.
Deliveries over a moved sheet 0.096 m (0.50 m away) and 0.030 m (1.06 m away) from its centre; no sheet, no delivery.
This runner calls the executive directly; `offboard_node.py` is covered by the 4 runs above and the unit tests.

## 33. Teach once, repeat: is a map from one flight enough? (2026-12-24)

A delivery flies the same way again. Test: a map from each of 16 single flights, built only from what the drone knew itself, every other flight scored on it. Not flown.

**Following it, started at the right place** (window 1.2 s, fit 0.5, error against the lidar truth, positions within 1 m of the taught way):

| Map | Scans with a fix | Error median / 95 % |
|---|---|---|
| none, dead reckoning (all positions) | 0 % | 0.63 / 1.65 m |
| hall map from many flights (all positions) | 65 % | 0.55 / 2.35 m |
| one flight, first 20 s of hover only (what the drone builds itself) | 51 % | 0.47 / 1.45 m |
| one flight, whole way, raw motion | 67 % | 0.58 / 1.80 m |
| one flight, whole way, cleaned on the laptop | 70 % | 0.44 / 1.64 m |

At 2-4 m beside the taught way the cleaned map gives a fix in 31 % of the scans, beyond 4 m in 7 %. Cleaning brings more fixes, hardly less error, so no laptop step was added.

**Finding the place after take-off is the weak part.** On one-flight maps the right place was the best one in 76-82 % of the tries at the taught spot, but only 30 % passed the limits.
New rule in `AutoMap` (`START_*`): on a map from one flight, within 1.2 m of the spot where that flight took off, at any heading, a fit of 0.25 is enough. The lead over every other place
(0.09) and two agreeing windows stay as they were. Maps from several flights are not affected (hall map: identical result).

| Real `AutoMap` | Old rule | New rule |
|---|---|---|
| Joined scans, take-off within 1 m of the taught one, 285 passes | 143 locks, 2 wrong adoptions | 178 locks, 2 wrong |
| The node's own single scans, 366 passes | 176 right, 16 wrong, 11 s median | 209 right, 17 wrong, 7 s |
| Tries from more than 2 m away accepted by the new rule alone | - | 0.1 % of 1,812 |

- A first idea, the same with the heading within 25 deg, gained almost nothing: only 39 of 111 take-offs at the same spot faced the same way.
- **7.5 % of the locks on one-flight maps are wrong**, before and after. About half are turned by more than 140 deg. Fit, lead and conflict do not tell them apart. The check every 5 s never corrected one.
  Dropping a lock that no check confirms within 30 s would remove 12 of 17 wrong ones and 51 of 209 right ones: not done.
- **In full replays of the node the position is not clearly better than without a map** (2 runs each, median error): `rec_20261223_095109` 0.71-1.14 m with, 0.52-1.04 m without;
  `rec_20261223_115117` 0.46-0.55 m with, 0.46-0.51 m without. With a map locked 14 m wrong (`rec_20261221_123258`) 0.62-0.78 m. Some of these runs shared the laptop with other work.

**More teaching flights do not help.** Maps from 1, 3, 5 or 9 flights drawn at random out of 10, the tested flight never among them, 2 draws each, old lock rule for all:

| Flights in the map | 1 | 3 | 5 | 9 |
|---|---|---|---|---|
| Passes that lock, thin walls (`hall_map_build.py`) | 48 % | 65 % | 48 % | 60 % |
| Passes that lock, every hit kept | 68 % | 65 % | 45 % | 30 % |
| Steps at a wrong place, thin / every hit | 0.1 / 2.5 % | 1.3 / 8.0 % | 0.2 / 6.8 % | 0.1 / 4.4 % |

20-40 passes per column, so 10-15 % is within chance. The 91 % of the hall map on these flights is flattering: most of them helped to build it. For a flight the map has never seen, expect 50-65 %.

**So:** a map is a help, not the way to 0.3 m. That stays the printed sheet at A and B. One to three teaching flights are enough.

## 34. Fault hunt through the flight code (2026-12-24)

Three helpers read the position, mission and obstacle code and drove the real classes with made-up inputs. 20 faults, 19 fixed the same day. Not on the Jetson, not flown.
Each fix has a test that fails on the code before it: `test_review_position.py`, `test_review_mission.py`, `test_review_obstacles.py`.

| Fault | What it did | Now |
|---|---|---|
| Lidar dies near a wall | The bin counted up from 199 to 349 cm while the real distance fell from 89 to 43 cm; walls at 1.2-3.0 m were reached at 0.8 m/s | Unknown at once, stops 0.86 m or more away |
| Map silent for 0.2 s over home with 1.7 m owed | RTH began to land at the wrong place at once | Waits: 2 s of good map samples, or 15 s |
| FC restarts, Jetson runs on | Old map lock pulled the drone 2.3 m in 10 s, 2.7 m in all (model) | Seen, lock dropped, maps searched again |
| Search for sheet A with one sector unknown | Flew to and fro between sheet and home for minutes | Goes to the sheet; 60 s limit |
| Sheet A 1.9-2.5 m away | RTH held for good, "implausible pad fix" | Lands on it |
| Position back after more than 36 s | RTH resumed and gave up in the same tick | Goes on |
| Mission with a ceiling under 1.5 m | SC up refused without a word, also on the next flight | RTH under the ceiling; limits end with the mission |
| Start Mission while holding | Setpoints stopped with the FC in Offboard | Refused, nothing changes |
| Leg of 70 s with a 65 s hold in it | Mission over the moment it resumed | A hold does not count |
| Covered depth lens | Read as healthy, 0.85 m/s ahead | Under 2 % of pixels filled = no picture (lowest flown: 14 % in the air) |
| D430 dead, console | Went on showing the last 15 Hz | 0 after 15 s; missing depth or lidar is a FAIL |
| Synced scripts, old process | Pre-flight green | New check of the process start |
| Lost lidar packet, tape on the lens | Read as clear to 8 m | nan = unknown |
| Helper process dies | Stayed dead | Starts again after 1 s |
| Late map extension | Put the small map back over the hall map | Only if the map is still the same |
| Self-map from two flights | The room twice in one map | Starts anew at arming, reset or a 20 s gap |
| `map_self` | False in the default mode, way-out pictures switched off by the drone's own map | True until the next arming |
| Scans kept across a map change; way-out pictures after an EKF reset | Points in the wrong frame; up to 4.4 m wrong and "ok" | Cleared; correction carried over |

- **Does the obstacle change stop the drone for nothing?** 17 flown bags, 5,216 scans while moving: way ahead unknown in 17 of them (15 with the old filter).
- **FC restart rule on real logs:** 0 alarms in 97 flight logs (187 min armed, 82 disarmings). In flight a fallen counter must be seen 3 times in a row before the lock goes.
- Left open here, closed in section 35: a 5-8 cm post beside or behind the drone was seen too late, and the take-off rule skipped the check against earlier scans.

**Checked together:** all 1,192 tests; the 13 scenarios of `mission_sitl_test.py` (1 run each, 0 contacts, landings 0.02-0.25 m, 1.31 m in the case with a position 1.2 m wrong and no sheet);
4 full-stack SITL runs without a saved map (landings 0.03-0.22 m); 3 flown bags before and after the fixes, 2 runs each: error 95 % 1.07 -> 1.04, 2.86 -> 1.23 and 0.77 -> 0.79 m
(the 2.86 is one bad run of two, so read it as no change). No false restart alarm in any of them. Not checked: the restart of dead helpers and the covered lens on the real Jetson.

## 35. Second fault hunt: programs that die in flight, planner, belly speed, thin posts (2026-12-24)

Two helpers read the areas section 34 had left out. Not on the Jetson, not flown.

**Programs that die or are stopped in flight** (`test_review_restart.py`, 20 tests). None of this was seen in a real flight.

| Fault | What it did | Now |
|---|---|---|
| `vio_autostart.py`: Docker does not answer for 11 s | Taken for "VIO is not running": the whole stack was stopped and started, in flight too | No answer = wait; "gone" must be seen 3 times in a row |
| `bench_ctl.py` Apply / Stop | Worked with the drone armed: about 30 s without position, lidar and RTH | Refused while the running stack says armed; a dead stack can still be started |
| `pos_supervisor.py`, `offboard_node.py`, `px4_imu_to_ros` die | Stayed dead | Start again after 1 s |
| `rs_ir_pub.py` dead, then OpenVINS ends | The container ended, lidar and position with it (never in 18 live logs) | Goes on without the camera until disarmed |
| uXRCE agent dies after it had a session | Stayed dead: no position, setpoints or IMU | Starts again |
| `offboard_node.py` starts while flying | **The spot it was over became home**; SC up would have landed there | Home and the way out are kept in RAM (`.offboard_flight.json`) and taken back for the same arming; else no home, RTH refused |
| The same for `pos_supervisor.py` | Home picture taken wherever it stood still | The saved picture comes back (`.home_picture.npz`); never a new one in the air |
| After such a restart PX4 is in Position with the failsafe flag up | RTH refused "FC failsafe active" | Allowed when the FC still wants Offboard: our own missing setpoints |

SITL, `kill -9` in flight, start again after 5 s (guess for the Nano): supervisor killed on the way out: holds, goes on by itself, lands 0.66, 0.64, 0.74 m off without the home picture, **0.18 and 0.14 m** with it;
killed during RTH 0.22 m; `offboard_node.py` killed on the way out, then RTH asked for: 0.13 m. After its restart no mission or RTH goes on by itself: move SC down and up.

**Route planner and holds** (`test_review_planner.py`)

| Fault | What it did | Now |
|---|---|---|
| Way search stopped after 2,500 cells and said "unreachable" | A 1 m crate in an open hall with B 10-16 m away ended the mission after 30 s | No cap; "no way" only when walls really cut the goal off. Prefers the goal's side (`astar_weight` 1.35) |
| Up to 3 searches in one 20 Hz tick | About 0.45 s on the Nano (estimate) without a new setpoint; PX4 gives up after 1.0 s | At most 1,500 cells per tick, about 0.09 s (estimate), goes on in the next |
| One late obstacle or position message | Mission or RTH held for good | Stands still, goes on after 1 s of fresh data, holds after 10 s |
| Heading counter ticks, turn 0.00 deg | Held for good. 4 of the 5 resets over the limits in 37 flights (88 min in the air) were this, just after lift-off | Only a turn over 5 deg counts |
| Real position reset | Held until the battery was empty, RTH too | Goes on by itself if the step is at most 1.0 m, the position source was unbroken and both agree for 3 s; else holds as before, and a low battery still starts RTH |
| "Set home here" during a mission or RTH | Moved B, fence and landing place (B 9.0 -> 12.3 m) | Refused; the console keeps its H |
| RTH looked 4 m to each side | An 8 m wide wall was "route blocked" | Looks once more, 9 m to each side; at most 12 m longer than straight |
| Second trip beside the first | The way home for the battery rule doubled (70 m at 10 m from home) | Counts from the crumb nearest home in clear sight; a full trail is thinned evenly |

44 made-up scenes with a way (crates, partitions, doors, 8-16 m): arrived 11 before, **44 now** in both of two seeds, nearest 0.41 m to an object from the centre (drone radius 0.40 m), longest search 7,343 cells.
None of these holds happened in an Offboard flight so far.

**Belly speed** (`test_review_belly.py`, 20 tests). The time between two pictures was taken from their arrival, rounded to 1/30 s. 9-29 % of the frames came one period early or late and read 1.9x or 0.65x.
Now one picture step unless the gap is long. 12 flights, moving: speeds more than 0.3 m/s from the EKF 48 -> 18 of 4,143, error 95 % 0.217 -> 0.166 m/s, against the lidar 0.167 -> 0.160 m/s.
A frozen picture used to read as "standing still, good"; it now counts as lost. 0 false alarms in 10,679 picture pairs. Left over: the belly reads 1-4 % low, cause unknown, no factor added.

**Thin posts** (fault left open in section 34). `--lidar-pair 0.15`: two neighbouring beams within 0.15 m are an object.

| Post | 1.0 m away | 1.5 m | 2.0 m |
|---|---|---|---|
| 5 cm: seen before -> now | 52 -> 100 % | 0 -> 91 % | 0 -> 43 % |
| 8 cm | 92 -> 100 % | 61 -> 100 % | 18 -> 100 % |

In 5,144 flown hover scans 0.10 more bins per scan under 1.9 m, none under 0.85 m. Price: the narrowest door it flies through is 2.0 m, was 1.9 m.

**Camera time against FC time: no gain (dead end).** FC stamps drift 3-9 ms per flight against the Jetson, the camera-IMU shift is fixed at 9.8 ms. `vio_offline.py --timeshift` 0 to 30 ms and OpenVINS's own estimate,
on the 3 flown bags with images: 5 s error 0.31-0.38, 0.34-0.46 and 0.22-0.30 m with no trend. Left as it is.

**Take-off rule of section 33** now also asks the scans from earlier in the flight: 185 instead of 186 of 336 passes lock, wrong adoptions 3 as before.

**Replay before and after** (flights #16 `rec_20261223_115450` and #17.1 `rec_20261223_133224`, hall map, 5 runs per version; before = section 34, after = this section).

| | #16 before | #16 after | #17.1 before | #17.1 after |
|---|---|---|---|---|
| Position error 95 %, median of 5 (range) | 0.89 (0.73-1.16) m | 0.82 (0.73-1.06) m | 0.83 (0.79-1.00) m | 0.88 (0.85-1.17) m |
| Error over home, median of 5 | 0.24 m | 0.41 m | 0.42 m | 0.47 m |

No difference that the run-to-run spread does not explain, for better or worse; the error over home is the one to watch on the next flight. The belly change alone makes none either.
`replay_bag_supervisor.py` had two faults that made the first comparison look worse: it rebuilt the belly pictures with a fixed 1/15 s step, and it began armed in the air, so no home picture
was taken. Both fixed; replays with it before 2026-12-24 have slightly wrong belly data. The belly log now has the time step used (`dt`, `dt_raw`).

## 36. Review of the new code, and the camera publisher (2026-12-24)

An independent review of section 35 found faults in the new code itself; another helper read `rs_ir_pub.py` and the pre-flight checks. Tests: `test_review_round3.py`, `test_review_unread.py`; each fails on the code before it.
Not on the Jetson, not flown.

| Fault | What it did | Now |
|---|---|---|
| RTH going on by itself after a position reset (new in 35) | Kept the home correction from before the step: landed 0.52-0.59 m off after a 0.6 m step | Correction moves with the step: 0.02 m |
| VIO container dies in flight (new in 35) | The dead stack's state file still said "armed", start refused, next try after 60 s | Next try after 4 s |
| RTH, wall 12-16 m wide, home more than 10 m away | Swung to and fro for 30 s, then held: 9 of 21 cases | 35 of 35 land (8-16 m walls) |
| Low battery right after a position reset | RTH began in the same tick, on a position 3 m off | Waits 5 s for the position to settle; critical battery still lands at once |
| `offboard_node.py` started again in flight | Took its position for exact, no search for sheet A | Possible error is saved too |
| Hold in front of the delivery | Counted as settling: delivered in the first tick after it | Settles again |
| RTH held by inputs more than 10 s late | Hovered until the battery was critical | Low battery starts it again once the inputs are back |
| `pos_supervisor.py` started again over a box (under 0.45 m) | Took the box as the take-off spot | A saved picture of this flight says it has flown |
| **Dotted pictures sent to OpenVINS** | When the picture with the projector dots filled less than the clean one, the two were swapped, for up to 45 s: 22 swaps in 5 of 18 flight-session logs (29 in 9 of 28 with the bench logs), mostly on the ground or carried | The camera's own label is kept once it has proved right |
| One IR stream stops, depth goes on (never seen) | Camera never reopened | Reopened after 3 s and 30 pictures without IR; a freeze of the whole Jetson does not count |
| Camera clock not matched yet (never seen, 28 logs) | Stamps in seconds since camera boot | Checked for every picture |
| Exposure write fails (never seen) | Picture stayed 4x too dark | Written again, at most 3 times |
| Pre-flight: battery, EKF, rangefinder or failsafe data stopped or never came | Stayed green, or no line at all | FAIL after 5 s |
| Empty 4S pack read as 3S | 4.67 V per cell, green | FAIL above 4.3 V per cell, console too |

**SITL, goal 12 m away behind a 1 m crate** (new case `sitl_crate_far`). Two faults of `scripts/mission_sitl_test.py` itself came out first:

- It passed a mission that gave up and landed well at home. Now the drone must have been within 0.5 m of every waypoint by its own position (`wp_nearest_m`; `wp_true_m` is the simulator's truth).
- It set "no depth return" to 6.0 m, exactly the range limit, so sectors ahead flipped between 5.99 m and unknown, and unknown beat a clear lidar. The drone stopped at every flip and ran into the 60 s limit of the task
  (new planner 0 of 4, nearest 1.4-7.7 m from the goal). In 12 real flights, about 1100 s in the air, no sector was ever unknown. The harness now uses the chain of `obstacle_px4.py` (`Perception`, `test_sitl_perception.py`).

On the corrected harness the old planner (6aa2a7e) never left the take-off spot, 0 of 3 (11.8 m short); the new one reached the goal in 3 of 3, nearest 0.79 m to the crate, landed 0.06-0.17 m from the take-off spot.

**Left open:** after a narrow door the planner keeps the smaller margin for 16-20 m (nearest 0.48 m from the centre, model); if only the depth stream stops the camera is not reopened, as that would interrupt VIO;
two sheets with the same letter in view can be mixed up (33 of 131 finds): never lay out two. `visual_reloc.py` stays off: it cannot tell places that look alike apart.

**CPU.** Same output in 6 replays of 3 flights and 12 tests against the old code (`test_review_speed.py`). Laptop, medians, not measured on the Nano:

| Program | What | ms per call |
|---|---|---|
| `offboard_node.py` | 20 Hz step, without the status dict nobody read | 0.88 -> 0.72 (-18 %) |
| `obstacle_px4.py` | depth picture | 0.69 -> 0.62 (-10 %) |
| `pos_supervisor.py` | state file (`json.dumps`, `json.dump` is the slow encoder) | 0.45 -> 0.28; whole program only -4 % |

**Would C++ help?** (asked by the user 2026-12-24) For a program whose cost is ROS messages in Python, yes: `px4_imu_to_ros` went from 68 % to 2.6 % of a core. Not for `belly_flow.py`: it uses no ROS, and about 65 % of its time is
already compiled OpenCV (600 frames of `belly_20261209_173608_0005.mkv`, 2.7-3.0 ms a frame on the laptop). `vio_view.py` must keep running: it holds the watchdog that restarts a diverging OpenVINS. The candidate is `obstacle_px4.py` (22 % of a core on
2026-12-12). First step: a profile on the Nano with today's code, as the table of 2026-12-12 is older than the CUDA camera path.

**Belly camera on four O-rings** (the user, 2026-12-24: "im not sure it always alight perfectly"). It does not wander sideways round its axis:

- Angle the drone learned by itself (`cal_deg`) at the end of five VIO starts: -11.0 deg on 2026-12-21, -10.4, -10.0, -10.0 and -10.1 deg on 2026-12-23. The corrected calibration of section 29 (9 deg) leaves about 1 deg.
- Against the lidar (legs of 2.5-8 m, 11 flights with 3 legs or more): median 8.9 deg, spread 1.5 deg; one leg is only good to about 11 deg, so this cannot show less.
- How far it leans: section 37 (measured on the video of 2026-12-20).
- New: pre-flight "Belly camera flow" warns when the learned angle is over 5 deg. Nothing read it before. It is learned slowly (9 deg took four flights), so a small number after one flight proves nothing.

**Last checks of the code of sections 31-36.** SITL, all 14 missions once: 14 passed. Position program killed in flight, whole stack: on the way out it held at 9.0 s, went on at 13.5 s, came home and landed; during RTH it held at 7.2 s,
went on at 13.8 s, landed. Replays of flights #16 and #17, 8 runs each of `6aa2a7e` and today's code: no difference beyond the spread between runs (home error 0.24 -> 0.25 m, p = 0.82, and 0.39 -> 0.48 m, p = 0.25;
navigation error, 95 % value, 0.90 -> 0.81 m, p = 0.41, and 0.84 -> 0.95 m, p = 0.06, so watch that one).

## 37. The belly camera and the PB04 do not look straight down (2026-12-24)

The user: "the optical flow also share the same angle with belly ... it not 90deg down". The code (`belly_vel.py`, `pad.py`) assumes that the middle of the picture is straight down.

**Belly camera: the middle of the picture looks 4-6 deg backwards**, up to 2 deg to the right. Video of flights #12.1-12.3 (2026-12-20, 8 min) with the FC's attitude:

| Method | Lean backwards | Right |
|---|---|---|
| Tape lines on the floor, 4,913 pairs of lines that must meet on the horizon | 3.6 deg (3.4-3.9 over the three flights) | -0.7 deg |
| Plane of the floor from 415 picture pairs | 3.7 deg (3.4-3.8) | 0.0 deg |
| Added by the lens, whose centre is about 10 px beside the middle of the picture | 1-2.5 deg | 1-2 deg |

- With the lean, 69 % of the line pairs are level within 2 deg; without it 9 %. The same floor points disagree by 11 mm instead of 14 mm.
- Lens: tape lines are straight with r = 250 px x (a + 0.195 a^3), centre (329, 189), bent by 0.18 px; with the model in the code 0.39 px. The focal length alone is only known to 200-300 px.

**What it does.** Simulated sheet A read by the real `pad.py`: 8 cm too far forward from 1 m, 3 cm from 0.35 m, 16 cm from 2 m. A climb or descent of 1 m reads as 7-10 cm of sideways motion.
That is not the 1.2-1.5 m of flight #17. **Not corrected in the code**: one day's video, the camera has been turned since, and it sits on O-rings.

**PB04: not settled.** In 40 FC logs its speed differs from the EKF's by +4.6 deg per climb rate (forward), the belly camera's by -1.2 deg: the two look about 6 deg apart, so they do not share one angle exactly.
Which of them is off cannot be read from the logs, as the EKF uses both. The lidar track is too coarse (0.06-0.20 m over 2 s). No FC parameter was changed.

**How to measure it on the real drone, 2 minutes:** `real/laptop/pad_check.sh A3 --right 0`, hold the drone level, a string with a nut from its middle over the middle of the sheet, 10 s at 1.0 m and 10 s at 0.6 m. New: it prints the error forward and right
and the lean (`test_pad_lean.py`, 4 tests with a leaning camera of 0-5 deg, right to 0.7 deg).

## 38. The route planner hovered in front of open doors (2026-12-24)

Test: the real `mission_nav.py` in the kinematic model of `test_review_planner.py`, 640 random halls 34 m long, half width 4-9 m, one or two walls with a door of 1.9-2.5 m,
0-4 crates of 0.8 m, goal 30 m ahead. 480 of the halls were not looked at while the first fixes were made. "Room" is half the widest way through; the drone needs 1.0 m (2.0 m door).

| Code | Arrived of 640 | Mean time | Mean way | Nearest to a wall |
|---|---|---|---|---|
| before | 600 | 75 s | 38 m | 0.70 m |
| after | 617 | 61 s | 33 m | 0.67 m (one hall, else 0.72) |

All 23 halls that still fail have less room than 1.0 m (0.00-0.90 m), so giving up is right there. The faults:

1. **Search and check disagreed.** The search started in the middle of the drone's 0.15 m cell, the check of the way from where the drone really was. A first leg that grazed one marked cell was dropped and found again,
   for ever. The search now starts at the drone, and a drone already inside the margin may leave it within 0.75 m (`leg_clear`).
2. **A way round looked short.** For a goal beyond the grid the way was measured to the edge of the grid and compared with the straight line to the goal, so the door beside the drone was not tried.
   Now it is measured to the goal (`_way_to_goal`).
3. **A tight shortcut the guard refuses.** Between two crates 1.7 m apart the planner says yes and the guard no. After 10 s without progress the planner goes back to the full margin and
   leaves shortcuts alone for 30 s (`shortcut_pause_s`).
4. **A dead end counted as a way.** With the full margin a door can be closed; the search then went as near to the goal as it could, up to the wall. Such a way now loses against any narrower way that leads on.
5. **No way out of a tight gap.** From inside the margin the search starts at the nearest free cell, but left that cell out of the way. The next leg then ran through marked cells, so the way was dropped and found
   again every other tick (0.05 s), and each time the speed command fell back to zero: the drone stood in the gap until the mission was given up. The way out is now the first leg.
6. **Detour or straight leg changed every 0.1 s** beside doors, 3.9 times per flight, with 1.0 instead of 0.6 m/s2 (95 % value). The straight line must now be clear for 0.5 s (`direct_hold_s`): 1.0 times per flight.

Tests: 11 new in `test_review_planner.py`, 7 of them whole halls; the old code fails the 4 small ones and halls 346 and 367. Which hall fails with the old code depends on small timing differences, so the 640 halls are the proof, not the 7.
`rth.py` has its own planner and none of these faults: it starts at the drone's position and follows its breadcrumbs. On the Jetson since 2026-12-24 18:13, not flown. The model has no wind, no position drift and no late setpoints.

PX4 SITL with this code, 14 missions: 13 passed, landing 0.02-0.20 m from home where a landing was scored. `sitl_home_drift_nosheet` (position shifted 1.20 m on purpose, no sheet) landed 1.56 m off, limit 1.55 m.
Repeated 5 times: 1.42-1.61 m. In these runs EKF and ground truth were 0.1-0.7 m apart at touchdown, which is SITL's GPS, so the limit is now shift + 0.60 m.

## 39. Bench evening before flight #18: H.264 slices ate the Jetson's memory (2026-12-24)

- 26 min after the sync: belly encoder 1.9 GB, 250 MB available, load 13-15, D430 off USB once (17:59:51), VIO restarted several times. Slices are the cause, table in [wfb-field.md](../wfb-field.md) "Video settings".
  Off since 18:13; after that 2800 MB available and flat, VIO 18 min without a restart, 38 ms per frame (95 % value 58 ms, 67 ms available).
- Nothing warned about it: `bench_ctl.py` now has a "Jetson memory" check (warn below 1000 MB, fail below 500).
- Each helper program killed once: back after 1.5-2.7 s, `pos_supervisor.py` sends positions again after about 6 s.
- Radio, drone on the bench beside the laptop, -37 dBm, 95 s each, seconds with video loss: FEC 8/12 1.1 and 6.3 %, FEC 4/6 6.3 and 14.6 %. The channel changes more between runs than between settings; both runs favour 8/12, which stays. Not measured at a distance.
- Video over the radio for 60 s: belly 29.4 pictures/s, longest gap 270 ms; IR 14.9, 137 ms.
- Paper read: SANDO (arXiv 2604.07599, route planner among moving obstacles). Whole planner: no. It needs Gurobi, ran on a NUC 13 i7 at 19-36 ms per plan with a 3D lidar, and its guarantee did not strictly hold on their own drone.
  One idea fits: a soft cost around a moving person and the predicted way (0.3 m/s wider with time) in the A* search. Our `mission_nav.py` tracks people and dodges them (ORCA), but its route search does not see them.

## 40. Flight #18: damaged lidar data, and an RTH that gave up for good (2026-12-24)

Two flights, FC logs `sess269/log100` and `2026-12-24_18_34_07`, console session `20261224_182932`. The new code of 18:13 flew for the first time.

**What happened.** #18.1: RTH from 13.3 m reached home in 39 s, then said "descent clearance unknown or obstructed" and hovered 110 s until the pilot landed. #18.2: RTH from 16.8 m stopped 4.9 m from home with
"forward sector unknown", again on the second try; the pilot landed.

**The lidar's data arrived damaged.** Bad packets (checksum) per 10 s in `vio_live.log`:

| | bad packets |
|---|---|
| On the ground before, between and after the flights | 0-1 % |
| #18.1, first 60 s in the air | 0-1 % |
| #18.1, from 18:31:34 | 4, 21, 38, 64 %, then 24-68 % until touchdown |
| #18.2 | 1-21 % for 70 s, then 51-94 % |
| All flights of #14-#17 with a log | under 1 %; one flight on 2026-12-20 up to 6 % |

The serial port of the Jetson counted 188703 framing errors and 653 breaks since boot, and 0 overruns: the signal on the wire is bad, the Jetson was not too slow. Same motor current (20 A) as in the good first
minute, so not simply the motors. Not found: which wire. The pattern (only in the air, worse with time, good again on the ground) fits a loose contact, ground (pin 9) or data (pin 10); [lidar.md](../lidar.md) has the same picture without the ground wire: 87-100 % bad.

**Our part.** Since the changes of this day a lost packet counts as "not measured"; before it counted as free space, so the old code would have flown on without seeing. That is right, but `rth.py` then held for good:
over home in the first tick with one unknown sector, on the way after 2 s. In #18.2 the lidar saw all around again 6 s after the stop, and RTH still did not move.

**Changed** (`rth.py`, `offboard_exec.py`, `ydlidar_s2.py`, `bench_ctl.py`, console, pre-flight):
1. Way ahead unknown: stand still and go on as soon as it is measured, however long it takes.
2. Landing spot: a sector counts as clear when it was measured clear in the last 5 s (15 s after 10 s of waiting) within 0.40 m of here. A sector never seen: no landing, it waits, says so, and after 3 s turns at 15 deg/s so that other sensors see that side.
   Something really there: wait 15 s for a person to leave, then hold as before. Something only the depth memory knows (a low table): hold at once, because that memory ends after 30 s.
3. A hold keeps its height. It only commanded "0 m/s": #18.1 sank from 1.60 to 0.75 m in 110 s, #18.2 rose from 1.33 to 2.35 m in 8 s.
4. Voice "Lidar data damaged. Land and check the lidar wire." from 15 % bad packets over 5 s; check line "Lidar wire" with the worst share since the start, so it stays visible after a landing.

**Flown data through the old and new `rth.py`:** over home in #18.1, started at 9 moments: old gives up after 0.0-1.0 s every time, new lands after 4.0-5.3 s every time. On the way in #18.2, from 4.9 m: the old code gives up
in 3 of 4 starts, the new one goes on and is 3.4-3.8 m from home when the pilot took over in the flight. It still stood 63-81 % of that time: code cannot replace the missing data.
**PX4 SITL:** new case `sitl_lidar_wire` (45 % of the lidar packets lost during RTH, 93 % for 4 s of every 12 s): 2 of 2 came home, 0.10 and 0.02 m off, no contact. `sitl_patrol_rth`, `sitl_home_drift_nosheet` and `sitl_sudden_obstacle`: 6 of 6 passed.
After the flights the user replugged the lidar twice. With the motors off it dropped out at 18:58:46, 18:58:56 and 19:00:57 (line breaks), and stayed clean after the second replug at 19:02:36, also when wiggled. Not proven in the air yet.
With the final code (slow turn added): `sitl_lidar_wire` 0.18 and 0.17 m, `sitl_home_drift` 0.06 and 0.05 m on the sheet; all 1428 tests pass. On the Jetson since 2026-12-24 19:27, not flown.

## 41. Flight #19: three good RTHs, one landing 1.6 m off, and a tracker for walking people (2026-12-24)

Three flights at 19:39-19:45, console session `20261224_193904`, no sheet on the ground, pad guidance off. RTH from 15.9, 22.4 and 13.9 m took 40, 61 and 45 s; none stopped for unknown sectors.

**The lidar wire is good again.** 2 damaged packets of 67776 since the VIO start, all three flights included (#18: up to 94 %).

**Landings.** Measured with the new `real/laptop/analysis/landing_miss.py`, which lays the lidar turns before the landing over those after the take-off:

| | pilot | lidar | EKF |
|---|---|---|---|
| #19.1 | great | 0.3 m | 0.2 m |
| #19.2 | about 1 m | 1.6 m | 0.1 m |
| #19.3 | great | bag starts after the take-off | |

**Why #19.2 missed.** The drone came home 1.84 m beside the spot. `home_anchor.py` saw it 8 s before the touchdown (90-121 points of the take-off picture fitted there, none at the EKF's place) and refused 20 of its first 22
fixes, because an error over 1.6 m counted as a bad match. RTH waited, got no correction and landed where the EKF said. In #19.3 the same picture corrected 0.5 m.
The voice "Home may be 2 metres off. Watch the landing." was right. Where the 1.84 m came from: section 42.

**Changed:** limit 2.6 m, search 2.5 m (was 1.6 and 1.5), the same limit in `offboard_exec.py`. Tested on 38 bags: the drone's own turns from a place beside home, handed to the picture as if it were at home:

| really beside home | 1.6 m limit: right / wrong lock | 2.6 m | 3.0 m |
|---|---|---|---|
| 0.8-1.4 m | 45 / 5.5 % | 55 / 5.5 % | 55 / 5.5 % |
| 1.4-2.0 m | 21 / 9.1 % | 68 / 5.2 % | 71 / 5.2 % |
| 2.0-2.6 m | 28 / 3.4 % | 58 / 2.2 % | 64 / 2.2 % |
| 5-9 m | 0 / 0.9 % | 0 / 1.2 % | 0 / 3.0 % |
| 9-25 m | 0 / 1.9 % | 0 / 5.9 % | 0 / 7.0 % |

Price: from 9-25 m beside home a wrong lock comes in 5.9 instead of 1.9 % of the cases. Not 3.0 m, because #17.2 matched 2.9 m off where the pilot estimated 1.2-1.5 m; not solved, a tape measure at the next far landing would decide it.
Replay of the approaches: #19.2 now locks 8.2 s before the touchdown at 1.84 m, 8 other flights unchanged. PX4 SITL, new case `sitl_home_picture` (1.84 m off, no sheet): 2 of 2 passed, landed 0.28 and 0.28 m from home; `sitl_patrol_rth` 0.23 m. Tests: `test_home_far_off.py`.

**Walking people.** New `people_track.py` finds them in the raw lidar turns: a narrow thing where an earlier turn looked through, and where nothing has been standing. `obstacle_px4.py` runs it, `offboard_exec.py` hands the people to
the mission and to RTH, which used a tracker on the 72 sectors of 5 deg until now; without fresh data they still do. A simulator without PX4, 320 halls with walking people: near-contacts 163 -> 58, in 86 -> 39 halls; without people no loss (39.7 s).
Flights #15-#17, 800 s of real turns: 465 -> 82 tracks, on standing things 161 -> 17. About 0.35 ms per turn on the laptop, not measured on the Nano. Off with `--no-people`. Tests: `test_people_track.py`.
Whole chain in PX4 SITL (`vio_px4_test.sh --exec`, world `indoor_long`, 14 m out and back, two people walking at 0.8 and 0.9 m/s): 2 of 2 flown, landed 0.45 and 0.17 m from the take-off by the EKF, nearest person 1.21 m centre to centre
(a touch is 0.65 m). A third run in the 3 m corridor of `indoor_long_w3` got lost and landed 60 m away: the EKF heading was 5.6 deg off, so the waypoint 30 m out lay in the wall, and the planner went on looking for a way to it (section 43).
The script called that run a PASS because a round trip starts at its last waypoint; `offboard_pattern_test.py` now counts it only after the first one was reached.

Not on the Jetson and not flown: both. The Jetson flew the code of 19:27.
After the third landing the motor controllers did not answer any more (19:45:42, battery in): the known fault, replug the battery. The RPM difference between the motor pairs and the yaw trim (0.040-0.045) are as in all flights since 2026-12-23.

## 42. Where flight #19.2 went wrong: the map lock jumped 1 m and took the drone along (2026-12-24)

At 19:42:10, 0.5 s after a good fix and 13 s after the first lock (3 of 12 scans agreed), the lock was lost and found again 1.0 m further east. A relock always moved the position, so the EKF followed within 3 s.
Two tracks that use no map say the drone had been right (EKF minus track, moved over the 15 s before): belly camera + gyro 0.09 m, lidar odometry 0.06 m; with the relock 0.95 and 0.92 m. The first lock had put the map 1 m wrong.
Without the jump the landing would have been about 0.9 m off instead of 1.6 m (EKF error at home minus the jump, a calculation, not a replay).

`lidar_truth.py` was no help in the middle of this flight: it slid 2.3 m to a neighbouring bay within 5 s, where both tracks show nothing. At the start and at home it agrees with `landing_miss.py`.

**A first rule failed:** "further than the drone can have drifted since the last fix (0.25 + 0.40 sqrt(m)): keep the drone, move the map". In the flights since 2026-12-19 such jumps were as often right as wrong: in #18.1 the EKF had been dragged 1.6 m off and the jump was the repair.

**In use now** (`--lidar-relock-keep-m`, default 0.5, 0 = off): the map moves only if that holds, the last fix is at most 10 s old, and the belly speed added up over the last 15 s agrees with the EKF (under 0.40 m) and not with the relock (0.40 m worse).
`real/laptop/analysis/relock_as_flown.py` feeds the flown positions, speeds and map matches into the real code: over 29 bags from 2026-12-19 to 24 with 41 relocks of more than 0.5 m it acts once, at 24.8 s of #19.2.
So there is one flown case for it. Tests: `test_relock_other_bay.py`.

`replay_batch.py` cannot judge this: it locks #19.2 after 14, 26 or 83 s from run to run. In 28 closed-loop replays (8 flights, old and new) the rule never acted, and the same code landed 0.4-2.5 m off in #16.2 depending on where it first locked.
That spread is the next thing to work on: the first lock on few scans.

## 43. A waypoint inside a wall led the drone away for ever (2026-12-24)

The limit for ways round (15 m longer than straight) was checked for each new plan, from where the drone was at that moment. A wall that looks open here and there then leads on without end. New: also give up once the drone is 15 m further from
the waypoint than the nearest it has been; then it waits 30 s and follows `abort_policy`. Model of that corridor (3 m wide, tilted 5.5 deg, waypoint 30 m out behind the wall): before, still looking when the 300 s were up; now it gives up after 125 s,
18 m away, and says "been 3 m from it, now 18 m". Test in `test_review_planner.py`. Neither 42 nor 43 is on the Jetson or flown.

**PX4 SITL, same corridor (2026-12-25):** 1 of 3 runs is usable, `ppl5`. EKF heading 7.1 deg off. The drone went 9 m past the waypoint (27 m without the limit), found no way, waited 30 s and started RTH.
16 m into the way back PX4 landed it 23.5 m from home: the simulated battery (`SIM_BAT_DRAIN` 165 s) was at 7 %, and the script runs the node with `--no-bat-req`. **Getting home from there is not shown.**
It gave up because the way was cut off, not because of the 15 m limit, so the limit itself has only been seen at work in the model. Runs `ppl4` and `ppl6` broke off because all programs on the laptop stood still for 2.4 and 4.5 s.
For missions of this length in SITL: `--px4-params "SIM_BAT_DRAIN 500"`.

## 44. Locks one hall length off: the map now knows where flights start (2026-12-25)

The hall looks the same again about 14 m further on. On 9 bags of 2026-12-23/24 that are not in the hall map, every good lock put the take-off within 1.3 m of the same spot (map x 0.1, y -0.45 m);
5 of 43 put it 14 m away and 1 put it 4 m away. The reference tracks of `rec_20261224_113406` (#18.2) and `rec_20261224_123946` (#19.1) were wrong in the same way (13.5 and 21 m).
Made again with `lidar_truth.py --near-start 4`, which knows nothing of the spot, they start at (-0.3, -0.6) and (0.8, -0.3) m. **Use `--near-start 4` for every flight that goes far.**
For #17.2 (`rec_20261223_133433`) that does not help: near 2 m and near 4 m give headings 25 deg apart, so its landing error (lidar 2.9-3.2 m, pilot 1.2-1.5 m) stays open.

**Rule:** the map file can hold `start`, one or more take-off spots (`real/laptop/map_start.py`). A place counts only if this flight would then have taken off within 1.5 m + 0.12 m per metre flown of a spot, and only such places are rivals for the lead.
Fit, lead and wall limits stay as they were. No `start`, or take-off not known (program started in the air, EKF jump): as before. The take-off is now kept over a gap of more than 20 s in the scans if the EKF frame did not change.

| The drone's own scans, start 0-5 s later | Old rule | With the spot |
|---|---|---|
| 9 new bags, 54 starts: right | 37 | 43 |
| wrong | 6 | 0 |
| #19.2 alone (6 starts) | 1 lock | 6 locks, 23-39 s |
| 16 older bags, 96 starts: right / wrong | 81 / 0 | 67 / 0 |
| mirrored hall, all 150 starts: false locks | 38 | 38 |

- Right and wrong are judged by the reference tracks, for #18.2 and #19.1 by the ones made again. Only 7 and 24 % of their positions are good, enough to tell 14 m, not decimetres.
- The 14 lost locks are in bags that begin in the air 3-7 m out. On the drone the take-off is known, or the rule is off.
- Looser limits (fit 0.25) locked #19.2 after 5 s, but gave 29 instead of 23 false locks on the new bags in the mirrored hall: not used.
- Search time on the laptop, 9 bags: median 107 -> 116 ms. Not measured on the Nano.
- Found on rereading: after more than 20 s without scans the old take-off was kept even if the EKF had jumped a few metres meanwhile. Now it is forgotten when the EKF frame number changed (test added; the table is the same with it).
- **Landing at B and taking off there** (found 2026-12-25): each arming made the place where the drone stood "the take-off". From B one hall length out, the true place was refused and in a model hall with two equal bays the second check moved a good lock by 14 m.
  Now a take-off over `HOME_SAME_M` 4 m from the last one keeps the last one as reference, or switches the rule off if the EKF was reset in between. Still open: power switched off and on at B. Then the drone takes B for home; name B with `map_start.py --spot` only if it is not one hall length (about 14 m) from A.
- A first version only lowered the limits near the spot, as section 33 does: 82 instead of 81 right locks. Dropped.
- **A flight from a spot that is not in the file gets no map position.** Name both A and B for deliveries. The console then shows "NO MAP: OTHER TAKE-OFF SPOT?" (`away` in the state file): with a wrong spot
  in the file it came up on 9 of 9 bags within 40 s, with the right one on 1 of 9 (#19.1, where a place one hall length off fits best).

**Closed-loop replays**, 6 flights, 3 runs each, plain map against map with spot: error at home 0.81 against 0.69 m, 95 % of the way 1.28 against 1.33 m. The gain is #19.2 (2.23 against 1.35 m, ranges 1.66-2.94 and 1.20-1.46 m); the other five do not differ
beyond the scatter. Tests: `test_home_spot.py`. Scripts and scans: `data_bench/map_home_spot_20261225/`. Not on the Jetson, not flown.

## 45. Point B in the hall map: the heading differs from flight to flight (2026-12-25)

EKF heading minus map heading (`lidar_truth.py`, median per flight), 13 flights from 2026-12-21 to 24 without #17.2: 171.6 to 188.3 deg, so -8 to +8 deg around 180. A waypoint given in EKF axes, or from the nose, is off by that angle: up to 4 m at 30 m and 14 m at 100 m.
In flight the lidar fixes correct the position in the map, but the mission did not know the map.

New mission frame `"map"`: the supervisor writes where the map lies in the EKF's frame (`map_place` in the state file), `offboard_exec.py` checks map name and lock before the start, `mission_nav.py` turns each point into EKF axes every step.
`test_map_waypoints.py`: 7 flights of the real executive and planner with real heading errors reach the same map point within 0.35 m. That model has a perfect position; on the drone the error of the lidar fix (median about 0.3-0.4 m) comes on top, so the printed sheet still does the last part.
Not on the Jetson, not flown.

**PX4 SITL, world `indoor`:** flight 1 made the lidar map (`auto` with an empty `--map-dir`), then `map_start.py --spot 0 0`, then two flights to map point x 3, y -4 (5 m out). By Gazebo's true position both were at the same place when over it:
n 3.68 e 3.69 and n 3.68 e 3.71 m, 2 cm apart. Their EKF headings were 5.8 and 6.5 deg off, that of the mapping flight 9.3 deg. The two headings are close to each other, so this shows that the chain works, not how it copes with a large difference; that is only in the tests.
The second flight broke off after the point ("local position invalid/stale", 1.42 s). A run with x and y swapped by the test script flew nowhere, waited 30 s and landed at home. Run it: `ROUTE_MAP=<map name> scripts/vio_px4_test.sh --exec --lidar-map auto --map-dir <dir> --route "x,y;..."`.

**Round trip in SITL (2026-12-25):** map point x 3, y -4, land, arm again there, fly to map point 0, 0, land (`ROUTE_MAP=room ROUTE_THEN="0,0" ... --route "3,-4;stay"`). Runs `ab3` and `ab4` flew all of it; true landing 0.13 and 0.23 m from the take-off. The start was refused until the map was found, then accepted.
True landing at B in four runs: n 3.71-3.77, e 3.75-3.85 m, at most 0.11 m apart, with the EKF heading off by 4.5 to 16.4 deg (`ab3`). In EKF axes the same landings were up to 0.89 m apart. So the map point also holds with a large difference in heading.
`ab1` stopped after the landing at B on a typing error in the command. In `ab2` PX4 did not arm again: `battery_status` and `cpuload` had stopped at the first arming.

## 46. New take-off spots are learned after the flight (2026-12-25)

The user also takes off elsewhere at times; from there a map with named spots gives no lock (section 44). `real/laptop/learn_spot.py` finds the take-off in the hall map from the whole flight: every place that fits any joined scan (one per metre of way, up to 12 m from take-off)
is scored on all of them; the lead over the next place says how sure it is. Learned only with fit >= 0.35, lead >= 0.15, at least 5 views.

- 26 recordings of 2026-12-09 to 24, on maps without the flight itself: 8 sure, all 8 within 1.5 m of the spot in use. The rest "ask"; in some of them the best place was a wrong one, up to 14 m off.
- Mirrored map, where any answer is wrong: 0 of 26 sure.
- The second best place is often 7 m further on (y direction), not only 14 m. A new spot 5.5-8.5 or 12-16 m from a known one is never learned alone; `map_start.py` warns about such pairs.
- Test with a map whose named spot was wrong on purpose: `rec_20261224_124140` added (-0.02, -0.22), the next recording was then "from the known spot".
- `after_flight.py` runs it on each session (step "spots"); the map goes to the drone with `install_drone.sh`. So the first flight from a new spot has no map position, and it may take several until one is sure.

**B is about 100 m away, outside the map (user, 2026-12-25).** The mission frame "map" goes on with the last known place there, so from the map's edge on the drift of the EKF is the error at B.
Change of the EKF's heading against the hall map, flights since 2026-12-21 without #17.2: within 40 s median 0.7, p90 2.1 deg; within 80 s median 1.0, p90 2.6, largest 3.8 deg (62 overlapping samples). 100 m take about 140 s at 0.7 m/s. Estimate from the 80 s numbers: 2.6 deg that build up evenly are 2.3 m beside B at 100 m, 4.5 m if they come at once,
the drift of the position not counted. The search for sheet B reaches 2.5 m. So 100 m need lidar positions along the way: a map of the route, or `--lidar-drift` (110 m in SITL 0.7-1.3 m off, not flown).

## 47. A map from one walk there and back (2026-12-25)

`real/laptop/route_map.py`: lidar odometry, then all half seconds moved together, then hung on the hall map at the known take-off spot. Made-up walks through `indoor_long`, 110 m each way (`analysis/route_walk_sim.py`):

- Seeds 0-2, position fitted on the first 6 m: at B the EKF is 0.5-1.8 m off, the odometry 0.2-0.5 m, the finished track 0.2-0.7 m; back at A 1.7-3.0, 0.03-0.9 and 0.01-0.09 m.
- Hung on the hall map, seeds 0-3: B 0.3-1.1 m from the truth. The map agrees with itself, so a mission to a point of this map does not see that error; walls of the way out and back are 0.01 m apart (0.21-0.96 m with the EKF's track).
- Not tested on a real walk. Search time on the Nano with a larger map not measured.
- The user's route goes through the open: [indoor-outdoor-route.md](../indoor-outdoor-route.md).

## 48. Old single-flight maps went round the take-off rule (2026-12-26)

The rule of section 46 was tested with the hall map alone. The Jetson searches five maps. Same 9 bags, 27 starts (0, 4, 8 s in), its real map files, 5 s per search as measured there:

- Before: hall map 17, an older map 4, none 6. One of the four was wrong: `auto_map_20261216_101648` put the take-off of `rec_20261224_123946` at (-0.74, 14.28), true (-0.14, -0.39): 14.7 m off, taken after 45 s.
- Now a map from one flight counts only for take-offs near that flight's own, once any map on the drone names spots. Hall 17, older map 2 (both right), none 8. None wrong. Longer waiting for the hall map (45 s) gave one more hall lock and kept the wrong one: not taken.
- Median time to the hall lock 10.6 s; with the hall map as the only file 7.7 s.
