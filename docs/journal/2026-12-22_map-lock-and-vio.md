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
