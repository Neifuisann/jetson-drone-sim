# Auto takeoff and landing (one-switch, DJI-style)

Status 2026-12-12: the patch is in every v1.18 image since `px4_v1.18.0_kakuteh7_port12_local_tko_gcc10_20261208.px4`
(flashed 2026-12-08; on the FC now: `..._tko_3motfix_bdshotfd_ihdg_gcc10_20261211.px4`), both param files applied
(backup `fc_backup/kakuteh7_px4_1180_20261208_1753_pre_tko.params`). Takeoff mode flown in log128/131/134 (section 7)
and, with the smooth-climb params, in log146/147/148 (section 8): the climb passes, tilt 6.9-9.0 deg does not.
Targets the PX4 v1.18.0 Kakute H7 port flashed on 2026-12-08 (v1.18 parameter names).

Files (project files `auto_takeoff_land/`, copies on the laptop):

| File | What |
|---|---|
| `real/params/kakuteh7_px4_v118_tko_land.params` | Part A: 4 params, safe on any v1.18 build |
| `real/params/kakuteh7_px4_v118_fltmode_tko_pos_land.params` | Part B: switch SB up/mid/down = Takeoff / Position / Land (`COM_FLTMODE1-6` 11 11 2 2 10 10: SB up is 2000 us on this radio). Only with the patch below |
| `real/firmware/px4_kakuteh7/auto_takeoff_nogps_v1.18.0.patch` | 35 lines in 3 files: Takeoff and Hold without GPS |
| `real/firmware/px4_kakuteh7/tko_xy_lock_v1.18.0.patch` + `real/params/kakuteh7_px4_v118_tko_xy_lock.params` | 2026-12-14, built, not flashed: level take-off (`MPC_TKO_XY_LOCK`), section 9 |
| `scripts/kakute_tko_sih.py`, `scripts/kakute_tko_sih_batch.sh`, `scripts/kakute_sih_regress_score.py` | SIH SITL with the FC's gains and noisy vision; take-off and regression profiles (section 9) |
| `sitl_tko_nogps_test.py` (project files) | SIH SITL test: no GPS, vision position from ground truth |

## 1. How it flies after Part A + B

1. SB middle (Position), throttle low, arm with the stick gesture as today.
2. Flick SB **up** (Takeoff) within 10 s (`COM_DISARM_PRFLT`). The drone spools up, climbs
   straight up at 0.7 m/s with XY locked to the liftoff point, stops at about 1.0 m and switches to
   Hold by itself. Sticks do nothing until you take over.
3. Flick SB to the **middle** (Position) to fly. Moving a stick fast in Takeoff/Hold/Land also
   takes over into Position (`MAN_OVERRIDE_SPD` 1, v1.18 default).
4. Flick SB **down** (Land): descends at 0.30 m/s, touches down, disarms by itself
   (log95 on v1.17: 3.3 s after first contact; see 5 for v1.18). Flick back to the middle to abort.

Flicking SB up while already flying just holds the current position and height (with the patch).
Altitude is no longer on the switch: PX4 still drops into it by itself if flow/VIO position is lost.
v1.18 also lets you arm with SB already up; the drone then takes off 0.5 s after arming
(read from the v1.18 code, not tested). Arming in Position first is the recommended routine.

## 2. Why today's throttle takeoff slides or rolls

log94_20000101_071050.ulg, Position mode, stick raised at t=206.0 s:

- PX4's takeoff ramp starts the climb-rate limit at 2.45 m/s **down** (-g / `MPC_Z_VEL_P_ACC` 4.0)
  and ramps it to the stick's climb rate over `MPC_TKO_RAMP_T` (1.0 s). During that second the
  vertical velocity integrator (`MPC_Z_VEL_I_ACC` 3.0) winds up downward.
- At the end of the ramp (t=207.0 s) the stick asked 0.22 m/s up but the controller still asked
  +1.97 m/s^2 **down**: thrust 0.28 against a 0.45 hover. Thrust crept up to 0.43 and the frame left
  the floor at t=208.6 s, **2.4 s** after the ramp started, and only after the stick went to 100 %.
- The integrator unwinds at `I x climb setpoint`. At 60 % stick (0.22 m/s) that is ~4 s of the drone
  sitting light on its skids with the XY controller already active and allowed 10 deg of tilt
  (`MPC_TILTMAX_LND`). Skids catch, it slides or tips: the "drift forward / roll" you see.
- Taking off in Altitude has no XY hold at all, and Stabilized gives raw throttle (log95 M2 hit 1.00
  at arming), so both are worse.

Fix: `MPC_TKO_RAMP_T` 1.0 -> 0.5 s halves the windup (~1.4 m/s^2), and Takeoff mode always climbs
at the full 0.7 m/s, which unwinds it in ~0.7 s. The pilot's throttle no longer matters.

## 3. Why stick-down landing doesn't disarm by itself

The land detector only starts looking for touchdown when the climb-rate setpoint is at least
1.1 x `LNDMC_Z_VEL_MAX` = 0.22 m/s down. Near the floor Position/Altitude mode caps descent at
`MPC_LAND_SPEED` 0.30 m/s, so the stick has to be ~75 % or more down; anything less and the drone
just pushes on the floor forever. Part A lowers `LNDMC_Z_VEL_MAX` to 0.15 m/s (threshold 0.165 m/s,
still 6x the 0.024 m/s grounded noise of log100). Land mode (SB down) does not depend on the stick
and already worked: log95 touched down at 0.30-0.37 m/s with <1 deg tilt and disarmed by itself.

## 4. What stock PX4 v1.18 does without GPS (SITL, SIH quad, vision position, no GPS)

EKF2 publishes no global position here (log94/95: `xy_global` 0, home `valid_hpos` 0), and the
navigator works in lat/lon. Results, stock vs patched:

| Case | Stock v1.18 | Patched |
|---|---|---|
| Takeoff from the floor at (4.0, 3.3) m | climbs in place to 2.0 m, but never "finishes" (stays in Takeoff) | climbs in place, then Hold at (4.2, 3.2, -2.2) |
| Takeoff selected in the air at (1.0, 1.1, -1.55) | **flies to the EKF origin (0, 0) and to 2.0 m** | holds (1.06, 1.14, -1.45), then Hold |
| Hold after a finished takeoff | needs a global position -> failsafe -> Land | runs in the local frame |
| Land | lands in place, disarms | same |

The middle row is why Part B (switch with Takeoff on it) waits for the patch: one flick up in flight
would fly the drone back to where the EKF/VIO started. On v1.17 even the floor takeoff would
head for the origin (v1.17 FlightTaskAuto has no takeoff XY lock).

## 5. v1.18 differences that matter here

- `LNDMC_TRIG_TIME` is gone (fixed 1.0 s instead of our 0.75 s): ~0.25 s more than log95's 3.3 s
  from first contact to disarm.
- New in v1.18: if a rangefinder is in use and `dist_bottom_valid` is false, land detection takes
  **3 s** instead of 1 s. With `EKF2_HGT_REF 2` our `dist_bottom_valid` stayed 0 on v1.17. Measure it
  on the first Land (step F4); if it is 3 s the drone sits ~3.5 s on the floor before disarming.
- `MPC_LAND_RC_HELP` is `MPC_AUTO_NUDGING` bit 1, `COM_RC_OVERRIDE` is `MAN_OVERRIDE_SPD`.

## 6. Test plan

Run each flight step from the taped mark and keep the FC log. `tko_trace.py LOG.ulg t0 t1 [step]`
(project files) prints mode, stick, tilt, position, climb setpoint, thrust and land flags, which is how
the log94 numbers above were read.

**Laptop**
- L1. Build the port + `auto_takeoff_nogps_v1.18.0.patch` (cloud build of stock v1.18 SITL + patch:
  0 warnings). Check the flash size stays under 1,703,936 B.

**Bench, props OFF, USB + battery (Part A, then Part B after flashing)**
- B1. Apply Part A (`--dry-run` first), reboot, read back the 4 values.
- B2. Part B: SB up/middle/down -> `listener vehicle_status` nav_state 17 / 2 / 18. (2026-12-08: SB up read 2000 us,
  so the first file version, 10 10 2 2 11 11, put Land on SB up; fixed to 11 11 2 2 10 10.)
- B3. Arm in Position, flick up: motors ramp; `listener trajectory_setpoint` x/y must equal the
  current `vehicle_local_position` x/y (not 0,0). Move the frame 1 m by hand with VIO running first.
- B4. Flick down (Land): motors drop, "Disarmed by landing" within ~5 s.
- B5. Arm with SB up: confirm whether it arms (v1.18) and that it spools up only.

**Bench results 2026-12-08 (log114, props off, v1.18 thread):** B2 pass with 11 11 2 2 10 10. B3 pass:
Takeoff with no GPS ramped thrust to 0.48 in ~1.5 s with the target x/y equal to the current local x/y.
B4/B5 not run: once Takeoff declared airborne with props off, the 3-motor detector fired (motor 2) and
ran the spin descent until the kill switch. That is expected with props off and `FT_3MOT_EN 1`, so the
Land -> "Disarmed by landing" check moves to the first props-on hover (F4).
Position mode drops to Hold ~5 s after selection when no Jetson obstacle data arrives (`CP_DIST` 0.8 m):
start the obstacle feed (`vio_bench.sh --to-fc`) before flying, or the drone will switch to Hold.

**Flights (Part A only first, low over a soft floor)**
- F1. Position-mode stick takeoff, 3x at 100 % stick, 3x at ~60 % stick. Pass: liftoff within 1.2 s
  of the stick, XY < 0.2 m and tilt < 5 deg in the first 3 s (log94 baseline: 2.4 s, 0.25 m, 3.2 deg).
- F2. Stick-down landing in Position, full down, 3x: "Disarmed by landing" within 4 s of touchdown.

**Flights with Part B (after flashing the patch)**
- F3. Takeoff 3x. Pass: holds 1.0 +/- 0.15 m (rangefinder), XY < 0.25 m, tilt < 5 deg, switches to Hold.
- F4. Land 3x from 1.0 m: touchdown 0.25-0.35 m/s, tilt < 3 deg, time touchdown -> disarm (see 5).
- F5. Fly 2 m away in Position, land, take off again: must climb in place (not head back).
- F6. In the air at ~0.8 m, flick SB up: must hold position and height.
- F7. Aborts: during Takeoff and Land flick to the middle -> Position holds; quick stick flick -> takes over.
- F8. With VIO off (flow + rangefinder only), repeat F3 and F4 once.

3-motor FTC: nothing here changes its code. Keep `FT_3MOT_EN 0` for these flights as in the
v1.18 test sequence, then repeat F3/F4 once with it on.

## 7. Not done / next

- A "Take off" / "Land" button in `flight_console.py` (laptop -> wfb -> Jetson -> DDS
  `vehicle_command`): possible once the switch flow works; not built.
- `MIS_TAKEOFF_ALT` 1.0 m is for indoors under the 1.5 m ceiling (the ceiling patch only acts in
  Altitude/Position). Raise it outdoors.

## 7. Flown results (2026-12-09 to 2026-12-11) vs a stick take-off

Takeoff mode (SB up) was flown in log128, log131 and log134. All three had motor-2 faults
(log128 loose prop; log131/134 motor-2 faults) and no belly velocity, so tilt and XY numbers are pessimistic.

| Take-off | Liftoff to 1.0 m | Peak climb | Tilt max | XY wander max |
|---|---|---|---|---|
| log128 Takeoff mode | 4.0 s | 0.34 m/s | 4.1 deg | 0.41 m |
| log131 Takeoff mode | 4.2 s | 0.38 m/s | 3.5 deg | 0.18 m |
| log134 Takeoff mode | 3.9 s | 0.37 m/s | 4.3 deg | 0.35 m |
| log145 stick, Position | 4.0 s | 0.24 m/s | 1.7 deg | 0.14 m |

Profile shape in Takeoff mode: for 0.5 s after the switch the climb setpoint is 0.6 m/s *down* (PX4's
ramp start, -g / `MPC_Z_VEL_P_ACC`) while thrust goes 0.27 -> 0.41. The drone then pops off the floor at
0.3-0.4 m/s, and the setpoint falls straight away to 0.27 m/s at 0.5 m and creeps at 0.1 m/s over the
last 0.2 m. The pilot reads that as "jump, then hesitate". The stick take-off in log145 climbed at a steady
0.10-0.24 m/s. DJI's auto take-off ends in a hover at about 1.2 m (DJI Mini 2 manual and Onboard SDK guide);
its climb speed is not published. Keep 1.0 m here: the lidar map needs a hover at or below 1.1 m.

## 8. Smooth climb: `kakuteh7_px4_v118_tko_smooth.params` (applied 2026-12-12 19:52, flown in log146-148)

Applied over USB and read back (`MPC_JERK_AUTO` 8.0, `MPC_TKO_SPEED` 0.7); backup
`real/params/fc_backup/kakuteh7_px4_1180_20261212_1952_pre_tko_smooth.params`. To undo: set both back to 2.0 / 1.5.

Cause of the jump-then-hesitate: below `MPC_LAND_ALT1` (10 m) the take-off trajectory's top speed is the
speed it can still stop from, jerk-limited. For a short distance d to the take-off height that is about
`MPC_JERK_AUTO / (2 x accel) x d`, i.e. 0.5 m/s per metre left with jerk 2 and accel 2. So the climb peaks just
after liftoff and creeps into hover. Fix: `MPC_JERK_AUTO` 2 -> 8 (keeps speed until near the top, brakes in
~0.7 s) and `MPC_TKO_SPEED` 1.5 -> 0.7 (caps the climb at 0.7 m/s and 1.4 m/s^2; without it jerk 8 pops to 0.79 m/s).
`MPC_TKO_SPEED` 0.7 equals `MPC_Z_VEL_MAX_UP`, so the Position-mode stick climb is unchanged.

SITL (`sim/kakute_cases_tko.txt`, `scripts/kakute_tko_test.py`, `scripts/kakute_tko_score.py`, v1.17 SITL with
sim GPS, `gz_t810_loaded_quad`, FC gains of log145), 3 runs each, ranges:

| Case | Liftoff after switch | Liftoff to 90 % | Peak climb | Dip after peak | 70->95 % | Overshoot |
|---|---|---|---|---|---|---|
| As flown (jerk 2, tko 1.5) | 3.0-3.1 s | 4.3-7.2 s | 0.27-0.28 m/s | 0.12-0.14 m/s | 2.2-3.9 s | 0.03-0.09 m |
| jerk 8, tko 1.5 (1 run) | 1.0 s | 3.3 s | 0.79 m/s | 0.77 m/s | 0.6 s | 0.03 m |
| jerk 6, tko 0.7 | 1.4-1.7 s | 2.1-2.7 s | 0.54-0.56 m/s | 0.03-0.07 m/s | 0.7-1.1 s | 0.03-0.05 m |
| **jerk 8, tko 0.7 (the file)** | 1.5 s | 2.1-2.2 s | 0.56-0.58 m/s | 0.00-0.01 m/s | 0.6-0.7 s | 0.03 m |
| jerk 8, tko 0.5 | 2.5-2.7 s | 2.1-2.5 s | 0.47-0.48 m/s | 0.00 m/s | 0.5-0.6 s | 0.03-0.09 m |

The real logs (section 7) scored 1.6-2.8 s for 70->95 % and a 0.22-0.28 m/s dip, so the sim shows the same crawl;
its liftoff is slower than the real 1.1-1.25 s. Land is unchanged by the jerk (0.30-0.36 m/s, floor 4.7-5.0 s after
the switch). `MPC_JERK_AUTO` acts in auto modes only (Hold, Land, Takeoff); Position mode uses `MPC_JERK_MAX`.
If 0.57 m/s feels fast, `MPC_TKO_SPEED` 0.5 gives 0.47 m/s with no dip but also caps the stick climb at 0.5 m/s
below 5 m.

Flight check (F6): 3 take-offs from the taped mark, score with `python3 scripts/kakute_tko_score.py LOG.ulg`.
Pass: dip < 0.05 m/s, 70->95 % < 1.0 s, overshoot < 0.15 m, tilt < 5 deg.

F6 flown 2026-12-12 evening (log146/147/148, 3 take-offs): liftoff to 90 % in 1.25-1.37 s (was 3.6-5.2 s),
70->95 % 0.38-1.05 s, overshoot 0.03-0.06 m, peak climb 0.74-0.78 m/s, dip 0.26-0.30 m/s, tilt 6.9-9.0 deg (was
3.5-4.3). The climb passes; tilt fails. The tilt is commanded: below 1 m PX4 copies the EKF's horizontal velocity
into the trajectory every cycle (FlightTaskAuto, take-off climb priority) and then pulls back to the lift-off point
at `MPC_JERK_AUTO`, so the horizontal acceleration feedforward swung 1.37-1.74 m/s^2 (jerk 2: 0.46-0.86) and the
attitude setpoint +/-5-8 deg at ~1.7 Hz while the position error stayed < 0.03 m. The sim's clean GPS velocity
does not show it. Options: `MPC_JERK_AUTO` ~4 (some crawl back), or a firmware change that keeps a lower horizontal
jerk in the take-off climb (needs a flash). `MPC_ACC_HOR` is not an option: Position-mode sticks use it.

## 9. Level take-off: `MPC_TKO_XY_LOCK` (firmware patch, 2026-12-14, built, not flashed)

Patch `real/firmware/px4_kakuteh7/tko_xy_lock_v1.18.0.patch` (on top of the flashed `ihdg` tree), param file
`real/params/kakuteh7_px4_v118_tko_xy_lock.params`. `MPC_TKO_XY_LOCK 1`: below 1 m above lift-off the horizontal
trajectory stays at the lift-off point with zero velocity and acceleration, so only the position/velocity PID
(`MPC_XY_P` 0.8, `MPC_XY_VEL_P_ACC` 1.8) corrects drift. Stock (0) re-seeds the trajectory's horizontal velocity
from the EKF every cycle and pulls back at `MPC_JERK_AUTO`: a jerk-limited, time-optimal loop around the ~0.2 s
actuation lag, so the acceleration setpoint swings about jerk x lag (~1.5 m/s^2 at jerk 8) whatever the noise.

Sim: PX4 SIH (no Gazebo) with the FC's gains, T810 mass/inertia (`sim/airframes/10090_sih_t810_kakute`), no GPS,
vision position + velocity at 15 Hz with noise (`scripts/kakute_tko_sih.py`, batch `scripts/kakute_tko_sih_batch.sh`,
score `scripts/kakute_tko_score.py`). Vision velocity noise 0.04-0.10 m/s gave the same tilt, and the sim reads
~1.3x the real tilt but the same jerk 8 / jerk 2 ratio (~2). Take-offs from a level rest, `MPC_TKO_SPEED` 0.7,
tilt counted from the switch to 3 s into Hold:

| Case | Runs | Tilt | Tilt setpoint | Horizontal accel setpoint | Liftoff to 90 % |
|---|---|---|---|---|---|
| jerk 8 stock (flown now; real 6.9-9.0 deg) | 4 | 8.3-11.2 deg | 9.6-13.5 deg | 1.60-2.09 m/s^2 | 1.6-2.6 s |
| jerk 4 stock | 3 | 4.3-5.8 deg | 5.4-6.7 deg | 0.82-1.13 m/s^2 | 2.1-2.7 s |
| jerk 2 stock (real 3.5-4.3 deg) | 4 | 3.5-4.3 deg | 4.0-4.9 deg | 0.73-0.93 m/s^2 | 2.6-2.9 s |
| jerk 8, lower XY jerk 0.5 in the climb (tried, dropped) | 4 | 2.8-5.2 deg | 3.2-6.3 deg | 0.26-0.81 m/s^2 | 1.6-1.8 s |
| **jerk 8 + `MPC_TKO_XY_LOCK 1`** | 6 | **1.7-2.8 deg** | 2.3-4.1 deg | 0.11-0.37 m/s^2 | 1.9-2.6 s |
| jerk 4 + `MPC_TKO_XY_LOCK 1` | 2 | 2.2 deg | 3.0 deg | 0.15-0.16 m/s^2 | 2.4-2.8 s |

The lower-XY-jerk variant let the trajectory drift with the drone (0.3 m in one climb) and then snapped back at
jerk 8 when Hold took over (10-14 deg), so it was dropped. With the lock, one later take-off drifted 0.3 m in the
climb and tilted 7.6 deg at the hand-over to Hold; the climb itself stays < 4 deg.

Regression (`--profile regress`, `scripts/kakute_sih_regress_score.py`, jerk 8, 3 runs stock, 4 with the lock):
Takeoff -> Hold -> Position stick pulses -> Takeoff selected in the air (goes to Hold) -> Land and disarm; Takeoff ->
Return (refused without a global position in both, as on the real drone) -> Land; Takeoff -> vision off 8 s
(failsafe Descend, then Land and disarm in both). Same mode changes, landings and disarms; Position, Hold and Land
peaks the same within run-to-run spread. At jerk 8 the switch into Land gives a ~1 s jolt of 9-12 deg in the sim
(both builds; jerk 4: 5-7 deg, jerk 2: 3-5 deg), then a level descent. Builds: SITL and `holybro_kakuteh7_default`
(gcc 13.2, 1,609,244 B).

Flash and check (F7): build the `ihdg` tree + this patch, flash (README in `real/firmware/px4_kakuteh7/`), back up,
apply the param file, 3 take-offs from the taped mark, `python3 scripts/kakute_tko_score.py LOG.ulg`.
Pass: tilt < 4 deg, tsp < 4 deg, asp < 0.5 m/s^2, 70->95 % < 1.0 s. Undo without a reflash: `MPC_TKO_XY_LOCK 0`.
