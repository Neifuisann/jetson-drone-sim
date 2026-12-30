# Return home and precision landing

The updated controller passed 42 of 42 offline scenarios, including holds and cancellations. The 2026-12-20 bench test did not qualify it for flight. Keep SC in the middle on the bench. See the [2026-12-20 bench results](journal/2026-12-20_long-horizon-rd.md).

Updated 2026-12-19. Printed A3 pad primary. Natural features remain **unproven
on this floor**, secondary and off by default. See the
[journal](journal/2026-12_rth.md).

The RTH controller (`real/jetson/rth.py`), nested pad detector
(`real/jetson/pad.py`), persistent arming-time home store (`HomeStore`),
outbound breadcrumb recorder (`BreadcrumbTrail`), and PX4 v1.18 handover gate
(`RthHandoverGate`) are now verified across offline regression (14 cases × 3
reps × 2 repeats = 84/84 runs) and real PX4 v1.18 + Gazebo Harmonic SITL
(18/18 core flights + 11/11 extended flights, zero contacts). Live companion
uXRCE-DDS publishing belongs exclusively to `real/jetson/offboard_exec.py` via
the shared `step_exec(obs)` contract and stays disabled until explicitly gated
for flight. Physical Jetson Nano ARM64 runtime timing, real flight on the
Kakute H7, and EV/OpenVINS EKF2 closed-loop in SITL remain unverified.

## Before the first automatic RTH (2026-12-19)

Review verdict on 2026-12-19: path to home and obstacle handling work, but three things blocked a real
RTH. All three are fixed and tested; none has flown.

| Problem found | Fix | Evidence |
|---|---|---|
| A* ran inside the 20 Hz tick. On the Nano (load 7-9) a failed plan with its 4 fallbacks took up to 0.9 s, during which PX4 kept the last setpoint | `rth.py` `async_plan`: `plan_with_fallbacks()` runs on a worker thread (latest request wins). `step()` hovers on a blocked leg until a plan arrives and drops any plan made > 0.60 m from where the drone is now, or for a target > 0.30 m away. The breadcrumb shortcut check is one numpy call (it was 14 scalar calls a step). Library default stays synchronous; `offboard_node.py` turns it on | Nano, same inputs, paced at 20 Hz: dense-clutter replay worst step 778 -> 54 ms (p99 643 -> 38 ms, 117 -> 4 late ticks); `sess257` stream worst 570 -> 42 ms (p99 235 -> 28 ms, 25 -> 0 late ticks). Synchronous mode gives bit-identical commands to the committed `rth.py` on 4575 recorded steps |
| A stick takeover only stopped the stream: PX4 flew the last setpoint for `COM_OF_LOSS_T` 1.0 s with sticks ignored | `offboard_exec.cancel()` sends `DO_SET_MODE` Position when the FC is still in Offboard; never after an SB flip, which the pilot's switch decides | `TestRthAsyncPlanAndTakeover`, `mission_test.py pilot_takeover` (`posctl_cmds=1`, `extra_sp=0`) |
| `offboard_node.py` was not started anywhere | `vio_bench.sh --px4` starts it dry-run with `--shadow-follow` and a decision log (`data/offboard/`) | Live on the Jetson with the full stack: 9 % of a core idle, tick p95 12 ms |

Shadow flight #9 (18:42, `sess258/log100`, [journal](journal/2026-12_rth.md)) found three more, fixed the same
evening and not flown:

| Problem found | Fix | Evidence |
|---|---|---|
| An obstacle less than `min_standoff_m` 1.04 m from home makes home unreachable for A*. RTH flew detours toward it until the 36 s stagnation hold (room replay, box 1.0 m from home: 77 s, 16 m) | Home blocked = a real return (not an occlusion shadow) `< 1.04 m` from home for 1.0 s (exit at 1.19 m). RTH then flies to the nearest free spot (clearance `standoff_m` + 0.05 m) within 2.6 m of home, faces home, waits 8 s (`home_blocked_wait_s`) and holds; if it clears (a person walks away) it resumes and lands. No 0.10 m progress toward that spot for 12 s = hold where it is. Occlusion-shadow cells within 1.56 m of home are dropped (a box 1.1-1.3 m from home hid home behind its shadow). Within 0.30 m of home with no progress for 3 s counts as arrived (an obstacle 1.05-1.15 m away kept the shield from the 0.12 m arrival) | `TestFlight9Fixes`: wall / 0.9 m box at 0.90-1.00 m hold 0.30-0.50 m from home in 14-31 s; 1.05-1.30 m all land 0.00-0.29 m from home (before: wall 1.05 m and every box `<= 1.3 m` held). Flight #9 room, box 1.0 m from home: holds 2.0 m out after 34 s, 5.3 m flown. Flight #8 room 7/7 and flight #9 room 7/7 starts still land, 4/4 boxes 1.8 m from home land with `>= 1.38 m` clearance |
| Live meant restarting the stack with `--offboard-args "--enable-live"` | Console button "RTH button: DRY-RUN / LIVE" (named "RTH mode" until 2026-12-23; it is only about the RTH button on the laptop, SC up is always live) -> `POST /live/set {"live": true}` (bench_ctl proxies it). LIVE only on the ground, disarmed, no task running; it lasts one flight: the next disarm puts the node back in dry-run. Going back to dry-run needs no confirm | `test_live_switch_*`, console `test_rth_live_switch_button_2026_12_19`; on the Jetson 2026-12-19 19:25: bad value 400, LIVE 200 (`dry_run` false in `.offboard.json`), dry-run 200 |
| A dry-run RTH that reached the landing ended in FAULT (no Auto.Land to confirm), and the decision log kept writing 1,400 idle lines after a cancel | Dry-run landing ends IDLE with "dry-run: would command Auto.Land here"; the log stops 5 s after CANCELLED / FAULT / IDLE | `test_dry_run_landing_ends_idle_not_fault` |

RTH is never battery-gated above critical: it ignores the 3.75 V/cell mission reserve and refuses only below
`crit_bat_land_v_cell` 3.50 V, where the executive commands Auto.Land anyway. Since 2026-12-19 the refusal message lists
only what blocked it (flight #9 was refused for position `none`, q 33).

## RTH from the transmitter: switch SC (flown 2026-12-19, flight #11)

RadioMaster Pocket `SC` = ch7, mapped to AUX1 on the FC (`RC_MAP_AUX1 7`, `real/params/kakuteh7_px4_rc_aux1_sc.params`).

| SC | What happens |
|---|---|
| middle -> **up**, flying | RTH starts, **live** even with the console in dry-run (the switch is the pilot's command); live ends at disarm |
| up -> middle (or down) | cancels the RTH: Position. Also aborts the Auto.Land that RTH handed over to; never a critical-battery landing |
| up at start-up, or still up after a cancel / landing | nothing until SC goes back to middle and up again |
| sticks or SB during an SC RTH | cancel as before (sticks -> Position, SB -> the pilot's mode) |

It needs the same entry checks as the console button (airborne, Position, SB middle, sticks centred, position
valid, home set). A refused start is logged ("SC up: RTH refused: ...") and stays dry-run. The console's Autonomy line
shows `SC UP / middle / down (aux1 +1.00)`. Bench check 2026-12-19: SC up = `aux1 +1.00` (ch7 confirmed); if the
transmitter layout changes, find SC's channel and change `RC_MAP_AUX1`. Turn it off with `rc_rth_aux_index None` in `offboard_exec.py`.

## In the repo, not on the Jetson (2026-12-24)

- RTH waits up to 15 s over home while more than 0.30 m of map correction is still open (`map_owed_max_m`, `map_owed_wait_s`), because flight #17 run 2 landed 1.2-1.5 m off that way.
  A map that falls silent does not end the wait: the descent needs 2 s of map samples with less owed (`owed_ok_s`), or the 15 s. Position lost altogether over a checked spot: it lands after about 5 s.
- Narrow gaps: walls more than 45 deg off the way may come to 1.00 m, blocked breadcrumbs are skipped after 8 s of standing (journal 2026-12-22 section 21).
- Our own printed sheet (IDs 45, 16, 23) seen in 8 frames in a row is believed up to 2.5 m from the believed home (`pad_home_id_max_disagreement_m`),
  any other tag up to 1.25 m as before. RTH takes a tag up to the same 2.5 m (`pad_max_offset_m`, one number for both); a tag further away is ignored, it no longer stops RTH. Use each ID on one sheet only.
  Sheet B (IDs 104, 4, 36) is for the delivery place: RTH ignores it, a delivery ignores sheet A ([offboard-mission.md](offboard-mission.md), `marker`). Tag guidance is still off by default.
- **Never lay out two sheets with the same letter.** With both in view their markers can be mixed: 33 of 131 finds in made-up pictures (2026-12-24). One A at home, one B at the delivery place.
- With it on, no sheet in view and home possibly more than 0.70 m off (`safety.pos_err_m`), RTH turns once on the spot (360 deg at 15 deg/s, 60 s at most, `pad_search_*`)
  before it lands without the sheet. Without a sheet this costs 24 s.
- D430 silent for 0.8 s: the drone moves only over ground it has seen or flown over in the last 180 s, at 0.30 m/s, else it stops
  (`depth_blind_slow` / `depth_blind_stop`). A mission turns home after 3.3 s, and does not start without depth. Before, the lidar's "clear"
  hid it. It stops again behind the RTH patience timers and then holds: take over by hand.
- After the fence bends a command, the obstacle check runs again on the new direction.

## Flying while turning (flown on flight #17, 2026-12-23)

Until flight #16 RTH stood still until the nose pointed along the way, so that the depth camera leads: it is the only sensor that sees things below the
lidar. In the four RTHs of flight #16 that cost 52 s, with yaw at 14 deg/s (the VIO limit, unchanged). For 49 of the 52 s the camera had already seen the
ground ahead earlier in the flight.

- `SeenGround` in `rth.py` remembers, from take-off on, which 0.20 m cells the camera has seen clear (1.35-3.2 m ahead, 0.30 m before the nearest return)
  or the drone has flown over. It is forgotten after 180 s, on arming on the ground, and on an EKF jump over 0.30 m or a heading reset. A cell does not
  count for flying more than 0.20 m lower than it was seen from. `offboard_exec.py` fills it.
- If the next 1.20 m are seen over 0.6 m width, RTH moves at once with any heading, at 0.40 m/s or more, and turns on the way.
- **Ground nobody has looked at still needs the nose first**, so it still stops there.
- The nose aims 1.5 m along the way, not at the next waypoint, and RTH slows down only for the end of the way. While the planner works (0.6 s at most)
  it goes on at 0.30 m/s if the lidar sees 0.6 m clear.
- The obstacle shield is unchanged and still acts last.
- What it cannot know: a low thing put on seen ground after the camera passed. Something the lidar sees (a person, a chair back) still stops it.
- Same day: home counts as blocked only when judged from within 4 m (`home_blocked_judge_m`). A far echo had made RTH give up 8.6 m out in SITL.
- A plan that turns back and is much longer than the last one must stay the only way for 1.5 s (`turn_back_wait_s`). Without it RTH went back and forth for 60 s in front of a 2.24 m gap in SITL.
- Off: `fly_while_turning` False in `RTH_DEFAULTS`. Test: `real/laptop/test_rth_fly_through.py` (run as a script with an old `rth.py`: table old/new).
  Evidence: [journal](journal/2026-12-22_map-lock-and-vio.md), section 14.

## Position lost during RTH: going on with belly velocity (2026-12-22, not flown)

In flight #13 RTH stood still for 35.6 s and 22.7 s with source `none` / `holdover`, while the belly camera's velocity
still reached the EKF. Now `offboard_exec.py` lets RTH go on in that state (`vel_src: belly` in `.vio_px4.json`):

- `rth.py` flies at `vel_aided_speed_ms` 0.30 m/s at most and turns at `vel_aided_yaw_scale` 0.5 (7 deg/s).
- Allowance `vel_aid_max_s` 30 s of outage, given back at 3x in healthy time. After it, or when belly velocity stops for more than
  `vel_aid_gap_s` 1.0 s, RTH freezes, and holds after the usual 5 s. `vel_aid_max_s 0` turns it off.
- Never in missions, with `ekf_vel_suspect`, or without belly velocity. `pos_supervisor.py` still sends no position.
- Why 30 s: belly velocity added up against hall-map lidar on flight #13 was off by p90 0.6-0.8 m after 20 s, 0.8-0.9 m after
  40 s, worst 1.4 m. The home snapshot below corrects up to 1.5 m.

Log replay: longest stop 35.6 -> 2.3 s (RTH 1) and 22.7 -> 2.5 s (RTH 2a). Tests: `TestFlight13Fixes`.

## Lidar home snapshot: landing on the real take-off spot (2026-12-21, not flown)

Flight #12 (2026-12-20, `sess261/log100-102`, [journal](journal/2026-12_rth.md#2026-12-20-flight-12-three-sc-rths-rth-3-landed-12-m-off))
handed off to PX4 Auto.Land 0.03-0.19 m from EKF home. RTH 3 touched down about 1.1 m from the take-off spot
by lidar scan matching (pilot estimate about 1 m).
The EKF drifted on the return leg (VIO 3 features, lidar rank 2 in the corridor) and the map localiser near home then
tracked a wrong minimum that agreed with the drifted EKF. RTH can only be as good as the home estimate, so RTH now
measures the EKF error over home directly:

| Part | What it does | Default |
|---|---|---|
| `home_anchor.py` (`pos_supervisor` lidar thread) | Stores 12-30 levelled scans while hovering within 0.40 m of the lift-off point in the first 15 s after take-off, in the EKF frame of that moment. Within 1.5 m of it (EKF minus the current lock), matches 0.8 s of merged scans to them (ICP + ±2.5 m / ±12° search) at 4 Hz. Takes an error up to 2.6 m (1.6 m until 2026-12-24: flight #19.2 was 1.84 m off and got no correction, [journal 41](journal/2026-12-22_map-lock-and-vio.md)). Accepts a fix only if rank 3, ≥ 30 points within 0.10 m, ≥ 60 % of overlapping points within 0.10 m, median residual ≤ 0.075 m, and it fits the scan clearly better than "the EKF is right" (≥ 20 % and ≥ 10 more points), or both agree. Locks on 3 fixes within 3 s that agree within 0.25 m. Resets on leaving the 1.5 m circle and at disarm | on; `--no-home-anchor` turns it off |
| `.vio_px4.json` `home_anchor` | `ok`, `err_n`, `err_e` (EKF minus true position, m), `lock_age_s`, `inside`, `ready`, last fix metrics | written at 5 Hz |
| `offboard_exec` | passes a lock younger than 2 s as `home_shift`; "matching but not locked" as `home_pending` | `home_anchor_enabled` True |
| `rth.py` | Aims at home plus the correction and freezes the correction once descent starts. In `acquire` with home > 0.25 m away and height ≥ 0.55 m, re-enters `return` at cruise speed. Waits up to 3 s over home while `home_pending` | `home_shift_max_m` 1.6, `home_reshift_m` 0.25, `home_anchor_wait_s` 3.0 |

Offline on the three flight #12 bags (`real/laptop/fixtures/flight12_home_anchor.npz`, made by
`make_home_anchor_fixture.py`):

| RTH | Error by independent scan-to-scan ICP | Anchor lock (N, E) | Lock vs arrival over EKF home |
|---|---|---|---|
| 1 | ~0.1-0.4 m (hall has a 2nd ICP minimum 0.5-0.6 m north) | +0.27..+0.29, +0.18..+0.31 (most fixes refused as ambiguous) | 1.4 s before |
| 2 | ~0.35 m | -0.16..-0.28, +0.25..+0.36 | 2.4 s after |
| 3 | ~1.1 m | -1.13..-1.21, +0.23..+0.27 | at arrival (83.1 s) |

Closed-loop kinematic check (`TestHomeAnchorFlight12`): with the RTH 3 error the old controller lands 1.2 m off; with the
shift it lands within 0.32 m of the real home, also when the lock comes 2.4 s after arrival (flies back in `return`).
On the Nano with live VIO running, the three fixture replays spent 0.28-0.55 s in scan processing per flight,
with a maximum of 50 ms per scan. The 417 ms cold initialization ran before the first scan. Landing accuracy
with the correction still needs a flight measurement. SC out of up cancels RTH. Disable the correction with
`--no-home-anchor` in pos_supervisor or `home_anchor_enabled` set to False in the executive.

## After the first live RTHs (flight #10, 2026-12-19)

Flown in flight #11 ([report](journal/2026-12-19_flight-11-report.md)): 2 of 3 RTHs landed, 5-9 deg of yaw within 1 m of home,
3 s from arrival to Auto.Land. The third held 9.4 m out because neither VIO nor the lidar gave a position there. The
"position lost over home" landing did not come up, so it is still untested in the air.

Flight #10 (`sess259`, [journal](journal/2026-12_rth.md)): 3 live RTHs from 6.4-12.4 m, path and obstacles fine,
landings 0.10-0.22 m from EKF home. Fixed the same evening:

| Problem | Fix | Evidence |
|---|---|---|
| RTH flew home lower than the pilot (1.05 m requested, flown at 1.2 m) | Console asks for 1.5 m; RTH cruises at the higher of that and its start height (cap 2.5 m, no upward sensor). It climbs and turns in place before it moves | `test_climbs_to_cruise_height_before_moving`: moves off at `>= 1.42 m` |
| ~200 deg spin 0.3-0.5 m from home (yaw chasing the bearing of a wandering estimate) | Without a pad camera, within 1.0 m of home: hold the heading and slide at <= 0.30 m/s | flight #9 room, 12 runs with a 0.05-0.12 m/sqrt(s) position wander near home: yaw within 1 m of home 0 deg (old: median 30-40, max 65-77 deg) |
| Slow landing: `align` turned to the take-off heading (120 deg, 9 s) and `acquire` waited 4 s for a pad that is never fed; the turn cost VIO features -> HOLDING 9 s / 19 s | `pad_available` False (offboard_exec: no `update_rth_perception`): no align, no pad wait. RTH descends at <= 0.50 m/s, centred and checking the spot, to 0.70 m, then PX4 Auto.Land (0.30 m/s) | arrival -> hand-over 2.0 s in all 12 runs (old 6.0 s median at 1.05 m); flight #8 and #9 rooms 7/7 + 7/7 land |
| Position lost > 5 s over home -> HOLDING in the air | Over home (<= 0.30 m), in acquire with the spot checked: land instead. Elsewhere it still holds | `test_position_loss_over_checked_home_spot_lands`, `..._away_from_home_still_holds` |

Still open:

- No pad detector or lidar-mapped home reaches the executive, so only Tier 3 landing exists: every bin `>= 1.2 m`,
  AGL `>= 0.5 m`, home error `<= 0.3 m`. The pilot stands `>= 2 m` from home. Landing accuracy is the EKF's: flight
  #10's ~1 m error was drift (lidar matched no saved map, 65 % of scans rejected).
- `sb_aux_index` is `None`: the SB switch is seen only through the FC mode change.
- Live: the SC switch (above) always is, whatever the console shows. The laptop's own RTH button needs "RTH button: LIVE" (one flight) or
  `--offboard-args "--enable-live"`.
- SC counts after 0.15 s in the new position (`rc_rth_debounce_s`, 2026-12-23): one bad radio frame cancelled the landing in flight #14 run 2
  ([kakute-h7.md](kakute-h7.md), "Receiver bytes lost").
- RTH may start outside the 15 m fence since 2026-12-23. The fence radius then grows to the farthest point flown + 1.50 m for that RTH only;
  the height limits still apply. Flight #14 run 2 was refused twice, at 15.30 and 15.35 m.

## Print and orientation

Print [A3](../sim/rth/pad_A3.pdf) or [A4](../sim/rth/pad_A4.pdf) portrait
at 100% on flat matte paper. Disable fit-to-page. PNG versions are 254 dpi.
Verify the outer black square with a ruler. The centre of the sheet, at
the centre of ID 16, is the landing point under the IMU. Put the separate
marker towards the tail. Align the nose with the opposite short edge.

| Paper | Sheet mm | ID 45 mm | ID 16 mm | ID 23 mm | ID 23 centre aft mm |
|---|---|---:|---:|---:|---:|
| A3 | 297 × 420 | 252 | 48 | 48 | 168 |
| A4 | 210 × 297 | 180 | 36 | 30 | 124 |

All IDs of sheet A use `DICT_4X4_50`; on sheet B 104 (big) is our own code, 4 (middle) and 36 (aft) are from that list, sizes as on A. The inner code sits in the white middle of ID 45.
The 0.22 m lever inferred from `log142` puts the origin outside the vertical
field at 0.196 m range; ID 23 provides the same origin through its known
168 mm aft offset and detected orientation.

`real/jetson/pad.py` defaults (`fallback=None`) to the tuned exact-code black-
border detector `square_ids` (`block=27, C=4, min_contrast=16, min_area=140` at
640 px, top-32 contour cap, fast conditional dim linear stretch when `p95 < 110`)
with a two-scale wide `cv2.aruco` fallback (`win=(17, 35, 18), perim=0.055`)
only on dim frames (`p95 < 105`), plus an early `< 22` contrast reject,
equidistant `t >= 1.45` guard, `min_edge_px = max(8.5, 11.0 * w/640)`,
`edge_tol = 0.28`, `agree_m = 0.055`, and 2-of-3 marker consensus. On the
10,800-frame domain-randomized GPU stress suite (`rl/pad_stress_a3_20261216.json`),
`tuned_square_robust` eliminates `cv2.aruco`'s nested-ID-45 dead-zone at
0.90–1.30 m (32% → 100% clean across 0.25–2.05 m, 99.8% hard shadow, 0/1,200 FP)
and cuts bare textured-concrete CPU from 13.30 ms to 2.94 ms (1 thread, laptop).

## Controller architecture & defaults (`real/jetson/rth.py`)

Parameters are calibrated to the Kakute H7 / PX4 v1.18 limits measured in the
2026-12-14/15 flights (`log13`: `MPC_XY_VEL_MAX=1.0 m/s`, `MPC_ACC_HOR=1.5 m/s^2`,
`MPC_LAND_SPEED=0.3 m/s`, `MAN_OVERRIDE_SPD=1.0`, `MAN_DEADZONE=0.14`,
`COM_OF_LOSS_T=1.0 s`, `COM_OBL_RC_ACT=0`) and cross-checked against 360,448
randomized CUDA flights (`rl/mc_opt_rth_mission_20261216.json`):

- **Obstacle avoidance & 2.5D planning**: swept radius 0.40 m + 0.80 m margin =
  `standoff_m = 1.20 m` (A* planning margin `+0.16 m`, soft inflation `1.85 m`,
  minimum fallback planning radius `1.04 m`). Sparse 0.20 m timestamped grid
  (`30 s` TTL, exact angular-bin clearing, 2-hit persistence beyond 2.2 m,
  15 s 2.5D occlusion shadows behind near forward-depth hits, `depth_seen` cells
  protected from 2D lidar over-the-top erasure and projected onto side/rear bins
  for 15 s). Flat-int A* detouring with string-pull smoothing, detour-side
  hysteresis, 2.0 s dead-end debounce (`block_hold_s`), and dead-end handling
  (`climb_over` up to `2.20 m` **only** when `overhead=True`, else safe `hold`).
- **Outbound breadcrumbs (`BreadcrumbTrail`)**: records safe visited airborne
  NED poses (`h >= 0.45 m`, 360° clearance `>= 0.85 m`, `0.45 m` spacing,
  `0.40 m` loop pruning) with live line-of-sight shortcutting during RTH.
  Since 2026-12-23 progress (the 36 s "dead end" timer) counts along the breadcrumbs, and on longer ways RTH aims up to 1.6 m further along
  them than the crumb it is level with (`breadcrumb_ahead_max_m`), because drift moves the line sideways into walls. 110 m building:
  [journal](journal/2026-12-22_map-lock-and-vio.md), section 6. 5 of 5 SITL round trips of 220 m; not flown on the drone.
  When no detour is found RTH hovers, looks to both sides and plans again for 34 s before it holds (`dead_end_patience_s`, 2 s until 2026-12-23; section 8).
  Since 2026-12-24 it then also looks 9 m instead of 4 m to each side (`wide_*`), so it gets round an 8 m wide wall; not flown.
  Beside the breadcrumbs by up to 3 % of the way flown (2.5-5 m) counts as drift, and when the line lies behind a wall RTH follows the corridor it sees
  (`_in_sight_beside`, `squeeze_margins_m`; section 9).
- **Cruise & reactive shield**: `cruise_speed_ms = 0.85`, `detour_speed_ms = 0.70` (0.55 / 0.48 up to flight #17, 2026-12-23),
  `max_accel_xy_ms2 = 1.20`, `yaw_rate_max_rads = 0.244` (14 deg/s for OpenVINS
  tracking), gentle `0.24 m/s` omni final creep when `<= 0.75 m` from verified-
  clear home, and an unconditional 20 Hz swept-corridor reactive safety shield
  (required because PX4 `CollisionPrevention` does not run in Offboard).
- **3-tier precision landing policy (no low hover without an AprilTag pad)**:
  1. **Tier 1 (A3 pad locked)**: precision visual descent (`center_tol_m = 0.07`,
     altitude-scaled plausibility cap `min(1.35, max(0.85, 1.35*h))`) down to
     `land_handoff_h_m = 0.30 m` → PX4 `AUTO.LAND`. Losing an established pad
     lock freezes descent immediately and holds (`'pad lost'`) after 2.0 s
     without silently downgrading.
  2. **Tier 2 (No pad after 4.0 s → takeoff lidar-map fallback)**: centers XY at
     safe optical-flow height (`>= 0.60 m`, `fallback_center_tol_m = 0.15 m`)
     and commits directly to continuous PX4 `AUTO.LAND` at
     `fallback_land_handoff_h_m = 0.60 m` (avoids ground-effect hover below
     0.55 m where PB04 optical flow degrades). Transient ICP dropouts freeze
     descent for up to 1.5 s (`map_lost_timeout_s`).
  3. **Tier 3 (No pad & no map, `allow_clear_home_land = True`)**: if all 72
     bins are known and `>= 1.20 m` clear, `h >= 0.50 m`, and `|home_vec| <= 0.30 m`,
     centers at `>= 0.60 m`, emits `'No pad/map — landing spot clear, committing
     AUTO_LAND on EKF home'`, sets `fallback = True`, and commits straight to
     PX4 `AUTO.LAND`. Any unknown (`65535`) or obstructed (`< 1.20 m`) bin,
     `h < 0.50 m`, `|home_vec| > 0.30 m`, or `allow_clear_home_land = False`
     triggers an immediate safe `hold`.
  4. **Range discontinuity (`> 0.12 m` in descent)**: stops descent and climbs
     `0.30 m` **only** when `overhead = True` (else immediate `hold`). Optional
     `resume_after_recover = True` requires 1.0 s stable range plus pad re-lock.
- **Persistent home (`HomeStore`) & PX4 v1.18 handover (`RthHandoverGate`)**:
  freezes home once on arming/liftoff (survives brief arming-time EKF glitches
  via `pre_arm_ground`, never overwritten mid-flight unless `set_explicit()`,
  atomic `/dev/shm` JSON persistence). `RthHandoverGate` never arms the FC;
  requires airborne Position (`NAV_POSCTL`), SB middle, valid home/sensors, and
  centered sticks (`<= 0.14`); pre-streams 20 Hz current-pose position setpoint
  for 2.0 s → sends `MAV_CMD_DO_SET_MODE (1, 6)` → requires both `COMMAND_ACK`
  and `nav_state == OFFBOARD` before RTH motion; immediately cancels and stops
  streaming on fast stick override (`MAN_OVERRIDE_SPD = 1.0`), SB down (Land),
  SB up (Takeoff/Hold), any mode change, or heartbeat loss (`> 0.5 s`),
  requiring a fresh request afterward.

## Disarmed hand check

From the laptop repository root, with the Jetson reachable over the existing
link, check host OpenCV. No install or rebuild needed.

```bash
j=$(python3 real/laptop/jetson_link.py --ssh) && ssh $j 'python3 -c "import cv2; print(cv2.__version__, hasattr(cv2, \"aruco\"))"'
```

Remove props. Keep the FC disarmed. Have `belly_flow` and `pos_supervisor`
running as for the flight console. The check only reads the GDP stream and
supervisor JSON; it never opens a camera or sends FC commands. Place a tape
mark 50 mm to the aircraft's left of pad centre (pad 50 mm right of IMU), nose
pointing away from ID 23, and hold 1.00, 0.60 and 0.30 m for ~12 s each:

```bash
real/laptop/pad_check.sh A3
```

For the lean of the camera use `real/laptop/pad_check.sh A3 --right 0` with the drone's middle over the sheet's middle (string and nut), at 1.0 and
0.6 m: the last line says how many degrees it leans. Expected from the video of 2026-12-20: 4-6 deg backwards, 8 cm too far forward from 1 m.

Logs go to `data_bench/pad_checks` on the laptop and `~/drone_ws/data/pad_*.jsonl`
on the Jetson. At 5 Hz, 20 ms per update uses 10% of one core excluding
transport. Check VIO load separately.

## Simulation and scoring

Run from the repository root. Use a fresh output directory for each batch.

```bash
python3 scripts/rth_pad.py --test
python3 scripts/rth_checks.py
OPENBLAS_NUM_THREADS=1 python3 scripts/rth_test.py --out /tmp/rth-offline
python3 scripts/rth_score.py /tmp/rth-offline
bash scripts/rth_batch.sh /tmp/rth_v118_core 2 core 3
bash scripts/rth_batch.sh /tmp/rth_v118_ext 2 blocked_crumbs,multi_obs,table_path,hb_loss 2
bash scripts/rth_batch.sh /tmp/rth_v118_tk 2 takeover 3
```

- **Offline regression (`rth_test.py`)**: 14 scenarios (6 core: `clear`,
  `blocked`, `wall`, `blank`, `dark`, `table`; 8 extended: `blocked_crumbs`,
  `multi_obs`, `table_path`, `dead_end`, `drift_stress`, `range_jump`,
  `takeover`, `pad_loss`) × 3 reps = 42 runs/pass. Uses a 0.20 s velocity lag
  (conservative vs the 0.168 s Kakute H7 SysID lag in `log13`), analytic lidar
  and forward depth, `scan_loc` ICP (`3.50 m` warm-started acquisition gate),
  and projected 640×360 grey pad images. `rth_score.py` enforces 0 contacts,
  `>= 0.70 m` swept clearance, `<= 0.15 m` median / `<= 0.30 m` worst error on
  pad cases, announced lidar-map fallback on `blank`/`dark`, and exact terminal
  states on fault/abort cases.
- **PX4 v1.18 + Gazebo Harmonic SITL (`rth_batch.sh`, `rth_gz.py`)**: stages
  the patched PX4 v1.18 SITL binary (`/dev/shm/px4_v118_build` or
  `PX4_V118_BUILD`) + `sim/airframes/4050_gz_x500_full` in a private tmpdir,
  strips ROS paths so Harmonic is never shadowed, and enforces a mandatory
  no-`GstCameraSystem` Gazebo server config (`GZ_SIM_SERVER_CONFIG_PATH`
  checked in both `rth_batch.sh` and `rth_gz.py:main()`) so headless SITL never
  transmits RTP video onto UDP 5600/5601. Exercises real mid-air `POSCTL` →
  2.0 s pre-stream → `DO_SET_MODE(1,6)` → `COMMAND_ACK` + `OFFBOARD` handover,
  injected 0.30/0.45/0.60 m consumer position bias, live Gazebo 2D lidar +
  forward depth + 640×360 belly camera, and real PX4 `COM_OF_LOSS_T=1.0 s` /
  `MAN_OVERRIDE_SPD=1.0` takeover & heartbeat-loss exit.
- **What SITL still does NOT cover**: physical PB04 / equidistant fisheye /
  tilted D430 optics, EV/OpenVINS fusion inside EKF2, uXRCE-DDS transport via
  `offboard_exec.py` (tested separately on `offboard_exec.py`), Jetson Nano
  ARM64 CPU timing, and real flight.

## Secondary natural-feature experiment

Run from the repository root with Python 3, pyulog, NumPy and laptop OpenCV
with SIFT (`python3 real/laptop/landing_eval.py`). Remains unproven and off by
default; see the 2026-12-13 journal entry for `log142`/`log145`/`log148` counts.
