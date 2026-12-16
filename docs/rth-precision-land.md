# Return home and precision landing

Updated 2026-12-16. Printed A3 pad primary. Natural features remain **unproven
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

All IDs use `DICT_4X4_50`. The inner code sits in the white middle of ID 45.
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
- **Cruise & reactive shield**: `cruise_speed_ms = 0.55`, `detour_speed_ms = 0.48`,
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
