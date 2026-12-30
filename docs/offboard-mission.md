# Offboard Executive & Autonomous Mission Navigation (PX4 v1.18)

Current state (`2026-12-16`): implemented, offline-verified (`12/12` unit checks, `20/20` kinematic runs), and PX4 v1.18 + Gazebo Harmonic SITL verified (`10/10` MAVLink closed-loop runs + `2/2` live ROS 2 uXRCE-DDS `offboard_node.py` + HTTP `:14680` runs). **Not yet flight-tested on physical Kakute H7 hardware or Jetson Nano ARM64.** Real-drone command publishing stays **off by default** (`dry_run=True`; explicit `--enable-live` required).

## Files

| File | Role |
|---|---|
| `real/jetson/offboard_exec.py` | Shared PX4 v1.18 Offboard Executive, 10-gate entry checklist, pilot takeover cancellation, safety monitors, kinematic braking velocity shield, persistent `HomeRecord`, `BreadcrumbTrail`, and RTH handoff arbiter (Python 3.6 clean). |
| `real/jetson/mission_nav.py` | General-purpose waypoint & automation task engine (`goto`, `hover`/`dwell`, `yaw_scan`/`inspect`, `deliver_hover`/`payload_hook`, `rth`, `land`), 2.5D depth-cone-aware local occupancy grid + A* detouring, smooth accel/jerk velocity filter, deadlock detector (Python 3.6 clean). |
| `real/jetson/offboard_node.py` | ROS 2 / uXRCE-DDS node wrapper (`drone-ros:vio` Humble or laptop Jazzy SITL), `/dev/shm/drone_vio/.offboard.json` atomic 5 Hz status writer, and loopback HTTP IPC on `127.0.0.1:14680` for `bench_ctl.py` / `flight_console.py` (Python 3.6 clean). |
| `sim/missions/*.json` | Example general-purpose indoor missions: `indoor_square_rth.json`, `inspect_deliver_rth.json`, `obstacle_corridor_rth.json`. |
| `scripts/mission_test.py` | Fast offline unit + 10-scenario closed-loop kinematic & fault-injection suite (`~5 s` for 2 repeats). |
| `scripts/mission_sitl_test.py` | Real PX4 v1.18 + Gazebo Harmonic 8.x closed-loop SITL runner (14 scenarios, each must also reach its waypoints; sensors go through the drone's own `obstacle_px4.py` functions; `MISSION_TRACE=1` saves every step + `--dds-only` live `offboard_node.py` + `MicroXRCEAgent` smoke test). |
| `scripts/mission_score.py` | Batch scorer for both offline and Gazebo SITL JSON outputs (exit `0` iff all checks, clearance, contact, and landing gates pass). |

## Architecture & Shared Contract (#8)

`OffboardExecutive` is the **sole** publisher of PX4 Offboard streams (`/fmu/in/offboard_control_mode`, `/fmu/in/trajectory_setpoint`, `/fmu/in/vehicle_command`). Both `MissionNav` and RTH (`real/jetson/rth.py`, via `step_exec(obs)` or `LegacyRthAdapter`) are pure-Python controllers that return desired setpoints without owning DDS I/O.

- **Never auto-arms**: `VEHICLE_CMD_COMPONENT_ARM_DISARM (400)` raises `RuntimeError` inside both `OffboardExecutive` and every transport (`Ros2DdsTransport`, `MavlinkSitlTransport`, `MockTransport`). The pilot always arms and takes off in `Position` / `Auto.Takeoff`, centers sticks, and keeps switch SB in the middle (`Position`).
- **Dry-run shadow default**: `ExecConfig.dry_run = True` (`offboard_node.py` without `--enable-live`). The full state machine, entry checklist, planner, safety monitors, `.offboard.json`, and HTTP IPC run with **zero** `/fmu/in/*` messages published.
- **Persistent arming home (`HomeRecord`)**: captured once on `DISARMED -> ARMED` with valid local position and ground rangefinder offset (`h_ground`, default `0.196 m`), frozen across in-flight mode switches, and shared with both `MissionNav` (`frame: "home_ned"`) and RTH.
- **Outbound safe breadcrumbs (`BreadcrumbTrail`)**: records visited `(n, e)` poses every `0.45 m` whenever 360-deg obstacle clearance is `>= 0.45 m` beyond the `0.40 m` swept radius (`>= 0.85 m` raw, no unknown bins), with safe loop pruning (`<= 0.45 m`), handed directly to RTH on completion or auto-RTH.
- **Status file**: `/dev/shm/drone_vio/.offboard.json` (tmpfs atomic rename at `5 Hz`, never synced to SD). Read by `bench_ctl.py /flight` and displayed in `flight_console.py`.
- **Loopback HTTP IPC (`127.0.0.1:14680`)**:
  - `GET /status`
  - `POST /mission/upload`, `/mission/start`, `/mission/pause`, `/mission/resume`, `/mission/cancel`
  - `POST /rth/start`, `/rth/cancel`
  - `POST /home/set`

## Safety Gates & Real Kakute H7 PX4 v1.18 Limits

Defaults are anchored to the Dec 14-15 Kakute H7 PX4 v1.18 flight logs (`fc_20261215/log13_20000101_070700.ulg`):

| Gate / Limit | Default | Rationale (Dec 14-15 real logs) |
|---|---|---|
| Entry checklist (10 checks) | Armed & airborne (`>= 0.40 m` AGL), `Position` mode (`nav_state=2`) & SB mid, valid local XY/Z (`<= 0.50 s`), VIO/supervisor `q >= 50` & `lag <= 200 ms`, fresh obstacles (`<= 1.0 s`), `v_cell_ema >= 3.75 V`, home valid, sticks centered (`<= 0.14`, `not sticks_moving`), min obstacle `>= 0.75 m`, inside geofence | Prevents offboard engagement on ground, with stale sensors, or while pilot is commanding sticks (`MAN_DEADZONE=0.14`). |
| PX4 v1.18 Offboard entry | `20 Hz` current-pose `OffboardControlMode` + `TrajectorySetpoint` pre-stream for `2.0 s` -> `DO_SET_MODE(1, 6)` -> require `VehicleCommandAck` `ACCEPTED (0)` + `nav_state == OFFBOARD (14)` within `1.5 s` | Satisfies PX4 v1.18 `COM_OF_LOSS_T=1.0 s` and rejects silent entry failures before commanding any motion. |
| Instant pilot takeover | Cancel in `0` ticks (`0.000 s`) on `sticks_moving`, stick `> 0.16`, stick rate `>= 1.0 /s` (`MAN_OVERRIDE_SPD=1.0`), SB move, or unexpected `nav_state` change; immediately stops streaming setpoints (`0` extra setpoints). Since 2026-12-19 a stick takeover or console cancel while the FC is still in Offboard also sends one `DO_SET_MODE` Position (`1, 3, 0`); an SB flip never does (the FC may still report Offboard on that tick, and Position would overwrite the pilot's Land) | Without the mode command PX4 kept flying the last setpoint (up to `0.55 m/s`, sticks ignored) for `COM_OF_LOSS_T=1.0 s` before its own `COM_OBL_RC_ACT=0` fallback. Requires explicit new `/mission/start` or `/rth/start` after cancellation. |
| Battery low / critical | Voltage-primary EMA (`tau=1.5 s`, `3.0 s` debounce): entry `>= 3.75 V/cell`, auto-RTH `< 3.60 V/cell`, critical land `< 3.50 V/cell`; `use_battery_rem_gate=False`; mission budget `<= 270 s` (`4.5 min`) | `log13` `BAT1_A_PER_V=19.8` under-reported true `21 A` hover draw ~3x, making `battery.remaining` read `50%` at `14.14 V` (`3.54 V/cell`). |
| ESC temperature | **Telemetry-only by default** (`esc_thermal_gate_enabled=False`); opt-in thresholds `warn=90 C`, `entry=95 C`, `rth=105 C`; ignores `edt_suspect=True` readings | Stock AM32 v2.22 on MicoAir 70A F421 had uncalibrated `22-33 C` jitter and floating-pin ADC drift (`111 C` / `21.8 V` at `5.3 A/motor`); reads `pos_supervisor.py` `fc.esc.{max_c,temps_c,edt_suspect}` and never false-blocks on drifted sensors. |
| VIO / EKF health | Fresh `source == "lidar"` with `lag_ms <= 200 ms` is healthy even when OpenVINS `q < 50`; `source == "vio"` requires `q >= 50` (brief dips cap speed to `0.35 m/s`); sustained `source == "none"` / stale / degraded (`> 5.0 s`), `not xy_valid`, or EKF reset (`> 0.30 m`, `> 0.50 m/s` or a turn `> 5 deg`) forces safe `HOLDING` / abort. A position step of at most 1.0 m under an unbroken source goes on by itself after 3 s (`reset_resume_*`). Late messages: stand still, go on after 1 s of fresh data, hold after 10 s (`late_hold_s`) | `log13`/`sess229` showed `vio_q < 50` on `11-25%` of flight while rank-3 lidar ICP + EKF stayed solid; hard aborts reserved for real outages or EKF jumps. |
| Kinematic obstacle shield | Independent velocity brake along all 72 bins: `v_max = min(room / T, v + 3.0 (room - v T))` with `v` the real speed, `T = 0.68 s` (measured response) `+ 0.35 s` (scan and transport) + age of the bins, `room` = distance - `hard_stop_obs_m=0.85 m` (`0.40 m` swept + `0.45 m` clearance) | PX4 `CollisionPrevention` (`CP_DIST=0.70 m`) does **not** run in Offboard mode; this shield enforces safe stopping distance independently of the planner. |
| Velocity / yaw clamps | `|v_xy| <= 0.85 m/s`, `v_up <= 0.50 m/s`, `v_dn <= 0.30 m/s`, `|yaw_rate| <= 20 deg/s` | Inside Kakute H7 `MPC_XY_VEL_MAX=1.0`, `MPC_Z_VEL_MAX_UP=0.7`, `MPC_LAND_SPEED=0.30`, `MPC_MAN_Y_MAX=20 deg/s`. |
| Geofence | Soft inward velocity clamp within `0.50 m` of cylinder radius; auto-RTH (`geofence_action="rth"`) beyond `radius + 0.60 m`; AGL clamped to `[0.25, 3.0] m` | Mission `geofence.radius_m` can only tighten, never widen, the executive hard limit. |

## Mission Schema (`real/jetson/mission_nav.py`)

Missions are JSON (or YAML when `PyYAML` is installed) validated by `validate_mission()`:

- `frame: "map"` (2026-12-25, not flown): points are `x`, `y` in metres of the saved lidar map named in `"map"`, `yaw_deg` counts clockwise from the map's x axis. **Use it for A to B:** the EKF's heading is off by -8 to +8 deg from
  flight to flight, 4 m beside a point 30 m out in the other frames. Starts only when the drone knows its place in that map for sure; flies on with the last known place if the map goes silent; goes home if the map moves the waypoint by over 3 m.
  Beyond the part of the hall that is in the map there are no fixes, so B has to be inside it. To get B: hold the drone over B by hand or in hover and read "here x .. y .." in the console row "Lidar map". Example: `sim/missions/deliver_map_rth.json`.
- `frame`: `"home_heading"` (`n` = forward, `e` = right of the nose at arming; `yaw_deg` and `dwell_at_deg` count from that nose), `"home_ned"` (arming `HomeRecord` as origin, EKF axes, default) or `"local_ned"`. Use `home_heading` in the hall: EKF north is the nose at boot, and 4 of 14 armings on 2026-12-20..23 had the nose 150-180 deg away from it.
- **Narrowest opening: 2.0 m** (door in a thin wall, kinematic runs of 2026-12-24: 2.0 m 8 of 8, 1.9 m 0 of 12, 1.6 m 0 of 8). The drone is 0.81 m wide with its props and the last guard keeps
  0.95 m from its centre to anything (`reactive_hard_m`). At 1.7-1.9 m it flies up to the door, waits and comes home after about 35 s. No route through ordinary doors.
- A `goto` point less than 0.95 m from a wall (0.70 m in narrow passages) cannot be reached: the drone goes to the nearest free spot in sight, at most
  0.60 m away (`wp_near_wall_m`, since 2026-12-23), and reports "waypoint N is in or too near a wall, moved X m". Before, it waited 30 s and flew home:
  SITL `vio_px4_flythru4` gave up a waypoint 1.2 m from a wall; replaying its positions and obstacles with the new code finds a way 1.3 s after the
  first "no clear A* path". Walls are marked up to 0.5 m too near, so keep delivery points 1.5 m or more from walls.
  Since 2026-12-30 a point close *behind* an obstacle moves too, to the nearest free spot on its own side (not flown): from in front of a crate nothing beside such a point is in sight, so the drone waited 30 s and flew home. Only while the possible drift (3 % of the way flown) is smaller than the gap between the point and the obstacle; else, and for a point inside an obstacle, it stays unreachable.
- `defaults`: `speed_ms` (`0.60`), `accel_ms2` (`0.75`), `jerk_ms3` (`2.20`), `z_speed_ms` (`0.35`), `yaw_rate_deg_s` (`16.0`), `accept_radius_m` (`0.25`), `accept_alt_m` (`0.15`), `accept_yaw_deg` (`10.0`), `yaw_policy` (`"face_target" | "fixed" | "hold"`), `timeout_s` (`60.0`), `abort_policy` (`"rth" | "hold" | "land"`).
- `geofence`: `radius_m`, `min_agl_m`, `max_agl_m`.
- `tasks` (ordered list):
  - `goto`: `n`, `e`, `agl` (or `d`), optional per-task overrides.
  - `hover` / `dwell`: `duration_s`, optional `n`, `e`, `agl`, `yaw_deg`.
  - `yaw_scan` / `inspect`: `dwell_at_deg` (list of target headings) or `sweep_deg`, `dwell_s`, `yaw_rate_deg_s`.
  - `deliver_hover` / `payload_hook`: descends/settles (`settle_s`) at target `agl`, invokes `payload_hook(task, obs)` once (`action_name`, `hook_params`), holds for `duration_s`.
    With `"marker": "B"` it delivers only over the printed sheet B ([A3](../sim/rth/pad_A3_B.pdf), [A4](../sim/rth/pad_A4_B.pdf); written 2026-12-24, not flown):
    it looks 1 s, then turns up to 200 deg on the spot at 15 deg/s, which shows the belly camera a disc of 1.3-1.5 m around the waypoint without
    flying sideways. Sheet seen: goes over it, and delivers after 8 fixes in a row within 0.12 m. Not seen: nothing is delivered and
    `abort_policy` applies (RTH), with the reason "not seen" or "seen but refused (why)". Works without `--enable-pad-guidance`.
    Example: `sim/missions/deliver_marker_rth.json`.
  - `rth`: hands off to `OffboardExecutive` RTH (`height_m`, `use_breadcrumbs`).
  - `land`: requests PX4 `AUTO.LAND` after `settle_s`.

Local obstacle avoidance uses a vectorized `0.15 m` `LocalOccupancyGrid` (`±9.0 m`, inflated to `0.85 m` clearance). All 72 fused bins mark hits (`< 2.5 m` latch immediately), while free-space carving is restricted to the forward `±35 deg` 3D depth cone so 2D lidar rays passing over a low table (`0.65 m` high) never erase it from memory. Before advancing along a new path direction, `MissionNav` yaws to within `12 deg` (`yaw_before_move_deg`) with zero horizontal velocity so the forward D430 always inspects the corridor ahead.

Missions with a point more than 20 m from home (2026-12-23): the grid is 24 x 24 m and moves with the drone, and a waypoint that
position drift has put inside a wall moves to the nearest free spot in sight (at most 3 % of the way flown, 1.5 m at most;
event "waypoint N is in a wall, moved ..."). In 90 simulated 110 m flights through 3-5 m corridors with drift, 88 arrive instead of 31
([journal](journal/2026-12-22_map-lock-and-vio.md), section 6). `offboard_node.py` still limits every mission to `--geofence-r`, 15 m by
default, so a longer delivery needs `--geofence-r` raised (the mission format allows 200 m, 50 m until 2026-12-23). RTH follows the
breadcrumbs back round corners (same section).
Not flown on the drone.

Blocked way and people (2026-12-23, journal `2026-12-22_map-lock-and-vio.md` section 8): with no way at 0.95 m from the marks the planner tries 0.80 and
0.70 m for 2 m of flight (the live guard stays at 0.95 m). Then it waits up to 30 s (`patience_s`), looks 50 deg to both sides, and only then follows
`abort_policy`. Giving way to a moving person never brings the centre nearer than 0.62 m to a wall. After a position drop-out of more than 5 s a held mission
goes on by itself after 3 s on a healthy source (`mission_resume_ok_s`), so **a holding drone may start moving again**; taking over with the sticks or the mode
switch still ends the mission.
Doors (2026-12-24, journal section 38): in 640 random halls 617 flights arrive (before 600), in 61 s instead of 75 s; every hall with a way of 2.0 m or more is passed. A way with a smaller margin is taken
when it is 3 m shorter (`squeeze_saves_m`) or when the full margin ends in front of a wall; after 10 s without progress in such a gap it goes back to the full margin for 30 s (`shortcut_pause_s`).
A way round more than 15 m longer than straight is not taken (`detour_max_extra_m`), nor does the drone go more than 15 m further from the waypoint than the nearest it has been: the drone waits, then follows `abort_policy`. The search runs over
several ticks, status `plan`: "searching", "way found", "no way". Home cannot be moved while a mission or RTH runs. Since 2026-12-24, section 35, not flown.
If PX4 itself leaves Offboard (VIO, lidar and belly velocity all gone for about 7 s) the mission is cancelled and stays so. `--vel-aid-mission` (off) lets a
mission creep on for up to 30 s on belly velocity instead of holding.

People are found in the raw lidar turns since 2026-12-24 (`people_track.py` inside `obstacle_px4.py`, off with `--no-people`; journal section 41, not flown). Without it the planner's own tracker on the 72 sectors runs.

Test it all together: `scripts/vio_px4_test.sh --exec --people "..." --route ...` flies the real `offboard_node.py`; 6 of 6 round trips of 220 m.

## How to Run

### 1. Offline Unit + Kinematic Suite (`~5 s`, 2 repeats)

```bash
OPENBLAS_NUM_THREADS=1 python3 scripts/mission_test.py --out /tmp/mission-offline --reps 2
python3 scripts/mission_score.py /tmp/mission-offline
```

### 2. Real PX4 v1.18 + Gazebo Harmonic SITL (14 scenarios x 2 repeats, about 2 min each)

Requires a staged PX4 v1.18 SITL build (`/dev/shm/px4_v118_build` or `~/src/px4_v118_test/build/px4_sitl_default`):

```bash
OPENBLAS_NUM_THREADS=1 python3 scripts/mission_sitl_test.py --out /tmp/mission-sitl --reps 2 --instance 5
python3 scripts/mission_score.py /tmp/mission-sitl --max-land-err 0.35
```

### 3. Live ROS 2 uXRCE-DDS `offboard_node.py` + HTTP IPC Smoke Test (2 repeats)

Requires `/home/neifui/Desktop/jetson/install/agent/bin/MicroXRCEAgent` and `/dev/shm/px4_msgs_v118/install/setup.bash`:

```bash
OPENBLAS_NUM_THREADS=1 python3 scripts/mission_sitl_test.py --out /tmp/mission-dds --dds-only --reps 2 --instance 7
python3 scripts/mission_score.py /tmp/mission-dds --max-land-err 0.35
```

### 4. Jetson / Bench Dry-Run Shadow Mode (safe default)

Since 2026-12-19 `vio_bench.sh --px4` starts it with the stack:
`offboard_node.py --shadow-follow --log /data/offboard --state-file /dev/shm/drone_vio/.offboard.json`.
It publishes nothing to `/fmu/in/*` (dry-run), answers the console's Home / RTH buttons through
`bench_ctl.py`, and logs one JSON line per tick while a task is active to
`~/drone_ws/data/offboard/offboard_<t>.jsonl`. `--shadow-follow` keeps a dry-run RTH alive while the
pilot flies, so a hand-flown return can be compared with the commands RTH would have sent; a mode
change still cancels it. `--no-offboard` leaves the node out; `--offboard-args "--enable-live"` starts it
live for every flight (never a default).

RTH from the transmitter (2026-12-19): switch `SC` (ch7 -> `RC_MAP_AUX1 7` -> `manual_control_setpoint.aux1`) into up
starts a live RTH while flying, out of up cancels it to Position (`rc_rth_*` in `ExecConfig`, details in
[rth-precision-land.md](rth-precision-land.md)).

Live for one flight (2026-12-19): the console's "RTH button: DRY-RUN / LIVE" button (SC up is live without it) posts `/live/set {"live": true}` through
`bench_ctl.py`. The node accepts it only disarmed with no task running (`409` otherwise, `400` for a value that
is not `true`/`false`) and goes back to dry-run at the next disarm. `.offboard.json` shows `dry_run` and
`live_one_flight`. In dry-run a task that reaches the landing ends IDLE ("dry-run: would command Auto.Land
here") instead of timing out into FAULT; the decision log stops 5 s after the task ends.

Measured on the Jetson 2026-12-19 with the full flight stack running (load 8.0-9.2): idle node 9 % of a
core, 20 Hz tick p50 4.2 ms, p95 12.0 ms, max 16.5 ms; reads `/fmu/out` (mode, AGL) and writes
`.offboard.json` (age 0.15 s); `POST /rth/start` while disarmed answers `409` with the checks that blocked it
(RTH skips the 3.75 V/cell mission battery reserve and refuses only below 3.50 V/cell).

```bash
# by hand, inside drone-ros:vio (never publishes /fmu/in/* without --enable-live)
python3 /scripts/offboard_node.py --shadow-follow --log /data/offboard --mission /data/indoor_square_rth.json
```

## Verification Summary (`2026-12-16`)

Full per-run tables, ULog notes, and bug root-causes are in [journal/2026-12_offboard-mission.md](journal/2026-12_offboard-mission.md).

| Suite | Pass | Min Clr (m) | Contacts | Med / Max Land Err (m) | CPU mean / p95 (ms) | Notes |
|---|---:|---:|---:|---|---|---|
| Offline unit suite (`mission_test.py`) | 12/12 | — | 0 | — | — | dry-run zero TX, no auto-arm, 10 gates, ESC opt-in + `edt_suspect`, lidar-primary health, non-sticky geofence, v1.18 ACK/CDR, HTTP IPC, arming home |
| Offline kinematic (`10` cases x `2` reps) | 20/20 | 0.551 | 0 | 0.0008 / 0.0026 | 0.48–2.31 / 0.68–7.75 | incl. low `0.65 m` depth-only table (`0.551 m` clr), `0.000 s` pilot override, VIO/EKF/geofence/deadlock |
| PX4 v1.18 + Gazebo SITL (`5` cases x `2` reps) | 10/10 | 0.692 | 0 | 0.0157–0.0201 / 0.0231 | 0.97–2.88 / 4.62–11.50 | `patrol`, `obstacle_detour` (`0.692 m` clr), `inspect_deliver` (`hooks=1`), `pilot_override` (`0.000 s`), `low_bat_rth` (`0.019–0.022 m` IDLE) |
| Live uXRCE-DDS `offboard_node.py` (`2` reps) | 2/2 | 2.529 | 0 | 0.2274 / 0.2411 | — | live `MicroXRCEAgent` + `/fmu/out/*_v4/_v1` + HTTP `:14688` `IDLE->ENTERING->ACTIVE_MISSION->LANDING->IDLE` |

Cross-check against Dec 14–15 Kakute H7 System ID (`rl/sysid_kakute_h7_20261215.json`, `875.9 s` airborne): real horizontal velocity lag is `0.168 s` (`tau=0.040 s + delay=0.128 s`), leaving `+0.082 s` margin inside `obs_delay_s=0.25 s`; real hover discharge `-0.299 V/min` reaches `3.60 V/cell` in `5.63 min`, leaving `1.13 min` RTH reserve beyond `max_mission_duration_s=270 s` (`4.5 min`).

## Not Yet Verified / Open Items

- **Physical Jetson Nano**: benchmarked 2026-12-19 (above and in [rth-precision-land.md](rth-precision-land.md)); never run during a flight yet.
- **RTH perception not fed on the drone**: `offboard_node.py` never calls `update_rth_perception`, so there is no pad fix and no lidar-mapped home: RTH can only use Tier 3 landing (all 72 bins `>= 1.2 m`, AGL `>= 0.5 m`, home error `<= 0.3 m`); stand `>= 2 m` from the landing spot.
- **Physical Kakute H7 PX4 v1.18 flight**: not tested on real hardware, real RC SB switch AUX mapping (`sb_aux_index` defaults to `None` until verified on the real transmitter), or real D430 active depth glare / indoor lighting.
- **Integrated multi-worktree SITL merge**: `offboard_exec.py` tested here against baseline `real/jetson/rth.py` via `LegacyRthAdapter`; combined verification with `@rth-builder`'s updated `rth.py` (`step_exec(obs)`), `@flight-analyst`'s `bench_ctl.py` / `flight_console.py`, and `@colab-gpu`'s `rl_policy_np.py` happens during `@sim-verifier`'s integrated merge check.
