# 2026-12 Offboard Executive & Autonomous Mission Navigation Journal

## 2026-12-16 — PX4 v1.18 Offboard Executive, Waypoint/Task Nav, Offline + Gazebo SITL + Live uXRCE-DDS Verification

### Scope & Design Inputs

Built the shared PX4 v1.18 Offboard Executive (`real/jetson/offboard_exec.py`), general-purpose waypoint & task navigation engine (`real/jetson/mission_nav.py`), ROS 2 uXRCE-DDS + HTTP IPC wrapper (`real/jetson/offboard_node.py`), example missions (`sim/missions/*.json`), and offline + Gazebo Harmonic SITL verification harness (`scripts/mission_{test,sitl_test,score}.py`).

Key flight-data and interface constraints applied:
- **Platform**: Kakute H7 on PX4 v1.18 ONLY; general-purpose autonomous task drone (no contest-specific logic).
- **Dec 14–15 real flight constraints** (`fc_20261215/log13_20000101_070700.ulg`, `sess229`, `log0`):
  - `COM_OF_LOSS_T=1.0 s`, `COM_OBL_RC_ACT=0` (POSCTL), `MAN_OVERRIDE_SPD=1.0`, `MAN_DEADZONE=0.14`, `COM_DISARM_LAND=0.5 s`, `CP_DIST=0.70 m`, `CP_DELAY=0.25 s`.
  - `MPC_XY_VEL_MAX=1.0 m/s`, `MPC_Z_VEL_MAX_UP=0.7 m/s`, `MPC_Z_VEL_MAX_DN=0.6 m/s`, `MPC_LAND_SPEED=0.30 m/s`, `MPC_ACC_HOR=1.5 m/s^2`, `MPC_JERK_MAX=3.5 m/s^3`, `MPC_MAN_Y_MAX=20 deg/s`, `MPC_TILTMAX_AIR=15 deg`.
  - `BAT1_A_PER_V=19.8` under-reported true `21 A` hover draw ~3x (`battery.remaining` read `50%` at `14.14 V` / `3.54 V/cell`), so battery gating uses filtered `battery_v_cell` EMA (`tau=1.5 s`, `3.0 s` debounce; `3.75 / 3.60 / 3.50 V/cell`, `use_battery_rem_gate=False`) plus a `270 s` (`4.5 min`) mission time cap.
  - `log13` `111 C` ESC temp was caused by AM32 v2.22 floating `PA3`/`PA6` ADC drift + unfiltered `22-33 C` jitter, so `esc_thermal_gate_enabled=False` (telemetry-only default, opt-in gate available once ESC firmware is fixed).
  - Cross-checked against Dec 14–15 System ID (`rl/sysid_kakute_h7_20261215.json`, `875.9 s` airborne): real horizontal velocity lag is `0.168 s` (`tau=0.040 s + delay=0.128 s`), leaving `+0.082 s` margin inside `obs_delay_s=0.25 s`; hover voltage slope `-0.299 V/min` reaches `3.60 V/cell` in `5.63 min` (`+1.13 min` RTH reserve past `4.5 min`).
- **Swarm Contract #8**: aligned `.offboard.json` schema, loopback HTTP IPC (`127.0.0.1:14680`), `HomeRecord`, `BreadcrumbTrail`, and `step_exec(obs)` controller contract across `offboard_exec.py`, `rth.py`, `bench_ctl.py`, and `flight_console.py`.

### Bugs Found & Root-Cause Fixes During Verification

1. **Dry-run shadow mode false pilot-override**:
   - *Symptom*: In `dry_run=True`, `OffboardExecutive` checked `nav_state != NAV_OFFBOARD (14)` and immediately cancelled because the FC stays in `NAV_POSCTL (2)` when no mode switch is sent.
   - *Fix*: `expected_nav = NAV_POSCTL if self.cfg.dry_run else NAV_OFFBOARD` in `real/jetson/offboard_exec.py`.
2. **Low `0.65 m` depth-only table erased from local occupancy grid (`obstacle_slalom_table`, `clr=0.082 m` -> `0.551 m`)**:
   - *Symptom*: Side/rear 2D lidar rays (`1.05 m` plane) shot over the `0.65 m` table and carved its `occ` cells back to `0` after the forward D430 rotated away; furthermore, `yaw_before_move_deg=28 deg` allowed slight lateral crabbing into the D430's blind spot (`clr=0.117 m`).
   - *Fix*: In `LocalOccupancyGrid.update_from_bins` (`real/jetson/mission_nav.py`), all 72 bins mark hits (and close hits `< 2.5 m` latch immediately), while free-space carving (`occ -= occ_miss_dec`) is restricted to the forward `±35 deg` 3D depth cone (`idx <= 7` or `idx >= 65`). Tightened `yaw_before_move_deg=12.0 deg` with zero horizontal velocity while turning. Clearance jumped from `0.082 m` -> `0.117 m` -> **`0.551–0.561 m`** (`0` contacts).
3. **False deadlock after 180-deg `yaw_align` turn (`obstacle_detour`)**:
   - *Symptom*: Turning `180 deg` at `16 deg/s` took `11.25 s > deadlock_window_s=10.0 s` while `_progress_hist` kept accumulating zero translation.
   - *Fix*: Reset `_progress_hist = [(t, dist_goal)]` during `yaw_align` in `real/jetson/mission_nav.py`.
4. **Unreachable-goal A* CPU spike (`deadlock_abort` p95 `38.5 ms` -> `0.68 ms`, 56x faster)**:
   - *Symptom*: When completely walled off, `max_expansions=6000` exhausted the full grid every `0.5 s`.
   - *Fix*: Reduced `max_expansions=2500` and throttled consecutive failed replans to `1.0 s`. `deadlock_abort` CPU dropped to `0.48 ms` mean / `0.68 ms` p95.
5. **PX4 v1.18 `rcS` resetting `UXRCE_DDS_DOM_ID` to `0` (`sitl_dds_offboard_node`)**:
   - *Symptom*: `MicroXRCEAgent` connected on UDP `8896` and created all `/fmu/*` writers, but `offboard_node.py` on `ROS_DOMAIN_ID=28` saw `0` messages (`status stale`) because `/dev/shm/px4_v118_build/etc/init.d-posix/rcS:312-318` runs `param set UXRCE_DDS_DOM_ID 0` when `ROS_DOMAIN_ID` is unset in PX4's environment.
   - *Fix*: Passed `ROS_DOMAIN_ID` explicitly into `SitlSession` (`scripts/mission_sitl_test.py`) and verified `offboard_node.py` `target_system` dynamically follows `VehicleStatus.system_id` (PX4 instance `i` uses `MAV_SYS_ID = i + 1`). Also guarded `if rclpy.ok(): rclpy.shutdown()` in `offboard_node.py` for clean SIGTERM exit.
6. **Gazebo Harmonic `+inf` depth ray mapped to `0` unknown (`sitl_low_bat_rth`, `0.157 m` HOLDING -> `0.019 m` IDLE)**:
   - *Symptom*: In `sitl_low_bat_rth`, facing the north wall `8.5 m` away (past Gazebo D430's `6.0 m` far clip) produced `+inf` depth pixels. Mapping `~isfinite(d)` to `0` turned empty open space into `65535` (unknown), which tripped `rth.py`'s `clear < 1.2 m` descent hold (`0.127–0.157 m` fallback land) instead of completing pad landing.
   - *Fix*: Mapped `np.isposinf(d)` to `6000.0 mm` (clear space at max camera range) while keeping `NaN`/`<= 0` as `0` (true blind hole) in `perception_from_gz()` (`scripts/mission_sitl_test.py`), and tightened all RTH SITL pass gates to require `final_state == "IDLE"`. `sitl_low_bat_rth` dropped from `0.127–0.157 m` (`HOLDING`) to **`0.0186–0.0216 m` (`IDLE`)**.
7. **Scorer filtering & pilot-override landing metric (`scripts/mission_score.py`, `scripts/mission_sitl_test.py`)**:
   - *Fix*: Made `mission_score.py` skip auxiliary state JSONs (`.offboard.json`, `.obstacles.json`) by requiring `"case"` and `"passed"`, and set `land_err_m = None` for `sitl_pilot_override` (where the pilot intentionally lands in-place `~2.9 m` away from home after instant takeover cancellation).
8. **QA review integration fixes (`real/jetson/offboard_exec.py`, `real/jetson/offboard_node.py`)**:
   - *Lidar-primary supervisor health*: Added `_supervisor_ok(t)` so fresh `source == "lidar"` with `lag_ms <= max_vio_lag_ms` stays healthy at entry and in-flight without requiring OpenVINS `q >= 50` (`q == 0` in `--no-vio` and `< 50` during `11.4–25.2%` of Dec 14–15 flights while lidar ICP + EKF held lock).
   - *Non-sticky per-mission geofence*: Saved `_base_geofence_r` / `_base_min_agl_m` / `_base_max_agl_m` in `CommandBridge` so each `/mission/start` clamps against base executive limits rather than permanently shrinking across subsequent missions.
   - *`pos_supervisor.py` ESC schema & `edt_suspect` immunity*: Added `ingest_vio_json()` reading `fc.esc.{max_c,temps_c,edt_suspect}` and top-level `esc_*` fields, passing `edt_suspect` into `update_esc()` so opt-in `esc_thermal_gate_enabled=True` ignores drifted AM32 EDT readings while still reporting `esc_max_c` and `esc_edt_suspect`.

### Verification Results

#### 1. Python 3.6 AST + Offline Suite (`mission-offline-fix`, 2 repeats)

Command:
```bash
python3 -c 'import ast
for p in ["real/jetson/offboard_exec.py", "real/jetson/mission_nav.py", "real/jetson/offboard_node.py"]:
    ast.parse(open(p).read(), filename=p, feature_version=(3, 6))'
OPENBLAS_NUM_THREADS=1 python3 scripts/mission_test.py --out /tmp/mission-offline-fix --reps 2
python3 scripts/mission_score.py /tmp/mission-offline-fix
```

- **Python 3.6 AST**: PASS on all 3 Jetson modules (`offboard_exec.py`, `mission_nav.py`, `offboard_node.py`).
- **Unit tests**: **PASS (12/12)**: `dry_run_shadow_zero_tx`, `no_auto_arm_guard`, `entry_checklist_all_gates`, `esc_telemetry_only_default_and_optin_gate`, `px4_v118_entry_prestream_ack_verify`, `entry_ack_denied_clean_abort`, `persistent_arming_home`, `http_ipc_and_shm_json_contract`, `v118_cdr_status_v4_and_ack_v1`, `lidar_primary_low_vio_q_healthy`, `non_sticky_geofence_per_mission`, `esc_pos_supervisor_schema_and_edt_suspect`.
- **Closed-loop kinematic & fault-injection runs (10 scenarios x 2 repeats = 20/20 PASS)**:

| Case | Pass | Lands | Med / Max Land Err (m) | Min Clr (m) | Contacts | CPU mean / p95 (ms) | Notes |
|---|---:|---:|---|---:|---:|---|---|
| `patrol_rth` | 2/2 | 2/2 | 0.0022 / 0.0026 | 2.547 | 0 | 1.09 / 5.30 | multi-WP patrol + RTH |
| `obstacle_detour` | 2/2 | 2/2 | 0.0016 / 0.0017 | 0.750 | 0 | 2.20 / 7.75 | corridor pillar detour + bc=2 |
| `obstacle_slalom_table` | 2/2 | 2/2 | 0.0008 / 0.0009 | 0.551 | 0 | 2.31 / 7.28 | 2 pillars + `0.65 m` low depth-only table |
| `inspect_deliver` | 2/2 | 2/2 | 0.0011 / 0.0018 | 2.548 | 0 | 0.80 / 4.93 | `yaw_scan` + `deliver_hover` (`hooks=1`) |
| `low_bat_auto_rth` | 2/2 | 2/2 | 0.0014 / 0.0017 | 2.547 | 0 | 0.53 / 4.22 | EMA `< 3.60 V/cell` auto-RTH at `19.9 s` |
| `pilot_takeover` | 2/2 | 0/2 | — | 2.548 | 0 | 1.00 / 4.72 | `cancel_lat=0.000 s`, `extra_sp=0` |
| `vio_ekf_degrade` | 2/2 | 0/2 | — | 2.548 | 0 | 1.02 / 4.67 | speed cap + `5 s` outage hold + EKF reset hold |
| `geofence_clamp` | 2/2 | 2/2 | 0.0008 / 0.0009 | 2.548 | 0 | 0.56 / 4.62 | `max_r=5.21 m`, auto-RTH |
| `deadlock_abort` | 2/2 | 2/2 | 0.0019 / 0.0023 | 2.448 | 0 | 0.48 / 0.68 | walled goal -> auto-RTH at `8.2 s` |
| `pos_vel_mode` | 2/2 | 2/2 | 0.0012 / 0.0020 | 2.547 | 0 | 0.93 / 4.87 | `pos_vel_ned` lookahead + vel feedforward |

#### 2. Real PX4 v1.18 + Gazebo Harmonic SITL (`mission-sitl-full`, 5 scenarios x 2 repeats = 10/10 PASS)

Build: `/dev/shm/px4_v118_build` (PX4 v1.18 with local Takeoff/Hold patches), Gazebo Harmonic 8.16.0, `4050_gz_x500_full` (`gz_rth_quad`), real Kakute H7 params (`COM_OF_LOSS_T=1.0`, `COM_OBL_RC_ACT=0`, `MAN_OVERRIDE_SPD=1.0`, `COM_DISARM_LAND=0.5`, `MPC_XY_VEL_MAX=1.0`, `MPC_ACC_HOR=1.5`, `MPC_JERK_MAX=3.5`, `MPC_LAND_SPEED=0.30`).

Commands:
```bash
OPENBLAS_NUM_THREADS=1 python3 scripts/mission_sitl_test.py --out /tmp/mission-sitl-full --reps 2 --instance 5
python3 scripts/mission_score.py /tmp/mission-sitl-full --max-land-err 0.05
```

| Case | Pass | Lands | Final State | Med / Max Land Err (m) | Min Clr (m) | Contacts | CPU mean / p95 (ms) | Notes |
|---|---:|---:|---|---|---:|---:|---|---|
| `sitl_patrol_rth` | 2/2 | 2/2 | `IDLE` | 0.0190 / 0.0220 | 2.455 | 0 | 1.76 / 11.50* | `entry=2.80–2.94 s`, `0.0159–0.0220 m` pad land |
| `sitl_obstacle_detour` | 2/2 | 2/2 | `IDLE` | 0.0162 / 0.0188 | 0.692 | 0 | 2.88 / 8.90 | detoured `0.50 m` pillar (`0.692 m` clr), `0.0135–0.0188 m` land |
| `sitl_inspect_deliver` | 2/2 | 2/2 | `IDLE` | 0.0157 / 0.0231 | 2.462 | 0 | 0.97 / 4.93 | `yaw_scan` + `deliver_hover` (`hooks=1`), `0.0082–0.0231 m` land |
| `sitl_pilot_override` | 2/2 | 2/2 | `CANCELLED` | — | 2.543 | 0 | 1.61 / 4.62 | MAVLink stick flick `cancel_lat=0.000 s`, `entry=2.86 s` |
| `sitl_low_bat_rth` | 2/2 | 2/2 | `IDLE` | 0.0201 / 0.0216 | 2.353 | 0 | 1.83 / 11.05* | `3.55 V/cell` sag -> auto-RTH `46.5–46.6 s`, `0.0186–0.0216 m` land |

*\*`sitl_patrol_rth` and `sitl_low_bat_rth` were re-run concurrently on two Gazebo instances after the `+inf` depth fix (`rep=0` single-load p95 was `5.76 ms` and `5.85 ms`; concurrent `rep=1` p95 was `11.50 ms` and `11.05 ms`).*

#### 3. Live ROS 2 uXRCE-DDS `offboard_node.py` + HTTP IPC (`mission-dds-live`, 2/2 PASS)

Stack: `/dev/shm/px4_v118_build` (inst=8, `ROS_DOMAIN_ID=28`, UDP `8896`) + Gazebo Harmonic + `/home/neifui/Desktop/jetson/install/agent/bin/MicroXRCEAgent` + `/dev/shm/px4_msgs_v118/install/setup.bash` + `real/jetson/offboard_node.py --enable-live --http-port 14688`.

Commands:
```bash
OPENBLAS_NUM_THREADS=1 python3 scripts/mission_sitl_test.py --out /tmp/mission-dds-live --dds-only --reps 2 --instance 7
python3 scripts/mission_score.py /tmp/mission-dds-live --max-land-err 0.35
```

- **`sitl_dds_offboard_node` rep=0**: PASS, `states=IDLE->ENTERING->ACTIVE_MISSION->LANDING->IDLE`, `max_n=2.491 m`, `clr=2.529 m`, `0` contacts, `land_err=0.2137 m` (pure local flow+rangefinder landing without pad vision), `0` node errors.
- **`sitl_dds_offboard_node` rep=1**: PASS, `states=IDLE->ENTERING->ACTIVE_MISSION->LANDING->IDLE`, `max_n=2.503 m`, `clr=2.542 m`, `0` contacts, `land_err=0.2411 m`, `0` node errors.

### Not Verified

- Physical Jetson Nano ARM64 CPU latency and ROS 2 Humble `drone-ros:vio` runtime (`PolledSubs`).
- Physical Kakute H7 PX4 v1.18 hardware flight, RC transmitter SB AUX channel index (`sb_aux_index`), and real D430 active depth glare / indoor lighting in live Offboard mode.
- Combined multi-branch SITL integration with `@rth-builder`'s updated `rth.py`, `@flight-analyst`'s `bench_ctl.py` / `flight_console.py`, and `@colab-gpu`'s `rl_policy_np.py`.
