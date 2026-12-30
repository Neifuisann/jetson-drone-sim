# VIO into PX4 EKF2 (Kakute H7 drone)

How OpenVINS reaches the Kakute H7's EKF2 as external vision (EV); written on PX4 v1.17, the FC runs v1.18.0 since
2026-12-08 (the EV messages did not change, [px4-v1.18-migration.md](px4-v1.18-migration.md) 4.4). The ArduPilot version
is [vio-flow-fusion.md](vio-flow-fusion.md) (`vio_mavlink.py`). State: built and tested in PX4 SITL on
2026-12-02 ([journal](journal/2026-12_sensor-fusion.md)). On the drone: DDS link on TEL1 through a USB-TTL adapter
("The link" below), Jetson side in `vio_bench.sh --px4` / `--to-fc`; flown with EV fusion since 2026-12-02 (log67),
on v1.18 from log127 (2026-12-08).

## How it works

```
D430 IR pair ─┐
FC IMU (DDS: vehicle_angular_velocity + vehicle_acceleration) ─┴─ OpenVINS ── vio_px4.py ── /fmu/in/vehicle_visual_odometry
                                                    /fmu/out/vehicle_attitude, vehicle_local_position ──┘   (uXRCE-DDS)
FC: EKF2 = IMU + EV (position, velocity, yaw) + flow + rangefinder + baro
```

- `real/jetson/vio_px4.py` reuses `vio_mavlink.py`'s `Bridge`: the same quality score (SLAM feature
  count, sigma growth, divergence = 0), and each OpenVINS session is rotated and shifted onto the EKF's
  yaw and position at its start.
- Sent as `POSE_FRAME_NED`, velocity in `BODY_FRD`, quality 0-100. EKF2 drops samples under
  `EKF2_EV_QMIN 50` and the flow carries alone. After a quality drop `< 50`, `Px4Bridge` holds quality
  `< 50` until it recovers `>= --q-recover` (65) for `--q-hold` (0.5 s) so flicker during turns does
  not restart `ev_yaw` and trigger EKF2 velocity resets.
- `send_odometry` sends the smoother 2-step secant velocity with `--vel-std 0.25` (`deriv3` stays active
  inside `Bridge` for divergence/jump detection); `/ov_msckf/init_state` publishes at 20 Hz only when
  `/ov_msckf/poseimu` has been silent `> 0.3 s` (startup or mid-air restart).
- Position std in the message is fixed at 0.15 m, not OpenVINS's own sigma. That sigma is relative to
  take-off and only grows, so EKF2 would trust VIO less the longer it flies.
- No re-align while OpenVINS keeps running (`--realign-after 0`). Only a restarted OpenVINS starts a new
  session.
- PX4 does not send flow over DDS, so the ArduPilot bridge's VIO/flow cross-check is off here.

## Parameters (SITL values; for the drone after a bench check)

| Parameter | Value | Why |
|---|---|---|
| `EKF2_EV_CTRL` | 13 (or 9: drop EV vel) | horizontal pos + yaw (`9`, `kakuteh7_px4_smooth_move.params`) avoids `reset_vel_to_vision` kicks during turns (`13` adds EV vel; 5 if compass is trusted) |
| `EKF2_MAG_TYPE` | 6 (init only) with EV yaw | compass sets the start heading, then VIO holds it |
| `EKF2_EV_QMIN` | 50 | same cut as `VISO_QUAL_MIN 50` on ArduPilot |
| `EKF2_EV_DELAY` | 0 | `timestamp_sample` is the pose's own time; PX4 subtracts this on top |
| `EKF2_EV_NOISE_MD` | 0 | message variances (max'ed with `EKF2_EVP_NOISE` / `EVV_NOISE` 0.1) |
| `EKF2_BARO_CTRL` | 1 (as on the Kakute) | with rangefinder-only height, EV velocity resets vz on every sample (below) |

## SITL results (2026-12-02, `scripts/vio_px4_test.sh`, x500_full in the indoor room, 0.7 m/s at 1.5 m)

EKF2's position (what the drone flies on) against ground truth, after a 2D yaw + offset fit:

| Case | flown | EKF error RMSE / max | true landing point from take-off |
|---|---|---|---|
| flow + rangefinder only (`--ev none`) | 22 m (3 m square) | 0.331 / 0.730 m | 0.436 m |
| VIO, NED, EV yaw, compass at start only | 22 m | **0.089 / 0.242 m** | 0.128 m |
| VIO, NED, compass yaw (`EV_CTRL 5`, mag auto) | 23 m | 0.127 / 0.603 m | 0.095 m |
| VIO, FRD frame, EV yaw | 33 m | 0.272 / 1.275 m | 0.043 m (1.9 m off the path in flight) |
| VIO, FRD, re-align after 1 s (`vio_mavlink.py` default) | 42 m | 2.665 / 4.196 m | 3.620 m |
| VIO, NED, EV yaw, 68 m room loop (`--route room`) | 76 m | 0.101 / 0.304 m | 0.152 m |
| ground truth as EV (bridge check), EV yaw | 22 m | 0.028 / 0.091 m | 0.030 m |

## Traps found

1. **FRD frame + EV yaw = yaw resets.** EKF2 v1.17 resets its yaw to EV and clears `yaw_align` every time
   EV yaw fusion (re)starts in an FRD frame. Each quality dip (fast turns: 0-5 SLAM features) then caused
   two resets of up to 1.8 rad: EV, then the compass realigning it. NED (the bridge already aligned the
   frame) fuses yaw as a plain measurement.
2. **Compass heading in this sim drifted 35-46° against the true heading** over a 25 m square in 2 of 3
   runs (the switch from heading to 3D mag fusion reset the yaw at 29 s). EV yaw with the compass for the
   start heading only fixed it. The real drone flies indoors next to steel, so expect the same or worse.
3. **Re-aligning a session on every quality dip locks in heading errors.** With EV yaw fused, a new
   session takes whatever heading the EKF drifted to while VIO was out. In one 3 m square, 18 re-aligns
   left the heading 67° off.
4. **Rangefinder-only height + EV velocity.** PX4 v1.17 fuses rangefinder height through `fuseHaglRng`,
   which never refreshes `_time_last_hgt_fuse`. So `isHeightResetRequired()` is always true, and EV
   velocity fusion resets vz on every EV sample (5583 resets in one flight). The land detector then
   never saw "landed", because the land setpoint restarts at each reset. With `EKF2_BARO_CTRL 1` (the
   Kakute's setting) baro fusion keeps the timer fresh.

## OpenVINS restarted in the air from the FC's state

OpenVINS initialises from stillness. A restarted OpenVINS in flight (a crash, or `vio_view.py` killing
a diverged one) never got going in SITL: "failed static init: platform moving too much", 672 times over
the rest of a room loop, which then ran on flow alone. `sim/patches/openvins-init-state.patch` adds the
ROS parameter `topic_init_state`. While OpenVINS is not initialised, it starts from the newest state on
that topic (via `VioManager::initialize_with_gt`) at the first camera frame. `vio_px4.py --init-topic
/ov_msckf/init_state` publishes the FC's attitude, position and velocity for it, converted to
north-west-up / FLU.

| Room loop, OpenVINS killed ~45 s in (2 runs each) | EKF error RMSE / max | landed from take-off |
|---|---|---|
| fresh OpenVINS waits for stillness (stock): never came back in the air | 0.347 / 0.684, 0.194 / 0.541 m | 0.492, 0.614 m |
| fresh OpenVINS starts from the FC's state | 0.118 / 0.253, 0.218 / 0.444 m | **0.067, 0.179 m** |

With the topic set, the first OpenVINS on the ground also takes the FC's state (once, over its own
static start, which succeeds a frame earlier); the flights were fine with that, biases start at 0.
On the drone: run OpenVINS with `-p topic_init_state:=/ov_msckf/init_state`, and run `vio_px4.py` with
`--init-topic`. The patch is in the laptop's OpenVINS tree, which `sync.sh --vio` copies into the
Jetson image.

## Before each flight

The checks and buttons are in [flight-console.md](flight-console.md). By hand:

1. FC first, then the Jetson: `vio_bench.sh --px4 --lidar` once the FC is up. **If the FC reboots, restart
   the Jetson stack**: after one, `vio_px4.py` saw stamps jump (25 s "lag"), opened 64 sessions and sent
   nothing. Since 2026-12-24 (not flown) `pos_supervisor.py` sees such a restart (reset counters fall, or the position jumps over 2 m uncounted), drops the
   old map lock and searches the maps again; before, it pulled the drone by up to 2.7 m in a model. Restarting stays the rule. The agent may need ~40 s to re-establish the DDS session after a start.
2. Hold the drone still on the ground ~2 s (OpenVINS initialises from stillness), then check
   `vio_px4: sent ~75 in 5 s`, `session 1`, and once it moves `q` >= 50; on a still drone with few features
   it reads q ~41 and EKF2 flies on flow alone, as intended.
3. Position mode is the one that uses VIO and collision prevention. Way out of anything odd: Altitude mode
   (no horizontal position, no collision prevention). If the Jetson stops sending obstacles, Position mode
   holds and does not move sideways: switch to Altitude.
4. After the flight: the FC log (`sess*/log*.ulg`) and `~/drone_ws/data/vio_px4/*.csv` on the Jetson.

## Slow absolute position supervisor (`real/jetson/pos_supervisor.py`, 2026-12-03)

Why: real logs showed direct VIO fusion is too tight for EKF2 — `log67_flight.ulg` (2026-12-02) had EV
velocity resets producing 0.27 motor-command steps in 20 ms, and `log79`/`log80` (2026-12-03) had
OpenVINS drift ~1 m/s and step up to 3.76 m while hovering, pulling EKF position 0.55 m and triggering
17 + 7 EKF position resets. With EV off (`log82`), EKF drifted with no absolute anchor.

```
/scan (6 Hz) ── scan-to-map ICP (worker thread, EKF prior) ──┐
/ov_msckf/poseimu + points_* (OpenVINS) ─────────────────────┼─ pos_supervisor.py ── /fmu/in/vehicle_visual_odometry (8 Hz)
/fmu/out/vehicle_{attitude,local_position}, manual_control ──┘     (position + yaw only, rate-limited <= 5 cm/s)
obstacle_px4.py (independent) ─────────────────────────────────────────────────────── /fmu/in/obstacle_distance (~10-18 Hz)
```

How `real/jetson/pos_supervisor.py` keeps EKF2 fast and smooth on IMU + PB04 flow + rangefinder while
correcting drift slowly:
- **FC, VIO and feature topics are polled, not called back** (`--poll-hz 25`, 2026-12-12): they queue on an
  unspun node (`px4_cdr.PolledSubs`) and are drained 25 times a second and right before each publish tick, each
  message stamped with its own DDS source time. CPU 55 % -> 24-26 % of a core on the Nano; `--poll-hz 0` restores
  per-message callbacks, `--sim` always uses them. See [jetson.md](jetson.md#cpu-budget-with-the-flight-stack-running).
- **Single EV publisher, position + yaw only**: never fuses velocity (`velocity = NaN` with
  `VELOCITY_FRAME_BODY_FRD` so PX4's `ev_control.cpp` does not early-return) and never sends VIO height
  (`EKF2_EV_CTRL` omits VPOS; `position[2]` echoes EKF z with variance 100 m^2 because `EKF2.cpp:2282`
  requires finite z to accept x/y).
- **Priority `lidar (rank-3) > lidar_r2 (corridor) > VIO > holdover > none`**: scan-to-map ICP runs in a
  worker thread using the EKF pose as prior (not VIO), so lidar keeps working even if OpenVINS restarts or
  diverges. In a parallel-wall corridor (`rank = 2`), `pos_supervisor.py` projects the lidar correction onto
  the cross-corridor wall normal `u_perp` + yaw while keeping fresh VIO (else EKF) along the corridor axis.
  During brief (`<= --holdover-s 2.5 s`) dual dropouts, EKF-propagated continuity (`pos_std = 1.50 m`,
  `yaw_std = 0.50 rad`, `quality = 55 >= EKF2_EV_QMIN`) keeps PX4 `ev_control.cpp:102` (`400 ms` timeout)
  from stopping EV and firing a hard `startEvPosFusion()` `xy_reset_counter++` reset (`22` airborne resets
  in `log85`); outages `> 2.5 s` drop cleanly (`quality = 0`) so EKF2 flies on optical flow.
- **Slow by construction (updated 2026-12-05 post-`log86`)**: **10 Hz** publish rate (`100 ms`, safely inside PX4's `EV_MAX_INTERVAL = 200 ms`), uniform `t_sample = now` via EKF-delta propagation across all sources (`lidar`, `lidar_r2`, `vio`, `holdover`; eliminates `> 400 ms` `timestamp_sample` jumps on `vio -> holdover` that triggered `20` airborne `xy` resets in `log86`; true OpenVINS latency is reported separately as `vio_age_ms`), single `98 Hz` `/fmu/out/vehicle_odometry` CDR subscription (`px4_cdr.OdometryParser`, replacing `98 Hz` attitude + `245 Hz` angular velocity with `1.5 s` auto-fallback), `lidar_relock_min_pts = 26` (`max(lidar_min_pts, 26)`), fast-local-ICP-first + wide global acquisition (`2.0 m / 25 deg`) on takeoff + throttled search (`0.4 s` / `1.5 s`), and separated `yramp` (`dt >= 0.8 s, > 1.2 deg, > 1.3 deg/s`) vs `ydrift` yaw gates (`0` false trips in `log86` vs `164` before). On `rec_20261205_091851` (`log86` replay) with `data_bench/hall_flight_map_20261205_r11.npz` (`rmax = 11.5 m`): lidar lock rose `50.3 -> 97.0 %`, grid searches dropped `594 -> 8`, `relock_sparse` `438 -> 0`, and EV `lag > 200 ms` / `dts > 400 ms` dropped `43 / 9 -> 0 / 0`.
- **Re-anchoring & bystander yaw gate**: `reset_counter` stays `0` forever (incrementing it forces an EKF2
  hard reset in `ev_control.cpp:52`). Single-frame VIO jumps (`> 0.25 m`), speed `> 2.5 m/s`, 1 s
  VIO-vs-EKF drift `> max(0.35 m, 45 % of EKF motion)`, quality drops, and source switches re-anchor
  internally at the current EKF pose with zero step; lidar fixes also gate single-scan yaw slip against EKF
  gyro (`--lidar-max-dyaw 3.0`, `--lidar-max-dyaw-rate 4.0 deg/s`) so walking bystanders cannot pull heading.
- **Hover-hold mode**: when sticks are centred, EKF speed `< 0.10 m/s`, tilt `< 5 deg`, and lidar has a
  rank-3 fix (`>= 28` matched pts for real large halls where median is `42`, inliers `>= 0.60`, held `>= 0.5 s`),
  `pos_std` tightens to `0.20 m` (`yaw_std 0.10 rad`). Moving or tilted immediately returns to `0.35 m` (lidar) / `0.45 m` (VIO).
- **Landing hold (2026-12-12, after `log145`)**: in Land mode below 0.5 m, or with ground contact / landed below
  0.5 m after the drone was airborne since arming, the source is `land`. The published position stays where it was
  when the hold began, with no VIO, lidar or EKF-following holdover, at `pos_std` 0.35 m. EV may lead the EKF by
  up to 0.6 m at 0.6 m/s, so a sliding EKF is pulled back. Below 0.35 m the belly velocity opens its EKF-disagreement
  gate to 1.0 m/s (`--belly-ground-gate`). Why: in `log145` a -1.2 m/s2 touchdown bump started the EKF sliding at 0.5 m/s
  while the drone sat still (belly video 0.01 m). Flow was rejected at 0.20 m and belly velocity was gated below 0.3 m.
  VIO stayed right, but it was re-anchored onto the EKF and holdover sent the EKF's own position, so EV followed a
  1.38 m slide. Pending lidar corrections are not paid during the hold: moving the EKF in the last 0.5 m would move
  the drone off the spot the pilot chose. Open-loop replay of `log145` (FC logged EKF, Jetson bag VIO, belly tracker
  CSV): belly velocity sent on 17 of 26 ticks after touchdown at -0.12 to 0.00 m/s (old: 0), and the published
  position held at the latch for 1.6 s until the open-loop EKF ran 0.6 m past it. First flown in `log146` (2026-12-12
  evening): it held the lead to 0.6 m while the EKF slid 1.35 m, which led to the parked hold below.
- **Parked hold, zero velocity, and tipped-over crash latch (2026-12-12 evening, updated 2026-12-16)**: the landing hold ended at disarm. In `log146`
  the EKF slid 1.35 m on the floor after touchdown (velocity up to 0.78 m/s from 235.2 s, flow rejected, belly velocity
  blocked below its 0.12 m floor while the EKF height read 0.05-0.13 m, belly video 0.01 m/s), the hold could only
  lead it by 0.6 m, and after disarm VIO re-anchored onto the slid EKF. The 16 deg yaw change on the floor was real
  (flight 2 lidar search agreed with the EKF yaw to 1-2 deg). Now a hold that is on at disarm stays on ("parked")
  while HAGL < 0.25 m, through the next arming, until airborne; lifting the drone ends it so VIO tracks a carry. After
  a touchdown and while parked disarmed, the message carries zero horizontal velocity (std 0.03 m/s, vertical
  variance 100). On 2026-12-16 (`eval_land_state`), added a tipped-over crash latch (`airborne` + `HAGL < 0.25 m` +
  `tilt >= 28 deg` -> `hold + zero-vel`) after `log0` (`324.5-330.2 s`, `roll = -34.5 deg`, `rng = 0.11 m`) slid `> 2 m`
  on the floor while armed in POSCTL. Verified in `real/laptop/test_flight_stack_opt.py`; not flown.
- **Lidar staleness, drop grace, and relock (2026-12-12, updated 2026-12-16)**: a lidar fix arrives 0.24-0.44 s after its scan
  (167 ms turn + 86-270 ms ICP), so with the 0.5 s limit the source flipped lidar <-> VIO 235 times in 150 s (flight 1),
  each a re-anchor. Even at `0.9 s`, Dec 14-15 flights still had `73-119` re-anchors/flight (~22/min), mostly sub-1 Hz dips.
  On 2026-12-16, raised default `--lidar-stale-s` to `1.2 s` and added `--lidar-drop-grace-s 0.35 s` (holds
  `active_source == "lidar"` carried via EKF delta at `pos_std >= 0.35 m`, `hover_hold = False`, cancelling immediately on
  EKF reset or `> 0.8 m` drift). Relock: two consistent candidates must be < 1.5 s apart, so the scan after a `relock_wait`
  is also matched from that candidate's pose moved on by the EKF (`did_search` 3 in the lidar CSV). Offline on `log147/148`:
  relocked `11.0 s / 8.9 s` after arming; unit test (`test_flight_stack_opt.py`): `0` re-anchors across `1.4 s` drops,
  clean `vio` fallback on `2.0 s` drops.
- **Auto-Map (`--lidar-map auto`, new default 2026-12-16)**: replaces manual map picking in `pos_supervisor.py`,
  `bench_ctl.py`, and `flight_console.py` (manual `<file>.npz` and `none` stay available as overrides). All map
  loading, candidate matching, fresh builds, online extensions, and atomic `.npz` saves run **100 % off-GIL** inside
  `_SelfMapWorker` (`nice 10`, forked pre-`rclpy`):
  1. Scans saved `*.npz` maps in `--map-dir` (default `/data`, newest first, capped at `--auto-map-max-candidates 5`, the largest always included,
     skipping hidden/temp/tiny `< 2 KB` or `> 25 MB` files).
  2. Buffers `4` steady probe scans (`>= 0.4 s` apart, `tilt <= 12 deg`, `>= 24` pts) in parallel with SelfMap
     collection, runs 360-deg multi-orientation coarse-to-fine search + strict multi-scan EKF-motion consensus
     (`rank == 3`, `inl >= 0.78`, median residual `<= 0.06 m`, `<= 0.25 m / 6 deg` EKF motion agreement across `>= 3`
     scans) so it never false-locks onto the wrong room.
  3. On match, adopts the map immediately (with `map_to_ekf_hint` prior for instant local ICP lock) and **extends it
     online** whenever `>= 15` strongly-locked rank-3 scans (`inl >= 0.78`, `dxy <= 0.30 m`, `dyaw <= 6 deg`,
     `tilt <= 10 deg`, `speed <= 0.8 m/s`) observe `>= 80` novel wall points (`> 0.15 m` from existing walls):
     preserves `100 %` of existing occupied cells, checks cell-count & `<= 2400x2400` bounds sanity, and saves
     atomically via sibling `.tmp_*.npz` + `os.replace`.
  4. If no saved map matches, falls back seamlessly to building a fresh SelfMap saved atomically as
     `auto_map_<YYYYMMDD_HHMMSS>.npz` in `--map-dir` so the next flight in that room recognizes it automatically.
  5. Exposes `auto_map` (`mode`, `status`, `active_map`, `candidates_checked`, `match_score`, `updates`, `info`) in
     `.vio_px4.json` -> `flight_console.py`. Offline 3-room + new-room + wing-extension test
     (`TestAutoMapOffGil` in `test_flight_stack_opt.py`): 135-deg rotated match `pos_err = 0.002 m`, `score = 1.000`,
     50 Hz loop `max_gap = 20.1 ms` (2 runs), new-room `0` false locks -> built & matched on next flight, extension `465 -> 711`
     occ with `100 %` original wall preservation and `+500 m` outlier rejection. Not verified on physical Jetson Nano yet.
  6. **Fuller map first (2026-12-22, flight #13, not flown)**: flight #13 took a 581-cell map over the 4,892-cell hall map
     and lost lidar position ~4 m from home. Now the 4 probe scans are joined for the search. Of two matching maps the one
     with `>= 1.5x` the wall cells wins unless its inlier share is `> 0.20` lower (`_fuller_map_wins`). A lone small match
     is kept aside up to `fuller_wait_s 12 s` while the fuller maps are retried. `max_search_attempts 8` (was 2),
     `retry_gap_s 1.0` (was 10 s or 1.5 m), and the SelfMap waits for the tries (`search_hold_s 30`). Replay, both maps
     offered: hall map in 20/20 take-off moments at laptop speed, 19/20 with matching 10x slower, no wrong place.
  7. **Current lock rule (2026-12-23, on the Jetson, not flown)**: two scan windows must agree, and the place must also explain earlier scans of the same
     flight. Limits, map in use and results: [lidar-loc.md](lidar-loc.md) "Hall map and lock rule". Where steps 2 and 6 differ from it, it wins.
- **Optional `/fmu/out/esc_status` DDS telemetry (2026-12-16)**: `pos_supervisor.py` subscribes gracefully to
  `/fmu/out/esc_status` (requires `real/firmware/px4_kakuteh7/uxrce_esc_status_v1.18.0.patch`, since stock PX4 v1.18 omits it),
  handles both v1.17 (8 ESCs) and v1.18 (12 ESCs) layouts, cross-checks `esc_voltage` against FC `battery_status.voltage_v`
  (`edt_suspect` flag for AM32 Issue #376 ADC drift), and exposes `fc.esc` in `.vio_px4.json`.
- **Zero SD writeback stalls & clock-jump immunity**: live state JSONs live in `/dev/shm/drone_vio/` (`tmpfs` RAM), CSV
  logs in both `pos_supervisor.py` and `belly_vel.py` write via non-blocking background threads, publish-rate windows use
  `time.monotonic()`, and `obstacle_px4.py` `ObstacleFilter` rebases `self.ts` on backward clock jumps (`< -0.5 s`).
- **Params file (flown in `log85`, 2026-12-04)**: `real/params/kakuteh7_px4_pos_supervisor.params`
  (`EKF2_EV_CTRL 9`, `EKF2_EVP_GATE 3.0`, `EKF2_EVP_NOISE 0.15`, `EKF2_EVA_NOISE 0.05`, `EKF2_EV_NOISE_MD 0`,
  `EKF2_EV_QMIN 50`, `EKF2_EV_DELAY 0`).
- **OpenVINS `EV_vel` fallback, EKF poison guard, and `MTF-01` de-weighting (2026-12-16, `log25` fix)**:
  In `log25`, `belly_vel` gated itself out (`NaN`) over a smooth floor patch and `MTF-01` aliased with wrong sign
  (`+0.37..+1.12 m/s` at `q=98..113`), poisoning EKF2 `vx` (`+7.90 m` error); `pos_supervisor.py` then blamed
  truthful OpenVINS (`vio_ekf_err`) and re-anchored it 5x onto the poisoned EKF. Three layered fixes:
  1. `pos_supervisor.py` (`--vio-vel-std 0.25`, `--vio-vel-max-lead 0.55`): when `belly_vel` is `None` in flight,
     publishes smoothed healthy OpenVINS velocity (rotated NED -> body FRD, clamped within `0.55 m/s` of EKF so it
     never triggers PX4 `log67` velocity resets).
  2. `pos_supervisor.py` (`--ekf-phys-err 0.38`): compares both EKF and VIO 1 s velocity changes against tilt-predicted
     $F=ma$ (`a_tilt = R_z(yaw)[-g tan(pitch), g tan(roll)] - 0.15 v`); when EKF violates $F=ma$ while VIO obeys it
     with good features, keeps VIO locked (`ekf_pois`) instead of re-anchoring onto the poisoned EKF (`log79/80` VIO
     runaways still violate $F=ma$ and are caught identically). `log25` replay: `64/64` VIO ticks, `0` holdover drops,
     `64/64` `EV_vel` ticks (vs `8` re-anchors / `24` holdover ticks before).
  3. FC params (`real/params/kakuteh7_px4_of_deweight_alt_slot2.params`, backup `*_20261216_1817_pre_fix3_sa.params`):
     `EKF2_OF_N_MIN 0.30`, `EKF2_OF_N_MAX 0.50`, `EKF2_OF_GATE 1.5` (keeps `EKF2_OF_CTRL 1` and `EKF2_OF_QMIN 25`,
     since Gazebo SITL proved `EKF2_OF_CTRL 0` deadlocks pre-arm `xy_valid`), plus `COM_FLTMODE2 1` (Altitude on CH6
     Slot 2 for an EdgeTX `SA down -> Replace -55%` emergency override). Gazebo SITL (`fix12_3a_clean`, 70 s faults +
     push + lidar drop + VIO jump + 360 deg yaw, `--belly-port 0`): `ekf_err` p50 `1.1 cm`, p95 `5.7 cm`, max `8.0 cm`,
     `0` resets (`xy/vxy/hdg`), `mot20ms = 0.011`, `EV_vel` fused `100.0 %`, landing `2.5 cm`.
     **Flight-verified in `log26` (2026-12-16, 212.7 s airborne):** white-floor excursion to `x = -8.6 m` held cleanly
     (`0` airborne `vxy/hdg/z` resets, `EV_VEL` `1981/1981 = 100.0 %` fused / `0.0 %` rej, `ekf_pois` fired 10 ticks at
     `t = 159..161 s` protecting VIO, `SA down` Altitude mode verified `5.6 s`, touchdown `~0.20 m` from home).
     ESCs on `16 kHz fixed + auto_advance` ran `-5.6..-6.0 degC` cooler steady-state (`dT = +36.5..+36.9 degC` vs
     `+42.5 degC` in `log17` at `24 kHz`; `M1` peak `80 degC` vs `89 degC`, `0` desyncs).

Why each default is what it is, flight by flight (log26, log27, log31-log33, sess257): [journal/2026-12_vio-px4-early.md](journal/2026-12_vio-px4-early.md),
"Changes after the flights of 2026-12-16 to 2026-12-19". Newest flight results: [flights.md](flights.md).

### Long legs without a saved map (`--lidar-drift`, 2026-12-23, off by default)

Lidar odometry takes the slow drift out of VIO and carries the position when VIO drops out: [lidar-loc.md](lidar-loc.md), evidence in
[the journal](journal/2026-12-22_map-lock-and-vio.md). Not flown. Without any position source PX4 leaves offboard and
descends where it is (nav_state 12, seen in SITL).

### In-flight lidar map (`--self-map`, 2026-12-11)

With no `--lidar-map`, `pos_supervisor.py` now builds the lidar map in flight (`SelfMap` class, default
`--self-map 20`). It collects levelled scans while the drone hovers steadily (HAGL `>= 0.5 m`, speed
`<= 0.30 m/s`, tilt `<= 8 deg`), placed at the EKF pose. After `20 s` of such scans (at least 60 scans; or
whatever it has at `--self-map-max 60 s`) it builds the grid. The map is drawn in the EKF frame of that moment,
so the first lock lands where the EKF already is, with no position step. From then on, scans matched with
rank 3 and `>= 0.75` inliers are added at their fixed pose, and the map is rebuilt every `--self-map-grow 15 s`.
Without that growth, a map made from one spot matched badly `2-3 m` away. VIO alone flies the first `20 s`.
The map is saved as `selfmap_<UTC time>.npz` in the `--log` dir; `.vio_px4.json` carries `self_map`
(state, scans, builds). `--self-map 0` turns it off. With `--no-lidar` (`vio_bench.sh` without `--lidar`)
nothing changes. `vio_bench.sh --supervisor --lidar` with no map picked now passes `--lidar-mount` and lets it
build the map.

Why: lidar fixes don't depend on heading (360 deg scan), so they hold position through a yaw turn in place,
where VIO drops above `~15-20 deg/s` (journal 2026-12-11 "why the drone wanders when it yaws in place").

Offline check, `real/laptop/replay_self_map.py` on `log140` + its Jetson bag `rec_20261211_130008`, open loop
(the logged EKF does not react). Errors are against the whole-flight lidar SLAM track, which comes from the same
lidar, so it is a consistency check, not independent truth:

| | Lidar fix error, median / p95 | Published target, median | FC EKF (what flew), median |
|---|---|---|---|
| `log140` 360 deg turn (`257-292 s`) | `0.05 / 0.15 m` (212 fixes) | `0.05 m` | `0.26 m` |
| `82-322 s` (first 4 min) | `0.07-0.13 / 0.18-0.50 m` | `0.12-0.18 m` | `0.13-0.29 m` |
| `322-562 s` (map grown from its own fixes) | `0.34-0.67 / 0.56-1.00 m` | `0.6-1.0 m` | `0.5-1.0 m` |
| Without growth, `322-562 s` | `0.66-1.53 m`, mostly `low_rank` / `bad_fix` | | |

The map was ready at FC `103.5 s`, `28 s` after takeoff (65 scans, 782 cells, 0.1 s build). Fix status was `ok` on
`>= 98 %` of scans for the rest of the flight. The late error is the grown map's own drift (no loop closure, like
dead-reckoned SLAM); it still tracks the takeoff area better than the EKF did. The build uses `scipy.ndimage` if
present, else OpenCV (`_Cv2Ndimage`; the Jetson container has `cv2 4.5.0` and no `scipy`), else numpy
(`_NumpyNdimage`). On the Nano with VIO running, a log140-sized map (555 x 479 cells) took `4.9-5.7 s` with numpy
and `0.7-1.4 s` with OpenCV (2026-12-12; the first build includes the `cv2` import). The log140 replay through the
360 deg turn: fixes `0.05 m` median with scipy, `0.07 m` OpenCV, `0.12 m` numpy, all against `0.26 m` for the EKF.
Synced to the Jetson 2026-12-12; the boot VIO starts without a map (console pick "none"). First flown in `log142`
(2026-12-12): built 27 s after takeoff, then mostly `bad_fix` because the lidar saw only 2-33 points per turn at
1.15-1.35 m height in that room (journal `2026-12_kakute-h7-px4.md` "log142").

## Belly camera velocity (2026-12-12)

A second velocity source for EKF2 next to the PB04: the belly camera tracks the floor and `pos_supervisor.py` adds
a body-frame velocity to the `/fmu/in/vehicle_visual_odometry` message it already sends.

- **Chain**: `belly_cam.sh` (decoded picture -> grey 640x360 at 15 fps on the hardware converter -> GDP over TCP
  127.0.0.1:5612) -> `belly_flow.py` (host Python 3.6, KLT + RANSAC rigid fit against a keyframe, one UDP packet
  per frame to 127.0.0.1:14670) -> `belly_vel.py` inside `pos_supervisor.py` (FC gyro removes roll/pitch, the
  rangefinder gives scale, `belly_calib.json` (rotation corrected by 9 deg on 2026-12-24, not flown) gives lens gain, camera rotation and the 0.22 m camera lever) -> 8 Hz
  velocity with sigma 0.12 m/s + 10 % of speed. When neither lidar nor VIO gives a position, the message carries
  the velocity alone (position and attitude NaN).
- **FC**: `EKF2_EV_CTRL` 9 -> 13 (bit 2, velocity), applied 2026-12-12 15:34 (`real/params/kakuteh7_px4_belly_vel.params`,
  backup `real/params/fc_backup/kakuteh7_px4_1180_20261212_1534_pre_belly_vel.params`). PB04 flow stays on.
- **Off switch**: `echo 0 > ~/drone_ws/data/.belly_vel` on the Jetson (live, within 1 s; bench: `cs_ev_vel` went
  false, EV position kept fusing). Delete the file to turn it on. FC-side: `EKF2_EV_CTRL 9`.
- **Guards** (`belly_vel.py`, updated 2026-12-16): nothing sent below 0.12 m or above 3 m rangefinder height, above 25 deg
  tilt, with `< 50 %` of frames tracked (was `60 %`; requires `>= 2` valid frames in a `0.25 s` window, `dt_max = 0.22 s`
  was `0.15 s`) or `< 25` median inliers across valid frames `g` (measured on `log145`: `nin 18-24` had `0.200 m/s` median /
  `0.829 m/s` p95 error vs `0.112 m/s` at `25-40` and `0.066 m/s` at `41+`; `std` inflated `1.25x` for `25 <= nin < 35`), or
  when belly velocity disagrees with EKF by more than `min(0.4 m/s, 2.5 x sigma)`, held off `1 s`. CSV logging now runs on
  an async writer thread (`_AsyncTextWriter`) so SD flushes never stall `pos_supervisor.tick()`. Both PX4 velocity-reset
  paths that hit `log67` remain avoided. Not flown yet since 2026-12-16 update.
- **Dashboard** (2026-12-12): pre-flight and the live flight console have a "Belly camera flow" row (OFF / waiting
  for height / sending, tracker fps and inliers, from `/flight`'s `belly_flow` + the supervisor's `belly`); the EKF2
  row lists it as "belly vel". `EKF2_EV_CTRL` 13 is INFO now, not FAIL, and `kakuteh7_px4_smooth_move.params` has 13,
  so the console's profile fix no longer puts 9 back.
- **Calibration**: offline on log142 (`real/laptop/belly_flow_eval.py`, journal 2026-12_kakute-h7-px4). Lens gain
  1.33 over a 150 deg equidistant model (~113 deg), from gyro-driven image motion. Against the EKF: error median
  0.042 m/s (PB04 0.067), in turns 0.045 (PB04 0.102). Scale reads 0.90 of the EKF; not settled (no checkerboard yet).
- **Half-size tracking** (2026-12-30, not on the Jetson, not flown): `belly_flow.py` tracks at 320x180 and goes to 640x360 while the floor gives
  few points. 34 % less time per frame (median, log142 on the laptop), same speed error within 0.003 m/s. `--scale 1` is the old way
  ([journal](journal/2026-12-30_cpu-budget.md)).
- **Load** (bench, full flight stack running, VIO still initialising): CPU idle 10 % without the tracker, 6 % at
  15 fps, 3 % at 30 fps. 6.5 ms per frame alone, 20-35 ms under load (nice 5, OpenVINS first).
- **Status 2026-12-12**: EKF fuses it on the bench (`cs_ev_vel` true with `cs_opt_flow` true). Props-off hand-move
  test at ~1 m (15:50, FC on battery, `real/laptop/belly_vel_check.py`): slope vs EKF +1.03 forward / +1.00 right,
  corr 0.90 / 0.84, extra delay +0.02 / -0.03 s (so `--belly-lat 0.06` stands), error median 0.034 m/s, 2 of 633
  outputs beyond the 0.4 m/s gate. Directions right; turned ON (flag file removed). First flown in `log145`
  (2026-12-12 evening): sent 52 % of the time, error against the EKF median 0.079 m/s (journal "log145").
  A first try at 15:46 was void: the FC had no power (USB pulled), so no gyro or EKF to compare.
- Logs: `~/drone_ws/data/vio_px4/belly_vel_<t>.csv` (8 Hz outputs and why), `..._frames.csv` (per frame),
  `~/drone_ws/data/belly_flow/` (tracker), `/run/lock/belly_flow.json` (tracker fps, inliers, ms).

## Run it

Sim (5-scenario stress suite + diagnostic plots `*_ekf_traj.png` / `*_lidar_icp.png`):
```bash
OMP_NUM_THREADS=2 ROS_DOMAIN_ID=11 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=px4_sitl_11 UXRCE_PORT=8899 bash scripts/vio_px4_test.sh --suite
python3 scripts/supervisor_plot.py --ulog <log.ulg> --out-dir diag_plots/
```

Sim (single supervisor fault run):
```bash
scripts/vio_px4_test.sh --ev supervisor --profile faults --ev-ctrl 9 --mag-type 6 \
  --evp-gate 3.0 --evp-noise 0.15 --eva-noise 0.05 \
  --lidar-map data_bench/sim_lidar/map1_slam.npz --obstacles --init-from-fc --vio-restart 95 \
  --fault-args '--seed 1 --drift "0.03 2.0 0.06" --vio-jumps "22:0.8:0,58:1.2:90,71:1.5:180" --lidar-drop "10-18,88-94" --corridor "65-77"'
```
Sim (legacy): `scripts/vio_px4_test.sh --ev vio --mag-type 6 --ev-ctrl 13 [--route room] [--record DIR]`
(`--ev none` for flow only, `--ev truth` to fly on the simulator's pose).

On the drone:

```bash
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --px4 --supervisor [--lidar [--lidar-map hall_map.npz]]'
```

The link (2026-12-02): Kakute TEL1 (T1/R1) -> 3.3 V USB-TTL adapter -> Jetson USB, 921600 baud,
FC params `real/params/kakuteh7_px4_uxrce_tel1.params` (applied). `--px4` starts `MicroXRCEAgent` on the
adapter (`/dev/serial/by-id/*-port0`, or `--px4-dev`), `px4_imu_to_ros.py --source filtered`,
`vio_px4.py --init-topic /ov_msckf/init_state`, `obstacle_px4.py`, and OpenVINS with
`-p topic_init_state:=/ov_msckf/init_state`. `drone-ros:vio` is built on `drone-ros:humble`, which has
`px4_msgs` and the agent.

**`UXRCE_DDS_PTCFG 1` is required.** The ROS nodes in `vio_bench.sh` run CycloneDDS with
`ROS_LOCALHOST_ONLY=1` (kept since a cable unplug starved OpenVINS on 2026-11-17). Cyclone then sees `lo`
as not multicast-capable and discovers by unicast to 127.0.0.1 only, while the agent's default Fast-DDS
participant announced the Jetson's other addresses. Test 2026-12-02: PX4 SITL (SIH) on the laptop over
UDP into the agent in `drone-ros:humble` on the Jetson: 0 `/fmu` topics with the default, 67 with
`PTCFG 1`, and `/fmu/in/vehicle_visual_odometry` published from the container arrived in PX4. A
default Fast-DDS profile for the agent (`FASTRTPS_DEFAULT_PROFILES_FILE`) did not help: PX4 creates
its participant from its own XML. (`ros2 topic list` against a just-started ros2 daemon also shows 0
topics; use `--no-daemon --spin-time 4` or `ros2 topic echo --once`.)

First bench runs, SITL fault suites and the flights before 2026-12-04: [journal/2026-12_vio-px4-early.md](journal/2026-12_vio-px4-early.md).
