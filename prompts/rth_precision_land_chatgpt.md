# Prompt for ChatGPT / Codex: auto RTH + precision landing on the take-off spot

Copy everything below the line into ChatGPT (Codex with this repo open, or ChatGPT with the repo
uploaded). Written 2026-12-13 from the repo state on branch `rl-nav-policy` (many uncommitted
changes; the working tree is the truth, not `main`).

---

You are joining a one-person drone project as a coding agent. The repo is at
`~/Desktop/jetson` on an Ubuntu 24.04 laptop. The owner writes short, terse messages and does all
hands-on work: carrying the drone, plugging cables, typing sudo passwords, flying. Your job: **build
an automatic Return-To-Home (RTH) that flies back to the take-off spot without hitting obstacles and
lands precisely on that spot, then prove it in simulation.** No real flights by you. Hardware steps
only as one-line commands the owner runs.

## 0. Read first (in this order, ~20 min)

1. `AGENTS.md` (same as `CLAUDE.md`): rules, where code runs, common commands. Follow its rules exactly.
2. `docs/systems.md`: which machine/FC is which. **The drone in use is the Kakute H7 on PX4 v1.18
   (custom port)**, not the MicoAir/ArduPilot boards also described there.
3. `docs/README.md` (index), then `docs/gotchas.md`.
4. Topic docs for this task:
   - `docs/auto-takeoff-land.md`: Takeoff/Position/Land on switch SB, the no-GPS patch
     `real/firmware/px4_kakuteh7/auto_takeoff_nogps_v1.18.0.patch`, why stock PX4 navigator fails without GPS.
   - `docs/flight-console.md`: the console's own "home point" (EKF NED at arming), touchdown freeze, obstacle display.
   - `docs/vio-px4.md`: `pos_supervisor.py` (sole publisher of `/fmu/in/vehicle_visual_odometry`),
     "Belly camera velocity" section.
   - `docs/lidar-loc.md`: lidar map localisation, self-map, and section 2 `obstacle_px4.py` (lidar + depth -> PX4 collision prevention).
   - `docs/sim.md`: PX4 SITL + Gazebo, the `x500_full` model (D430 IR/depth, lidar) and the Kakute stage (airframe 4052, no cameras), `sim_batch.sh`.
   - `docs/px4-v1.18-migration.md`: v1.18 parameter renames (`MAN_OVERRIDE_SPD` replaces `COM_RC_OVERRIDE`, override also in offboard).
5. Skim the headers (docstrings) of: `real/jetson/pos_supervisor.py`, `real/jetson/belly_flow.py`,
   `real/jetson/belly_vel.py`, `real/jetson/belly_cam.sh`, `real/jetson/obstacle_px4.py`,
   `real/jetson/depth_obstacle.py`, `real/jetson/px4_cdr.py`, `real/jetson/lidar_loc.py`,
   `real/laptop/flight_console.py` (home point code), `scripts/offboard_hover_test.py`,
   `scripts/kakute_obstacle_test.py`, `scripts/sim_batch.sh`. Every script's top docstring explains
   *why* each default is what it is; keep that style.
6. `docs/journal/` only when you need the evidence behind a number.

Do not trust this prompt over the code: verify each fact below before you build on it.

## 1. What the system is (facts as of 2026-12-12)

**Airframe**: ~2.8-3.1 kg quad, T810 plates, 3115 motors, 10" props, 4S, ~6 min flight (pack empty
at 3296 mAh; `BAT1_CAPACITY` 3300, low/crit(Land)/emerg 15/7/3 %). Indoor / small outdoor area, no GPS used.

**Flight controller**: Holybro Kakute H7, custom PX4 v1.18.0 build. No GPS fix, no compass in use.
EKF2 runs in a **local NED frame only**: no global position, `home_position_invalid`. Consequences:
- **Stock PX4 RTL does not work** (navigator works in lat/lon). The console's home point is the EKF
  NED position at arming, kept by `flight_console.py`, not by the FC.
- A local-frame patch already exists for Takeoff/Hold (`auto_takeoff_nogps_v1.18.0.patch`). Takeoff
  climbs at 0.7 m/s to ~1.0 m then Hold; Land descends at 0.30 m/s and disarms itself.
- **PX4 collision prevention (`CP_DIST`) only acts in Position mode** on stick input, not in auto
  or offboard modes. Verify in the v1.18 source (`CollisionPrevention` usage in
  `FlightTaskManualAcceleration*`), then design around it.
- EKF2 inputs: IMU, PB04 optical flow + rangefinder (height owner), external vision from
  `pos_supervisor.py` (position from lidar map ICP or VIO, slowly nudged, never resets; plus belly-camera
  body velocity, `EKF2_EV_CTRL` 13). Talk to PX4 over uXRCE-DDS (`/fmu/in/*`, `/fmu/out/*`), via
  `px4_cdr.py` raw CDR (no px4_msgs Python deserialisation on the Nano).
- Pilot override: moving a stick fast in an auto/offboard mode hands control back
  (`MAN_OVERRIDE_SPD` 1). Switch SB = Takeoff / Position / Land.
- **Do not change FC parameters or flash firmware.** If your design needs a param or a PX4 patch,
  write the `.params` file / `.patch` and the sim evidence, and list it for the owner to approve.

**Companion computer**: original Jetson Nano 4 GB (Maxwell GPU, 128 CUDA cores), L4T R32.7.1,
Ubuntu 18.04, **host Python 3.6** (no f-string `=`, no walrus, no pymavlink), OpenCV 4.1.1 with
GStreamer on the host (check whether it has CUDA; assume not). ROS 2 Humble only inside Docker
(`drone-ros:humble`). Edit files under `real/jetson/`, then `real/jetson/sync.sh` copies them to
`~/drone_ws` on the Jetson.

**CPU budget is the hard constraint.** Live on the Nano: OpenVINS (stereo VIO from D430 IR), `pos_supervisor.py`
(lidar ICP ~22 ms/scan at 6 Hz), `obstacle_px4.py`, `belly_flow.py` (6.5 ms/frame at 640x360, 1 core
at 1.48 GHz, `nice 5`), `belly_cam.sh` video link. Load average 4-8 on 4 cores; depth obstacles
already drop to 1.5-8.7 Hz of 15 Hz. Rules for new code:
- Target **<= 10 % of one core averaged** for landing vision, and do nothing heavy outside the
  RTH/landing phases. Measure it (on the laptop scaled, then a one-line Jetson benchmark for the owner).
- Prefer: downscaled grey images (320x180), FAST/ORB or KLT + RANSAC, phase correlation, run at 3-5 Hz
  only while descending; GPU (CUDA/VPI) only if it is actually available on this L4T and frees CPU.
  No deep-learning matchers on the CPU. No new ROS image subscriptions in Python (CDR parsing with numpy
  as in `depth_obstacle.py`, or reuse an existing stream).
- `nice` the process; never starve OpenVINS.

**Sensors you can use**:
- **Belly camera** (downward, wide lens ~113 deg FOV measured from gyro; calibration
  `real/jetson/belly_calib.json`, 0.22 m lever from the IMU). MJPEG decoded in hardware by
  `belly_cam.sh`, which already serves grey 640x360 @ 15 fps over GDP/TCP 127.0.0.1:5612 to
  `belly_flow.py`. **The camera can be opened by one process only**: reuse this stream (extend
  `belly_flow.py`, or add a second consumer / tee in `belly_cam.sh`); do not open the device again.
  Belly MJPEG is also recorded to a ring at `~/drone_ws/data/belly` on the Jetson (real data for offline tests, e.g. flight log142 era).
- **RealSense D430** facing forward, tilted 12 deg, IR pair 15 fps (used by OpenVINS), depth
  `/camera/depth/image_rect_raw`, projector dots on by default. Only one process may use the D430;
  get IR/depth from the topics `rs_ir_pub.py` already publishes.
- **YDLIDAR S2 Pro** 2D lidar, 360 deg, 6 Hz, scan plane ~7 cm above the top plate; map localisation
  and self-map in `pos_supervisor.py` (works best hovering <= 1.1 m). Misses anything above/below its plane.
- **PB04 flow + rangefinder** in the FC (height above ground, `dist_bottom`).

**Known traps from flights**:
- Yaw faster than ~15-30 deg/s kills VIO: turn toward home slowly (<= 15 deg/s).
- After touchdown the EKF can "slide" >1 m while the drone sits still (log145): judge landing accuracy
  from the belly camera / ground truth, not from post-touchdown EKF.
- VIO/EKF drift of 0.2-0.4 m over a flight is normal; that is why the final approach must be visual.
- Passive depth has holes on blank walls: an unknown bin is **unknown, never clear**
  (`depth_obstacle.py` rule). Depth noise spikes 20-34 cm close in are filtered below 0.35 m.

## 2. What to build

### 2a. RTH flight (Jetson side, new node, e.g. `real/jetson/rth.py`)

DJI-like behaviour, adapted to no GPS and indoors:
1. **Home record**: at arming / during the Takeoff climb store home = EKF NED + yaw, and the lidar-map
   pose if a map is locked (more stable than EKF over a flight). Persist to `/dev/shm` so a node restart keeps it.
2. **Trigger**: (a) a command from the laptop console (`flight_console.py` button over the existing link),
   (b) optionally an RC channel, (c) later: low battery / link loss. Propose triggers (b)/(c) as
   params/switch changes for the owner; don't apply them.
3. **Mode**: most likely PX4 **Offboard** with `TrajectorySetpoint` (position + velocity feed-forward)
   in local NED, published by the Jetson over DDS at >= 10 Hz with `OffboardControlMode` heartbeats;
   on any internal fault (stale estimate, stale obstacle map, lost home, node exception) send Hold or
   Land, never keep flying blind. Compare against the alternative of a local-frame RTL patch in PX4
   (like the takeoff patch) and recommend one with reasons; the owner decides on firmware changes.
4. **Path**: yaw slowly to face home (so the forward depth cone covers the direction of travel), hold
   or move to an RTH height bounded by the room (default ~1.0-1.2 m indoors so the lidar map keeps
   working; configurable), fly a straight line home at <= 0.5-0.8 m/s, then hover over home.
5. **Obstacle safety ("don't drift into things")**: the owner keeps the path clear; the requirement is
   that drift or a wrong estimate never pushes the drone into a wall/person/object.
   - Read the same merged 360 deg obstacle map `obstacle_px4.py` builds (reuse its code or have it
     also publish its bins locally; don't add a second publisher to `/fmu/in/obstacle_distance`).
   - Speed limit along the commanded direction scales with clearance; stop and hold at a margin
     (start from `CP_DIST` 0.7-0.8 m); unknown bins in the travel direction count as blocked at short range.
   - Lateral push-away: if anything is closer than the margin on any side, command a gentle velocity away.
   - If the straight line stays blocked for N s: try a simple limited sidestep (bug-style, max ~1 m)
     else hold and wait for the pilot. No full planner needed.
   - Must also work during the descent (legs vs furniture edges below the lidar plane: use depth).

### 2b. Precision landing on the take-off spot

Goal: touch down within **0.15 m** of the take-off spot (stretch 0.10 m) even with 0.5 m of EKF/VIO drift.

Suggested design (improve it if you find better):
1. **Memorise the spot during take-off**: while the drone climbs from the ground to ~1.0 m, grab belly
   keyframes at several heights (e.g. 0.3, 0.5, 0.8, 1.0 m from the rangefinder) with the EKF pose,
   attitude and height. Store downscaled grey images + ORB/FAST descriptors (KB, not MB). Mask the legs
   and antenna like `belly_flow.py` does. At ground level the camera is too close / blocked by legs:
   check what is visible in real belly recordings before choosing heights.
2. **Optionally** a forward D430 IR keyframe at take-off for a heading/position cross-check (cheap
   ORB, only if CPU allows), and the lidar scan at home for a map-relative home position.
3. **Return**: coarse-fly to stored home XY (lidar map > EKF), hover at ~1.0 m.
4. **Visual lock**: match the current belly frame to the keyframe of the closest height; homography /
   similarity with RANSAC; remove roll/pitch with FC attitude and scale with rangefinder height (same
   geometry as `belly_vel.py`); output the metric XY offset of home in NED and a quality value
   (inliers, reprojection error, consistency over frames).
5. **Descend while centring**: small corrections (rate-limited, like the supervisor's slow nudges),
   switch keyframes as height decreases, descend only while the offset is < ~0.1 m and lock is good.
   Below ~0.3 m commit: hand to PX4 Land (it disarms itself).
6. **Fallbacks**: no lock within T s -> search pattern of small radius at the same height, then land
   at the coarse home and say so. Lighting/texture-poor floors: offer an **optional** printed
   ArUco/AprilTag pad as a fallback target detector (only if trivially cheap) — natural features stay primary.
7. Lock quality and offset go to the console (it already draws home `H`) and to a log.

## 3. Simulation (main deliverable of this round)

- Extend the PX4 Gazebo model you will use (`sim/models/...`) with a **downward belly camera**
  matching the real one (~113 deg FOV, 640x360, 15 fps, 0.22 m from the IMU, same mounting) and make
  sure the sim world floor has realistic, not-too-rich texture (also test a low-texture floor). The
  Kakute stage (airframe 4052) has no cameras; `x500_full` has D430 + lidar. Pick or combine, and
  document what differs from the real drone.
- Feed sim images to your code through the **same interface the Jetson uses** (GDP/TCP grey frames
  like `belly_cam.sh`, or one thin adapter), so the code tested is the code that flies.
- Write `scripts/rth_test.py` (flight script in the style of `kakute_obstacle_test.py`): take off,
  fly a route away (incl. yaw changes and >= 5 m out), inject EKF/VIO position drift (0.3-0.6 m;
  see `scripts/ev_fault_inject.py`), trigger RTH, land. Scenarios: clear path; an obstacle placed on the
  straight return line; a wall beside the path with drift pushing toward it; low-texture floor;
  low light; table edge below the lidar plane near home.
- Score with a script (`scripts/rth_score.py`): landing error vs take-off spot from ground truth,
  minimum clearance to any obstacle over the flight, time to home, lock time, number of fallbacks,
  CPU ms/frame of the landing vision. Run each case >= 3 times (use `scripts/sim_batch.sh`, `--parallel` modest:
  laptop has 12 threads) and report median and worst.
- Offline check on real data: run the matcher on recorded belly video (`~/drone_ws/data/belly` ring,
  copy over the USB cable with `scp`) of real take-offs/landings: does a take-off keyframe match the
  same spot at landing height? Report inliers and offset error.
- Give the owner a one-line Jetson benchmark command for the landing vision running next to live VIO,
  and record load/latency.

Acceptance for this round: in sim, median landing error <= 0.15 m and worst <= 0.30 m over all
texture-OK cases with drift injected; zero obstacle contacts; minimum clearance >= the margin minus
0.1 m; landing vision <= 10 % of one core equivalent on the Nano. Report honestly if a target is missed.

## 4. Working rules (from AGENTS.md, repeated because they matter)

- **sudo needs a password** everywhere: give the owner one single-line command and wait.
- **Never `pkill -f` a pattern that appears in your own command line**; use `pgrep -f "[x]yz" | xargs -r kill`.
- Never build PX4 in a shell that sourced ROS (`source scripts/env.sh`). Python tools reading bags
  need `source /opt/ros/jazzy/setup.bash`.
- Long jobs (sim batches, image builds) run in the background; don't poll them in a tight loop.
- Only one process may use the D430 and only one the belly camera. Never record without a fixed
  duration while live OpenVINS runs.
- Anything on the Jetson that must survive the USB cable being pulled is started detached
  (`(setsid sh -c "..." </dev/null >/dev/null 2>&1 &)`).
- **Don't change FC parameters, don't flash, don't arm anything.** Prepare files; the owner applies them.
- Jetson-side Python runs on 3.6. Bash scripts `set -e` where safe. Every new script starts with a
  usage block that explains why each default is what it is.
- Docs: plain English, a number and a unit for every claim, recording/log names, dates YYYY-MM-DD.
  Add a topic doc `docs/rth-precision-land.md` (current state, how to run, numbers, open items), a row
  in `docs/README.md`, and dated results in `docs/journal/2026-12_rth.md`.
- Commit only when the owner asks. Commit message: summary line + body with the reason. Don't commit
  recordings (`data_bench/`), logs, upstream trees or firmware binaries.
- The working tree has many uncommitted changes from other work: don't revert, reformat or "clean
  up" files you didn't need to touch.

## 5. How to report back

Short and concrete: what you built (files), how to run the sim test (exact commands), the results
table (per case: landing error median/worst, min clearance, CPU), what is not verified, and the list
of things the owner must decide or do (params, firmware patch, RC channel for RTH, Jetson benchmark
command, first tethered/low-height real test plan). Ask before any step that touches hardware.

Start by reading section 0, then reply with a one-page plan (architecture, the offboard-vs-patch
choice, the sim changes) before writing code.
