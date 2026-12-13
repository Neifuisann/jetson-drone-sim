# Return home and precision landing

2026-12-13. Printed A3 pad primary. Natural features are **unproven on
this floor**, secondary and off by default. The previous recordings could
lack overlapping views. See the [journal](journal/2026-12_rth.md).

The controller is a simulation prototype. No Jetson flight-command
publisher, persistent arming home, flight console trigger or physical
flight is enabled. No parameter or firmware changes. The 18 offline
cases gave 15 landings and 3 pilot holds. PX4/Gazebo, real offsets and
Nano CPU remain unverified.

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

All IDs use DICT_4X4_50. The inner code sits in the white middle of
45. The 0.22 m lever inferred from log142 puts the origin outside the
vertical field at 0.196 m range. More pixels cannot repair that. ID 23
provides the same origin through its known offset and detected orientation.
This depends on the actual mounting and the direction of the lever.

## Disarmed hand check

From the laptop repository root, with the Jetson reachable over the existing
link, check host OpenCV. No install or rebuild needed.

```bash
j=$(python3 real/laptop/jetson_link.py --ssh) && ssh $j 'python3 -c "import cv2; print(cv2.__version__, hasattr(cv2, \"aruco\"))"'
```

Remove props. Keep the FC disarmed. Have the existing belly_flow and
pos_supervisor running as for the flight console. The test only reads
the GDP stream and supervisor JSON. It never opens a camera or sends FC
commands. Place a tape mark 50 mm to the aircraft's left of pad centre
so that the pad is 50 mm right of the IMU. Keep the nose pointing away
from ID 23. Hold the IMU over that mark with the frame level.

```bash
real/laptop/pad_check.sh A3
```

During the 60 s run hold 1.00, 0.60 and 0.30 m for about 12 s each,
measuring vertically from the rangefinder to the paper. Watch h in metres.
Do not use the lens as the XY reference. A 35 mm height window groups
the samples. Output includes IDs, lock, north/east offsets in metres,
error against the taped offset, CPU ms per update and 1 minute load.
The summary includes locked and total counts. Compare stationary sections,
excluding movement. Logs go to data_bench/pad_checks on the laptop and
~/drone_ws/data/pad_*.jsonl on the Jetson. At 5 Hz, 20 ms per update
uses 10% of one core excluding transport. Check VIO load separately.
Supervisor attitude is a snapshot so this check assumes slow hand motion.

## Simulation and scoring

Run from the repository root. Use a fresh output directory for each batch.

```bash
python3 scripts/rth_pad.py --test
python3 scripts/rth_checks.py
OPENBLAS_NUM_THREADS=1 python3 scripts/rth_test.py --out /tmp/rth-offline
python3 scripts/rth_score.py /tmp/rth-offline
scripts/rth_batch.sh logs/rth_v118_01 2
```

The first batch uses a 0.20 s velocity lag, simulated range, analytic rays,
a take-off lidar scan, scan_loc ICP and ideal projected pad images. The scorer
returns 1 on any incomplete return, including the blocked-path holds.
It excludes dark and blank cases from accuracy and requires an announced
map landing in both. Clearance is horizontal distance to obstacle boxes
less a conservative 0.40 m swept radius. Contact counts are geometric
overlap flags. The map gate opens within 2.65 m. A missing pad for 4 s
at acquisition selects the lidar map only while valid. Losing an established
lock stops descent. No map plus no pad requests pilot assistance.

The last command is the unverified v1.18 PX4/Gazebo batch. The wrapper
stages the existing px4_sitl_test binary and the repository 4050 sim
airframe in a temporary tree. It uses sim_batch.sh, Harmonic and the
x500_full frame with a 640×360, 15 Hz, 113 degree pinhole belly camera.
It inherits the sim flow unit and forward sensors, including a level depth
camera. These differ from the PB04, equidistant lens and tilted D430.
The adapter uses simulated MAVLink local velocity setpoints and yaw rate.
It injects 0.30, 0.45 and 0.60 m of bias at the position consumer over
5 s. It does not exercise EV fusion inside EKF2, OpenVINS, real DDS mode
entry, or the Jetson console. Ground truth odometry scores the first return
to within 15 mm of the initial height. Inspect telemetry before relying
on any result. No autonomous flight is qualified by the offline tests.

## Secondary natural-feature experiment

Run from the repository root with Python 3, pyulog, NumPy and laptop OpenCV
with SIFT. The local MKVs, track timestamps and ULogs are listed in the
[journal](journal/2026-12_rth.md).

```bash
python3 real/laptop/landing_eval.py
```

The offline matcher compares 320x180 ORB and forward/backward KLT. It uses
the gyro-derived lens scale, body rotation, lever arm, FC attitude and range.
An offset is the estimated camera-platform displacement in north/east metres
between two images. A climb frame can itself be displaced from the arming
point. The experiment does not correct for that displacement.

Screening requires at least 12 inliers within 0.035 m on each of 3 images
at 5 Hz. The inlier hull must cover the central 20% of width and height in
both views. This rejects clusters on one mark. Shadows and reflections can
still fool it. A hull spanning the centre cannot establish free space.

## Proposed handover for later SITL work

- Use the working tree at `~/src/px4_v118_test` with the local Takeoff and
  Hold changes. Verify the built binary against that tree before testing.
  The main checkout is v1.17. If v1.18 Gazebo fails to build, separately
  exercise v1.18 stick takeover, local Takeoff/Hold, Land, touchdown and
  disarm timing in SIH. Report v1.17 results separately.
- Request RTH only from airborne Position with SB middle. Keep SB there.
  Validate home, local position, sensors and pilot input. Stream position
  OffboardControlMode and a current-pose TrajectorySetpoint at 20 Hz for
  2 s. Send VEHICLE_CMD_DO_SET_MODE (1, 6) on /fmu/in/vehicle_command.
  Require acceptance and vehicle_status Offboard before moving. On rejection
  or timeout abandon entry. Never arm from the companion.
- A fast stick override requests Position on v1.18 (MAN_OVERRIDE_SPD 1
  stick travel/s in log148). An active failsafe can change the result.
  SB down selects Land. SB up selects Takeoff, with the patched airborne
  hold behaviour. Any pilot mode change cancels RTH and stops its stream.
  SB already in the middle produces no new switch event. After takeover
  check the reported mode. After landing leave SB middle before the next
  arming. Require a fresh RTH request after cancellation or restart.
- A dead Jetson cannot issue Hold. In log148 COM_OF_LOSS_T was 1.0 s and
  COM_OBL_RC_ACT was 0 (Position). The v1.18 offboardCheck.cpp checks
  heartbeat age and local position. failsafe.cpp can degrade Position to
  Altitude and then Stabilized. A total Jetson loss also removes obstacle
  updates and external vision. Zero drift is unproven. Test heartbeat loss
  and full companion loss separately, including with invalid XY and RC loss.
  Keep the recorded settings for the first simulation. No parameter file needed.
- For a range discontinuity during descent, stop and request a 0.3 m
  recovery climb only with valid altitude and overhead clearance. Otherwise
  hold if possible and alert the pilot. Require stable range and central
  floor evidence before resuming. Test table edges, occlusion and shadow
  motion. Treat low light and low texture as separate fallback tests that
  require an explicit warning and safe outcome. Exclude them from accuracy
  statistics and report all missed locks.

Next evidence needed is a repeatable same-spot reference with measured
offsets. Compare a textured patch or printed pad against the bare floor.
