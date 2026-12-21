# 2026-12-20 flight preparation and disarmed logging

**Flight #12 remains blocked.** All recordings below are from the ground. No arming, motor command, firmware change or FC parameter change was made. The earlier [offline report](2026-12-19_rd-optimization-swarm.md) predates this deployment.

## Deployed code

The Desktop main working directory incorporates the uncommitted R&D worktree at base c11b78c.
The Jetson received the runtime files from the sync manifest. The first VIO run used
the ARM64 CPU library. The belly service was still running its earlier code at that point. The backup of the
original recorder is ~/drone_ws/bench_ctl.before_f12.py. The remaining pre-sync scripts are in
~/drone_ws/f12_staging/before-sync.tar.gz, which contains the updated recorder.

Kept the existing automatic map choice and disabled experimental pad guidance, visual
relocalisation, online calibration and battery compensation. The offboard process starts
in dry run. SC can still trigger live RTH in flight. Keep SC in the middle.

## Recorder check

Laptop folder `data_bench/flight_sessions/20261220_153314/`. The first 3 names reflect the
Nano clock before correction. The bench controller received a 60 s limit with raw IR off.
Each database was copied over USB and checked against the Jetson SHA-256 and SQLite integrity check.

| Bag | First message | Writing mark | Stop request to finish | Configuration |
|---|---:|---:|---:|---|
| rec_20261209_104834 | 22.61 s | 23.62 s | 17.74 s | Flight #11 baseline |
| rec_20261209_105135 | 3.52 s | 4.01 s | 1.58 s | Updated recorder only |
| rec_20261209_105613 | 3.66 s | 4.31 s | 1.39 s | Updated stack |

The third bag had 14,264 IMU messages, 347 scans and 565 visual odometry messages.
OpenVINS held a stationary zero-velocity update and published 0 poseimu messages.
This does not verify tracking in motion. In 61 samples at 1 Hz the Nano averaged 346% of
400% CPU and peaked at 1,159 MB RAM. The camera overrun counter rose from 18 to 65
in the 13 reporting intervals around that run. The handoff target was 0 new overruns,
at least 14.5 Hz, under 260% CPU and under 2,400 MB RAM.

## Offline and native checks

- `bash real/jetson/sync.sh --check` validated 5 root files, 56 scripts and 3 GPU Python files.
- `python3 scripts/mission_test.py` passed 12 checks and 20 scenario runs with 0 contacts.
  `python3 scripts/rth_checks.py`, `scripts/rth_test.py` and `scripts/rth_score.py` passed
  42 scenario runs, including deliberate holds and cancellations. Minimum swept gap was 0.854 m.
- Additional 20 Hz kinematic probes used 1.2 m/s head-on and 1.5 m/s crossing targets.
  Minimum centre separations were 1.16 m and 1.28 m for missions, 1.48 m and 1.62 m for RTH.
  The 2.05 m corridor and 1.80 m dead end produced mission abort and RTH hold.
  In the 2.20 m and 2.34 m probes the mission finished and RTH held 0.12 m from the goal.
  Static edges during 2 yaw sweeps produced 0 dynamic tracks.
- `real/jetson/rl_shadow.py --bench -n 500 --policy rl/general_nav_v6_gru_policy.npz`
  measured 0.126 ms median inference on the laptop. The offline `scripts/rl_px4_sitl_bench.py`
  run with that policy passed 6 of 6 shielded cases. No v7 training or deployment.
- `make -C real/jetson/gpu cpu` exported 24 drone symbols on the laptop. On the Nano,
  `make -C gpu CUDA_ARCH=sm_53 all` in f12_staging built both backends before the clock correction.
  On 13 timed 640 × 480 synthetic stereo pairs after 2 warmups, the CPU median was 13.81 ms
  and CUDA 6.33 ms. CUDA remains in staging.
- `real/loopclose/scan_loc.py merge` combined rec_20261219_124008, rec_20261219_124210,
  rec_20261219_124500, rec_20261209_103727, rec_20261209_103835 and rec_20261209_104202.
  The candidate hall_merged_20261220.npz has 762 × 664 cells, 4,892 occupied.
  It remains in f12_staging pending independent validation.

## Final clock-corrected check

The laptop and Nano clocks agreed to 0.1 s. All 64 files checked from the runtime manifest
matched by SHA-256. The final ground bag `rec_20261220_084806` received its first message
after 3.65 s, showed writing at 4.47 s and closed about 1.8 s after stop.
The USB copy passed SQLite integrity and SHA-256 checks. All 10 discovered topics contained
messages. There were 14,314 IMU samples, 350 scans and 576 visual odometry messages to the
FC at 10.0 Hz. The first of 350 OpenVINS poses arrived 35.39 s after start.
All 112 FC status messages showed disarmed with preflight checks failing.

The 61 CPU samples averaged 355% of 400%, with 1,194 MB peak RAM. Exposure messages averaged
13.90 Hz. The camera overrun count went from 5 to 77 across the 13 reports around the test.
These results miss the CPU and camera targets. Keep the drone grounded while investigating.
The laptop folder contains camera_final.txt, tegrastats_final.txt and final.txt.

`python3 real/laptop/preflight.py` at 15:49 local time reported 6 failures and 2 warnings.
Battery voltage and RC channels were absent, 0 of 4 ESCs were online, and the previous
motor test flagged M1 and M2. The FC reported Auto mode. A fresh props-off check of the
powered system and a successful motor test are still needed. No motor test ran today.
PX4 reported no active logger. Readback confirmed SDLOG_MODE 1 and SDLOG_BOOT_BAT 1,
which skips the boot log on USB power. No new airborne ULog was collected.

## Test accounting

The main-folder run of `python3 -m pytest real/laptop/ rl/tests/ -q -rs` with the project
ROS environment, offscreen Qt, MAVLink 2 and rl/.torch passed 878 tests. The remaining
test lacked the companion CSVs for vio_px4_fix12_3a_clean.ulg. After copying the matching
vio_px4_fix12_3a_clean_sup directory from the worktree, all 23 tests in
test_supervisor_score_realism.py passed, including that case. No scoring limits changed.

## Camera CUDA and CPU load

All runs used a 60 s limit on the disarmed USB bench with alternating IR and depth,
10 telemetry topics and no image recording. The folders are under data_bench/flight_sessions/.
CPU is the mean of 1 s tegrastats samples across 4 cores. The overrun column is the
increase in the camera worker counter around each run.

| Folder | Recording | Configuration | CPU of 400% | Exposure Hz | Overruns |
|---|---|---|---:|---:|---:|
| 20261220_153314 | rec_20261220_084806 | CPU | 354.5% | 13.90 | 72 |
| 20261220_155504_cuda | rec_20261220_085506 | Initial CUDA | 348.3% | 14.08 | 60 |
| 20261220_155936_cuda | rec_20261220_085938 | Optimised CUDA and 460.8 MHz floor | 331.4% | 14.93 | 1 |
| 20261220_160335_cuda | rec_20261220_090336 | Plus camera nice −3, lighter host checks and updated belly flow | 289.4% | 15.00 | 0 |
| 20261220_160801_cuda | rec_20261220_090802 | Repeat of the row above | 304.5% | 15.00 | 0 |

The repeat bag passed the SQLite integrity check: 14,512 IMU samples, 354 scans, 585 visual odometry
messages to the FC at 10.00 Hz. The drop counter stayed at 4. The CPU gap between the last 2 rows is mostly
OpenVINS and scatter: the first bag holds only 140 poses, the repeat 878. Take 290-305% as the load while
recording. Without recording it was 278.8%. Neither meets the 260% target.

The 314 regression tests run after the camera change all passed (laptop).

## Where the remaining CPU goes

Profiled on the Nano in a container without network, replaying rec_20261220_090802 with 8 saved IR and depth
frames, `cProfile` on CPU time. The profiler roughly doubles the cost, so only the shares count.

- In `vio_view.py` and `offboard_node.py` about 58% of the time is rclpy's executor waiting for and collecting
  events, 45% in `obstacle_px4.py`, 20% in `pos_supervisor.py`.
- Writing the state JSON takes about 26% of `offboard_node.py`, 15% of `pos_supervisor.py` and 12% of
  `obstacle_px4.py`.
- `vio_view.py` wakes for every camera frame and pose even with no viewer. No fix was made.

Profiling next to live VIO raised the camera counters to 30 overruns and 86 drops. They did not rise in the
checks after it ended. The scripts are in `~/drone_ws/f12_staging/prof` on the Nano.

## Pre-flight at 16:15

`preflight.py` reported 6 failures and 2 warnings on USB power: battery, RC, ESCs, the FC health and pre-arm
lines that follow from them, and the motor test of 2026-12-16. The Nano side passed, apart from the load average (9.8),
read just after profiling. The GPU minimum clock after a reboot is still unchecked.
