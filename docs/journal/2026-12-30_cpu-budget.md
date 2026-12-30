# Same accuracy for less CPU (2026-12-30)

Goal: cut the computing on the Jetson Nano and keep at least 80 % of the accuracy. Everything here was measured on the laptop: the Jetson was
off. **Not on the Jetson, not flown.** What changed and how to go back: [jetson.md](../jetson.md) "Cheaper data path".

## Where the Nano's CPU goes

Measured on the Nano on 2026-12-20, % of one core (it has 400 %): `rs_ir_pub` 38, OpenVINS 25-36, `belly_flow` 31, `pos_supervisor` 28-31, `obstacle_px4`
27-28, bag recorder 23, belly camera pipeline 16.5, MicroXRCEAgent 12-13, `vio_view` 7-13, `offboard_node` 9.5, `px4_imu_to_ros` 8.5, lidar driver 7.7, `ir_tap` 5.7,
`bench_ctl` 2.8. Total 279-329 %.

Three things stand out: rclpy's executor costs 1.6-1.8 ms per wake-up there, 640x480 pictures are copied to readers that use every 2nd or
4th pixel, and the C++ versions of the hot NumPy loops lie in the repo but `sync.sh` never built them.

## The four Python nodes

`cpu_bench.py`, a made-up flight at real speed, 60 s x 3 runs, median, % of a laptop core. Accel library off (NumPy) as on the Nano today.

| | `pos_supervisor` | `obstacle_px4` | `offboard_node` | `vio_view` | Sum |
|---|---|---|---|---|---|
| Before | 14.55 | 6.35 | 1.27 | 0.93 | 23.10 |
| Plain timers instead of the executor (`LeanLoop`) | 12.97 | 5.00 | 0.62 | 0.67 | 19.25 (-17 %) |
| and small pictures | 12.50 | 4.02 | 0.60 | 0.52 | 17.63 (-24 %) |

With the C++ kernels as well (the first two nodes only, 60 s x 2): `pos_supervisor` 12.42 -> 5.36, `obstacle_px4` 3.98 -> 3.29. The two together: 20.90 -> 8.65 % (-59 %).
On the laptop the executor is cheap compared with NumPy; on the Nano its share was measured larger (45 % of `obstacle_px4`, 58 % of `vio_view` and `offboard_node`).

## C++ kernels

`gpu/selftest.py` runs each kernel and its NumPy version on the same made-up input. Laptop, ms per call:

| Kernel | NumPy | C++ | Largest difference |
|---|---|---|---|
| Scan matching (ICP) | 0.52 | 0.04 | 6e-17 |
| Corner strength, belly | 0.24 | 0.03 | 1.4e-9 |
| Patch correlation, belly | 0.20 | 0.03 | 0 |
| Depth to obstacle bins | 0.70 | 0.34 | 0 |
| Depth to lidar slice | 0.86 | 0.23 | 2.4e-7 |
| Glare mask on depth | 0.33 | 0.26 | 0.02 % of the pixels |
| Glare mask, belly | 0.44 | 0.42 | 0.03 % of the pixels |

They build with GCC 13 and GCC 9. The Nano has GCC 7: not tried. If the build or the self-test fails there, `build_native.sh` removes the library, the nodes use NumPy and `sync.sh` prints a warning.

## OpenVINS on 320x240 pictures

OpenVINS halved the 640x480 pictures itself (`downsample_cameras: true`). Halved in the camera node instead, with halved intrinsics: `rec_20261204_131232`, 8277 frames, difference 0.0 in
every output column except the time.

**Cheaper settings were tried and rejected.** Three flights of 2026-12-23, 9 start times each, and two walks with 4 start times each:

| Setting | CPU, s per s | Error over 5 s | Runs that diverged | Start-to-end error, fast walk |
|---|---|---|---|---|
| 200 points (as flown) | 0.0596 | 0.16-0.48 m | 1 of 27 | 7-10 m |
| 170 points | 0.0512 | 0.16-0.42 m | 2 of 27 | not run |
| 150 points | 0.0489 | 0.16-0.43 m | 2 of 27 | **83-619 m** |
| 130 points | 0.0452 | 0.16-0.54 m | 2 of 27 | not run |

150 points save 14-23 % and look the same in calm flight, but VIO ran away in all 4 starts of the fast walk. Settings unchanged. 15 instead of 25 SLAM features and 6 instead of 8 clones save 6-8 %: not worth
the risk, tested on the three flights only (3 start times).
On the same flights one start (`rec_20261223_115303`, 6 s in) diverges with the flown settings too.

**Tone mapping after halving was tried and rejected.** `rs_ir_pub.py` tone-maps 640x480 and then halves. The other way round costs 0.63 instead of 2.09 ms a pair (laptop, no CUDA), but on the fast
walk VIO ran away in 6 of 6 starts (47-395 m start to end, instead of 6-10 m). On the slow walk 0.32-0.72 m instead of 0.18-0.60 m.

## Belly tracker at half size

`belly_bench.py`, flight log142, C++ library off:

| | ms per frame, p50 / p90 | Slope against the EKF | Error against the EKF, p50 / p95 |
|---|---|---|---|
| 640x360 (as flown) | 2.41 / 6.37 | 1.000 | 0.046 / 0.122 m/s |
| Corners at half size, tracking at full size | 2.12 / 3.00 | 0.997 | 0.046 / 0.126 m/s |
| `AutoTracker` (now the default) | 1.58 / 2.59 | 0.999 | 0.048 / 0.125 m/s |

Half size alone was wrong on a bare floor at night (`belly_20261212_200535_0001`: speed read 7 % low). So `AutoTracker` goes to full size when a frame has few inliers and tries half size
again after 3 s, later up to 24 s. Ten other videos: 3-5 ms -> 1.6-2.75 ms a frame, speed within 0.97-1.035 of the full-size tracker where the drone moves, tracked frames within 1.6 points.

## Recorder

`/fmu_imu` was 31,041 of 63,376 messages (49 %) in a flight bag without pictures. Only the picture tools read it, so it is recorded only with pictures now.
`vehicle_odometry` (99 a second) is the next largest; the replay tool needs it.

`ir_tap.py` on plain timers instead of the executor: 2.8 and 2.7 % of a laptop core instead of 2.5 and 2.6 %. No gain, not changed.

## Accuracy of the position, old against new

`replay_batch.py`: 8 flown bags through `pos_supervisor.py` of before and of now (with the C++ library), each 3 times, three of them 7 or 8 times. Medians, in m, against the lidar reference track.

| Bag | Runs each | p50 old / new | p95 old / new | Error at home old / new |
|---|---|---|---|---|
| `rec_20261219_124210` | 3 | 0.23 / 0.23 | 0.68 / 0.68 | 0.18 / 0.22 |
| `rec_20261220_091929` | 3 | 0.36 / 0.42 | 0.67 / 0.67 | 1.99 / 1.63 |
| `rec_20261221_123258` | 8 | 0.55 / 0.53 | 1.06 / 1.03 | 0.78 / 0.79 |
| `rec_20261223_115117` | 3 | 2.14 / 0.72 | 2.84 / 2.61 | 2.74 / 2.47 |
| `rec_20261223_115303` | 3 | 0.51 / 0.42 | 0.88 / 1.12 | 0.68 / 0.67 |
| `rec_20261223_115450` | 3 | 0.48 / 0.40 | 1.09 / 0.90 | 0.33 / 0.20 |
| `rec_20261224_113406` (damaged lidar data) | 7 | 0.04 / 0.04 | 2.00 / 2.07 | 1.90 / 2.03 |
| `rec_20261224_124140` | 7 | 1.22 / 1.39 | 2.64 / 2.64 | 1.18 / 1.35 |
| **Mean of the 8** | | 0.69 / 0.52 | **1.48 / 1.47** | 1.22 / 1.17 |

- The gain in the p50 mean is luck: it comes from `rec_20261223_115117`, where single runs of the same code give 0.53 to 2.25 m.
- `rec_20261224_124140` is 14 % worse at p50 and at home, **because the lock falls on another scan, not because the C++ results are worse**. The map search takes
  0.1 s instead of 0.4 s, so the first fix uses an earlier scan. The offset between map and EKF is set once, at that moment: (0.99, 0.22) m and 179.7 deg in all 8 runs with NumPy, (1.00, -0.05) m and
  -179.4 deg in 7 of 8 with C++, 0.27 m and 0.9 deg apart. Both stay as they are to the landing. Against the map itself the two are equal: p50 0.45 m old, 0.41 m new.
  So one lock is only as good as its scan, about 0.3 m here. Averaging the first fixes would help both versions; not tried.
- `rec_20261224_113406`: the map lock is a matter of luck there (old 4 of 7 runs, new 3 of 7).
- `rec_20261221_123258` looked worse after 3 runs (0.44 -> 0.56 m). With 5 more runs each it is gone.
- `maplock_sim.py`, 45 passes: the lock holds the right place, no place, a wrong place for 5645 / 1958 / 71 keyframes with old code, new code, NumPy and C++ alike.

PX4 SITL (v1.17, `indoor`, mission by the real `offboard_node.py` with `--obstacles --belly-sim`, then RTH), 2 of 2 flown: landed 0.07 and 0.23 m from the take-off point (truth), after 23 and 29 m.

## What is not proven

- No CPU number from the Nano yet. Estimate: 309 -> about 245 %, from the Nano's own table of 2026-12-20 times the savings measured on the laptop (`pos_supervisor` 31 -> 12, `obstacle_px4` 27 -> 14,
  `belly_flow` 31 -> 20, recorder 23 -> 12, `vio_view` 13 -> 7, `offboard_node` 10 -> 5). The camera node and OpenVINS save something too, not counted. An earlier guess of 190 % was too kind.
- The bags hold no depth pictures, so the replays do not cover the small depth topic. The obstacle bins and the lidar slice from it are equal in `test_lean_pipeline.py` (6 real pictures of a desk, 3 made-up).
- PX4 SITL runs the nodes with `--sim`, which keeps the executor: it does not cover `LeanLoop`. The replays and `cpu_bench.py` do.
