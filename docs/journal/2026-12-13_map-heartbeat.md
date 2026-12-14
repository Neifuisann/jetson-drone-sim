# 2026-12-13: first-map heartbeat, cloud microbenchmark

A tiny warmup reduced the typical peak gap on the OpenCV path. A fresh
process made the map available later and did not eliminate the larger outliers.
None of the 96 trials reproduced the [0.803–1.816 s flight gaps](2026-12-13_flight-log-review.md#1-supervisor-timing).
This is a scheduling comparison, not evidence that a particular operation
blocked flight output. Keep the live settings unchanged on this evidence.

## Reproduction

Base `ce524e59`, shared x86-64 cloud host, Python 3.12.16, NumPy 2.3.5,
opencv-python-headless 4.12.0.88 and SciPy 1.17.0. From the repository root
with the [two public recordings](../cloud-data.md) extracted:

```bash
python3 -m unittest real.laptop.test_map_heartbeat
for backend in opencv numpy scipy; do
    python3 real/laptop/bench_map_heartbeat.py \
        data_bench/flight_20261212_1831/vio_px4/selfmap_20261212_113203.npz \
        data_bench/flight_20261212_2000/vio_px4/selfmap_20261212_130053.npz \
        --backend "$backend" --repeat 4 --tick-ms 5 > "heartbeat-$backend.csv"
done
```

The [runner](../../real/laptop/bench_map_heartbeat.py) uses a fresh interpreter
for every trial. NumPy and `scan_loc` are already imported; filesystem caches
are not flushed. The OpenBLAS, OMP and MKL thread limits are 1. The runner
hides SciPy for the OpenCV path and both for NumPy. NumPy `imports` does
nothing and is a repeatability check. Each mode occupies each position in the
four-run order once per map. The main thread wakes on 5 ms absolute deadlines,
counting skipped periods instead of running catch-up callbacks.

The work is `SelfMap.build`, compressed NPZ save to temporary storage, then
the ICP wall index. `cold` uses the normal lazy backend in a thread;
`imports` imports that backend before starting the timer; `tiny` builds a
four-point grid before starting it. `spawn` creates a fresh process, sends the
inputs, builds, saves, indexes and sends the full indexed map back to the worker
thread. Ready time includes worker launch, transfer and shutdown but excludes
prewarm and correctness checks. It is not a ROS publish timestamp.

## Results

[All 96 trials](2026-12-13_map-heartbeat.csv). Each row below pools four trials
on each of the two maps. Gap is the median of the eight **largest per-trial**
heartbeat intervals, not the median interval. Worst is the largest single
interval. Startup work and ready time are separate medians, all in ms.

| Backend | Mode | Gap | Worst | Prewarm | Ready |
|---|---|---:|---:|---:|---:|
| OpenCV | cold | 13.92 | 25.01 | 0.00 | 146.82 |
| OpenCV | imports | 6.94 | 11.64 | 37.61 | 146.16 |
| OpenCV | tiny | 6.48 | 18.92 | 20.18 | 140.82 |
| OpenCV | spawn | 9.94 | 55.23 | 0.00 | 415.45 |
| NumPy | cold | 7.64 | 68.63 | 0.00 | 464.83 |
| NumPy | imports | 7.82 | 36.02 | 0.00 | 484.64 |
| NumPy | tiny | 6.73 | 69.81 | 18.75 | 464.47 |
| NumPy | spawn | 9.59 | 80.55 | 0.00 | 736.35 |
| SciPy | cold | 38.98 | 90.56 | 0.00 | 536.19 |
| SciPy | imports | 7.11 | 9.62 | 231.19 | 177.87 |
| SciPy | tiny | 7.10 | 21.34 | 243.28 | 196.85 |
| SciPy | spawn | 22.26 | 106.54 | 0.00 | 857.06 |

For OpenCV the median spawn launch took 169.82 ms and return plus shutdown
53.67 ms. A persistent worker was not measured. Longer builds also expose
more ticks to host noise. Small samples and shared CPU load limit conclusions
about tail latency or whether import-only is better than the tiny build.

## Equality and limits

These fixtures reproduce the **grid**, not the original scan traffic. They
retain singleton cell means and generate two points per occupied cell, moving
one pair symmetrically if needed to restore a lower bound. The 18:31 map uses
3,306 points, 427 × 455 cells and 1,015 occupied cells. The 20:00 map uses
1,259 points, 377 × 492 cells and 449 occupied cells. All trials reproduce
each archive's origin, resolution, occupancy and cell means exactly. OpenCV
also reproduced all remaining saved grid fields (nearest indices, distances,
normals and linear mask) in all 32 trials. The other two backends did not.
For each fixed map/backend, all 16 hashes matched across modes, including the
poses, range and both in-memory wall tables.

The Nano's CPU, Python 3.6, OpenCV 4.5, storage, VIO load and ROS scheduling
are not represented. A 5 ms Python wakeup is not a 10 Hz EV callback, and
a timely wakeup does not guarantee that a publish completed.

## What to measure next

Review a new trace from the diagnostic sidecar in the watchdog/diagnostics
change. The reviewer separates callback cadence, callback work, local
publish returns, and callbacks that ran but did not publish:

```bash
python3 real/laptop/review_map_timing.py path/to/pos_timing_YYYYMMDD_HHMMSS.csv
python3 real/laptop/review_map_timing.py path/to/pos_timing_YYYYMMDD_HHMMSS.csv --json
```

To evaluate prewarming on the Jetson, first look for repeated callback-start
gaps spanning the first build, with publications before and after the build
and without comparable gaps elsewhere. A gap made up of regular callbacks
with skipped or velocity-only outputs is not evidence of timer starvation.
Cross-check local publish gaps against FC receipt separately.

The separate handoff study is also executable without hardware:

```bash
python3 real/laptop/handoff_study.py > handoffs.csv
```

It uses initial residuals from five recorded transitions followed by synthetic
continuations. The worst first step was 14.25 cm with the current method,
0 cm with carry, and 4.39 cm with rate bounding. Median settling time
against the capped target rose from 1.1 s to 1.5 s or 1.4 s, respectively.
All three converged to the deliberately false persistent fix; smoothness
alone cannot validate a position source. No flight default changed.
