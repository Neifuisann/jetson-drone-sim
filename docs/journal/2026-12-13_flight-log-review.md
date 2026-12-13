# December 12 flight-log review

This read-only review compares Jetson recordings, supervisor traces and PX4 ULogs from the public [data-bench release][release]. The six review tracks are below. Findings describe recorded estimator and sensor behavior, not surveyed vehicle position. No flight software or settings were changed.

## 1. Supervisor timing

| Flight | Reported first lidar map build | Gap in external-vision messages at the flight controller |
| --- | ---: | ---: |
| 142 | 1.6 s | 0.803 s |
| 145 | 1.8 s | 1.202 s |
| 146 | 2.3 s | 1.816 s |

The [flight 145][flight145] and [flight 146][flight146] bags contain 18 and 22 OpenVINS poses, respectively, inside those external-vision gaps. Lidar scans and obstacle messages also continued. The last scan saved in each first map arrived before the next expected output was missed. This points to a stall in the supervisor path, not a simultaneous loss of the upstream streams. The output resumed before the reported build interval ended; the evidence does not identify the blocking operation. Compare cold, prewarmed and isolated builds with timestamps around the supervisor tick and [build phases][builder]. Matching Jetson output to PX4 receipts verifies the message gap, not camera, lidar or flight-controller clock synchronization.

## 2. Compute and process lifecycle

In the [flight 142 Jetson log][jetson], 320 of 7,734 queued clean IR frames were overwritten in airborne reporting windows (4.14%), despite zero drops or stalls in the camera counters. OpenVINS processing took 27.4 ms at the median and 69.8 ms at p95. About 37% of samples exceeded a 30 Hz frame period. These are not per-process CPU measurements or a native 30 Hz hardware result.

The same log shows two watchdog resets followed by replacement processes being killed and started again, once while airborne. The [watchdog's delayed name-wide kill][watchdog] can overlap with the [launcher's earlier respawn][launcher]. The sequence supports, but does not prove, that the watchdog killed the replacement. Reproduce the lifecycle with a dummy process before changing flight behavior. Keep the current camera rate pending a disarmed benchmark.

## 3. Imaging and position availability

Flight 145's 25.99 s position outage still contained more than 320 OpenVINS poses. The supervisor primarily reported weak features or recovery hysteresis rather than loss of the camera stream. During fast turns, lidar covered 123 of 144 such supervisor ticks in flight 146 but none of 188 in flights 147–148. Count availability of independent position fixes, not just frame or pose rate. The evening bags provide exposure updates and pose messages, not raw stereo imagery or a controlled emitter comparison.

## 4. Localization recovery and handoffs

The same map yielded 583 accepted lidar fixes out of 661 attempts in flight 146, then 0/517 and 0/284 in flights 147 and 148. Among 113 consecutive relock candidate pairs, 53 missed the time window, 48 disagreed geometrically, and the other 12 had intervening rejected scans. A wider time window alone does not address the evidence; use the full recorded sequence for regression testing.

Five airborne VIO-to-lidar handoffs changed the published position relative to the flight controller's estimator by over 5 cm, three by about 12–14 cm, without simultaneous flight-controller position resets. After landing in flight 146, one transition moved the published position about 35 cm in 104 ms while the flight controller estimate moved 4 mm. These are output discontinuities, not measured physical movement; the [handoff code][handoff] provides a separate place to check for continuity.

## 5. Shadow fusion

The independent review reproduced the four [published replay scenarios][fusion] and passed 7/7 unit tests. Across ten overlapping lidar-outage windows on the same simulated route, whole-run p95 improved in seven, with a median gain of 3.6 mm. During outages, median p95 improved by 3.5 cm, but the worst window regressed by 6.3 cm. When both inputs were removed, shadow output was unavailable 0.8 s longer in the reproduced scenario. This fixed-trajectory replay is not closed-loop flight validation. Keep fusion in observation-only mode.

## 6. Readiness and operator telemetry

- **Touchdown:** The [console][console] froze the displayed position about 2.14, 1.29 and 0.96 s before PX4 ground contact in flights 146–148. Report near-ground and confirmed contact separately, with measurement timestamps. Neither estimate establishes physical landing accuracy.
- **Obstacle display:** Flight 145's 16 cm event came from one lidar beam, held in the merged output for 0.677 s. The next eight scans had no return in that bin. Distinguish fresh from held returns without weakening the conservative obstacle response; the logs do not establish whether it was noise or a real obstacle.
- **Tracking health:** All 71 airborne holdover snapshots displayed quality 55 and zero lag, while 66 had raw VIO quality below 50. Label holdover and show the age of the last independent fix.

## Recommended order

1. Instrument and isolate the first map build; verify that position output stays continuous.
2. Verify the watchdog can restart exactly one process without killing its replacement.
3. Replay relock and handoff failures and correct the operator status labels.
4. Keep the camera rate and fusion authority unchanged until controlled tests support a change.

[release]: https://github.com/Neifuisann/jetson-drone-sim/releases/tag/data-bench
[jetson]: https://github.com/Neifuisann/jetson-drone-sim/releases/download/data-bench/data_bench__flight_20261212_jetson.tar.zst
[flight145]: https://github.com/Neifuisann/jetson-drone-sim/releases/download/data-bench/data_bench__flight_20261212_1831.tar.zst
[flight146]: https://github.com/Neifuisann/jetson-drone-sim/releases/download/data-bench/data_bench__flight_20261212_2000.tar.zst
[fusion]: https://github.com/Neifuisann/jetson-drone-sim/blob/e1daf7c3a221746a1a65c57b3e9253c19d0685f8/docs/journal/2026-12_sensor-fusion.md#L1213-L1247
[builder]: https://github.com/Neifuisann/jetson-drone-sim/blob/e1daf7c3a221746a1a65c57b3e9253c19d0685f8/real/jetson/pos_supervisor.py#L214-L231
[watchdog]: https://github.com/Neifuisann/jetson-drone-sim/blob/e1daf7c3a221746a1a65c57b3e9253c19d0685f8/real/jetson/vio_view.py#L153-L170
[launcher]: https://github.com/Neifuisann/jetson-drone-sim/blob/e1daf7c3a221746a1a65c57b3e9253c19d0685f8/real/jetson/vio_bench.sh#L400-L417
[handoff]: https://github.com/Neifuisann/jetson-drone-sim/blob/8739afff03fce64a8e2abce65ade6a36088b7680/real/jetson/pos_supervisor.py#L1492-L1580
[console]: https://github.com/Neifuisann/jetson-drone-sim/blob/8739afff03fce64a8e2abce65ade6a36088b7680/real/laptop/flight_console.py#L1498-L1528
