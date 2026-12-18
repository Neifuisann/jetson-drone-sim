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

## Detailed reports

The following sections retain the measurements, how the recordings were cross-checked, and which conclusions still need validation. Flight numbers are PX4 log numbers; the [bench index][release] links the associated recordings. The [raw flight-controller archive][fclog] provides the PX4 ULogs and the [session archive][sessions] provides the console records. The evening ROS bags are grouped into [flight 145][flight145] and [flights 146–148][flight146].

### Supervisor timing and clock alignment

**Cross-check.** Flight 142's first map build was reported at 1.6 s in the [Jetson log][jetson]. The corresponding PX4 external-vision (EV) output gap was 0.802767 s. For flight 145, the reported build was 1.8 s, the gap between stamped Jetson EV samples was 1.202358 s, and the bag receipt gap was 1.209173 s. For flight 146, the equivalents were 2.3 s, 1.815481 s and 1.818201 s. Jetson and PX4 measurements of the two gaps differed by about 18 and 21 microseconds, respectively. This agreement concerns the duration of the same missing-output interval, not absolute alignment of capture clocks.

**What kept running.** Inside those receipt gaps, the flight 145 bag recorded 18 raw OpenVINS poses, seven lidar scans and ten obstacle messages; flight 146 recorded 22 poses, 11 scans and 19 obstacle messages. Flight 146 also had optical-flow updates and ran 179 PX4 estimation cycles without EV. Flights 147–148 reused the map and had no comparable interruption in the equivalent window. In both bags the last scan captured in the saved map can be identified by its exact header stamp. Its receipt was about 63 ms (145) and 47 ms (146) after the preceding EV receipt, before the next normal EV tick was due. Console obstacle status advanced while supervisor status froze. Flight 146 was nearly stationary during the gap.

**PX4 cross-check.** The maximum airborne gaps in any EV packet were 6.31, 1.82, 0.32 and 1.30 s in flights 145 through 148. Flight 145's longer gap is separate from the map-build interval. These four flights recorded 13, two, two and three XY reset events; all 20 aligned within about 41 ms of the start or restart of EV position or yaw fusion. Of 5,944 matched aid samples with finite XY, none recorded rejection; the 575 rejection flags in the matched set were on velocity-only samples without finite XY. An absent measurement and a rejected measurement are different failure modes. Flight 146 recorded a vision reset about 229 ms after output resumed and the next observed XY reset counter change at about 255 ms, with an 8.1 cm correction. All 7,094 inspected EV messages in flights 145–148 had identical `timestamp` and `timestamp_sample`. The ULogs have no raw camera or lidar headers and no `timesync_status` samples, so they cannot establish acquisition age or sensor clock offset.

**Open question.** EV resumed before the reported map-build duration elapsed. The [duration marker][builder] also precedes later save and table construction, making those later phases and ICP less likely explanations for the onset of the gap. The evidence supports testing cold startup/import costs, compute contention and scheduling in the supervisor; it does not establish which one caused the stall. Time callback entry and exit separately from processing duration, and compare cold, prewarmed and isolated builds. A zero feature count after a pause might be stale cache data rather than loss of visual tracking.

### Compute load and watchdog lifecycle

**Disarmed baseline.** The [published CPU profile][cpu] recorded about 290% total across four cores; the IR publisher used about 82% of one core and OpenVINS 35%. This measures the disarmed setup, not how the workload was distributed in flight. Median airborne PX4 CPU was 59–60%; ULogs showed no dropouts or broad timing interruption during EV gaps. Brief load spikes are still possible.

**Frame handling.** In 104 airborne reporting windows in the [afternoon Jetson recording][jetson], 320 of 7,734 queued clean IR frames were overwritten before consumption (4.14%). Camera counters registered zero drops and stalls in those windows. OpenVINS processing took 27.4 ms at the median and 69.8 ms at p95; 37.2% of measured frames took longer than the 33.3 ms budget of 30 Hz. Afternoon processing-time measurements do not establish which process consumed the most CPU or GPU during the evening flight gaps.

**Evening throughput.** The four evening recordings yielded roughly 11.3–12.9 distinct OpenVINS poses/s. The exposure stream delivered 11.6–12.9 updates/s. Pose-stamp-to-bag receipt was 152–204 ms at the median and 285–343 ms at p95 across the evening recordings; that interval is not an end-to-end latency measurement at PX4. Flight 145's separate 6.31 s EV gap still had 58 OpenVINS poses, with a median recorded age of about 326 ms. A separate 5.4 s pose interruption in flight 145 occurred while exposure, IMU and scan streams continued. Age and supervisor acceptance need to be broken out from the camera and pose rates.

**Restart sequence.** In `vio_live.log` around lines 7784–7827 and 29431–29463, the old OpenVINS PIDs 205 and 2733 exited after interrupts; replacement PIDs 2703 and 9747 were then reported killed, followed by another startup. The first incident occurred in flight and the second on the ground. The [watchdog][watchdog] sends an interrupt by process name and escalates to a name-wide kill after three seconds. The [launcher][launcher] can respawn after one second. This fits a delayed escalation catching a replacement, but the log does not identify who killed each PID. Verify against a disposable process lifecycle and record which PID sent and received each signal. Keep restart ownership and elapsed-time watchdog thresholds separate from camera tuning.

**30 Hz evidence gap.** The [documented clean-stream bench path][bench] provides a disarmed clean-30 run with profiling and a USB-speed guard. The examined captures do not include a matched native 30 Hz hardware result or airborne per-process resource telemetry. Compare consumed clean frames, overwrite count, processing-time tails and pose age at matched conditions before changing the current alternation.

### Imaging and independent fix availability

| Episode | Continued upstream evidence | Output-side result |
| --- | --- | --- |
| Flight 140 | 356 OpenVINS poses | No PX4 EV packet for 25.50 s; the yaw-study label “VIO max gap” refers to the PX4 EV stream here |
| Flight 142 | OpenVINS restarted after the watchdog event | External initialization resumed after about 4.76 s; accepted VIO resumed after about 12.13 s |
| Flight 145, longest finite-XY outage | More than 320 OpenVINS poses and 326 exposure updates | No finite XY for 25.99 s; 208 of 209 supervisor rows reported no source, associated with feature checks or recovery hysteresis |
| Flight 146, first-map-build gap | 22 poses and 22 exposure updates | Roughly 1.82 s interruption, with only one nearby supervisor row in the gap analysis |
| Flight 148, one XY outage | 31 poses and 32 exposure updates; exposure spacing did not exceed 67 ms | No position output for 2.08 s despite the active image pipeline |

Feature/hysteresis rows were more frequent above 15 degrees/s absolute body-z rate: 76.9% versus 27.3% in flight 145; 84.2% versus 14.3% in 146; 56.0% versus 4.2% in 147; and 53.7% versus 10.6% in 148. Lidar covered 13/313 such fast-turn rows in 145 and 0/94 in each of 147 and 148. During fast turns, lidar supplied position on 123 of 144 low-feature or hysteresis ticks in flight 146. None of those 144 ticks had no source. In flights 147–148, lidar covered none of 188 comparable ticks: 70 had no source, 117 used holdover and one used the landing latch. Holdover is not a new independent position measurement. This comparison is more informative than counting images or pose messages alone. The bags have exposure updates and derived streams, but do not contain raw stereo frames or a controlled A/B recording of emitter configurations.

### Localization recovery and output continuity

**Map reuse and relock.** The same map went from 583 accepted matches in 661 attempts on flight 146 to zero in 517 attempts on flight 147 and zero in 284 on flight 148. Scan point counts were similar across the runs. Of 113 consecutive relock candidate pairs, 53 missed the 1.5 s window, 48 within the window disagreed by at least 0.15 m or 2.5 degrees, and the 12 that passed both conditions had two to eight intervening rejected or low-rank scans. Increasing the time allowance alone does not address disagreement or interrupted sequences. Compare the hinted-relock and age/hold changes with the original logic by replaying the complete ordered scans, including rejected candidates.

Flight 145 accepted 395 of 1,441 airborne lidar results. The estimated XY displacement over the two seconds after PX4 ground contact was 0.982, 0.559, 0.018 and 0.363 m for flights 145–148, respectively. These are estimator outputs, not surveyed motion.

**Source-switch steps.** Five adjacent airborne VIO-to-lidar switches changed the EV position relative to PX4's estimate by over 5 cm; three were in the 12–14 cm range. The [handoff projection][handoff] reproduced these five steps to within 0.12 mm. The handoff uses a zero elapsed-time path that bypasses the usual slew behavior. No same-time PX4 position reset was found at those switches. Treat this as output continuity evidence, not a measure of aircraft motion.

**Landing transition.** At the land-to-VIO transition after disarm in flight 146, the published position moved 34.95 cm in 104 ms while PX4's estimate moved about 4 mm. The [innovation cap][cap] changed from 0.60 m to 0.25 m. The change appears in the EV messages themselves, not as a PX4 reset. Use the recorded transition as a continuity regression case and separate disarm behavior from the accuracy of landing.

**Matching quality.** The recovery review matched 5,897 of 5,912 airborne EV poses to companion traces. Per-flight p95 residuals in the matching timestamps were 1.9–10.6 ms. This is a packet association check, not physical position accuracy or proof that sensor acquisition clocks were synchronized.

### Shadow fusion replay and outage sensitivity

**Reproduction.** Seven of seven unit tests passed. The review independently regenerated 613 lidar scan fixes, 609 of them full-rank, and used 6,887 original flight-controller samples from the [simulation archive][sim]. All four [published replay scenarios][fusion] reproduced. In the published 40–60 s lidar-outage scenario, whole-run p95 changed from 0.438 m to 0.373 m; with both sensors available it changed from 0.381 m to 0.378 m. When both inputs were removed, shadow was unavailable for 18.2 s versus 17.4 s for the supervisor. Error scores exclude ticks where either side lacked an estimate. The bundled drift CSV is not the identical locate stream used in this run; regenerate the scan matches for a comparison against these results.

**Sensitivity to outage placement.** Ten overlapping 20 s lidar outages were injected on the same recorded route, starting at 10, 20, through 100 s, with 300 ms arrival delay accounted for. Whole-run p95 improved in seven windows, with a median paired improvement of 3.6 mm and a range from about 10 cm better to 1.6 cm worse. Restricting the score to the outage windows, the median improvement was 3.5 cm and the worst regression was 6.3 cm. Overlapping windows on one route are not independent flights and cannot establish a general improvement.

**Limits.** The [replay code][replay] holds yaw and flight-controller motion fixed and removes inputs after matching. It does not test closed-loop motion or whether map relock succeeds on a real outage, and it supplies no field ground truth or readiness evidence. Retain the shadow stream for comparison only.

### Operator telemetry and readiness

**Touchdown metric.** Matching the [console freeze logic][console] to bag poses and PX4 ground-contact messages produced the following results. Both distances are estimator-derived, not independently measured landing errors.

| Flight | Age of frozen pose at PX4 contact | Displayed home distance | PX4-estimated distance at contact |
| --- | ---: | ---: | ---: |
| 146 | 2.143 s | 1.279 m | 0.733 m |
| 147 | 1.294 s | 0.351 m | 0.206 m |
| 148 | 0.960 s | 0.239 m | 0.518 m |

The console freezes its previous value under the Land/range check below 0.30 m. Distinguish near-ground, contact, landed and disarm events and report the age of the pose used for each metric. During late intervals in flights 145 and 148, derived belly tracks moved 0.008 m and 0.004 m, respectively, while PX4's estimates moved 0.926 m and 0.440 m. This is consistent with estimator drift near or after contact, but does not establish actual position or landing error.

**Obstacle evidence.** The flight 145 reading at about 155 degrees came from a single 0.163 m beam in raw scan 1380. Adjacent beams and the next eight scans contained no matching return. The [held-output logic][hold] emitted the reading eight times over 0.677 s; the roughly 1 Hz console log did not show the event. Eight emissions are not eight independent detections. Log whether a return is fresh or held and how many raw observations back it. Keep conservative obstacle handling; this capture alone does not establish a real obstacle, noise, or contact.

**Health display.** Of 634 airborne console snapshots, 71 used holdover. Every holdover snapshot showed quality 55 and zero lag, while 66 underlying raw VIO quality readings were below 50. Separate propagated estimates from independent fixes and expose the age of the last independent measurement. The [return-to-home journal][rth] records 15 kinematic landings and three blocked-path holds, but no PX4 or hardware return-to-home runs. The reviewed ULogs show no Offboard operation. Count safe aborts separately from successful landings, and do not infer surface clearance from completion of a landing sequence. The evening release does not provide surveyed ground truth or raw forward depth or stereo imagery, so the logs cannot validate a physical landing-accuracy claim or certify flight readiness.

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
[fclog]: https://github.com/Neifuisann/jetson-drone-sim/releases/download/data-bench/data_bench__fclog.tar.zst
[sessions]: https://github.com/Neifuisann/jetson-drone-sim/releases/download/data-bench/data_bench__flight_sessions.tar.zst
[bench]: https://github.com/Neifuisann/jetson-drone-sim/blob/e1daf7c3a221746a1a65c57b3e9253c19d0685f8/docs/jetson.md#L206-L218
[cap]: https://github.com/Neifuisann/jetson-drone-sim/blob/8739afff03fce64a8e2abce65ade6a36088b7680/real/jetson/pos_supervisor.py#L1611-L1619
[sim]: https://github.com/Neifuisann/jetson-drone-sim/releases/download/data-bench/data_bench__sim_lidar.tar.zst
[replay]: https://github.com/Neifuisann/jetson-drone-sim/blob/e1daf7c3a221746a1a65c57b3e9253c19d0685f8/real/laptop/xy_replay.py#L43-L108
[hold]: https://github.com/Neifuisann/jetson-drone-sim/blob/8739afff03fce64a8e2abce65ade6a36088b7680/real/jetson/obstacle_px4.py#L208-L220
[cpu]: https://github.com/Neifuisann/jetson-drone-sim/blob/e1daf7c3a221746a1a65c57b3e9253c19d0685f8/docs/jetson.md#L177-L202
[rth]: https://github.com/Neifuisann/jetson-drone-sim/blob/8739afff03fce64a8e2abce65ade6a36088b7680/docs/journal/2026-12_rth.md#L85-L112
