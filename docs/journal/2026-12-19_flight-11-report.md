# Flight #11 report: RTH from the SC switch (2026-12-19, 20:29-20:35)

Three short flights (`sess260/log100-102`) to try return-to-home (RTH) from the transmitter, with the fixes made after
flight #10. What to do next is in the [handover](../handoff-2026-12-19.md).

## Result

- **RTH flew home and landed 2 times out of 3**, from 4.7 m and 8.3 m. The spin over home and the slow landing of
  flight #10 did not come back.
- **The third RTH (9.4 m out) did not move, because the drone had no position there.** The VIO had 0-4 features and the
  lidar cannot match that far from the take-off point. RTH held in place, as designed, until the pilot cancelled.
- **The main weakness is now the lidar map, not RTH.** No lidar scan gave a position more than 6 m from the take-off
  point, so beyond that the drone flies on VIO alone.

## The SC switch

SC went up five times. Times are laptop time.

| Time | Flight | Distance from home | What happened |
|---|---|---|---|
| 20:30:05 | 1 | 4.7 m | RTH started, landed, disarmed after 32 s |
| 20:32:23 | 2 | 10.1 m | Refused: no position (`vio_ok: q=55 src=holdover`) |
| 20:32:52 | 2 | 9.4 m | RTH started, turned in place, then held. SC to middle at 20:33:18 cancelled it to Position |
| 20:33:23 | 2 | 9.3 m | Refused: no position (`q=1 src=none`) |
| 20:34:53 | 3 | 8.3 m | RTH started, landed, disarmed after 35 s |

The console's RTH button was also refused, at 20:32:44, for the same reason. The pilot gets no sign of a refusal without
reading the laptop. Start, cancel and the return to dry-run at disarm all worked.

## The two RTHs that landed

| | RTH 1 | RTH 3 | Flight #10, for comparison |
|---|---|---|---|
| Turn to face the route | 9.0 s | 3.9 s | 1.2-10.2 s |
| Fly home | 13.5 s | 21.6 s | 12.8-40.6 s |
| Arrival to Auto.Land | 3.3 s | 3.0 s | 5.5 s in RTH 1; RTH 2-3 also held 9 s and 19 s |
| Heading change within 1 m of home | 9 deg | 5 deg | about 200 deg in RTH 2 |
| Nearest obstacle | 1.75 m | 1.13 m | 1.6 m or more |
| Distance from home at touchdown, drone's own estimate | 0.02 m | 0.02-0.06 m | 0.10-0.22 m |
| Same, lidar against the estimate just before landing | about 0.3 m | about 0.25 m | not measured |

The drone's own estimate cannot show its own drift, so the lidar row is the better guide to the real error. Nobody
measured the landing spot on the floor. In RTH 3 the estimate was about 0.5 m off until the lidar matched again
0.8 m from home and pulled it back.

## Why RTH 2 did not move

Times are seconds after SC went up at 20:32:52.

| Time | What happened |
|---|---|
| -17 to -1 s | No usable VIO (3-4 features). It recovered 0.8 s before the switch, so RTH was accepted |
| 2.1 s | RTH active. It began turning at 14 deg/s to face back along the route it had flown |
| 3.2 s | VIO lost its features again. The drone kept turning, 94 deg in all |
| 8.5 s | No position for 5 s, so RTH went to HOLDING |
| 26.8 s | Pilot moved SC to middle. VIO came back 5 s after that |

RTH resumes by itself once VIO has been good for 1.5 s, but that never happened during the 18 s hold. The turn probably
made the VIO worse, but did not cause the problem: VIO was already failing at that spot before RTH started.

Flying home by hand, the first lidar match put the estimate **0.83 m** off.

### The lidar only works near the take-off point

All in-flight scans from the three flights, by distance from the take-off point:

| Distance | Scans | Scans that gave a usable match | Median points per scan |
|---|---|---|---|
| 0-2 m | 397 | 97 % | 49 |
| 2-4 m | 172 | 33 % | 21 |
| 4-6 m | 210 | 10 % | 13 |
| 6-12 m | 907 | 0 % | 14-22 |

The map in use, `auto_map_20261216_085451.npz`, was recorded from within about 2 m of the take-off point. In the laptop's
copy of it, the nearest mapped wall is 6.7 m from where RTH 2 stopped. The Jetson's copy is newer and has more cells
(1834 against 1122), so its edge may be a little further out. Online extension added only 10 cells that evening. Scans
also have few points out there, and those under 16 points are thrown away before matching (142 of 400 around RTH 2).

## Other problems found

1. **The ROS bags miss the start of every flight.** The first message arrives 22-23 s after the recorder starts.
   - Flight 1's bag also started 29 s after arming. The Jetson's clock returns to the same time on 2026-12-09 at every
     boot, so the new bag got the name of an older one (`rec_20261209_103659`). The evidence fits this, but the
     recorder's own log was not kept.
   - That older bag on the Jetson very likely had its `meta.json` overwritten. Its data file was not touched.
   - Auto-stop took about 28 s after disarm instead of 8 s, so flight 2's bag ran into flight 3 and delayed its start.

   | Bag | Covers |
   |---|---|
   | `rec_20261209_103727` | The last 9 s of RTH 1 and the landing |
   | `rec_20261209_103835` | Flight 2 from 23 s after arming (all of RTH 2), and the first 13 s of flight 3 |
   | `rec_20261209_104202` | Flight 3 from 10 s into RTH 3 |

2. **The battery was close to the critical-landing limit in RTH 3.** The lowest reading was 3.485 V/cell under load, with
   48 % left on the gauge. The executive lands on the spot if its smoothed voltage stays at or below 3.50 V/cell for
   3 s. It dipped below only briefly (0.2 s in total), so nothing triggered. All three flights used one pack, 1.7 Ah in total.
3. **`flight_report.py` raises a false alarm on flight 2.** It reports 5 EKF position resets and 17 % rejected positions.
   The resets were all under 0.06 m, at the moments a position came back. The "rejected" samples are the periods with no
   position to send.
4. **FC log `log100` has 27 SD-card dropouts, 2.9 s in total.** `log101` had 1 and `log102` had none.

Nothing wrong was found with the motors (no slip, desync or link loss), ESC temperature (77 C at most), vibration or
tilt (8.2 deg at most). The depth mask added after flight #8 hid 0.4-4.1 % of the image in the air.

## Data

| What | Where |
|---|---|
| FC logs | `~/Documents/log_bay/kakute_20261219/sess260_log100.ulg`, `_log101`, `_log102` (also `data_bench/fclog/fc_20261219c/`) |
| Console log | `data_bench/flight_sessions/20261219_202902/console.jsonl` |
| Jetson logs and bags | `data_bench/flight_sessions/20261219_202902/jetson/` |

- **Clocks:** laptop time is Jetson time plus 874,357 s. The executive's `t` is Jetson epoch time minus 1796812560.7.
- **`auto_map_20261209_103711.npz` in that folder is not the map this flight used.** It was copied by mistake. The current
  copy of the right map is only on the Jetson.
- The recordings are not in git.

To repeat the health check:

```bash
python3 real/laptop/flight_report.py ~/Documents/log_bay/kakute_20261219/sess260_log101.ulg --console data_bench/flight_sessions/20261219_202902/console.jsonl
```
