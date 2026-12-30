# What to do next, ranked

Ranked by what it does for the aim: carrying a box from A to B again and again, partly indoors without GPS, also in places never seen before, 100 m and more.
Each idea has its evidence and the first test. Written 2026-12-23 after flight #17. When one is done or dead, say so here.

| # | Idea | Why it is worth it | State, first test |
|---|---|---|---|
| 1 | **Different printed tag at A and at B** | Only thing tried or read that promises under 0.3 m at B. Home has a lidar anchor, B has nothing: 0.29-0.74 m in 6 simulated 220 m trips | Landing code exists, off by default. Gate repaired 2026-12-24 (2.5 m for our own IDs), not flown. Sheet B and a search by turning on the spot written 2026-12-24: 0.04-0.10 m from its centre in 8 PX4 simulations with the position 0.5-1.06 m wrong. Next: print both, hand-held test, then a 5 m flight (`sim/missions/deliver_marker_rth.json`) |
| 2 | **Depth camera health apart from the lidar** | The lidar reports infinity as clear, so a dead D430 is never noticed: 0 % unknown front sectors in every flight | Written 2026-12-24 (silent stream, and a frozen picture that keeps coming), tests pass, not flown. Holes on blank walls are only logged (`depth_front`) until flights give a limit |
| 3 | **Tape measure at every landing** | The lidar truth is good to 0.1-0.35 m only | 20 landings |
| 4 | **Distance limit from the battery** | 333-352 mAh/min in most of 42 flights. About 85 m each way with a 7.5 min plan, 100 m at the very most | Written 2026-12-24, tests and SITL pass, not flown (docs/battery-endurance.md) |
| 5 | **Know how wrong it may be** | Flight #17 run 2 reported 0.35 m for 95 s without a fix. The error grows with the root of the way flown | Written 2026-12-24, not flown: 0.25 m + 0.40 x sqrt(m since the last map fix), right in 86-97 % on 17 flights (journal section 26). RTH turns once over home to look for sheet A when it is over 0.7 m. Does not see a lock at the wrong place (#12.3) |
| 6 | **Stopping distance 0.6 s x speed + scan age, and a last check after the fence** | 13 of 14 real stops were longer than the formula, at most by 0.068 m | Both written 2026-12-24, not flown: a hard stop takes 0.68 s x speed and the scan is 0.23-0.34 s old. In simulation 0.72 m stay to something that appears 1.8 m ahead at 0.8 m/s, 0.2 m with the old rule (journal section 27) |
| 7 | ~~Bent routes~~ | Dead 2026-12-24: for a fixed A and B a bend only adds metres, about 10 % more error on 17 flights | Only fly over a tag or a mapped corner on the way (idea 1). Journal section 29 |
| 8 | **Lidar pictures along the way out** | Completely new place, no map: error at home 0.54 -> 0.31 m median, 0.77 -> 0.51 m mean (13 flights) | Written 2026-12-24, off by default (`--trail-anchor`), not flown. Never used in a flight where a map gave the position. One of 13 flights stays 1.6 m off. Journal section 30. Next: pictures kept between flights, for a taught A-B route |
| 9 | **Heading from wall direction** | 5 deg is 9 m beside the target after 100 m | **Rejected 2026-12-24:** end error 3.9 deg against 3.5 deg for VIO. Better lead: the gyro bias measured standing still (map gone 60 s: 7.4 -> 4.9 deg). Needs a new FC build, journal section 31 |
| 10 | **Floor picture at home** | 0 wrong in 249 frames | **Not built:** found in 46 of 138 frames within 1 m, 0-5 of 24-26 while landing. The printed sheet does this job |
| 11 | **Teach a route once, repeat it** | One-flight map: 51-70 % of scans near the taught way get a fix | Measured 2026-12-24, journal section 33. New take-off rule: 209 instead of 176 right locks in 366 raw-scan tries, not flown. 7.5 % of those locks are wrong and the position gain in full replays is within the noise. Maps from 3, 5 or 9 flights lock no better. The sheets do the last metre |
| 12 | **`obstacle_px4.py` in C++** | 22 % of a core on 2026-12-12, much of it ROS messages in Python; the Nano is busy 342-345 of 400 % | Not started, and less needed: since 2026-12-30 (laptop only) plain timers, small depth pictures and C++ kernels take about half of its CPU on the laptop ([journal](journal/2026-12-30_cpu-budget.md)). Measure that on the Nano first |

Tried without gain on 2026-12-24: searching the hall map for the whole flight, looser rules for a map lock, scans with few points (journal section 28), bent routes (section 29).
Tried without gain on 2026-12-23: gyro-seeded tracking (70 % with and without at 30-45 deg/s), row search for near stereo points (twice as many near points, same VIO error), wide search with lidar pictures (25 % over 0.5 m). Details: journal 2026-12-22 section 22.

## What limits the D430

The picture looks clear to a person, but VIO needs the same small corner found again in every frame.

- **Turning smears and replaces the picture.** 0-4 points are left above 15-30 deg/s.
- **Bare walls have no corners.** The infrared pattern gives depth there, but it moves with the drone, so VIO must not use it.
- **The two lenses are 50 mm apart.** Depth error grows with the square of the distance, so far points say little about distance flown.
- **It only looks forward.** The lidar sees all round. That is why ideas 8 and 9 use the lidar.

Tried without gain: other OpenVINS settings, stereo-only odometry (14.1 % error against 10.9 %), learning the VIO scale in flight.

## In a completely new place, today

It flies on VIO, the belly camera and the lidar, avoids obstacles, and comes back along its breadcrumbs. It does **not** learn the place well enough yet: 0.4-1.5 m off at home in replays without a saved map. Idea 8 halves that in replays.
Ideas 1, 5 and 8 are the way there.
