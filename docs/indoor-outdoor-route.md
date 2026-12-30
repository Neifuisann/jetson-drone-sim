# A to B through the open: indoors, outdoors with GPS, indoors

Plan, 2026-12-25. Nothing of it has flown. The user's route: A in a building, out into the open, a few hundred metres with GPS, B perhaps inside
another building without GPS, then back to A. About 300 m in all, few people, no doors or stairs, some trees and columns.

## What is there

| Part | State |
|---|---|
| GPS | iFlight BLITZ M10 on TEL3 works (bench, 2026-12-26, indoors): UBX, 115200 baud, 10 Hz, 0 satellites. It was never seen in a log because the SD card's `logger_topics.txt` has no `sensor_gps`, and never on the Jetson because `SYS_HAS_GPS` is 0. Change ready, **not applied**: `real/params/kakuteh7_px4_gps_to_jetson.params`. `EKF2_GPS_CTRL 0` stays |
| Compass | QMC5883P on I2C1, not used (`EKF2_MAG_TYPE 5`) |
| Position programs | `pos_supervisor.py` knows VIO, lidar and belly camera, nothing of GPS |
| Speed | `MPC_XY_VEL_MAX 1.0`; missions fly 0.5 m/s |
| Obstacles in sunlight | not known: the depth camera reported false obstacles at a sunlit doorway (flight #8), the S2 lidar was never flown outdoors |

## Battery (3300 mAh used, 10.3 % a minute, start 95 %, 1.2 min for take-off, landings and hover; no wind)

| Whole way | 0.7 m/s | 1.0 m/s | 1.5 m/s | 2.0 m/s |
|---|---|---|---|---|
| 300 m | 9 % left | 31 % (22 % with 15 % more power for a box) | 48 % (41 %) | 57 % (51 %) |
| 600 m (300 m each way) | no | no | 14 % (2 %) | 31 % (22 %) |

The FC warns at 15 % and lands at 7 %. So 300 m in all needs 1 m/s on average, 300 m each way 2 m/s. Stopping from 2 m/s takes about 1.4 m by the 0.68 s rule, not flown.

## Proposed

1. **Buildings:** one lidar map at A, one at B, each from a walk (`route_map.py`). Both ends in the same frame, tied together by GPS points taken outside each entrance.
2. **Open part:** GPS never moves the position the FC holds. `real/jetson/gps_place.py` works out where north and point B lie in the EKF's
   frame, and the waypoint moves, as with points of a lidar map. Written and tested on made-up data; not connected to the missions yet.
3. **Going in:** GPS puts the drone within about 5 m (p90) of B, 8-9 m at worst. That rules out look-alike places 14 m away, **not** those 7 m
   away. So the lidar map of B must decide by itself, or a printed sheet at the door. Slow down, find the map, then go in. No place found: stop outside.
4. **Going out:** keep the last lidar place, wait for a good GPS fix (several seconds, stated error, agrees with VIO), then speed up.

Order: GPS data on the ground first; then record a hand-carried walk through the entrance with GPS, lidar and camera; replay it offline; then simulator; then fly the open part alone. Vietnamese rules for outdoor flights and the site owner's permission are up to the user.

## What GPS is worth here (made-up flights, `analysis/gps_leg_sim.py`, 60 each)

Distance from B when the drone thinks it is there, median / p90 / worst, m. GPS error 1.5 m on each axis, changing over 200 s, also in B's own coordinates.

| Open part | With GPS | EKF alone, north known at the start |
|---|---|---|
| 150 m, 1 m/s | 3.0 / 4.8 / 7.6 | 3.6 / 6.2 / 9.2 |
| 300 m, 1 m/s | 3.4 / 5.1 / 8.7 | 8.4 / 15.1 / 24.9 |
| 300 m, 2 m/s | 3.3 / 5.6 / 7.7 | 7.2 / 12.3 / 18.4 |

- Up to about 150 m GPS hardly helps if the heading comes from the map at A; from 300 m on it does. It also stops a lost VIO from going unnoticed.
- No compass: north is known only after 5 m of flight, "sure" after 6-13 s of movement.
- A GPS jump of 4 or 8 m for 15 s beside a wall is refused (1 % of fixes taken at most). A jump of 8 m that stays: 10 % taken, "not sure" 88 % of the time.
- Not in it: multipath, trees, wind, the real module.
