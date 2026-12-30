# Flights

Every armed time of 5 s or more that a file on the laptop knows about, newest first. Written by `python3 real/laptop/flight_catalog.py`:
do not edit it here. Flight numbers and the last column come from [flights_notes.json](flights_notes.json).

- **When** = laptop clock at arming. "before" = no console saw it, only the day the FC log was copied is known.
- **Armed / air** in seconds (air: the FC's land detector; 0 = never left the ground).
- **Bag** names use the Jetson's clock, which was wrong until 2026-12-23. `?` = the time fits more than one session.
- Full paths, the reference track, and files that belong to no flight: `flight_catalog.py --show <number, log, bag or date>` and `--loose`.

| When | Flight | Armed / air | FC log | Console session | Jetson bag | Lidar map | Ref | What happened |
|---|---|---|---|---|---|---|---|---|
| before 2026-12-24 |  | 10 / 0 | sess270/log100 | none | none | unknown |  | unknown |
| 2026-12-24 19:44 | #19.3 | 84 / 83 | 2026-12-24_19_44_11 | 20261224_193904 | rec_20261224_124411 | hall_merged_20261220 |  | RTH from 13.9 m in 45 s, corrected 0.5 m by the take-off picture, landing great (pilot). Motor controllers silent after the landing [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-24 19:41 | #19.2 | 123 / 120 | 2026-12-24_19_41_39 | 20261224_193904 | rec_20261224_124140 | hall_merged_20261220 |  | RTH from 22.4 m in 61 s, landed about 1 m off (pilot), 1.6 m by the lidar, 0.1 m by the EKF: the take-off picture measured 1.84 m and was refused (limit 1.6 m) [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-24 19:39 | #19.1 | 83 / 80 | 2026-12-24_19_39_46 ? | 20261224_193904 | rec_20261224_123946 | auto |  | RTH from 15.9 m in 40 s, landed 0.3 m off by the lidar (pilot: great). Lidar data clean again after the replug [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-24 18:34 | #18.2 | 156 / 155 | 2026-12-24_18_34_07 | 20261224_182932 | rec_20261224_113406 | hall_merged_20261220 |  | RTH from 16.8 m stopped 4.9 m from home (twice): up to 94 % of the lidar data damaged, way ahead unknown, RTH held for good. Landed by the pilot, 0.34 m by the EKF [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-24 18:30 | #18.1 | 205 / 201 | sess269/log100 | 20261224_182932 | rec_20261224_113025 | hall_merged_20261220 |  | RTH from 13.3 m in 39 s, then 110 s of hovering over home without landing: up to 68 % of the lidar data arrived damaged (probably a loose wire), RTH gave up at the first unknown sector. Landed by the pilot, 0.72 m by the EKF [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 20:34 | #17.2 | 152 / 149 | 2026-12-23_20_34_34 | 20261223_203152 | rec_20261223_133433 | hall_merged_20261220 |  | RTH from 14.6 m in 62 s: landed 1.2-1.5 m beside the take-off spot (pilot), while the EKF said 0.17 m: 95 s without a map fix, heading 13-19 deg off, 3 map fixes over home lost again; stood still 4.5 s. All ESCs silent after disarm (parameter flash erase): third arming refused [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 20:32 | #17.1 | 87 / 85 | sess268/log100 | 20261223_203152 | rec_20261223_133224 | hall_merged_20261220 |  | RTH from 10.8 m in 36 s, flying while turning: 0.42 m by the EKF at touchdown; stood still 3.4 s [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 18:54 | #16.4 | 71 / 69 | 2026-12-23_18_54_50 | 20261223_184912 | rec_20261223_115450 | hall_merged_20261220 |  | RTH from 5.9 m: landed under 1 m (user), 0.12 m by the EKF; stood still 14.1 s to turn [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 18:53 | #16.3 | 90 / 87 | 2026-12-23_18_53_02 | 20261223_184912 | rec_20261223_115303 | hall_merged_20261220 |  | RTH from 6.8 m: landed under 1 m (user), 0.22 m by the EKF; stood still 20.1 s to turn [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 18:51 | #16.2 | 80 / 79 | 2026-12-23_18_51_19 | 20261223_184912 | rec_20261223_115117 | hall_merged_20261220 |  | RTH from 8.4 m: landed under 1 m (user), 0.59 m by the EKF; stood still 7.2 s to turn [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 18:49 | #16.1 | 63 / 62 | sess267/log100 | 20261223_184912 | rec_20261223_114943 | hall_merged_20261220 |  | RTH from 4.4 m: landed under 1 m (user), 0.04 m by the EKF; stood still 10.7 s to turn [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 16:53 |  | 11 / 0 | 2026-12-23_16_53_23 | 20261223_164353 | rec_20261223_095324 | hall_merged_20261220 |  | Armed 11 s on the ground after run 3 |
| 2026-12-23 16:51 | #15.3 | 118 / 116 | 2026-12-23_16_51_08 | 20261223_164353 | rec_20261223_095109 | hall_merged_20261220 | yes | Run 3, RTH from 16 m: 4 s hold on a false velocity warning, landed under 0.4 m (user) [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 16:48 | #15.2 | 114 / 110 | 2026-12-23_16_48_33 | 20261223_164353 | rec_20261223_094834 | hall_merged_20261220 | yes | Run 2, RTH from 18 m, outside the fence: started at once, stopped for the user standing in front, landed under 0.4 m (user) [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 16:46 | #15.1 | 96 / 94 | 2026-12-23_16_46_28 | 20261223_164353 | rec_20261223_094613 | hall_merged_20261220 | yes | Run 1, RTH from 4.2 m: landed under 0.4 m from the start (user); VIO rejected 9 times by the heading check [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 16:46 |  | 8 / 7 | sess266/log100 | 20261223_164353 | rec_20261223_094613 | auto | yes | Armed 8 s on the ground, no take-off |
| 2026-12-23 14:40 | #14.3 | 82 / 79 | sess265/log103 | 20261223_143440 | rec_20261209_103659, rec_20261209_104201 | auto_map_20261216_113648 | yes | Run 3: RTH and landing fine [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 14:37 | #14.2 | 151 / 149 | sess265/log101 | 20261223_143440 | rec_20261209_103659, rec_20261209_103908 | auto_map_20261216_113648 | yes | Run 2, about 14 m out: RTH refused at the far end (outside the fence), worked nearer; a bad RC frame cancelled the landing, pilot landed [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-23 14:35 | #14.1 | 95 / 91 | sess265/log100 | 20261223_143440 | rec_20261209_103659, rec_20261209_103703 | auto_map_20261216_113648 | yes | Run 1, near: RTH and landing fine, 0.15 m from the start [doc](journal/2026-12-22_map-lock-and-vio.md) |
| 2026-12-21 19:32 | #13.2 | 148 / 146 | sess262/log101 | 20261221_192500 | rec_20261221_123258 | auto_map_20261219_124037 | yes | RTH 2a from 10.9 m cancelled, RTH 2b from 10.5 m landed 0.09 m from the corrected home [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-21 19:28 | #13.1 | 216 / 212 | sess262/log100 | 20261221_192500 | rec_20261221_122849 | auto_map_20261219_124037 | yes | RTH 1 from 12.0 m landed 0.12 m from the corrected home; stood still 38 s without position (581-cell map) [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-20 16:22 | #12.3 | 94 / 92 | sess261/log102 | 20261220_161906 | rec_20261220_092257 | auto_map_20261216_101648 | yes | RTH 3 from 9.9 m landed 1.1 m off (0.19-0.28 m by the EKF's own estimate) [doc](journal/2026-12_rth.md) |
| 2026-12-20 16:21 | #12.2 | 91 / 90 | sess261/log101 | 20261220_161906 | rec_20261220_092105 | auto_map_20261216_101648 | yes | RTH 2 from 7.0 m landed, real error about 0.35 m [doc](journal/2026-12_rth.md) |
| 2026-12-20 16:19 | #12.1 | 76 / 74 | sess261/log100 | 20261220_161906 | rec_20261220_091929 | auto_map_20261216_101648 | yes | RTH 1 from 4.2 m landed, real error about 0.1-0.4 m [doc](journal/2026-12_rth.md) |
| 2026-12-19 20:34 | #11.3 | 64 / 63 | sess260/log102 | 20261219_202902 | rec_20261209_103835, rec_20261209_104202 | auto_map_20261216_085451 | yes | RTH from 8.3 m landed [doc](journal/2026-12-19_flight-11-report.md) |
| 2026-12-19 20:31 | #11.2 | 176 / 175 | sess260/log101 | 20261219_202902 | rec_20261209_103835 | auto_map_20261216_085451 | yes | RTH 9.4 m out held in place without a position, pilot cancelled [doc](journal/2026-12-19_flight-11-report.md) |
| 2026-12-19 20:29 | #11.1 | 61 / 58 | sess260/log100 | 20261219_202902 | rec_20261209_103727 | auto_map_20261216_085451 | yes | RTH from the SC switch: started 4.7 m out, landed [doc](journal/2026-12-19_flight-11-report.md) |
| 2026-12-19 19:44 | #10.3 | 111 / 107 | sess259/log102 | 20261219_193936 | rec_20261219_124500 | auto_map_20261219_124037 (built in flight) | yes | RTH from 6.6 m landed (EKF error 0.22 m), 19 s hold over home [doc](journal/2026-12_rth.md) |
| 2026-12-19 19:42 | #10.2 | 109 / 108 | sess259/log101 | 20261219_193936 | rec_20261219_124210 | auto_map_20261219_124037 (built in flight) | yes | RTH from 12.4 m: about 200 deg spin near home, held without position, pilot landed [doc](journal/2026-12_rth.md) |
| 2026-12-19 19:40 | #10.1 | 59 / 56 | sess259/log100 | 20261219_193936 | rec_20261219_124008 | auto_map_20261219_124037 (built in flight) | yes | First live RTH, from 6.4 m, landed (EKF error 0.13 m) [doc](journal/2026-12_rth.md) |
| 2026-12-19 18:42 | #9 | 372 / 368 | sess258/log100 | 20261219_184113 | rec_20261219_114213 | auto_map_20261216_085451 | yes | Shadow (dry-run) RTH flight, flown by hand [doc](journal/2026-12_rth.md) |
| 2026-12-19 16:22 | #8 | 432 / 429 | sess257/log100 | 20261219_162122 | rec_20261209_103701 | auto_map_20261216_085451 |  | 7.2 min by hand, no wobble; stopped by false depth obstacles at the sunlit doorway [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-19 15:31 | Dec 18-19 no. 4 | 239 / 236 | sess256/log100 | 20261219_153111 | rec_20261219_083137 | auto_map_20261216_085451 |  | motor_cool_dz params flown: 40.6 Hz chatter down 89 % [doc](vio-px4.md) |
| 2026-12-19 14:05 | Dec 18-19 no. 3 | 342 / 338 | sess255/log100 | 20261219_140356 | rec_20261219_070526 | auto_map_20261216_085451 |  | 5.6 min; lidar saw the drone's own rear at 47 cm as an obstacle (fixed after) [doc](vio-px4.md) |
| 2026-12-18 20:47 | Dec 18-19 no. 2 | 248 / 245 | sess254/log100 | 20261218_204622 | rec_20261218_134722 | auto_map_20261216_101648 |  | Dim room: VIO, belly velocity and AutoMap with sparse lidar [doc](vio-px4.md) |
| 2026-12-18 19:51 | Dec 18-19 no. 1 | 225 / 222 | sess253/log100 | 20261218_194925 | rec_20261209_103646 | auto_map_20261209_103711 (built in flight) |  | First flight on 2026-12-18, 3.7 min in the air [doc](vio-px4.md) |
| 2026-12-16 19:45 | #7 | 239 / 236 | log27 | 20261216_194450 | none | auto_map_20261216_113648 |  | 3.9 min; AutoMap matched in 1.9 s and grew 8 times, to -5.6 m [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-16 18:36 | #6 | 216 / 213 | log26 | 20261216_183549 | none | auto_map_20261216_113648 (built in flight) |  | 3.5 min; fixes after log25 worked, white floor crossed without trouble [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-16 17:16 | #5 | 51 / 48 | log25 | 20261216_171556 | none | auto_map_20261216_101648 (built in flight) |  | White floor: wrong flow velocity moved the EKF 7.9 m, drone touched the wall, kill [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-16 15:54 | #3 | 175 / 171 | log20 | 20261216_155357 | rec_20261216_085423 | auto_map_20261216_085451 (built in flight) |  | 2.8 min; --lidar-rmin 0.32 m: no more lidar hits on the drone itself [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-16 14:53 | #2 | 180 / 177 | log19 | 20261216_145255 | rec_20261216_075340 | auto_map_20261216_075409 (built in flight) |  | 2.9 min; new Jetson stack, landed about 0.15 m from the start [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-16 12:09 | #1 | 266 / 262 | log17 | 20261216_120847 | none | unknown |  | 4.4 min baseline on the patched AM32 ESC firmware, automatic landing [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-15 18:37 |  | 328 / 324 | sess236/log100 | 20261215_183633 | none | unknown |  | First flight on the new MicoAir AM32 ESC, 5.4 min, automatic landing [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-14 20:33 |  | 301 / 297 | sess229/log100 | 20261214_203256 | none | unknown |  | First flight after the ESC flip, 5 min, no motor stop, touchdown 0.30 m from home [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-14 17:15 |  | 259 / 254 | sess223/log100 | 20261214_171519 | none | unknown |  | CRASH: motor 2 stopped 248 s after take-off, at 1.12 m [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-12 20:06 |  | 69 / 64 | log148 | 20261212_195958 | rec_20261212_130020 | unknown |  | Take-off mode climb test 3 of 3; EKF 0.21 m off the setpoint at the start of the hold [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-12 20:03 |  | 117 / 112 | log147 | 20261212_195958 | rec_20261212_130020 | unknown |  | Take-off mode climb test 2 of 3 [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-12 20:00 |  | 153 / 149 | log146 | 20261212_195958 | rec_20261212_130020 | unknown |  | Take-off mode climb test 1 of 3; source flipped lidar/VIO 235 times in 150 s [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-12 18:31 |  | 369 / 365 | log145 | 20261212_183020 | rec_20261212_113120 | unknown |  | First flight with belly velocity: two trips to about 17 m; EKF slid 1.4 m after touchdown [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-12 18:31 |  | 10 / 0 | log139 | 20261212_183020 | none | unknown |  | Armed 10 s on the ground, just before log145 |
| 2026-12-12 14:28 |  | 556 / 552 | log142 | 20261212_142800 | rec_20261209_104149 | unknown |  | 9.2 min; first with MPC_XY_I_HDG 1 and the lidar map built in flight [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-11 20:00 |  | 502 / 498 | log140 | 20261211_195950 | rec_20261211_130008 | unknown |  | 8.3 min hover on one-way DShot300, no motor stop [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-11 19:13 |  | 80 / 72 | log139 | 20261211_191034 | none | unknown |  | 65 s hover on one-way DShot300, ended by the kill switch (log139) [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-09 19:37 |  | 101 / 97 | log134 | 20261209_190940 | none | hall_flight_map_20261205_r11 |  | CRASH: motor 2 fault 95 s after take-off, 3-motor landing rolled over [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-09 17:38 |  | 33 / 24 | log131 | 20261209_173408 | rec_20261209_103712 | hall_flight_map_20261205_r11 |  | CRASH: motor 2 fault 20 s after take-off at 1.13 m, pilot kill, fell from 1.7 m [doc](journal/2026-12_kakute-h7-px4.md) |
| before 2026-12-09 |  | 28 / 23 | log128 | none | none | unknown |  | CRASH: dark flight without Jetson, motor 2 lost at 1.21 m, 3-motor landing fell at 3.0 m/s [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-08 19:27 |  | 299 / 295 | log127 | 20261208_192420 | rec_20261208_122709 | unknown |  | 4.8 min; VIO gaps of 14.9 and 7.3 s in full-stick yaw, no lidar map [doc](journal/2026-12_kakute-h7-px4.md) |
| before 2026-12-08 |  | 32 / 26 | log114 | none | none | unknown |  | unknown |
| before 2026-12-08 |  | 11 / 0 | log111 | none | none | unknown |  | unknown |
| before 2026-12-08 |  | 11 / 0 | log110 | none | none | unknown |  | unknown |
| before 2026-12-08 |  | 11 / 0 | log109 | none | none | unknown |  | unknown |
| before 2026-12-08 |  | 10 / 0 | log108 | none | none | unknown |  | unknown |
| 2026-12-07 20:26 |  | 392 / 391 | log95 | 20261207_202506 | rec_20261207_132547 | hall_flight_map_20261205_r11 |  | 6.5 min moving with full 360 deg turns, automatic landing 0.6 deg tilt [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-07 18:20 |  | 445 / 441 | log94 | 20261207_181438 | rec_20261207_112145 | hall_flight_map_20261204 |  | 7.3 min clean, first on the 3-motor firmware [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-05 16:19 |  | 226 / 221 | log86 | 20261205_161652 | rec_20261205_091851 | hall_flight_map_20261204 |  | CRASH: motor 1 stopped after 211 s in the air [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-04 20:13 |  | 438 / 428 | log85 | 20261204_201002 | rec_20261204_131232 | unknown |  | 7.1 min hover at 0.92 m, clean landing [doc](journal/2026-12_sensor-fusion.md) |
| 2026-12-04 20:13 |  | 7 / 5 | none | 20261204_201002 | rec_20261204_131232 | unknown |  | unknown |
| before 2026-12-03 |  | 35 / 35 | log83 | none | none | unknown |  | On the ground after the log82 crash, motors never ran [doc](journal/2026-12_kakute-h7-px4.md) |
| before 2026-12-03 |  | 277 / 273 | log82 | none | none | unknown |  | CRASH: motor 1 stopped after 4.4 min hover at about 1.1 m [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-03 20:39 |  | 677 / 298 | none | 20261203_200511 | none | unknown |  | unknown |
| 2026-12-03 20:18 |  | 22 / 18 | log80 | 20261203_200511 | none | unknown |  | 18 s hop, EKF switch moved the position, kill switch [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-03 20:18 |  | 24 / 18 | log79 | 20261203_200511 | none | unknown |  | 18 s hop, EKF switch, kill switch [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-03 18:59 |  | 202 / 194 | log77 | 20261203_183956 | none | unknown |  | First flight after Bluejay, 3 min in Position mode, kill switch at the end [doc](journal/2026-12_kakute-h7-px4.md) |
| 2026-12-03 18:59 |  | 10 / 0 | none | 20261203_183956 | none | unknown |  | unknown |
| 2026-12-03 18:58 |  | 10 / 5 | none | 20261203_183956 | none | unknown |  | unknown |
| 2026-12-03 18:58 |  | 6 / 0 | none | 20261203_183956 | none | unknown |  | unknown |
| 2026-12-03 18:58 |  | 10 / 0 | none | 20261203_183956 | none | unknown |  | unknown |
| 2026-12-03 18:57 |  | 10 / 0 | none | 20261203_183956 | none | unknown |  | unknown |
| before 2026-12-02 |  | 187 / 184 | log67 | none | none | unknown |  | CRASH: first flight with VIO fused, motor 1 lost thrust after 3 min [doc](journal/2026-12_sensor-fusion.md) |
| before 2026-12-01 |  | 127 / 119 | sess144/log100 | none | none | unknown |  | First flight fully loaded (about 3 kg), no flow, Altitude mode, dropped by the kill switch [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-29 |  | 291 / 288 | sess142/log101 | none | none | unknown |  | Normal flying with one hand push [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-29 |  | 103 / 100 | sess142/log100 | none | none | unknown |  | Hover, then a weight put on the drone: sank 0.31 m, back after 5.2 s [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 140 / 135 | sess140/log102 | none | none | unknown |  | Flies well; ended when the battery slipped out of its mount, kill switch [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 197 / 194 | sess140/log101 | none | none | unknown |  | Full set of IMU split, alignment and centred throttle; flies well [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 90 / 87 | sess140/log100 | none | none | unknown |  | First on the full set of IMU split, alignment and centred throttle; flies well [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 85 / 79 | sess139/log101 | none | none | unknown |  | IMU split: struggled to hold height at first, moving OK [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 112 / 105 | sess139/log100 | none | none | unknown |  | First flight on the IMU split, OK [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 89 / 84 | sess138/log101 | none | none | unknown |  | Same boot as log100 but flown on the BMI088 [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 140 / 135 | sess138/log100 | none | none | unknown |  | Flown on the ICM-42688P; height drifted, ended by the kill switch [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 70 / 61 | sess137/log100 | none | none | unknown |  | Height OK, drifts: level trim leaned the drone back-left [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 83 / 78 | sess118/log101 | none | none | unknown |  | unknown |
| before 2026-11-28 |  | 102 / 97 | sess118/log100 | none | none | unknown |  | T810 frame; flight during the "so unstable" analysis [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 118 / 112 | sess119/log100 | none | none | unknown |  | T810 frame; flight during the "so unstable" analysis [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 25 / 20 | sess134/log101 | none | none | unknown |  | Props-off boot [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 28 / 17 | sess134/log100 | none | none | unknown |  | Props-off run (2.1 A) [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 13 / 9 | sess136/log102 | none | none | unknown |  | Unstable: the FC's baro read board temperature [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 19 / 15 | sess136/log101 | none | none | unknown |  | Unstable: the FC's baro read board temperature [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-28 |  | 54 / 47 | sess136/log100 | none | none | unknown |  | Unstable: the FC's baro read board temperature [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-26 |  | 100 / 94 | sess117/log101 | none | none | unknown |  | Flight 8 of November, second log [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-26 |  | 73 / 68 | sess117/log100 | none | none | unknown |  | Flight 8 of November: position hold OK, height drifts while moving [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-26 |  | 64 / 54 | sess114/log100 | none | none | unknown |  | Flight 6 of November: 54 s, reached 1.61 m [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-26 |  | 87 / 80 | sess113/log100 | none | none | unknown |  | Flight 6 of November: 80 s, height lock pushed the drone down twice [doc](journal/2026-11_kakute-h7-px4.md) |
| before 2026-11-26 |  | 45 / 38 | sess111/log101 | none | none | unknown |  | unknown |
| before 2026-11-26 |  | 94 / 86 | sess111/log100 | none | none | unknown |  | unknown |
| before 2026-11-26 |  | 101 / 92 | sess108/log101 | none | none | unknown |  | unknown |
| before 2026-11-26 |  | 60 / 52 | sess108/log100 | none | none | unknown |  | unknown |
| before 2026-11-26 |  | 102 / 94 | sess107/log100 | none | none | unknown |  | unknown |
| before 2026-11-26 |  | 104 / 94 | sess105/log101 | none | none | unknown |  | unknown |
| before 2026-11-26 |  | 155 / 148 | sess105/log100 | none | none | unknown |  | unknown |
| before 2026-11-26 |  | 104 / 97 | sess102/log100 | none | none | unknown |  | unknown |
