# Battery: endurance, low-battery thresholds, current sensor

**Applied 2026-12-12 (log142):** `BAT1_CAPACITY 3300`, `BAT_LOW_THR 0.15`, `BAT_CRIT_THR 0.07` (Land, `COM_LOW_BAT_ACT 2`),
`BAT_EMERGEN_THR 0.03` (`real/params/kakuteh7_px4_bat_low_log142.params`, backup
`fc_backup/kakuteh7_px4_1180_20261212_1451_pre_bat_low.params`; voltage params unchanged). log142 flew 9.2 min (558 s
airborne) and used 3296 mAh at 20-22 A; the pack sat at 13.6 V (3.40 V/cell) on the ground afterwards, i.e. empty, while
PX4 (capacity 4500) still said 25-30 % and gave no warning in the air. The current sensor reads sanely now (0.2-0.3 A
disarmed, 20-22 A hover). In v1.18 the lower of the mAh count and the voltage estimate wins, and the voltage side reads
high (online R 0.013 ohm/cell), so the mAh count sets the warnings: replay (`real/laptop/bat_replay_v118.py`) of log142 gives
LOW 7.9 min, Land 8.6 min, EMERG 8.9 min airborne; log140 (8.3 min) LOW at 8.0 min only. Capacity is for the pack flown
in log142; a partly charged pack is over-estimated (the voltage line 3.30-4.20 V reads high), so start full.

**Way home (2026-12-24, in the repo, not flown):** 42 real flights use 296-367 mAh/min (median 341, most 333-352, 20.4 A), 10.3 % of the 3300 mAh a
minute. `offboard_exec.py` turns a mission home when `remaining` is down to way / 0.45 m/s + 35 s at the current flown now (20 A at least)
+ 10 %, for 3 s; way = along the breadcrumbs. That is 18 % left 5 m out, 22 % at 15 m, 35 % at 50 m, 48 % at 85 m. Before, it was the FC's 15 %
everywhere, and the FC lands by itself at 7 %. A route that does not fit is refused before the start; one that ends with `land` needs no way
back. Flown by hand, the console says "Battery only just covers the way back". Replay of 34 real flights: never fires; 23 real returns used at most
the forecast + reserve (21 of 23 without the reserve). Straight out at 0.45 m/s from 95 %, it turns at about 100 m: the most this pack
allows with a return, without a box and without wind. Off: `--no-return-charge`. If `BAT1_CAPACITY` changes, change `bat_capacity_mah` too.
The check also runs while a mission is blocked and waiting. `vio_px4_test.sh` switches it off (`--no-bat-req`), and its simulated pack lasts 165 s: a long run there ends in a landing on the way (2026-12-25).

Status 2026-12-07, from log94 and log95 (`data_bench/fclog/`), T810 quad 3087 g, 4S Ovonic 5200 mAh.
Until 2026-12-12 nothing here was applied to the FC. Proposals: `real/params/proposed/kakuteh7_px4_bat_*.params`.
Re-run on a new log: `python3 real/laptop/bat_endurance.py <ulog> [--a-scale 1.165] [--power W]`.

## Answer

- **Hover endurance from a full pack: ~8.7 min to 25 % left** (8.1-9.1 min for a 4000-4500 mAh pack),
  ~8.0 min with light manoeuvring (365 W). Plan 7.5 min flights.
- **The current battery settings warn too late.** PX4's remaining % read ~0.10 high in log94 and
  ~0.10-0.15 high in log95. With `BAT_LOW_THR 0.22` and `BAT_CRIT_THR = BAT_EMERGEN_THR = 0.05`, the
  first warning would come at a true ~12 % and Land at ~0 %.
- **Biggest flight-time gain is weight:** the UPS is ~370 g. A 5 V 5 A BEC (~30 g) instead gives
  ~10.4 min (+1.8 min). See "Weight, props, motors".

## What the logs show

| | log94 | log95 |
|---|---|---|
| Flight | 441 s Position hover at 1.2 m, 0.04 m/s median | 390 s, up to 2.6 m, 0.46 m/s p95 |
| Pack before takeoff | 16.52 V (4.13 V/cell, ~92 %) | 16.78 V (full) |
| Loaded voltage, minute 1 -> last | 15.76 -> 14.47 V | 16.01 -> 14.63 V |
| On the ground right after landing | 14.82 V; 15.1 V rested later | 14.93 V |
| Current sensor disarmed | 0.5-0.9 A (BAT1_A_PER_V 17.0) | **16.0 A** (19.8) |
| Hover current / power | 22.6 A / 337 W (sensor x 19.8/17.0, charger-calibrated) | sensor says 14 A: broken; voltage fit says ~365 W |
| Hover throttle | 0.42 -> 0.47 as the pack sags | 0.41 -> 0.46 |
| PX4 remaining at landing | 0.27 (capacity was 3300) | 0.49 (model: ~0.38) |

- Pack resistance: 0.021-0.024 ohm from the takeoff and landing current steps (fast part);
  0.030 ohm effective over a minute (fit of the loaded voltage, rms 0.02 V). That is 0.0075 ohm per
  cell. PX4's online estimate was 0.0153 per cell in log94 (twice that) and fell to 0 in log95 when
  the current went bad.
- Capacity: the voltage fit of log94 at 337 W gives 4200 mAh usable; the charger calibration gives
  4500 mAh. Capacity and power trade off in the fit, so the charger's 3169 mAh is the anchor. If the
  charger count is right, the pack gives ~81-87 % of its 5200 label.
- Energy: 41 Wh in 441 s. At 25 % left the pack sags to ~14.3 V under hover load (3.57 V/cell).

## Why the PX4 % is wrong

PX4 v1.17 (`src/lib/battery/battery.cpp`) maps the load-compensated cell voltage linearly between
`BAT1_V_EMPTY` and `BAT1_V_CHARGED`, pulls its estimate toward that every 10 ms, and caps it with
1 - used mAh / capacity. Three things push it high:

1. `V_EMPTY 3.30 / V_CHARGED 4.20` is a poor line for a LiPo: a 30 % pack (3.77 V rested) maps to 52 %.
   A line through 3.65 V = 0 % and 4.05 V = 100 % matches the curve within ~0.03 from 10 to 50 %.
2. The online resistance (0.0153 ohm/cell) over-compensates the 23 A sag by ~0.17 V/cell: at 6.6 min
   in log94 PX4's voltage estimate said 68 % when the model says ~36 %.
3. In log95 the current reads low in flight, so the mAh cap doesn't help either.

PX4 latches the worst warning while armed, so a 1-2 s voltage dip triggers it early. Replays show this
happens 0.05-0.10 before the average; the proposed thresholds allow for it.

## Proposed settings

Replay of both logs with each set (first time the warning would latch, minutes after takeoff):

| Set | LOW | CRIT -> Land | EMERG | Use |
|---|---|---|---|---|
| Flown (3.30/4.20, R est, 4500, 0.22/0.05/0.05) | never | never | never | - |
| `kakuteh7_px4_bat_interim_no_current.params`: `BAT1_A_PER_V 0`, `V_EMPTY 3.48`, `V_CHARGED 3.88`, `R_INTERNAL 0`, 0.35/0.22/0.12 | 5.4 / 5.4 | 7.2 / - | - / - | until the sensor is fixed |
| `kakuteh7_px4_bat_after_current_fix.params`: `V_EMPTY 3.65`, `V_CHARGED 4.05`, `R_INTERNAL 0.0075`, `CAPACITY 4300`, 0.35/0.22/0.12 | 5.4 / 5.9 | - / - | - / - | once the bench check passes |

(log94 / log95; neither flight was long enough to reach CRIT with a working sensor: the model puts
CRIT at ~8 min.) With the broken log95 current and the after-fix set, Land would latch at 5.4 min
and EMERG at 5.9 min: safe but far too early, which is why the interim set zeroes the current.

Interim caveat: with 0 A the % reads 100 on the ground for anything above 15.5 V. Check the pack is
above 16.4 V before arming. `V_EMPTY`, `V_CHARGED` and `R_INTERNAL` need a reboot.
`COM_LOW_BAT_ACT 2` (Land at CRIT and EMERG) is right for indoor flying; keep it.

`kakuteh7_px4_bat_failsafe.params` (same folder, from the tuning review the same night) raises only
the thresholds (0.25 / 0.15 / 0.08) and keeps `V_EMPTY 3.30 / V_CHARGED 4.20` and the online
resistance. With the ~0.10 high reading above, its Land would still come at a true ~5 %. Use one of
the two sets here instead; they replace it.

## Current sensor bench check (props off, ~15 min)

log94 read 0.5 A disarmed; log95 read 16.0 A disarmed and moved opposite to throttle (r -0.55). Only
`BAT1_*` params changed between them, so suspect the wire: 16 A / 19.8 A/V = 0.81 V on a pin that
should sit near 0 V, which looks like a floating or ground-shifted current line.

1. Props off, Jetson unplugged, battery in, disarmed. In the QGC MAVLink console:
   `listener battery_status -n 3`. Pass: `current_a` under 1 A.
2. Multimeter between the ESC's CUR pad and its GND pad, then CUR to the FC's GND: both should read
   the same, ~0-0.05 V. A different reading means a ground problem; >0.1 V on both is ESC offset
   (set `BAT_V_OFFS_CURR` to it).
3. Wiggle the ESC-FC harness while watching step 1. A jump means the connector or a crimp.
4. Load check: a DC clamp meter (or an inline watt meter) on the battery lead. Motor test props off,
   one motor at 20 %, 40 %, 60 % for 5 s each. FC current / meter current should be the same ratio at
   every step, within 5 %. New `BAT1_A_PER_V` = 19.8 x meter / FC.
5. Plug the Jetson back in, disarmed: the FC current must not change if the Jetson's 4S feed bypasses
   the ESC's sensor. If it doesn't change, the charger calibration has already folded the Jetson
   (~1 A) into 19.8, so recalibrate against the clamp meter with the Jetson off.
6. Confirm in flight: 5 min hover, then compare FC `discharged_mah` with the charger's mAh (within 5 %).

## Weight, props, motors

- Hover power goes as mass^1.5: each 100 g is ~16 W and ~0.5 min (8.6 -> 9.1 min to 25 %).
- UPS ~370 g (HUONG_DAN parts list): replacing it with a 5 V 5 A BEC saves ~340 g: 283 W, **~10.4 min**.
  Ask first what the UPS is for (Jetson survives battery swaps?). If it has its own cells and charges
  them from the 4S in flight, it also costs that charge power.
- 6200 mAh pack (+~100 g, assuming the same 83 % of label): ~9.8 min. With the BEC swap: ~11.7 min.
- Efficiency: 3087 g / 337 W = 9.2 g/W. Momentum theory for four 10" discs (air 1.17 kg/m3 at 30 C)
  gives 242 W ideal, so figure of merit x motor x ESC = 0.72. That's high; 0.5-0.6 is usual. Either the
  props are bigger than 10" or the current calibration still reads ~20 % low. **Check the prop size.**
- At the end of a flight the hover throttle is 0.47, so thrust/weight is still ~1.8: no problem.
- `docs/drone-layout.md` predicted 554-565 W hover and ~6.3 min; the real hover power is 40 % lower.

## Jetson, D430 and avionics

Not in the logs separately. Estimates from typical figures: Jetson Nano 5-7 W with VIO, D430 with
the emitter ~2 W, YDLIDAR S2 ~1.5 W, 5 GHz radio 2-4 W, UPS/buck loss ~10 %: 11-16 W, 3-5 % of hover
power, ~0.3 min of flight. Not worth trimming before the UPS weight. If the Jetson was off in log94,
subtract ~0.3 min from the endurance numbers.

## Open

- Prop size and the UPS's job (above).
- Rested voltage after log95 wasn't recorded; record the rested voltage ~5 min after each landing.
- Run the bench check, pick the interim or after-fix set, then fly a 7 min hover to confirm LOW comes
  at ~6.5-7 min.
