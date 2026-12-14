# VIO and clearance handoff, 2026-12-13

Keep the flight settings unchanged. Logs 145–148 showed 1.0 m/s and 0.70 m
clearance. The 1.5 m/s profiles are simulator experiments. Neither 1.20 m
nor 1.50 m clearance held throughout the pillar route. A saved lidar map
helped startup but did not ensure continuous horizontal position.

## Evidence

- [Measurements, run tags and limitations](2026-12_sensor-fusion.md#2026-12-13-t810-speed-low-table-clearance-and-30-hz-stereo)
- [Supervisor results](2026-12_sensor-fusion.md#pr-4-supervisor-and-longer-approaches-2026-12-13)
- [Clearance sensitivity](2026-12_sensor-fusion.md#clearance-sensitivity-with-the-saved-maps-2026-12-13)
- [Disarmed D430 comparison](../jetson.md#disarmed-30-hz-trial-2026-12-13-laptop-code-only)

The 30 Hz saved-map table repeat reached 1.52 m/s and 1.21 m centre
clearance. The pillar repeat reached 1.30 m/s and 1.09 m centre clearance
with a 5.50 s gap in external XY. Message quality alone missed this gap.
In the real log 145 the controller continued receiving velocity during a
25.993 s external XY gap. Optical flow remained active.

## Recheck on the laptop

Run from the repository root with the project dependencies installed.
The last two commands need the local logs for the same run tag.
The raw recordings are excluded from Git.

```bash
env -u PYTHONPATH /usr/bin/python3 -B -m unittest discover -s real/laptop -p 'test_*.py' -q
python3 -B -m unittest scripts.test_log67_supervisor_score
python3 scripts/log67_sim_score.py logs/log67_sim_repeat4_faster_*.ulg
python3 scripts/log67_supervisor_score.py logs/log67_sim_repeat4_faster_*.ulg
```

## Resume with the Jetson

1. On a disarmed bench with propellers removed, confirm USB 3 and a single
   camera owner. Keep the D430 at 640×480. Confirm the actual rates because
   the clean30 trial falls back to 15 Hz on USB 2.
2. Compare alternating IR and active depth against passive --clean30 with
   --profile-ir in both runs. Repeat each twice with matched load and lighting.
   Measure the wall and low table separately at known distances, then repeat
   the same motion for tracking. Record camera overruns, pose rate and age,
   recovery after feature loss, depth misses and obstacle delivery.
3. Check the controller log for finite XY, velocity-only intervals and
   obstacle gaps. Replay the measured latency and depth failures in SITL.
   The laptop simulation used PX4 v1.17 and synthetic depth noise. The
   aircraft runs v1.18. Actual braking and passive coverage remain unverified.
