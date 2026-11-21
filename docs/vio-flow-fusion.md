# VIO + optical flow + depth: position hold on the ArduPilot drone

How the Jetson's OpenVINS, the MTF-01P flow and the D430 depth come together on the MicoAir743v2
(ArduCopter 4.8, [ardupilot-drone.md](ardupilot-drone.md)) to hold position without drift.
State: built and tested in SITL on 2026-11-20 ([journal](journal/2026-11_vio-flow-fusion.md));
not flown yet.

## Design (what the big ones do, and what we copy)

DJI, Skydio and PX4/ArduPilot companion setups all do the same thing: one estimator on the flight
controller fuses every sensor, each with its own noise, and the companion only *reports* what it
sees with a confidence. Nothing switches modes on a timer; a bad sensor just stops being fused.

| Sensor | What it gives | Weakness | Role here |
|---|---|---|---|
| FC IMU | attitude, short-term motion | integrates to drift in seconds | EKF3 core |
| MTF-01P flow + ToF | velocity over ground (100 Hz, low lag), height 0.02-12 m | position drifts (integrated velocity); needs floor texture and light | velocity, height |
| Stereo VIO (OpenVINS, D430 IR pair) | position + attitude in a fixed world frame | ~1-2 % of distance travelled; lost in the dark/blur; restarts with a new frame | position (anti-drift), velocity |
| D430 depth | distance to what is ahead | holes on blank walls (projector off) | wall braking (proximity), not hold accuracy |

```
D430 IR pair ─┐
FC IMU (USB) ─┴─ OpenVINS ── vio_mavlink.py ── ODOMETRY + quality ──┐
D430 depth ───── depth_obstacle.py ── OBSTACLE_DISTANCE ────────────┤ UDP 14600
                                                                    ▼
                                        fc_mavlink_imu.py (router, IMU, DataFlash log) ── USB ── FC
FC: EKF3 = IMU + ExtNav position/velocity + flow velocity (FuseAllVelocities) + rangefinder height
    simple avoidance from the proximity sectors
```

- **One EKF3 source set does both** (`real/params/ap_vio_flow.param`): `EK3_SRC1_POSXY 6`,
  `VELXY 6` (VIO) plus `EK3_SRC_OPTIONS 3` (bit 0 FuseAllVelocities fuses the flow velocity of set 2
  at the same time; bit 1 keeps ArduPilot's copy of the VIO frame aligned when set 2 is selected by
  hand). Height from the rangefinder (`POSZ 2`; no baro, and VIO height drifts ~1.3 cm/m).
  Yaw from the compass.
- **When VIO is missing or bad** the FC ignores it (quality < `VISO_QUAL_MIN 50`, or no data for
  0.3 s) and EKF3 carries on with flow velocity: Loiter keeps working, the position slowly drifts
  like flow-only. Nothing to switch, no Lua (the SD card is dead, and Lua lives on it).
- **When VIO comes back** (OpenVINS restarts in a new frame at its own origin with a new heading),
  `vio_mavlink.py` rotates and shifts the new session onto the EKF's current yaw and position before
  sending anything, so the EKF sees no jump. ArduPilot's own T265/VOXL alignment is not used
  (`VISO_TYPE 1`): T265 mode throws away 1 s after each reset and never re-aligns yaw.
- **Quality** (0-100 in ODOMETRY): features in the last OpenVINS update (100 at >= 15, 0 at <= 3;
  in practice the SLAM features, max 25: the old 35 / 5 kept quality under 50 half the time in the
  ArduPilot sim, [sim-ap.md](sim-ap.md)), capped by position sigma > 0.3 m, the first 1.5 s of a
  session, and a VIO-vs-flow cross-check (net displacement over 2 s differs by > max(0.3 m, 30 %):
  catches VIO that freezes in a hover); -1 on divergence (speed > 5 m/s, jump > 30 m/s2). Defaults
  and the reasons are in the usage block of `real/jetson/vio_mavlink.py`.

## Run it

Jetson on the drone, FC on the Jetson's USB, D430 forward and level (2026-11-20):

1. FC params (props off, laptop on the FC's USB once, or later through the Jetson):
   `python3 real/params/ap_set_params.py real/params/ap_vio_flow.param`, reboot the FC, run it again
   (the `VISO_*` params appear only after `VISO_TYPE 1` and a reboot).
2. `real/jetson/sync.sh`, then on the Jetson, detached:
   `ssh jetson 'cd ~/drone_ws && (setsid sh -c "./vio_bench.sh --to-fc > data/vio_live.log 2>&1" </dev/null >/dev/null 2>&1 &)'`
   `--to-fc` uses the factory calibration with `--imu-rot fwd` until the drone has its own Kalibr run.
3. Keep the drone still ~2 s so OpenVINS initialises. The log shows
   `vio_mavlink: session 1 ... aligned` and every 5 s `poses .., sent .. (.. % fused, mean quality ..), lag min .. ms`.
4. Set `VISO_DELAY_MS` to that "lag min" + 2 ms (80 in the file is a guess).
5. GCS over Wi-Fi: Mission Planner / QGC "UDP client" to `<Jetson Wi-Fi IP>:14600`.
   Loiter on the sticks needs nothing else. GUIDED / AUTO need an EKF origin, which a drone
   without GPS never gets by itself: set one from the GCS (Mission Planner: map, right-click,
   "Set EKF Origin Here"); the takeoff command was refused (result 4) without it in SITL.
6. Logs: `~/drone_ws/data/fclog/fc_<UTC>.bin` (FC DataFlash: XKF*, VISP/VISV/VISQ, OF),
   `~/drone_ws/data/vio_fc/vio_fc_<UTC>.csv` (what was sent, quality, the EKF's answer, flow).

Depth avoidance: check `depth_obstacle:` lines (nearest cm, ~10 Hz) with a hand in front, then
`real/params/ap_depth_avoid.param` (PRX1_TYPE 2, AVOID_ENABLE 2, margin 1.0 m, stop).

## Before the first flight (in this order)

1. **Drone Kalibr calibration** (camera + the MicoAir743v2's IMU): the bench file is for the
   Omnibus. Until then the factory intrinsics + nominal forward rotation (no lever arm) cost
   accuracy; on the bench "Kalibr vs factory" was 0.6-0.9 m vs 2.35 m on a 56 m loop.
2. **Time shift** on the drone (`cam_imu_check.py`): the IMU path changed (HIGHRES_IMU, other
   filters), so the bench's 14.8 ms - E/2 must be re-measured.
3. **Props-off checks**: `FLOW_ORIENT_YAW` (roll/pitch test, still open in ardupilot-drone.md);
   carry the drone 1 m forward and 1 m right: the EKF position (GCS) and the VIO position
   (vio_fc CSV `x,y`) must move the same way, by the same amount.
4. **Vibration**: VIO on a flying frame sees prop vibration on the FC IMU. Check the
   `/fmu_imu` noise at hover throttle (props on, tied down) before trusting it.
5. First hover in AltHold, then Loiter with VIO, then pull the lens cap / turn the lights off
   to watch the fall-back to flow.

## SITL results (2026-11-20)

`python3 real/laptop/sitl_vio_test.py` (real EKF3, simulated flow/rangefinder, wind 3 m/s, fake
OpenVINS from the truth with 80 ms lag, 2 mm/s drift; details and all runs in the journal):

| Phase (2 runs) | true position wander, max |
|---|---|
| hold 30 s, VIO + flow | 0.13 / 0.16 m |
| VIO lost 10 s (flow carries) | 0.10 / 0.06 m |
| VIO back in a new frame, 30 s | 0.06 / 0.10 m (no jump at re-acquire) |
| flow only 40 s | 0.16 / 0.18 m (SITL flow is ideal: not representative) |

The hold is as good as the VIO's own hover drift (a 1 cm/s fake drift gave 0.5 m in 30 s).
