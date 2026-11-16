# Real drone: vibration fix and re-tune

Findings from the logs in `~/Documents/log_bay` (Nov 12-13, board MICOAIR_H743_V3DUAL), made with
`scripts/flight_summary.py`:

- Vibration is very high: IMU vibration metric 11-27 (healthy: below 10), raw gyro spread
  0.25-0.5 rad/s, accelerometer spread 6-10 m/s2. The peak is at prop-rotation frequency.
- The gyro low-pass was raised to 80 Hz (PX4 default 40) and no notch filter is on, so almost all
  of that vibration reaches the rate controller: rate errors are larger than the commanded rates.
- Motors 1 and 2 (one diagonal) run about 0.05-0.1 higher than 3 and 4 in every flight: a
  constant yaw torque from a twisted motor mount or mismatched props.
- The firmware (`v3b-handoff`, PX4 1.18 beta) has no gyro FFT module and no bidirectional DShot
  parameter, so a dynamic notch is not possible yet. It has the low-pass filter and two static
  notches (`IMU_GYRO_NF0_*`, `IMU_GYRO_NF1_*`).
- The true vibration frequency is not certain from these logs (the gyro is logged at ~200 Hz):
  the newer board shows 80-95 Hz, but an older flight with a wide throttle range behaves like a
  130-150 Hz peak folded back. Hence the raw-gyro log below before setting a notch.

## Step 1: hardware (before anything else)

1. Balance the props, replace any chipped or bent one. All four the same model and pitch.
2. Check every motor sits flat and is not twisted on its arm (fixes the motor 1+2 imbalance).
3. Soft-mount the flight controller (foam or gel pads); keep wires from pulling on it.
4. Tighten frame screws, check the arms do not flex.

## Step 2: load `params/vibration_pretune.params` and reboot

| Parameter | Old | New | Why |
|---|---|---|---|
| `IMU_GYRO_CUTOFF` | 80 | 40 | PX4 default. Cuts a 90 Hz peak by about 14 dB and a 130 Hz peak by about 20 dB, against about 4 and 9 dB at 80. Adds a little lag; the re-tune absorbs it. |
| `IMU_DGYRO_CUTOFF` | 20 | 20 | Unchanged, listed so the file is the full filter set. |
| `SDLOG_PROFILE` | 1 | 257 | Adds raw high-rate gyro (FIFO) to the log, so the real vibration frequency can be measured. Logs get larger (tens of MB per minute); set back to 1 after. |
| `MPC_THR_HOVER` | 0.50 | 0.43 | The measured hover thrust, so take-off and altitude hold start from the right value. |

### Sim check (Nov 15)

The sim was given prop vibration at the real drone's gyro level (`scripts/sim.sh x500_full
--vibration real`: one tone per motor at its rotation rate, 88 Hz in hover), then flew a 1.5 m
hover from a fresh start each time, on the sim's stock rate gains:

| Gyro low-pass | Hover passed | Gyro noise reaching the controller | Motor command jitter |
|---|---|---|---|
| 40 Hz (new) | 4 of 5 (one flipped at take-off) | 0.07-0.09 rad/s | 0.03 |
| 80 Hz (old) | 0 of 5 (lost height, or lost control) | 0.42-3.6 rad/s | 0.19-0.49 |

At 80 Hz the sim shows the same filtered gyro noise as the real drone's logs (0.25-0.56 rad/s).
With normal-sized gains that is not flyable; the real drone only copes because its autotune
pulled the gains down (roll rate P 0.027), which is likely why those gains are so low and uneven.

Two conclusions for the real drone:
- The 40 Hz filter cuts the noise reaching the motors by about 7x. Load it.
- It is not enough on its own at today's vibration level (one flip in five, and position hold
  drifted 0.4-0.9 m against 0.07 m without vibration). Do the hardware step first.

Limits of the sim check: the sim IMU runs at 250 Hz (real: kHz), so it cannot show a tone above
125 Hz properly, and its accelerometer vibration is set lower than real because at 250 Hz it
folds into a slow wobble that upsets the height estimate far more than on the real drone.

## Step 3: one test flight, then measure

Hover 60 s in Position mode at 1-2 m, a few gentle climbs and descents (changing throttle makes the
vibration frequency move, which identifies it). Copy the log off the SD card, then:

```bash
python3 scripts/flight_summary.py <path to the new .ulg>
```

Send me the log path: the raw gyro gives the true peak, and from it the static notch
(`IMU_GYRO_NF0_FRQ` / `IMU_GYRO_NF0_BW`) can be set.

Target before re-tuning: vibration metric below 10, motors within 0.03 of each other.

### Result of that flight (log sess014, Nov 15; copy in `~/Documents/log_bay/log/sess014/`)

107 s in the air, flow + rangefinder module now 10 cm behind the centre (`EKF2_OF_POS_X` and
`EKF2_RNG_POS_X` = -0.10). Hover thrust has gone up to 0.53 (was 0.43): the drone is heavier.

- **Rangefinder: fine.** Fused all flight, innovations under 0.1 m, reads 0.19 m on the ground.
  What looked odd was the barometer, below.
- **Barometer: drifts badly.** Pressure fell 1340 Pa during the flight (looks like 110 m of
  climb): about 5 hPa within seconds of take-off, then another 10 hPa over two minutes, and it did
  not come back after landing. Every log so far shows 4-15 hPa per flight, on both boards, so it
  is the mounting (airflow / temperature), not one bad chip. Because the baro is fused, it pulled
  the height estimate 0.27 m away from the rangefinder and tripped EKF instance 0's "bad vertical
  accel" check (7.4 s), which made PX4 switch to instance 1 (the noisier IMU).
- **Vibration peaks, from the raw 8.4 kHz gyro:** 100-130 Hz (motor rotation, all three axes)
  and 190-245 Hz (twice rotation, two humps at 204 and 229 Hz because motors 1+2 spin faster
  than 3+4). Raw level 0.19 rad/s roll/pitch. The 40 Hz low-pass already cuts what reaches the
  controller to about 0.02 rad/s (it was 0.05-0.06 at the old 80 Hz).
- **Motors 1+2 run 0.13 above 3+4** (was 0.05-0.1): the yaw controller holds +0.06 torque all
  flight against it. Twisted motor mounts or mismatched props; worse than before.
- **Roll tracks poorly, but not because of vibration.** The roll rate error is as big as the
  roll rate command (0.31 rad/s RMS against 0.05 on pitch), and it is slow (about 1 Hz). The roll
  gains are very low (P 0.027, I 0.022 against pitch 0.099 / 0.109), from an autotune done while
  the vibration was bad. Step 4 fixes that.

### Height: rangefinder only (`params/height_rangefinder_only.params`)

| Parameter | Old | New | Why |
|---|---|---|---|
| `EKF2_BARO_CTRL` | 1 | 0 | Stop fusing the drifting baro. Height comes only from the rangefinder. |
| `EKF2_BARO_NOISE` | 3.5 | 15 | The least trust PX4 allows, in case baro fusion is turned back on. |
| `EKF2_HGT_REF` | 2 | 2 | Unchanged: the rangefinder is the height reference. |
| `EKF2_RNG_CTRL` | 2 | 2 | Unchanged: use the rangefinder at every height and speed. |
| `EKF2_MIN_RNG` | 0.01 | 0.19 | What it really reads on the ground; used if it gives no reading while landed. |

Sim check (`scripts/sim.sh x500_full --world indoor --baro real`, same Position-mode flight as
the real one): with the drift and the baro fused, the height estimate slid 0.06 m further from the
truth over the flight and PX4 reported "height estimate not stable" after landing. With
`EKF2_BARO_CTRL 0` it stayed flat, the same as a run with no drift at all.

Limits that come with it: with no baro there is no height source the rangefinder cannot see.
Stay below about 10 m (the MTF-01P's limit is 12 m), and over a floor it can read (very dark or
shiny floors can make it drop out). A short dropout is bridged by the IMU; a long one leaves the
height estimate unaided and drifting, and PX4 goes to its failsafe. Keep the RC in hand. The proper fix is in hardware: cover the
baro with open-cell foam and shield the flight controller from prop wash, then the baro can be
fused again as a backup.

### IMU: notch filters (`params/imu_notch.params`)

| Parameter | Old | New | Why |
|---|---|---|---|
| `IMU_GYRO_NF0_FRQ` / `_BW` | 0 / 20 | 115 / 40 | First notch over the rotation peak (95-135 Hz). |
| `IMU_GYRO_NF1_FRQ` / `_BW` | 0 / 20 | 215 / 60 | Second notch over the twice-rotation peak (185-245 Hz). |
| `IMU_GYRO_CUTOFF` | 40 | 40 | Unchanged. Raising it gives the noise back (checked: at 60 Hz the notches only break even). |
| `MPC_THR_HOVER` | 0.43 | 0.53 | The new measured hover thrust. |

Checks:
- PX4's own filter chain run over the real raw gyro: noise reaching the rate controller drops by
  about 45% on roll and yaw and 25% on pitch, for 2.5 degrees more lag at 10 Hz.
- Sim with the real vibration (`scripts/sim.sh x500_full --world indoor_1k --vibration sess014`:
  1 kHz IMU, tones at 109 and 218 Hz at the real gyro's level, baro fix on), four flights each:
  hover position wobble (true position) x/y/z 6 / 7.6 / 7.3 cm without the notches, 1.6 / 1.9 /
  0.6 cm with them, against 0.6 / 1.5 / 0.2 cm with no vibration at all. All eight flights passed.
  Without notches the sim's gyro noise at the controller matched the real-data number (0.015 /
  0.021 rad/s roll / pitch), so the sim vibration is a fair copy.

The notches are static: they fit the hover speed (motor command ~0.53). A much heavier or
lighter drone, or flying with a lot more throttle, moves the peaks; re-check from a new raw-gyro
log after any change of props, motors, battery or payload.

To load: `params/sess014_fix.params` holds both sets in one file (or load
`height_rangefinder_only.params` and `imu_notch.params` separately, any order). Reboot, then a
short hover to confirm before Step 4.

## Step 4: re-tune

Autotune (`MC_AT_EN` is already 1) in Altitude or Position mode, in calm air, with space around.
The current rate gains (roll P 0.027, pitch P 0.099) were tuned against the vibration; expect
autotune to land on higher, more even values once it is gone. Then set `SDLOG_PROFILE` back to 1.

## Later: firmware with a dynamic notch

When the firmware is rebuilt (for the DDS link to the Jetson: `firmware/README.md`), include the `gyro_fft` module and,
if the ESCs support it (BLHeli32/AM32/Bluejay), bidirectional DShot. Then `IMU_GYRO_DNF_EN`
follows the vibration as the motors speed up, which a static notch cannot.

## Jetson: lidar (YDLIDAR S2 Pro) on ROS 2

Wiring on the Jetson Nano 40-pin header (the lidar has no RX and takes no commands):

| Lidar | Connect to | |
|---|---|---|
| V5.0 | its own 5 V buck converter (not the Jetson) | ~300 mA at start-up |
| GND | buck GND **and** Jetson pin 9 (GND), that wire twisted with TX | see below |
| TX | Jetson pin 10 (UART1 RX, `/dev/ttyTHS1`) | 3.3 V, 115200 8N1, ~40 cm |
| M-C | Jetson pin 33 (PWM2, `/sys/class/pwm/pwmchip0/pwm2`) | motor speed |

The direct GND wire matters: with the lidar's ground reaching the Jetson only through the
buck's supply, every motor current surge (M-C low = full drive) shifted the TX level the Jetson
sees and 87-100 % of the packets were corrupted. With a GND wire from the lidar connector to
pin 9, twisted with TX, the data is 95-100 % clean at every motor setting.

One-time pin setup (from the laptop, `real/jetson/sync.sh` copies the files), then on the Jetson:

```bash
sudo bash ~/drone_ws/setup_lidar_pins.sh && sudo reboot
```

It turns off `nvgetty` (L4T's login console on ttyTHS1) and has jetson-io set pin 33 to `pwm2` (moved there from pin 32 / `pwm0` on Nov 16)
(a new device tree in `extlinux.conf`). This Nano is an A02 carrier board; L4T only ships the
B00 board's DTB in `/boot/dtb`, so the script first copies the A02 one there (otherwise
jetson-io stops with "No DTB found").

Run (in the container; `/scripts` is `~/drone_ws/scripts`):

```bash
~/drone_ws/run.sh python3 /scripts/ydlidar_s2.py
```

`/scan` (`sensor_msgs/LaserScan`, frame `laser`, 360 bins of 1 degree, nearest echo per bin,
`inf` = no echo), one message per revolution, like the sim's `/scan`. The node also publishes a
static TF `base_link -> laser` from `mount_x/y/z`, `mount_yaw` (degrees) and `upside_down`.
Options and protocol notes are at the top of `real/jetson/ydlidar_s2.py`.

Live view in a browser (no rviz): `real/jetson/scan_view.py` serves a top-down plot of `/scan`
(front up, nearest echo circled) on the Jetson's localhost:8090. Lidar + viewer in one
container, then a tunnel from the laptop and open http://localhost:8090:

```bash
ssh jetson 'docker run -d --rm --name lidar-view --privileged -v /dev:/dev -v ~/drone_ws/scripts:/scripts --network host --ipc host drone-ros:humble bash -c "python3 /scripts/ydlidar_s2.py & python3 /scripts/scan_view.py; wait"'
```
```bash
ssh -N -L 8090:localhost:8090 jetson
```

Stop it with `ssh jetson docker rm -f lidar-view`.

Checked on the Jetson (Nov 16): 3-byte samples with intensity; default 6.05 Hz with ~290-330 points
per revolution, or 18.5 Hz with ~70 (`-p duty:=50`); 0 bad packets.

### Motor speed: two speeds only, 10 Hz needs a buffer on M-C

The Jetson's PWM is right (registers: 9.87 kHz, duty as set), but straight from the header pin
the lidar does not follow the duty (measured Nov 16, direct GND wire in place):

| M-C (pin 33) | Motor | Data |
|---|---|---|
| steady high (duty 100 %) | ~6 Hz | clean |
| PWM 2-99.6 % at 10 kHz, 1 kHz or 100 Hz | 16-18.6 Hz, barely changing with duty | 95-100 % clean (10 kHz near 98 % / 5-20 %: 72-77 %) |
| steady low | fast | |

The ESP32 in `lidar.cpp` got 30 % = 6 Hz and 80 % = 17 Hz from the same lidar, so the duty is
not reaching it: the dev kit's header pins go through TXB0108 auto-direction level shifters,
which cannot hold a level into a loaded input (likely an RC filter on M-C). `scan_hz` control
therefore cannot settle at 10 Hz. The node's default is M-C held high (`duty 100`, `scan_hz 0`): ~6 Hz,
~330 points per turn. Fast option: `-p duty:=50` (with the default `pwm_hz 100`): measured
18.5 Hz, 0-1 bad packets per 10 s, but only ~70 valid points per turn (~5 degrees apart; the
lidar returns fewer usable echoes at that speed: ~1350 valid points/s against ~2000 at 6 Hz),
and above the 12.7 Hz its own rate field can report. Chosen: 6 Hz (Nov 16) - thin obstacles
(poles, cables) can fall between points at 18.5 Hz; the fast mode only pays off flying fast in
open space. The node leaves M-C high (~6 Hz) when it exits.

For 10 Hz: give M-C a real push-pull or open-drain driver, e.g. an N-MOSFET (2N7000 / BSS138:
gate to pin 33 through 100 ohm plus 100k to GND, source to GND, drain to M-C, 10k from M-C to
3.3 V; inverts, the node measures the direction itself) or a 74LVC1G17 buffer on 3.3 V. Then:

```bash
~/drone_ws/run.sh python3 /scripts/ydlidar_s2.py --ros-args -p scan_hz:=10
```

and check the status line for "0 bad" and ~10 Hz.

Earlier software-only attempts (before the GND wire, when M-C low also corrupted the data):
slow PWM and one low pulse per revolution reached 9-12 Hz but lost 30-45 % of the points.

Gotcha: ttyTHS1 comes up 7-bit after boot (`AA 55` arrives as `2A 55`); the node sets 8N1
itself, but any other tool reading the port must too (`stty -F /dev/ttyTHS1 115200 cs8 raw`).

Conflict: `real/firmware/README.md` puts the flight controller's DDS link on ttyTHS1 too (pins
8/10). One UART cannot do both: the FC needs pin 10 for its TX. Move one of them to a USB-serial
adapter (`/dev/ttyUSB0`).

## Jetson test bench: Wi-Fi, FC IMU, RealSense, OpenVINS (Nov 16-17)

Bench, not the drone: Jetson Nano + D430 on top (USB 3) + a standalone FC on USB. The bench FC
runs **ArduPilot 4.8.0** (MicoAir743v2), not the drone's PX4.

**Wi-Fi + SSH.** USB dongle = Realtek RTL8821CU (Wi-Fi + BT). `ssh jetson-wifi` from the laptop
(mDNS `neifui-desktop.local`); the micro-USB cable (`ssh jetson`) is only a fallback.

- The dongle starts as a "driver CD-ROM" (0bda:1a2b) and must be ejected into Wi-Fi mode
  (0bda:c820). If usb-storage touches it first it hangs until replugged:
  `sudo sh scripts/setup_wifi_dongle.sh` (udev eject rule + `usb-storage.quirks=0bda:1a2b:i`
  on the kernel command line).
- L4T's built-in `rtl8821cu` v5.8.1.5 never associated with the lab router (ASSOC-REJECT
  status 1 on both bands, with NetworkManager, plain nl80211 and wext). morrownr's `8821cu`
  v5.12.0.4 connected first try: clone https://github.com/morrownr/8821cu-20210916 on the laptop,
  rsync to `~/drv/8821cu`, `make -j3 KVER=$(uname -r)` on the Jetson, then
  `sudo bash scripts/install_8821cu.sh` (installs, blacklists the old driver, power saving off,
  country VN, connects). Redo after an L4T kernel update. `btusb` is blacklisted (the dongle's
  BT half fails its firmware download).
- **40 MHz, not 80**: at the driver's default 80 MHz any sustained upload (viewer stream, copying a
  recording) stalled after 20-40 MB and the link came back only a minute later, with nothing logged.
  150 MB upload test: 80 MHz stalled with and without AMPDU, 40 MHz 10.8 MB/s, 20 MHz 6.0 MB/s.
  `install_8821cu.sh` sets `rtw_bw_mode=0x11`. Copy big recordings over the USB cable anyway (~36 MB/s).
- Saved networks (autoconnect priority): `B4-520 5G` 10, `Mikudayo` (phone hotspot) 5, `B4-520` 1.
- Laptop desktop icon **Bench VIO** (`real/jetson/bench-vio-laptop.sh`): starts VIO, tunnels and opens
  the browser viewer (`vio_view.py`, http://localhost:8091: tracked features, path from above,
  height); closing its window stops VIO and restarts the Jetson's depth service.
  The tunnel goes over the Jetson's Wi-Fi IP (asked from the Jetson, cached in ~/.cache/bench-vio)
  and re-opens itself if it drops; the USB cable is only the fallback. Not via
  `neifui-desktop.local`: the Jetson announces that name on the cable too, and with the cable in
  it resolves to 192.168.55.1, so the "Wi-Fi" tunnel died when the cable was pulled.

**FC IMU.** `scripts/fc_mavlink_imu.py` (standard library only; pymavlink no longer runs on
Python 3.6): plays ground station over USB MAVLink and asks for HIGHRES_IMU at 200 Hz (every
sample unique; 400 Hz is refused at SCHED_LOOP_RATE 400). `--ros` publishes `/fmu_imu` (FLU),
plain run prints rates and values. ArduPilot already filters it (INS_GYRO/ACCEL_FILTER 20 Hz).

**OpenVINS.** Image `drone-ros:vio` = `drone-ros:humble` + Ceres 2.0.0 (miniglog) + OpenVINS
(pinned commit, Jazzy header patch reversed): `real/jetson/sync.sh --vio` (~45 min on the Nano).
Run on the Jetson: `cd ~/drone_ws && ./vio_bench.sh` (stops the depth supervisor, writes the
camera file from the D430's factory calibration, starts the IMU and IR publishers and OpenVINS;
config `real/openvins_bench/`). Keep the bench still for the first 2 s.

- `--imu-rot right` (default): the FC's arrow points to the camera's right on this bench.
- Light: at night under room light the IR pair is nearly black at the daylight 4 ms / gain 64
  (mean 17/255) and OpenVINS tracks noise ("platform moving too much"), so the default is auto
  exposure (went to 30 ms / gain 200, mean 80). In daylight try `--rs "--exposure 8000 --gain 64"`.
- The D430 needs a hardware reset after the depth supervisor (opens, then no frames):
  `rs_ir_pub.py` does it on start.
- First run (Nov 17, still bench, night): initialised at once, 3 mm drift in 20 s, pose at
  ~184 Hz; CPU: OpenVINS 60 % of a core, IMU reader 23 %, camera 12 %.
- **Diverged as soon as the bench was moved** (100+ m) with the first config. Debugged offline:
  `./vio_bench.sh --record 90` on the Jetson (IMU + IR pair only, ~9 MB/s; never record open-ended
  next to live OpenVINS: 5 GB in 10 min stalled the Jetson), copy to `data_bench/`, then
  `python3 real/jetson/cam_imu_check.py data_bench/rec_<time> --plot out.png` (Jazzy sourced):
  camera vs gyro rotation correlate 0.8-0.9 per axis with slope ~1 and the IMU 5 ms ahead, i.e.
  mounting rotation, gyro signs and timestamps are right. Replaying the recording through the
  laptop's OpenVINS reproduced the divergence; the sim's tracker settings diverged too. Fixed by
  turning off online camera-IMU extrinsic and time-offset calibration and tripling the IMU noise:
  bounded, ends 0.15 m from the start after ~90 s of hand motion, still periods within 2-9 mm.
- **Jumped to kilometres when the micro-USB cable was unplugged mid-run** (live test 2026-11-17,
  bounded within 0.5 m for the first 93 s). Cyclone DDS had bound to the USB link (l4tbr0); with it
  gone every IMU/image message failed to send (`ddsi_udp_conn_write ... failed` in the log) and
  OpenVINS starved. `vio_bench.sh` now runs the container with `ROS_LOCALHOST_ONLY=1`, so
  plugging or unplugging the cable (or Wi-Fi dropping) no longer touches VIO.
- **Lost track during fast moves** (live, 2026-11-17: fine for 100 s, then ran off to 1 km).
  OpenVINS needs ~31 ms per frame still and 45-55 ms moving on the Nano (budget 66 ms at
  15 Hz), with spikes to 130 ms in fast motion; the 30 ms indoor exposure also blurs fast moves.
  A 60 s recording of similar motion replays fine on both the laptop (ends 0.71 m from the
  start) and the Jetson (0.55 m), so it is a margin problem, not a wrong setting. Once lost,
  OpenVINS never recovers: `vio_view.py` now restarts it when the pose moves faster than 5 m/s
  for 0.5 s or gets 30 m from the start (`--reset-speed`, `--reset-dist`); hold the bench still
  and it re-initialises. `replay_jetson.sh <rec> <cfg dir> <log>` replays a recording on the
  Jetson to test configs at the Nano's real speed.
