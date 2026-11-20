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
runs **ArduPilot 4.8.0**, not the drone's PX4: a MicoAir743v2 until Nov 17, an **Omnibus F4 Pro**
(MPU6000) since Nov 18 (see "New FC, fixed exposure, camera-IMU time offset" below).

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

**RTL8812EU (the wfb-ng card, 0bda:a81a) as the Wi-Fi adapter** (Nov 18). One driver for both jobs:
svpcom's `rtl8812eu` (laptop clone `~/rtl8812eu`):
`git archive --prefix=8812eu/ HEAD | ssh jetson 'cd ~/drv && tar x'`, then on the Jetson
`cd ~/drv/8812eu && make -j4 ARCH=arm64 KSRC=/lib/modules/$(uname -r)/build` (~15 min), then
`sudo bash scripts/install_8812eu.sh`. Switch jobs with `sudo bash scripts/wifi_mode.sh wifi|wfb|status`
(reloads the driver; `wfb` refuses when your ssh comes in over this card, `--force` to override).
- **5 GHz only in practice**: it hears 37 APs on 5 GHz (best 77 %) and 1 on 2.4 GHz (9 %), so the
  Mikudayo hotspot runs on 5 GHz now (-33 dBm, 650 Mbit/s VHT80 2x2 next to the bench). Its USB is 2.0.
- **80 MHz is fine on this card** (the 8821cu stalled there): Jetson -> laptop over ssh, both on the
  hotspot, 300 MB at 10.8 MB/s and 1 GB at 13.6 MB/s (seconds between 7.6 and 22.8), no stall, link
  at 866 Mbit/s VHT80 throughout. Every byte crosses the air twice through the phone, so the
  hotspot sets that number; it already beats the 8821cu's best (10.8 MB/s at 40 MHz).
- svpcom builds with wfb-ng's power options as the default (`rtw_tx_pwr_by_rate=0`,
  `rtw_tx_pwr_lmt_enable=0`: flat power per rate, no limit table). `/etc/modprobe.d/8812eu.conf`
  sets both to 1 for Wi-Fi; `wifi_mode.sh wfb` loads with 0/0.
- Auto connect/retry/startup: the driver loads at boot by USB ID; all Wi-Fi profiles are
  autoconnect with unlimited retries and no band lock (Mikudayo was saved as 2.4 GHz-only); and
  `wifi-watchdog.service` (`real/jetson/wifi_watchdog.sh`, enabled at boot) runs `nmcli dev connect`
  whenever the card sits disconnected with APs in view. NetworkManager alone is not enough: after an
  association timeout (weak signal, hotspot off) it decides the password is wrong and blocks that
  profile until someone activates it by hand. The watchdog also loads/reloads the driver or
  re-plugs the USB device when the card hangs, and leaves wfb mode alone. Logs:
  `journalctl -u wifi-watchdog`. To keep the card off: `sudo systemctl stop wifi-watchdog` first.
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
  (mean 17/255) and OpenVINS tracks noise ("platform moving too much"); auto exposure went to
  30 ms / gain 200 (mean 80). Since Nov 18 the default is a fixed exposure for the hall in daytime
  (below); at night use `--rs "--exposure 0"` or sweep again.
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

### New FC, fixed exposure, camera-IMU time offset (Nov 18)

**FC IMU.** The bench FC is now an Omnibus F4 Pro (ArduPilot 4.8.0, `usb-ArduPilot_omnibusf4pro_*`,
MPU6000 on SPI, INS_GYRO/ACCEL_FILTER 20 Hz, SCHED_LOOP_RATE 400, FC arrow still to the camera's
right). Its F4 build sends no HIGHRES_IMU, so `fc_mavlink_imu.py` now picks the message itself
(`--source auto`: HIGHRES_IMU if it shows up within 3 s, else RAW_IMU). RAW_IMU arrives at 200 Hz,
every sample unique, gyro rounded to 1 mrad/s and accel to 1 mg. Still: gyro bias 2-6 mrad/s
(the FC does not remove it), |accel| 9.91-9.96 m/s2; the FC reports "3D Accel calibration needed".

**Exposure: fixed 3000 us, gain 160** (`vio_bench.sh` default). Sweep with the bench on its spot
facing the hall, daytime, projector off (`scripts/realsense_ir_check.py --reset --width 640 --height
480 --exposures ... --gains ...`, now takes lists): 3000/160 gives mean grey 69 with only the doorway
and ceiling lamp clipping (3 %), 1.8 px blur at 90 deg/s; 4000/128 is as bright and as clean but
blurs 2.4 px. Fixed rather than auto: the camera's frame stamp sits at a fixed point of the exposure,
so a changing exposure would move the camera-IMU time offset under OpenVINS. Re-sweep at night or
in a different place (facing the windows, 4000/128 saturated most of the image).

**Camera-IMU time offset: +13.3 ms** (IMU stamps lag the camera's; `timeshift_cam_imu` /
OpenVINS `calib_cam_timeoffset`, t_imu = t_cam + 13.3 ms), plus the measured camera-IMU rotation.
Kalibr was the plan, but its target cannot be shown on the laptop screen: the D430's IR cameras see
the LCD at almost no contrast (LCD pixels do not block near-infrared and the backlight has none).
Kalibr needs a laser-printed AprilGrid (toner is black in IR); the pieces are in `real/kalibr/`
(slim Noetic Dockerfile, `rec_to_kalibr.py` to turn a recording into Kalibr's input folder, camera
and IMU yamls), not run yet. Measured targetless instead:

1. `./vio_bench.sh --record 75` on the Jetson, bench still for 3 s, then turned by hand around all
   three axes for a minute while it keeps seeing the hall. Copy to `data_bench/`.
2. `python3 real/jetson/cam_imu_check.py data_bench/rec_<time> --solve-rotation --plot out.png`
   (Jazzy sourced): camera rotation per frame pair from KLT tracks (now a pure-rotation fit, half the
   noise of the old essential matrix; `--essential` for near scenes), gyro bias from the still start,
   then the time shift (0.5 ms grid + parabola) and the rotation (Kabsch) that best map the gyro onto
   the camera.

| Recording | Shift | Each half | Camera vs gyro | Rotation vs nominal "right" |
|---|---|---|---|---|
| rec_20261118_070331 (75 s) | +13.3 ms | +13.1 / +13.5 ms | r = 1.00, rms 0.013 rad/s | 4.3 deg |
| rec_20261118_070935 (45 s, fresh start) | +13.3 ms | +13.3 / +13.2 ms | r = 1.00, rms 0.017 rad/s | 4.4 deg (0.4 deg from the first) |

OpenVINS run with online offset estimation from 0 settled at +11 to +12 ms on the first recording,
which agrees. Likely makeup: ~8 ms of ArduPilot's 20 Hz low-pass plus USB/MAVLink delay that the
least-delay clock mapping does not remove. The mean rotation is `--imu-rot bench` in
`rs_ir_pub.py` (`ROTATIONS_FLU`); `vio_bench.sh` passes it and `--timeshift 0.0133` by default.
Translation FC-camera is still unmeasured (0). Re-measure after changing the FC, its filters, the
IMU message or the exposure.

**Open: VIO diverges with this FC.** Replaying both recordings through OpenVINS (laptop, one at a
time) ends hundreds of metres to kilometres off with the measured calibration, and also with the old
settings (offset 0, nominal rotation) in 3 of 4 runs; the drift grows smoothly from ~5 s into the
motion, like an IMU the filter believes too much. Runs are chaotic (the same config gave 0.6 m and
22 m), so single replays prove little: a 2.5 % gyro scale change or a faster accel bias walk once
stayed within 3 m. Suspects: the uncalibrated accelerometer (do the FC's accelerometer calibration
first), the camera seeing 2-3 % more rotation than this gyro (MPU6000 scale tolerance), and IMU
noise values that were tuned for the previous FC.


### RealSense on USB 2 for the drone (Nov 19)

USB 3 is not trusted on the drone (link stability under vibration), so the D430 now runs on a USB 2
link. On the Nano all four USB-A ports sit behind one onboard hub, and its USB 2 side
(bus 1, 480 Mbit/s) also carries the Wi-Fi radio (RTL8812EU) and the FC's USB serial: the camera
shares one USB 2 bus with Wi-Fi. Firmware 5.17 on USB 2.1 offers the IR pair and depth at 640x480 @
6/15/30, 480x270 @ up to 60, 848x480 @ up to 10. IR and depth come from one sensor, so they must use
the same resolution and rate.

Measured with `real/jetson/rs_usb_check.py` (it counts gaps in the camera's own frame counter, the
longest gap between frames, left/right pairs out of step, and stalls). Fixed exposure 3000 us,
projector off:

| Camera streams (640x480) | Camera MB/s | Other load | Result |
|---|---|---|---|
| IR pair @ 15 | 9.2 | none | clean, 2 % CPU |
| IR pair + depth @ 15 | 18.4 | none / 19 MB/s Wi-Fi upload, 120 s | clean |
| IR pair + depth @ 15 | 18.4 | 2-way Wi-Fi (16 + 3 MB/s) + all 4 cores busy, 300 s | **clean, 0 drops, max gap 70 ms** |
| IR pair + depth @ 15, through `rs_ir_pub.py` into ROS | 18.4 | same, 15 min | **clean: every 5 s report 15.0 Hz, 0 drops, 0 stalls**, publisher ~6 % of a core |
| IR pair @ 30 | 18.4 | 18 MB/s Wi-Fi upload, 90 s | clean (same traffic as IR + depth @ 15) |
| IR pair + depth @ 30 | 36.9 | none | clean |
| IR pair + depth @ 30 | 36.9 | 19 MB/s Wi-Fi upload | **camera starved: 17 s gaps, 133 stalls**; Wi-Fi kept its rate |

(Depth is 2 bytes per pixel: IR pair + depth at 640x480 @ 15 = 4.6 + 4.6 + 9.2 MB/s.) The bus
gives out between ~37 MB/s in total (camera 18.4 + Wi-Fi 19: clean for 20 min) and ~43 MB/s (see the
projector rows below), and when it is oversubscribed the camera loses, not Wi-Fi. Hence **640x480 @
15 fps native, IR pair + depth** (`rs_ir_pub.py` defaults now: `--fps 15`, depth on, `--no-depth` for
IR only). The old setup (30 fps, every other frame published) would double the camera's USB traffic
for the same 15 Hz. Without a limit, the most Wi-Fi this radio carried already put the bus right at
the clean edge, so Wi-Fi is now capped (`wifi_cap.sh`, below). The camera's frame
stamp is its own clock (global time domain), so the extra transfer time on USB 2 (stamp lag 62 ms at
15 fps, which is one frame period: the camera spreads each frame over the whole period) does not move
the stamps. It does make the VIO output about 30 ms later than at 30 fps. The +13.3 ms camera-IMU
offset was measured at 30 fps on USB 3; re-measured at 15 fps on Nov 20 (below): it follows the
exposure, not the frame rate, so +13.3 ms should still hold at 3000 us (a daytime run would confirm it).

Depth: `/camera/depth/image_rect_raw` (16UC1, mm, left-IR frame, same stamp as the IR pair). Passive
stereo, because the projector stays off for VIO (its dots move with the camera). It works on textured
surfaces and is weak on blank walls. **Projector alternating** (dots for depth, clean IR for VIO: `emitter_on_off`, every other frame
lit, each frame's metadata says which, as the boot depth service does) needs 30 fps of all three
streams to keep 15 Hz of clean IR. Measured with `rs_usb_check.py --alternate` next to two-way Wi-Fi
(~9 MB/s out + ~6 MB/s in) and all cores busy, 120 s each:

| 30 fps, alternating | Camera MB/s | Clean IR pairs (VIO) | Lit depth |
|---|---|---|---|
| 480x270 | 15.6 | 15.0 Hz, max gap 82 ms | 15.0 Hz |
| 640x360 | 27.6 | 2.4 Hz, gaps 2.6 s | 1.5 Hz |
| 640x480 | 36.9 | **0 Hz for 106 s** | 0 Hz |

Only 480x270 fits, and that would cut the VIO's images to fewer pixels (fx ~240 vs 385, 270 rows vs
480). VIO comes first, so it stays 640x480 clean IR + passive depth.

**Self-recovery in `rs_ir_pub.py`** (all tested on the Jetson, 2026-11-19):
- No frameset for `--stall` s (default 1): reopen the pipeline, then hardware-reset, then retry with
  backoff, forever, until frames flow. Camera hardware-reset from outside mid-stream: back in ~4.5 s.
  Bus overloaded on purpose (30 fps + Wi-Fi): reopened/reset until the Wi-Fi load ended, then back at
  full rate by itself.
- librealsense also reconnects by itself after the camera drops off the bus, and the frames simply
  resume, but the **camera comes back with its defaults: projector on, auto exposure** (seen: 8.5 ms /
  gain 16, dots in the IR). So the publisher checks projector/exposure/gain every 2 s, and right away
  when the frame counter restarts, re-applies them and skips 0.3 s of frames. Projector switched on
  from outside: fixed within 2 s.
- The log line every 5 s: rate (IR and depth), stamp lag, dropped frames (counter gaps), split
  pairs (skipped), stalls, reopens, restarts, settings fixes. Any non-zero count is worth a look.
- Kernel side already in place: USB autosuspend off for every device (`99-usb-always-on.rules`).

Hardware notes: short cable, a strain relief or glue on both plugs (a micro-disconnect costs
~4.5 s without images), and no big file copies over Wi-Fi while flying. The tests used the most traffic this
radio carried here (~19 MB/s).

**Wi-Fi cap** (`real/jetson/wifi_cap.sh`, installed in /usr/local/sbin, re-applied every 20 s by
`wifi-watchdog`, so it survives reconnects, driver reloads and reboots): out 64 Mbit/s (HTB, packets
under 512 B in their own priority class: SSH, MAVLink, ACKs), in 40 Mbit/s (this kernel has no
ingress qdisc or policer: iptables `hashlimit` drops TCP segments of 1000 B and up above the rate and the
sender's TCP slows down). Wi-Fi then stays at or below ~13 MB/s, and camera + Wi-Fi at ~31 MB/s,
under the ~37 MB/s that was clean for 20 min. For big copies on the ground: `sudo wifi_cap.sh off`
(until reboot or `on`); `wifi_cap.sh status` shows the counters. Install/update:
`sudo install -m 755 wifi_cap.sh wifi_watchdog.sh /usr/local/sbin/ && sudo systemctl restart wifi-watchdog && sudo wifi_cap.sh on`.
Gotcha: in byte mode `hashlimit` refuses a burst smaller than one second of its rate.

**wfb-ng in flight:** no cap needed, and this one stands aside (it skips monitor mode; the
mode switch reloads the driver, which drops the qdisc). wfb's USB traffic is its configured video
bitrate plus FEC, a few MB/s. In monitor mode the card also hands the Jetson every frame it hears on its
channel, including other networks' traffic, which no cap can stop because it has already crossed USB. Pick
a quiet channel and check once with wfb running: `rs_usb_check.py --streams ir:640x480@15,depth:640x480@15
--seconds 120` (not measured yet).


### Camera-IMU offset at 15 fps, Kalibr target (Nov 20)

**Time offset follows the exposure: about 14.8 ms - exposure / 2.** Two recordings at 640x480 @ 15
on USB 2 (`./vio_bench.sh --record 75 --rs "--exposure E --gain G"`, bench turned by hand), at night
under room light, solved as above with `cam_imu_check.py --solve-rotation`:

| Recording | Exposure / gain | Mean grey | Shift | Each half | Camera vs gyro |
|---|---|---|---|---|---|
| rec_20261119_171427 | 3000 us / 160 | 18 | +15.6 ms (fixed rotation +16.8) | +19.7 / +12.4 ms | r = 0.70-0.87, camera = 0.73-0.80 x gyro, rms 0.13 rad/s: **too dark to trust** |
| rec_20261119_171609 | 20000 us / 248 | 35 | **+3.4 ms** (fixed rotation +4.3) | +2.3 / +4.2 ms | r = 0.93-0.99, camera = 1.00-1.04 x gyro, rms 0.06 rad/s |

From 3 to 20 ms of exposure the shift dropped by ~10 ms, about half the 17 ms difference (8.5 ms):
the D430's frame stamp sits at the **end** of the exposure, so the middle of the exposure (what the
camera actually sees) is stamp - E/2. With the IMU path delay d: shift = d - E/2, and the daytime
+13.3 ms at 3 ms gives d = 14.8 ms, which predicts +4.8 ms at 20 ms (measured +3.4 / +4.3). The
frame rate does not enter (global-time stamps; 30 vs 15 fps only changes the transfer lag, which is
not in the stamp), so **the default `--timeshift 0.0133` stays right for the fixed 3000 us
exposure**; the dark 3000 us run (+15.6, halves 7 ms apart) does not contradict it. For another
fixed exposure E (s) pass `--timeshift` = 0.0148 - E/2; with auto exposure (`--rs "--exposure 0"`)
the offset wanders by up to half the exposure range, one more reason to keep it fixed. Worth one
daytime 3000 us run at 15 fps to close it. The solved rotation was 11 and 18 deg from the Nov 18
one on these runs (slow, mostly single-axis motion leaves it poorly constrained; the Nov 18 runs
agreed within 0.4 deg), so `--imu-rot bench` is unchanged.

Gotcha found on the way: `./vio_bench.sh --record` run from a terminal (`ssh -t`) wrote nothing.
`timeout` puts `ros2 bag record` in a background process group, it touched the tty and sat stopped
(SIGTTIN/SIGTTOU, state `T`). Its stdin is now `/dev/null`.

**Kalibr.** The `kalibr` image is built on the laptop (`real/kalibr/Dockerfile`, 4.5 GB; it needed
`python3-wxgtk4.0`, which the calibrators import even with `--dont-show-report`). Target:
`real/kalibr/aprilgrid_6x4_33mm_A4.pdf` (6 x 4 tag36h11, 33 mm tags, spacing 0.3, A4 landscape,
11-13 mm margins) and `real/kalibr/aprilgrid.yaml`. Kalibr's own `kalibr_create_target_pdf` fails in
this image (its caption needs TeX); the PDF was made with the caption call stubbed out. Dry run of the
whole chain on a target-less recording reached the target detection ("Need min. one observation").

1. Laser-print the PDF at 100 % (not "fit to page"), tape it flat to a stiff board, measure one tag's
   black edge and fix `tagSize` in `aprilgrid.yaml` if it is not 33.0 mm.
2. Light: the target must be bright in IR at the fixed exposure (a lamp on it; mean grey ~60+), so the
   camera-IMU part sees the same 3000 us as VIO, without blur.
3. `./vio_bench.sh --record 90` on the Jetson with the target 0.4-1 m in front: 3 s still, then move
   the bench (camera) so the target is seen by both cameras from many angles, tilted up to ~45 deg,
   near and far, in all image corners; for the IMU part also excite all 3 rotation and 3 translation
   axes, not too fast. Copy to `data_bench/`.
4. On the laptop (Jazzy sourced):
   ```
   python3 real/kalibr/rec_to_kalibr.py data_bench/rec_<time> real/kalibr/work/<name> --skip 3
   real/kalibr/kalibr.sh rosrun kalibr kalibr_bagcreater --folder <name> --output-bag <name>.bag
   real/kalibr/kalibr.sh rosrun kalibr kalibr_calibrate_cameras --bag <name>.bag --target aprilgrid.yaml \
       --models pinhole-radtan pinhole-radtan --topics /cam0/image_raw /cam1/image_raw --dont-show-report
   real/kalibr/kalibr.sh rosrun kalibr kalibr_calibrate_imu_camera --bag <name>.bag --target aprilgrid.yaml \
       --cam camchain_d430.yaml --imu imu_fc.yaml --dont-show-report
   ```
   (The bare command name is not on the image's PATH: keep `rosrun kalibr`.) The IR streams are factory-rectified, so the
   camera run should give near-zero distortion and fx ~385; the camera-IMU run gives a second,
   target-based `timeshift_cam_imu` (expect ~+13 ms at 3000 us) and `T_cam_imu`, including the
   translation that is still 0.

**Kalibr run, Nov 20 (night, lamp-less room light, 3000 us / gain 160).** Target printed at ~91 %
("fit to page"): tags measure **30.0 mm** (`tagSize: 0.030`; the spacing fraction is unchanged). The
target is a mid grey at 3000 us but detects fine (OpenCV with `markerBorderBits=2` found 19 of 24 tags
in a still frame; 8000 us found 1). `./vio_bench.sh --record 90` with the target propped up and the
bench moved around it -> `data_bench/rec_20261119_174217` (a first try died with the bench's power;
its empty folder is still on the Jetson, root-owned). `rec_to_kalibr.py --skip 3` -> 432 stereo
pairs at 5 Hz. Results and reports in `real/kalibr/results_20261120/`.

Two Kalibr gotchas in this image: cam1's automatic focal-length init failed and the manual-init
prompt then read garbage from the non-interactive stdin, so feed it the guess:
`printf '385\n385\n' | real/kalibr/kalibr.sh rosrun kalibr kalibr_calibrate_cameras ...`; and this Kalibr
estimates the time offset by default (`--time-calibration` is not a flag; `--no-time-calibration`).

| Stereo calibration (pinhole-radtan) | Factory (OpenVINS uses this now) | Kalibr cam0 | Kalibr cam1 |
|---|---|---|---|
| fx / fy | 385.0 / 385.0 | **393.9 / 393.4** (rerun 392.7 / 392.3) | **394.6 / 394.1** (rerun 393.6 / 392.9) |
| cx / cy | 316.4 / 237.9 | 315.8 / 236.1 | 308.7 / 232.3 (with a 1.1 deg yaw of cam1, which it trades against) |
| k1 / k2 | 0 / 0 | 0.053 / -0.032 | 0.041 / 0.020 |
| baseline | 49.94 mm | 50.12 mm | |
| reprojection 1 sigma | | 0.33 / 0.25 px | 0.31 / 0.23 px |

(414 of 432 views detected; Kalibr keeps 75-81 by information gain, so reruns differ by ~1 px in f.)
**The focal length is ~2.3 % longer than the factory value.** Focal length does not depend on the tag
size, and the baseline matching the factory one to 0.4 % says the 30 mm tag size is right. It
explains the Nov 18 finding that "the camera sees 2-3 % more rotation than this gyro": re-solving
rec_20261119_171609 (`cam_imu_check.py`) with Kalibr's fx moves camera/gyro from 1.04 / 1.03 / 1.00
(x / y / optical axis) to 1.02 / 1.01 / 0.99. Only x and y were off and the optical axis was not, the
signature of a focal length error rather than an MPU6000 scale error. It is a strong suspect for the
open VIO divergence (a 2.5 % gyro scale change once stayed within 3 m); not tested in OpenVINS yet.

| Camera-IMU (kalibr_calibrate_imu_camera, Kalibr camchain above, `imu_fc.yaml`) | Result |
|---|---|
| time shift (t_imu = t_cam + shift) | **+13.8 ms** (cam0), +14.1 ms (cam1): the targetless +13.3 ms and the 14.8 ms - E/2 rule hold at 15 fps |
| rotation vs the Nov 18 targetless one (`--imu-rot bench`) | 4.4 deg (vs nominal "right" 3.4 deg) |
| IMU in the left IR camera frame (right, down, forward) | 87, 60, 6 mm (first measurement; check with a ruler) |
| residuals | reprojection 0.41 / 0.39 px mean, gyro 0.6 mrad/s, accel 0.009 m/s2 |

Not applied to VIO yet: `rs_ir_pub.py --write-calib` still writes the factory intrinsics, the
`bench` rotation and zero translation into the OpenVINS config at every start.

**Kalibr calibration in OpenVINS, replayed on the laptop (Nov 20).** `real/kalibr/ov_calib_configs.py`
writes three calibration sets onto the current estimator and IMU-noise settings (those of
rec_20261119_174217), and `real/jetson/replay_laptop.sh <rec> <cfg dir> <log> <ROS domain>` replays a
recording through the laptop's OpenVINS in real time (4 in parallel, each on its own domain). The
timeshift is held per recording (13.5 ms at 3000 us, 4.5 ms at 20000 us), so only the geometry
differs. FAC = factory intrinsics + `bench` rotation + zero translation (what VIO uses now); INTR =
Kalibr intrinsics/distortion and stereo geometry but the old rotation and zero translation; KAL =
everything from Kalibr. End / max distance from the start, 3 runs each (the bench ends near where
it started):

| Recording | FAC | INTR | KAL |
|---|---|---|---|
| rec_20261119_171609 (turned in place, 20000 us) | 0.29 / 0.88 m (x3) | 0.44 / 0.96 m (x3) | **0.07 / 0.73, 0.17 / 0.72, 0.07 / 0.73 m** |
| rec_20261119_174217 (Kalibr target run, moved 0.3-1 m) | 0.09 / 0.28 m (x3) | 0.08 / 0.29 m (x3) | 0.09 / 0.29 m (x3) |
| rec_20261118_070331 (Nov 18, hall) | 0.8 / 2.5, 14 / 16, 1433 / 1492 m | 24, 314, 314 m | 35, 163, 35 m |
| rec_20261118_070935 (Nov 18, hall) | 4.2 m (x3) | 53, 3.2, 53 m | 1.7, 6.9, 11.9 m |

- On tonight's recordings every set stays bounded. KAL ends closest on the in-place run (0.07 m vs
  0.29 m factory, all 3 runs) and ties on the target run.
- INTR is worse than FAC. Kalibr's intrinsics only fit together with its own extrinsics (cam1's cx
  trades against a 1.1 deg yaw of cam1, and the old rotation was solved with the wrong fx), so use
  all of Kalibr or none of it.
- The Nov 18 recordings diverge with every set, so the focal length was not their cause. Their IMU
  differs: |accel| at rest is **9.91-9.92 m/s2**, against 9.77-9.81 tonight. Local g is about 9.78,
  so on Nov 18 the accelerometer read ~1.3 % high; the FC asked for "3D Accel calibration" then
  and did not tonight. With a hall full of far features, translation rests on the accelerometer.
  Those two recordings are not a fair test of anything any more; record new ones in the hall in
  daylight.

**Kalibr calibration is the default now** (`vio_bench.sh --calib kalibr`; `--calib factory` for the
old behaviour). `rs_ir_pub.py --write-calib` still runs first (camera reset and check), then the
container copies `openvins_bench/imucam_kalibr_20261120.yaml` over `kalibr_imucam_chain.yaml` with
`--timeshift` (default now from the exposure, 14.8 ms - E/2; see below). It refuses `--rs "--width/--height"`:
the file is for 640x480. Copy the new yaml with `sync.sh` (or scp over Wi-Fi without the cable).

Live test, Nov 20 01:15, night room light, 3000 us / gain 160, through the **Bench VIO** launcher:
initialised in place, ran 10 min without a restart (camera 15.0 Hz, 0 drops; OpenVINS 25-33 Hz
per update, ~5 ms behind). Hand-carried loop from a marked spot and back: **3.6 m of path, up to
0.75 m away and 0.29 m up, several half turns of yaw, back on the mark ending 0.05 m from the start**
(about 1.4 % of the path), heading within ~2 deg. A first "loop" was not captured (the bench had
not moved while VIO ran). Still to do: the same in the hall in daylight, where it diverged on Nov 18
(with an uncalibrated accelerometer then).

### Kalibr re-run at school, VIO scored against the target (Nov 20, day)

Same bench, same print, school work area (big room, ceiling lamps), 3000 us / gain 160 (target
mean grey 30, a bit brighter than the night run's 18), `./vio_bench.sh --record 90` with the target
leaning on a laptop -> `data_bench/rec_20261120_103253` (15.0 Hz, 0 drops). Results in
`real/kalibr/results_20261120/school/`.

- **Kalibr's tag detector found nothing** in the raw frames (the target spanned only 25..44 grey,
  against 29..74 the night before). `rec_to_kalibr.py --stretch` (per-image grey-level stretch, no
  pixel moves) -> tags in 394 of 432 frames.
- **The print was creased down the middle and not taped flat**, and that spoils the camera
  calibration: fx/fy **403.3 / 404.2**, k1 0.18 (night: 393.9 / 393.4, k1 0.05), reprojection
  0.73 px (night 0.33). Per-corner PnP residuals form a ridge down the grid's middle columns (up to
  2.3 px) where the night run's are flat (0.2-0.5 px). Not a camera change: the night calibration
  stands. Tape the target flat to something stiff before recording.
- Camera-IMU with the **night's camchain** on this recording: **time shift +13.5 ms** (night
  +13.8, targetless `cam_imu_check.py` on the same recording +13.4): repeatable. Rotation 2.7 deg
  from the night's (mostly pitch) and translation (83, 43, -30) mm vs (87, 60, 6), with twice the
  residuals: bent-target bias, see the VIO check below.

**VIO against the target.** A calibration recording is also ground truth: the AprilGrid gives the
camera pose in every frame that sees it. `real/kalibr/export_corners.py` (in the kalibr image,
`kalibr.sh` copies it into `work/`) writes the detected corners; `real/kalibr/ov_vs_target.py`
solves the camera pose per frame (PnP, night intrinsics), aligns an OpenVINS run's camera
trajectory to it (rigid, then similarity for the scale) and prints ATE, scale and rotation rms.
OpenVINS writes timestamped poses only when `save_total_state` and `filepath_est` are given as ROS
parameters (`-p save_total_state:=true -p filepath_est:=...`; the yaml keys are ignored). Laptop
replays, 4 in parallel, 2 runs each, the bench moved within 0.46 x 0.32 x 0.46 m of the target:

| Config (on the current Kalibr default) | ATE | Scale | Rotation rms |
|---|---|---|---|
| Kalibr night calibration (default) | **1.4 / 1.5 cm** | 0.999 / 1.000 | 1.8 / 1.8 deg |
| factory calibration | 1.7 / 2.4 cm | 1.004 / 1.008 | 2.4 / 2.9 deg |
| today's camera-IMU extrinsics | 1.5 / 1.6 cm | **0.981 / 0.974** | 1.7 / 1.8 deg |
| gravity_mag 9.78 | 1.5 / 1.6 cm | 1.000 / 0.994 | 1.8 / 2.0 deg |
| IMU noise x0.5 / x2 | 1.5 / 1.5, 1.5 / 1.7 cm | 1.000, 0.999 / 0.990 | 1.8, 1.7 / 2.1 deg |
| up_*_sigma_px 1.0 | 1.5 / 1.5 cm | 1.007 | 1.8 deg |
| num_pts 200 | 1.4 / 1.4 cm | 0.990 | 1.8 deg |

- The night calibration is the best or tied; factory is the worst. Today's extrinsics get the scale
  2-3 % wrong, so their 2.7 deg difference is the bent target, not a camera that moved. Nothing
  changed in `vio_bench.sh`.
- The tuning knobs all tie at 1.4-1.7 cm: a slow 0.5 m motion in front of a near target cannot tell
  them apart. Tuning needs a harder recording (walking loops in a big room or the hall).
- OpenVINS initialised 26 s into the recording, when the bench first moved after a long still start.

### Walking loops at school: exposure matters more than tuning (Nov 20, day)

**Live loop, 3000 us / gain 160** (`vio_bench.sh` default, started over Wi-Fi, cable pulled): no restarts,
no link drops, heading back within 2 deg, but **2.6 m off at the end**, almost all of it a steady climb
(+2.1 m in 65 s of walking). OpenVINS estimated an x/y accelerometer bias of -0.17 / -0.30 m/s2 (the
Omnibus asks for an accel calibration). A recorded walk at the same setting
(`rec_20261120_110311`, not closed) reproduced it in every config: +2.4 to +3.4 m of height over
~47 m of path. `cam_imu_check.py` on it: **KLT keeps a median of only 78 corners** (10th pct 20; 313 on
the target recording) and only 987 of 1785 frame pairs gave a rotation: in this big dim room the
3000 us frames are black above the table (mean grey 24), so VIO leans on the IMU.

Exposure sweep on the bench there (`realsense_ir_check.py`, 640x480 @ 15): 3000/160 mean 34, snr 32;
**8000/160 mean 61, snr 58**; 12000/248 starts clipping the lamps. 8000 us blurs ~1.4 px at the
median walking turn rate (0.45 rad/s); time shift 14.8 - 4.0 = 10.8 ms.

**Closed loop at 8000 us / 160** (`rec_20261120_112708`, 179 s: 21 s still on the mark, walking to
106 s with one full turn, then on the mark again; first and last view correlate 0.96). Recorded
with `real/jetson/record_loop.sh`: it starts the recording, speaks the cues (hold still / go / head
back / put it on the mark / hold still / done) and shows them full screen on http://localhost:8092,
then copies the bag (over the cable if it is plugged back in). Earlier attempts with written
instructions and clock times failed (started off the mark, recording ended mid-walk, or the bench
never moved). Scored with `real/jetson/ov_loop_score.py` (end-to-start drift, since start == end),
laptop replays, 4 in parallel:

| Config (Kalibr calibration, timeshift 10.8 ms unless noted) | Drift (xy, z) | % of ~56 m path | Yaw |
|---|---|---|---|
| default settings, 2 runs | 0.73 m (0.23, +0.70), 0.88 m (0.29, +0.83) | 1.3, 1.6 | +0.5, -2.1 deg |
| factory calibration | 2.35 m (1.55, +1.76) | 4.0 | +1.2 |
| IMU noise x0.5 | 0.61 m (0.38, +0.48) | 1.1 | 0.0 |
| num_pts 250, fast_threshold 5, min_px_dist 10 | 0.68 m (0.15, +0.66) | 1.2 | +0.5 |
| IMU noise x2 | 0.75 m (0.51, +0.55) | 1.3 | -1.0 |
| gravity_mag 9.78 | 0.77 m (0.27, +0.72) | 1.4 | -1.7 |
| max_slam 40, max_clones 11 | 0.80 m (0.06, +0.79) | 1.4 | +0.2 |
| timeshift 8.8 / 12.8 / 13.8 ms | 0.86 / 0.78 / 0.91 m | 1.6 / 1.4 / 1.6 | -1.6 / -1.3 / +0.9 |
| up_*_sigma_px 1.0 | 1.43 m (1.23, +0.73) | 2.6 | +2.7 |

- **8000 us cut the climb from ~2.5 m to ~0.7 m** on a longer walk. The Kalibr calibration beats factory
  by 3x; pixel sigma 1.0 is worse. Everything else ties within the run-to-run spread (0.73 vs 0.88 m for
  the same config), so no estimator setting was changed.
- A small upward drift (~1.3 cm per metre walked) remains in every config: still open (accelerometer
  calibration on the Omnibus is the first suspect).

**`vio_bench.sh` defaults since then: `--exposure 8000 --gain 160`**, and `--timeshift` follows the
exposure in `--rs` when not given (0.0148 - E/2: 10.8 ms at 8000 us, 13.3 ms at 3000 us; 13.3 ms with
auto exposure or none given). Checked live on the Jetson: Kalibr calibration, 8000 us / 160,
timeshift 0.0108 s, initialised, 15 Hz with no drops. For bright places pass
`--rs "--exposure 3000 --gain 160"` (the offset follows).

