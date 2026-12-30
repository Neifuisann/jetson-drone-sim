# Lidar: YDLIDAR S2 Pro on the Jetson (ROS 2)

What the scans are used for (map-relative position fixes, obstacles for PX4): [lidar-loc.md](lidar-loc.md).
Record them with the bench: `vio_bench.sh --record N --lidar`.

Set up and measured Nov 16 2026. Node `real/jetson/ydlidar_s2.py`, viewer `real/jetson/scan_view.py`.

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

**Damaged data in flight (2026-12-24, flight #18):** clean on the ground, 24-94 % bad packets in the air, framing errors but no overruns. RTH stood still because of it
([journal 40](journal/2026-12-22_map-lock-and-vio.md)). The check line "Lidar wire" shows bad packets now and the worst since the start. To find the wire: lidar running, motors off, bend the ground wire
(pin 9), the data wire (pin 10) and the lidar's own plug one at a time and watch this count; a good wire stays at 0 bad:

```bash
ssh jetson 'while sleep 1; do cat /dev/shm/drone_vio/.lidar_link.json; echo; done'
```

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
`inf` = no echo, `nan` = not measured: lost packet or something nearer than `range_min`, since 2026-12-24), one message per revolution, like the sim's `/scan`. The node also publishes a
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

Check on the drone (2026-12-02, lidar on the top mast, `real/jetson/lidar_check.py`: host Python, no ROS,
10 s per run; the port must be free):

| M-C | Turns | Samples / turn | No echo | 1-deg bins with an echo | Bad packets |
|---|---|---|---|---|---|
| not driven (pwm2 not exported after boot) | 18.52 Hz | 162 | 85 % | 7 % | 0 of 1089 |
| held high (node default) | 6.08 Hz | 493 | 80 % | 22 % | 0 of 852 |

The link is clean. Only ~100 valid points per turn at 6 Hz (290-330 on the bench, Nov 16), and the
lidar's front 330-30 deg had 0 % echoes in both runs; no hand seen. Recheck (15 s, 6.08 Hz, 0 bad of
1276): a hand at ~30 cm in front was seen in 96-97 % of turns at 340-30 deg, 0.18-0.43 m (median
0.29 m), ~13 echoes per 10 deg per turn, and the share without echo fell to 72.5 %. So the front was not
blocked: the empty sectors (front in the first runs, 210-270 deg in the recheck) faced nothing within
range (half the ranges here were 7-11 m, the edge of what it reaches) or glass / dark surfaces. The low
point count follows the room, not the lidar.
Note: after a Jetson boot pwm2 is not exported, so the lidar spins at ~18.5 Hz until ydlidar_s2.py runs.

## Motor speed: two speeds only, 10 Hz needs a buffer on M-C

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
