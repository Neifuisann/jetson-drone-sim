# Journal: Jetson test bench and VIO, Nov 16-20 2026

Dated lab notes, kept as written (numbers, dead ends, why each default is what it is). For how
things work now, read [../bench-vio.md](../bench-vio.md) and [../calibration.md](../calibration.md)
first; come here for the evidence behind a setting. Laptop-side tools mentioned here now live in
`real/laptop/` (the paths below are updated); "README" in old notes means this file.

## Wi-Fi, FC IMU, RealSense, OpenVINS (Nov 16-17)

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
- Laptop desktop icon **Bench VIO** (`real/laptop/bench-vio-laptop.sh`): starts VIO, tunnels and opens
  the browser viewer (`vio_view.py`, http://localhost:8091: tracked features, path from above,
  height); closing its window stops VIO and restarts the Jetson's depth service.
  The tunnel goes over the Jetson's Wi-Fi IP (asked from the Jetson, cached in ~/.cache/bench-vio)
  and re-opens itself if it drops; the USB cable is only the fallback. Not via
  `neifui-desktop.local`: the Jetson announces that name on the cable too, and with the cable in
  it resolves to 192.168.55.1, so the "Wi-Fi" tunnel died when the cable was pulled.

**FC IMU.** `real/jetson/fc_mavlink_imu.py` (standard library only; pymavlink no longer runs on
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
  `python3 real/laptop/cam_imu_check.py data_bench/rec_<time> --plot out.png` (Jazzy sourced):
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

## New FC, fixed exposure, camera-IMU time offset (Nov 18)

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
2. `python3 real/laptop/cam_imu_check.py data_bench/rec_<time> --solve-rotation --plot out.png`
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


## RealSense on USB 2 for the drone (Nov 19)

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


## Camera-IMU offset at 15 fps, Kalibr target (Nov 20)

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
rec_20261119_174217), and `real/laptop/replay_laptop.sh <rec> <cfg dir> <log> <ROS domain>` replays a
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

## Kalibr re-run at school, VIO scored against the target (Nov 20, day)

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

## Walking loops at school: exposure matters more than tuning (Nov 20, day)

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
with `real/laptop/record_loop.sh`: it starts the recording, speaks the cues (hold still / go / head
back / put it on the mark / hold still / done) and shows them full screen on http://localhost:8092,
then copies the bag (over the cable if it is plugged back in). Earlier attempts with written
instructions and clock times failed (started off the mark, recording ended mid-walk, or the bench
never moved). Scored with `real/laptop/ov_loop_score.py` (end-to-start drift, since start == end),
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


## 2026-11-21: wfb-ng link, belly camera, field-test window

Setup and current numbers: [../wfb-field.md](../wfb-field.md).

- wfb-ng (laptop checkout `~/src/wfb-ng` at 15dc77f) built on the Jetson without internet or sudo:
  bionic arm64 -dev .debs for libpcap/libsodium/libevent from ports.ubuntu.com, SHA256 checked against
  the Jetson's apt index, unpacked with `dpkg -x`. gcc 7.5 rejected two designated initializers in
  `rx.cpp` (`real/jetson/wfb_gcc7.patch`). `wfb_tun` links `-levent` (no `libevent_core` runtime on the Jetson).
- First link test: the air link worked (the laptop card counted 466 frames/s = the Jetson's injection rate),
  but both `wfb_rx` captured 0. Cause: `-p 0x20` parses as 0 (`atoi`), and the receivers lacked `-i 7669`.
  After the fix: video 426 packets/s, 0 lost, RSSI -15 dBm at 1 m; tunnel ping 5.7 ms mean.
- Belly camera icSpring 32e6:9221: MJPEG 1280x720 @ 30 = 6.5 MB in 6 s (1.1 MB/s on USB, desk scene); 640x480
  0.41 MB/s. `nvv4l2decoder mjpeg=1` + `nvv4l2h264enc` 3 Mbit/s: 213 frames in ~7 s, ~11 % of a core;
  `nvjpegdec` failed (streaming error -5). With VIO (IR pair + depth @ 15) + belly stream + wfb: `rs_ir_pub.py`
  15.0 Hz, 0 dropped, 0 stalls.
- D430 exposure in the hall (gain 160): 3000 us mean 31, 5000 us mean 39 / 0.6 % saturated, 8000 us mean 52 /
  0.95-1.1 %. Belly camera auto exposure: mean 84, 0 % clipped; auto white balance was off (5600 K, green), now
  set on by `belly_cam.sh`.
- SD card: 600 MB `dd` with fdatasync at 39.5 MB/s, so the bag's ~9 MB/s is not what stalled the Jetson on 2026-11-17.
- OpenVINS pose rate live: 7.5 Hz (spacing 0.133 s, std 2 ms) at `track_frequency: 15.0` with 15 fps input:
  every other frame is skipped. Not changed yet.
- Setting the clock (`date -s`, +19 h) during a live run reset OpenVINS ("speed 69586 m/s") and left
  `split 141, stalls 1` in the publisher counters. No further events in the following ~10 min.

## 2026-11-21: first wfb walk, ZUPT throughout, IR stream

Recording `rec_20261121_092048` (bench_gui.py over wfb, 8000 us / gain 160, Kalibr): two ~25 m out-and-back laps
in the hall, ~115 m, 150 s of walking, turns up to 2.6 rad/s, 2.2 s still at the start (the recorder started
6.0 s after the button) and 14 s still on the mark at the end. `cam_imu_check.py`: KLT median 393 corners,
camera-IMU shift +11.3 ms (10.8 used), camera = 0.98 x gyro, correlation 0.98-0.99.

Live VIO failed: it was already drifting at the bag start (still bench, -13 m), reset 4 times ("speed 5-6 m/s"),
no pose from 21 s to 164 s. Not CPU: OpenVINS update latency median 6 ms, p99 22 ms. Laptop replays
(`real/laptop/replay_laptop.sh`, configs `data_bench/opt_092048/cfg/`, 4 in parallel), end-to-start:

| Config | Runs | Drift | xy / z | Yaw |
|---|---|---|---|---|
| live (ZUPT only at start, track 15 Hz) | 2 | 86.9 m both, flies off when the bench stops | | -7.6 deg |
| + track_frequency 20 | 2 | 95 / 143 m | | |
| **zupt_only_at_beginning false** | 4 | **3.99 / 4.25 / 4.57 / 5.19 m** (3.5-4.6 %) | 2.9-4.4 / -2.7..-2.9 | -2.6..-9.1 deg |
| + track_frequency 20 | 2 | 5.04 / 6.92 m | 4.3-6.4 / -2.6..-2.7 | -9.7 / -15.2 deg |
| + time shift 11.3 ms | 3 | 600 / 2488 m (diverged at ~80 s), 4.46 m | | |
| + gravity 9.78 | 3 | 1443 / 1594 m (diverged at ~90 s), 5.28 m | | |

ZUPT throughout is now the bench default (`estimator_config.yaml`; `vio_bench.sh --to-fc` writes a copy with
true for the drone). The ~80-90 s divergences are the first turnaround near the start (standing, turning
at ~0.5 rad/s, a 1 s pause at 87 s). OpenVINS estimates accel bias -0.20 / -0.36 m/s2 on x/y there: the
Omnibus accelerometer is still uncalibrated ("3D Accel calibration needed" since 2026-11-18), the first
suspect for the z loss and the fragility.

Also today: IR preview as H.264 (ir_tap.py -> bench_ctl.py encoder -> tunnel -> UDP 5601, 1.0 Mbit/s measured);
laptop wfb supervisor (radio replug: back 4 s after the card reappeared); GUI start from the desktop icon in
its own systemd scope (GNOME killed it with the terminal); the recorder start waits for data in the bag.

## 2026-11-21: indoor exposure x gain sweep under the hall lamps (evening)

Why: outdoors (afternoon, `rec_20261121_101232`) needed 3000 us / gain 80, indoors under the lamps
the IR preview looked dark until 30000 us / gain 160 - a 20x range in exposure x gain, too wide for
one fixed setting. The D430's stereo imagers have no IR-cut filter (they see the room light), so the
question was how short an exposure still gives a usable image, not whether more light is needed.

`realsense_ir_check.py --reset --width 640 --height 480 --fps 15 --exposures 4000,...,30000 --gains 80,160,248`,
bench still, hall lamps, live VIO stopped. Frames: Jetson `~/ir_check_lamp_20261121/`.

| exposure us | gain | median grey - 17 (black level) | p95-p5 spread | spread / noise | blur at 90 deg/s, px @640 |
|---|---|---|---|---|---|
| 4000 | 248 | 10 | 19 | 18 | 2.4 |
| 8000 | 248 | 19 | 32 | 31 | 4.8 |
| 12000 | 160 | 19 | 32 | 31 | 7.3 |
| 12000 | 248 | 29 | 48 | 23 | 7.3 |
| 16000 | 248 | 38 | 62 | 30 | 9.7 |
| 30000 | 160 (live default tonight) | 47 | 77 | 49 | 18.1 |

- The raw IR is linear with a black level of ~17 grey: the darkest pixels never go below it, so the
  preview looks flat and dark. Signal above black scales with exposure x gain (8000 x 248 has 2.4x
  less than 30000 x 160 and 2.5x less signal).
- After OpenVINS's CLAHE at 320x240 the 8000-12000 us / 248 frames show the same structure as
  30000 / 160, noisier; 4000 / 248 has only ~19 grey levels of scene contrast.
- The noise estimate is limited by 8-bit steps (1.05 / 2.10 are quantisation levels), so gain 160 vs
  248 cannot be told apart here. The tool's `fast` column counts noise corners after `equalizeHist`
  (9000+ at 4000 us, falling as the image gets cleaner): do not use it to pick a setting.
- Open: whether VIO tracks as well at 8000-12000 us / 248 as at 30000 / 160 needs a walking loop of
  each in the hall, scored by replay.

Then, same evening: **metadata probe, exposure controller, OpenVINS crash found.**

- Per-frame metadata works on this Jetson (V4L2 backend, fw 5.17): actual_exposure, gain_level,
  frame_timestamp, sensor_timestamp. frame_timestamp - sensor_timestamp = exactly E/2 (2000 us at
  4000 us, 10000 at 20000, 6000 at 12000): the global-time stamp is the end of the exposure, which is
  the 14.8 ms - E/2 Kalibr found. The frame period stayed 66.6 ms across exposure changes (end of
  exposure locked to the frame clock). A new exposure shows in the next frame, a new gain 1-2
  frames later. Each `set_option` blocked 65-75 ms; the first switch (4000 -> 20000 us) lost one
  frame, the others none.
- `rs_ir_pub.py` now stamps every frame at mid-exposure (stamp - E_actual/2) and `vio_bench.sh`
  uses 14.8 ms for all exposures. The controller (module docstring) went from its 6000 us / 80
  start to 12000 us / 248, grey 48, in 3 writes in the hall; 15 Hz, 0 dropped. rs_ir_pub.py 15 % of a
  core.
- The field window's IR picture is now after CLAHE (ir_tap.py, 11 % of a core).
- `estimator_config.yaml`'s `zupt_only_at_beginning: false # bench: ...` parsed as a map in OpenCV's
  YAML reader: OpenVINS stopped with "unable to parse all parameters" and segfaulted at every start
  since that config went onto the Jetson: rec_20261121_093636, _094947 and _101232 (the outdoor
  walk) have 0 /ov_msckf/poseimu messages, _092048 has 170. Their IMU and IR pair are fine for replays. Comment moved off the line;
  OpenVINS initialised and ran with 0 restarts afterwards.
- Not tested yet: a walk from the hall to outdoors with auto exposure, and a replay of it.

## 2026-11-21 evening: short hall walk with auto exposure (rec_20261121_105445)

Field window, auto exposure, ~105 s walking (go 502.8 -> back 607.0 in marks.csv), back on the
start mark. Start still (gyro < 0.01 rad/s for 16 s); first and last IR views match within about
half a metre (same shop front and lamp).

- Auto exposure sat at its 12000 us / gain 248 limit the whole walk (one 0.3 s dip to 10680 us),
  grey 22-88, mostly 40-55: the hall at night is darker than the controller's target.
- Time: `cam_imu_check.py` gives camera vs gyro **+14.4 ms** (rms 0.155 rad/s, correlation 0.96 /
  0.99 / 0.84 on x/y/z), against the 14.8 ms in use. The old end-of-exposure stamps would have needed
  8.8 ms at 12 ms exposure: the mid-exposure stamping works. KLT kept a median of 378 corners frame
  to frame.
- **VIO ran at 7.5 Hz, not 15**: live poses exactly 133.2 ms apart. OpenVINS drops a frame stamped
  less than 1/track_frequency after the last one it took (ROS2Visualizer::callback_stereo); the
  D430's period is 66.59 ms, under 1/15 s, so track_frequency 15.0 kept every second frame. This has
  been so since the camera went to 15 fps (2026-11-19), so every bench result since was at 7.5 Hz.
  Now track_frequency 16.0: live odometry 14-15 Hz = the camera rate, OpenVINS 32 ms per frame
  moving (p90 36, max 50) of the 66 ms.
- Replays on the laptop (time shift 14.8 ms, the recording's config):

| config | runs | end-to-start |
|---|---|---|
| track_frequency 15 (7.5 Hz) | 3 | 33 m, 562 m, 879 m (all diverged at 33-49 s) |
| **track_frequency 16 (15 Hz)** | 3 | **2.87 m, 3.19 m** (9.7-10.7 % of ~30 m), 833 m |
| 16 + fast_threshold 20 | 2 | 597 m, 597 m |
| live (7.5 Hz) | 1 | 2.87 m |

- Still open: even the runs that held drift ~10 % with -15 deg of yaw, and one in three diverges
  near the fastest turn (2.0 rad/s at ~48 s). Suspects: the dark, noisy night image at the exposure
  limit (FAST finds ~2500 corners per frame even standing still: noise after CLAHE), the fast
  turns, and the Omnibus accelerometer still uncalibrated (OpenVINS ends with accel bias -0.10 to
  -0.27 m/s2 on x/y). School loops in daylight at 8000 us were 1.1-1.6 % (2026-11-20).

## 2026-11-21 evening: accel calibration, then a hall loop (rec_20261121_112027)

**Accel calibration.** The bench FC (Omnibus F4 Pro, ArduPilot 4.8.0) had never been calibrated ("3D Accel
calibration needed" since 2026-11-18). Full 6-position calibration over MAVLink: live VIO stopped,
`fc_mavlink_imu.py --udp 14600 --udp-bind 0.0.0.0` on the Jetson as the router, pymavlink on the
laptop sending MAV_CMD_PREFLIGHT_CALIBRATION (param5 = 1) and answering each MAV_CMD_ACCELCAL_VEHICLE_POS.
Result: INS_ACCOFFS -0.087 / +0.057 / -0.054 m/s2, INS_ACCSCAL 1.0012 / 1.0036 / 0.9926, AHRS_TRIM
0.033 / 0.046 rad. FC rebooted by replugging. At rest |a| = 9.79-9.80 m/s2.

**Recording.** Field window, auto exposure, 132 s bag, still for the first 9.4 s (gyro max 0.002 rad/s),
~114 s of walking a ~14 m loop that stayed within 2.9 m of the mark, 0.17 m/s median. First and last
IR views show the same shop front; something near the lens covers the top-left of the last frame.
`cam_imu_check.py`: KLT median 391 corners, camera-IMU shift +14.7 ms (14.8 in use), correlation 0.91-0.99.

**Replays** (laptop, the recording's own config = track_frequency 16, ZUPT throughout, Kalibr,
14.8 ms; configs in `data_bench/opt_112027/cfg/`), end-to-start:

| config | runs | drift | xy / z | yaw | accel bias at the end (x / y) |
|---|---|---|---|---|---|
| live on the Jetson | 1 | 1.19 m (8.5 % of 14.0 m) | 1.18 / -0.06 | | |
| **BASE** | 3 | **0.15 / 0.39 / 0.52 m** (1.0-3.9 %) | 0.15-0.52 / -0.10..+0.02 | -0.1..-2.9 deg | +0.03..+0.05 / -0.01..0.00 m/s2 |
| accel noise + random walk x0.5 | 2 | 0.54 m, 193 m (diverged) | 0.40 / +0.37 | +8.2 deg | |
| max_clones 11 | 2 | 0.72 m, 351 m (diverged) | 0.72 / -0.03 | -5.4 deg | |
| num_pts 200, min_px_dist 10 | 2 | 0.39 / 0.77 m | 0.39-0.77 / -0.08..+0.06 | +7.5 / -5.8 deg | |

- The accelerometer calibration took the estimated accel bias from -0.20 / -0.36 m/s2 (rec_20261121_092048)
  to about +0.05 / -0.01, and z closed within 0.10 m in every run that held. The upward drift is gone on
  this loop.
- No variant beats BASE; two of six variant runs diverged, none of the three BASE runs did. Defaults kept.
- The live run (1.19 m) is 2-8x worse than the replays of the same bag. Open.
- A 14 m loop exaggerates the percentage: 0.2-0.4 m of mark placement is already 1.5-3 %.

Also: the RTL8812EU read 82 C (driver `thermal_state`) at 16 dBm per path; `wfb_drone.sh` now sets
10 dBm (`WFB_TXPOWER=1000`), 74 C ten minutes later.

**Why live (1.19 m) was worse than the replays, same evening.** Same bag, BASE config:

| run | where | drift | yaw |
|---|---|---|---|
| live | Jetson, full live stack | 1.19 m | |
| replay x3 | laptop | 0.15 / 0.39 / 0.52 m | -0.1..-2.9 deg |
| replay x2 (`real/jetson/replay_jetson.sh`, now saves est.txt) | Jetson, live VIO stopped | 0.49 / 0.44 m | -1.3 / -0.2 deg |
| replay x2 | Jetson + 1.5 busy cores | 0.49 / 0.55 m | -1.4 / -1.0 deg |

- Timing while moving: live 31 ms per frame (p90 42), 7 ms behind (p90 14); Jetson replay 27 ms, 7 ms;
  laptop 16 ms, 7 ms. Not CPU-bound.
- Frames: live poseimu and the replays' est.txt have the same 1808 stamps in the walk window, 0 missing.
- Init: live orientation 0.0224 / 0.0158 / 0.9996, replays 0.0225-0.0227 / 0.0158-0.0159; biases ~0.
- Config: the Jetson's openvins_bench/*.yaml are byte-identical to the recording's copy.
- Live vs replay positions part gradually between 10 and 40 s of walking (to ~1 m, yaw up to 8 deg),
  then hold; replay vs replay differ 0.3-0.6 m.
- Left: the 13 s live OpenVINS ran before the recorder started (bench being set down; init attempts
  "moving too much" until it settled), which a replay cannot reproduce. With one live sample here
  and live = best replay on rec_20261121_105445, no live penalty is established.

## 2026-11-21 evening: 70 m hall loop (rec_20261121_120344)

Field window, auto exposure (12000 us / 248 at the end), 165 s bag, still for the first 24 s, back on
the mark (first and last IR views: same shop front and lamp, lamp ~30 px = ~4.5 deg apart).
`cam_imu_check.py`: KLT median 371 corners, 2419 of 2482 frame pairs usable, shift +14.9 ms, camera =
0.96 / 1.00 / 0.95 x gyro (x / y / z; y is the yaw axis).

- Live (Jetson): path 69.5 m (68.8 m horizontal, 5.1 m vertical bounce), end-to-start **1.28 m = 1.8 %**
  (xy 1.27, z -0.17), heading -708.6 deg = two full turns + 11.4 deg, 15.0 Hz poses, 0 resets.
- Laptop replays, BASE config (the recording's), 3 in parallel: **all diverged**, at 63, 68 and 102 s
  after their start (1305 m, 39 m, 87 m). No tracking loss there (pyrLK on 200 corners keeps 160-200,
  gyro up to 1.1-1.7 rad/s). So the earlier "live worse than replay" (rec_20261121_112027) is the
  same spread seen from the other side: a run that holds lands 0.15-1.3 m off, and some runs on the
  same data diverge. Divergence, not drift, is the bigger problem.
- How much of the live xy error is heading: spreading the 11.4 deg back over the run (in proportion
  to time, or to rotation done) and re-integrating leaves 0.80 / 0.37 m of the 1.27 m. Allowing for
  the +-4.5 deg true heading change from the images: 0.02-0.99 m left. Heading is most of it.

## 2026-11-21 night: why replays diverge - triangulation limits

Same recording (rec_20261121_120344). In the 3-5 s before each divergence the accel bias stopped moving
and the velocity std grew steadily (0.03 -> 0.17 m/s): the filter was propagating on the IMU with little
visual correction, although tracking was fine (pyrLK keeps 160-200 of 200 corners).

DEBUG-verbosity replays (they held: 2.13 / 1.13 m; the slower logging changes the timing) printed the
features per update: MSCKF median 1 (0 in half the updates), SLAM median 12. A temporary count in
`UpdaterMSCKF::update` (removed again) over one run: 10077 MSCKF candidates -> 6848 with 2+ measurements
at clone times -> **2161 triangulated** -> 1422 passed chi2. Per update: 6 -> 4 -> 1 -> 1. The config
set no `fi_*` keys, so OpenVINS's defaults applied: `max_baseline` 40 (a feature farther than 40 x the
camera travel over the 8-clone, ~0.5 s window is dropped; turning in place leaves only the 50 mm stereo
baseline, i.e. ~2 m) and `max_cond_number` 10000. The hall's features are mostly 5-30 m away.

Replays with `fi_max_baseline: 200`, `fi_max_cond_number: 20000` (the upstream kaist config's values),
everything else BASE:

| recording | BASE (old limits) | FI200 |
|---|---|---|
| rec_20261121_120344, 70 m | 0.70 m; 3 diverged (1305 / 39 / 87 m) | 0.50 / 1.41 / 1.52 / 1.64 / 1.87 m (0.7-2.7 %) |
| rec_20261121_105445, ~19 m | 2.13 m, 833 m; earlier 2.87 / 3.19 / 833 m | 0.31 / 0.46 m |
| rec_20261121_112027, ~14 m | 0.15 / 0.39 / 0.52 m | 0.26 / 0.44 m |
| rec_20261121_120344 on the Jetson | | 1.11 / 1.06 m (1.5-1.6 %) |

- 0 of 11 FI200 runs diverged; 6 of 11 BASE runs on the same three recordings did.
- Cost: laptop 10-13 ms per frame median (BASE 14); Jetson 33 ms per moving frame median, p99 74 ms
  (BASE 27 ms on rec_20261121_112027), 7 ms behind. Fits the 66 ms frame period.
- Heading drift is unchanged (+5..+15 deg on the 70 m loop); it is still most of the horizontal error.
- Now the default in real/openvins_bench/estimator_config.yaml; live VIO restarted with it.

## 2026-11-21 night: 102 m hall loop (rec_20261121_124946), new triangulation limits live

Field window, auto exposure, 196 s bag; still at the start apart from small bumps (gyro 0.05-0.14 rad/s
at 2-8 s), walking 18-153 s, 43 s still on the mark at the end; first and last IR views match. KLT median
255 corners (10th pct 67), 2650 of 2939 frame pairs usable, shift +15.1 ms. Raw IR grey falls from ~40
to 18-23 at 30-50 s (dark stretch, exposure at its 12000 us / 248 limit).

| run | config | drift | z | yaw |
|---|---|---|---|---|
| live (Jetson; VIO started 37 s before the bag) | fi 200 / 20000 | 3.08 m (3.0 % of 102 m) | +2.30 m | +3 deg (363 = one turn) |
| replay x3 | fi 200 / 20000 | diverged at +17 / +28 / +28 s (bag 25-36 s) | | |
| replay x3 | old limits (40 / 10000) | 3.27 / 5.62 / 6.81 m | +2.86..+3.51 m | -11..-18 deg |

- The new limits do not prevent divergence: here they failed 3 of 3 where the old held 3 of 3. Totals over
  four recordings: new 3 of 14 diverged, old 5 of 15. Kept as the default for now (live held with it), but
  this is not settled.
- The height climb is back in every run, old limits too (+2.3..+3.5 m over 102 m, ~2-3 cm per metre),
  rising steadily from 15 s to 130 s of the walk. The 70 m loop an hour earlier closed z within 0.2 m.
  Asked whether the route has a slope.

## 2026-11-21 night: leftover replay nodes; clean re-run; the climb

`pgrep -af run_subscribe_msckf` on the laptop: 47 OpenVINS nodes, configs from opt_092048 (2026-11-20/21)
to the last batch. `replay_laptop.sh` sent SIGINT/SIGKILL to the `ros2 run` wrapper's PID; the node
survived and stayed subscribed on its ROS domain (61-64 in every batch), so each later replay was processed
by the new node plus every old one on that domain (load average ~12 on 12 cores during batches). Fixed:
the script now stops the node by its unique `filepath_est` argument. Jetson replays use `docker run --rm`
and were not affected (they always agreed within 0.05 m).

Clean re-run (no leftover nodes before or after; 4 at a time), end-to-start:

| recording | old limits (40 / 10000) x3 | new limits (200 / 20000) x3 |
|---|---|---|
| rec_20261121_120344, 70 m | 1.38 / 0.58 / 1.66 m, z -0.15..-0.18, yaw +8.1 / +2.5 / +11.3 deg | 0.83 / 0.83 / 0.92 m, z +0.13, yaw +5.2 / +5.2 / +7.2 deg |
| rec_20261121_124946, 102 m | 3.45 / 3.80 / 3.80 m, z +3.12..+3.32, yaw -14.5 / -20.1 / -20.1 deg | 3.04 / 3.14 / 3.14 m, z +2.71..+2.89, yaw -4.3 / -2.5 / -2.5 deg |

- 12 of 12 held; repeats are close to identical (some bit-identical). The earlier divergences on these
  bags, and the divergence/variance arguments built on them today, were the leftover nodes.
- New limits: small xy gain, large heading gain on the 102 m loop. Kept as the default.
- The climb on rec_20261121_124946 is real (all runs, live +2.30 m). In 124946_NEW_a: +0.032 m/s mean
  vertical velocity while moving (116 s, +3.66 m), -0.007 m/s while still; +0.027..+0.066 m/s in each of
  eight 45 deg heading sectors and +0.027..+0.042 m/s at 0-25 m from the start. Carry: pitch +0.5 deg
  (std 2.6), roll -0.2, speed 0.83 m/s. The 70 m loop: +0.004 m/s moving, pitch 0.0, speed 0.76 m/s.
  The floor is flat (user). Cause unknown.

## 2026-11-21 night: 74 m hall loop (rec_20261121_132942), same route as rec_20261121_120344

Field window, auto exposure, 182 s bag, still for the first 11.5 s; the bench moved until 171 s (after
the "back" mark at ~136 s), last 3 s gyro max 0.053 rad/s. End view matches the start but closer to the
chair. KLT median 336 corners (10th pct 150), shift +14.3 ms.

| run | drift | z | yaw |
|---|---|---|---|
| live (new limits) | 3.09 m (4.2 % of 73.7 m) | +0.95 m | |
| clean replays x3 (recording's config = new limits) | 2.40 / 1.93 / 1.93 m (2.7-3.3 %) | +1.02..+1.03 m | +12.1 / +10.0 / +10.0 deg |

- Worse than the same route at 12:03 UTC (rec_20261121_120344: 0.83-0.92 m, z +0.13). The climb is here
  too: +0.017 m/s while walking, +1.44 m gained moving (124946: +0.032 m/s). Removing the heading drift
  leaves 1.4-1.7 m of the 2.17 m xy.
- Climb by recording (UTC): 11:20 none, 12:03 none, 12:49 +2.7..+3.3 m / 102 m, 13:29 +1.0 m / 74 m.

## 2026-11-23: VINS-Fusion vs OpenVINS on the bench loops (offload question)

Question: is VINS-Fusion with loop closure enough better than OpenVINS to be worth splitting it
(feature tracker on the Jetson, back end + loop closure on the laptop over wfb-ng)?

Setup: VINS-Fusion upstream `be55a93` in Docker on the laptop (`real/vins/`, ROS Noetic; OpenCV 4
renames patched, `loop_fusion` logs loop candidates / matches / accepts). Bags converted to ROS 1 with
`rosbags`, played in real time. Config from `real/vins/make_config.py`: Kalibr intrinsics and
`body_T_cam = inv(T_cam_imu)` from `imucam_kalibr_20261120.yaml`, stereo + IMU, extrinsics fixed,
`estimate_td: 1` starting at 14.8 ms (10.8 ms = 14.8 - 8000/2 us for rec_20261120_112708, end-of-exposure
stamps), 150 points per camera, all 15 Hz frames. Scored with `real/laptop/ov_loop_score.py` (end-to-start,
% of that run's own path). Loop runs: `real/vins/loop_est.py` applies each keyframe's final pose-graph
correction to the dense odometry, because no keyframes are made while the bench stands on the mark at
the end. OpenVINS: the clean replays from 2026-11-21 (new triangulation limits); rec_20261120_112708 was
replayed again today with the same config (its old scores predate the leftover-node fix). Runs in
`data_bench/opt_vins/`. All four bags start still and end on the start view (sections above).
`ov_vs_target.py` does not apply: none of these is an AprilGrid recording.

Settings found on the way (rec_20261121_120344):
- OpenVINS's IMU noise (acc_n 0.008, gyr_n 0.0011) made VINS's scale run away 3 s into the walk:
  68 m end-to-start, 2 of 2. VINS's EuRoC values (0.1 / 0.01) hold: used for everything below.
- `multiple_thread: 1` keeps only every 2nd frame (1231 of 2483 poses, 7.5 Hz); `0` keeps all frames.
- td converged to 14.2 ms from 14.8 ms.

End-to-start drift, 2 runs each (3 at a time on the laptop):

| recording | OpenVINS (clean replays) | VINS odometry | VINS + loop_fusion (stock) | VINS + loop_fusion, MIN_LOOP_NUM 10 |
|---|---|---|---|---|
| rec_20261120_112708, 56 m, 8000 us | 0.87 / 0.87 m (1.6 %) | 1.49 / 1.19 m (2.1-2.6 %) | 1.39 / 1.39 m (2.5 %), 0 loops | 1.41 / 1.41 m (2.5 %), 3 loops |
| rec_20261121_120344, 70 m | 0.83 / 0.83 / 0.92 m (1.2-1.3 %) | 1.09 / 0.30 m (0.4-1.5 %) | 1.37 / 1.02 m (1.4-1.9 %), 0 loops | **0.25 / 0.13 m (0.2-0.3 %)**, 2 loops |
| rec_20261121_124946, 102 m (the climb) | 3.04 / 3.14 / 3.14 m (3.0 %), z +2.7..+2.9 | 3.11 / 3.11 m (2.8 %), z +2.9 | 3.10 / 3.02 m (2.7-2.8 %), 0 loops | **0.16 m (0.1 %)**, 14 loops / diverged (8336 m) |
| rec_20261121_132942, 74 m | 2.40 / 1.93 / 1.93 m (2.7-3.3 %) | 2.14 / 1.80 m (2.4-2.8 %) | 2.04 m (2.6 %) / diverged (224 m), 0 loops | **0.06 / 0.18 m (0.1-0.2 %)**, 59-60 loops |

- **VINS odometry ties OpenVINS** within run-to-run spread on 3 of 4 loops and is worse on
  rec_20261120_112708 (1.19-1.49 vs 0.87 m). It shows the same +2.9 m climb on rec_20261121_124946, so the
  climb is in the data (IMU or camera), not in OpenVINS. Odometry diverged in 2 of 24 VINS runs
  (rec_20261121_132942 to 224 m, rec_20261121_124946 to 8336 m; OpenVINS 0 of 17 clean replays).
- **Stock loop closure never closed a loop**: 0 accepted in 8 runs. At the end, DBoW proposes the right
  start keyframe with 26-39 BRIEF matches, but PnP RANSAC keeps only 5-11 inliers, and upstream needs
  more than 25. Same with 300 points per camera.
- **With the limit lowered to 10**, the loops close and the end pose snaps back to the start: 0.06-0.25 m
  on 3 recordings (6 of 7 runs that held). This is the point the closure is made against, so it shows
  that closure works when the start view is seen again. It does not show accuracy mid-lap.
  rec_20261120_112708 did not improve (3 loops, 1.41 m; the closure at the end paired two late keyframes,
  1176 -> 1120). A limit of 10 inliers also accepts loops that stock VINS calls too weak, so false loops
  are a real risk (not measured: no ground truth mid-lap).

Verdict: not worth building the VINS front/back split. Its odometry is no better than OpenVINS. The
only gain is loop closure, and that needs a non-default acceptance threshold to fire at all on the IR
images. What it buys is "snap back when the start view is seen again", and a laptop-side map that
relocalises at ~1 Hz and sends corrections back (like the ArUco fixes) gives the same thing without
moving the estimator off the Jetson. That is the ORB-SLAM3 relocalisation test, next.

## 2026-11-23: ORB-SLAM3 stereo-inertial, and relocalisation against a saved map (offload question, part 2)

Question: is a laptop-side visual map that relocalises keyframes sent over wfb-ng at ~1 Hz (fixes sent
back like the ArUco ones, latency-tolerant) worth building? Running full VIO offloaded is not considered.

Setup: ORB-SLAM3 v1.0 (`4452a3c`) headless in Docker on the laptop (`real/orbslam3/`, driver `orb_run.cc`,
frames paced in real time). Bags exported to EuRoC folders by `export_euroc.py`. Image stamps are moved
onto the IMU clock (+14.8 ms; +10.8 ms for rec_20261120_112708), because ORB-SLAM3 does not estimate the
offset. Images get CLAHE (clip 10, 8x8 tiles), the same as OpenVINS: without it ORB found 14 corners at
64 s of rec_20261121_120344 (mean grey 28) and the 70 m loop split into 4-5 maps. Settings come from
`make_settings.py`: Kalibr `imucam_kalibr_20261120.yaml`, OpenVINS's IMU noise, 1200 features, FAST 20/7.
Patches in the Dockerfile:
- `Map::PreSave` iterated over a set while erasing from it, so saving the Atlas after a map merge
  segfaulted.
- Three patches for localising in a loaded map. Upstream starts a new empty map after loading, and in
  localisation mode a failed relocalisation creates a map.
- The first frame against a loaded inertial map counts as a "timestamp jump" (the previous stamp is 0),
  so `Track()` started a new map. Every relocalisation then searched an empty map: 0 of 2739 frames
  relocalised, even against the recording's own map. Fixed in the same Dockerfile.
Runs are in `data_bench/opt_orb/` (A_*, B/*).

**Test A**: stereo-inertial with loop closing, 2 runs each, end-to-start drift (`frames_est.py`, then
`ov_loop_score.py`). Live = every frame's pose as it came out (what the drone would have). Final =
`traj.txt` after Shutdown, with every later loop or bundle-adjustment correction applied (not available
live).

| recording | OpenVINS (clean replays) | ORB live | ORB final | maps / loops+merges / losses | IMU init (VIBA 1) |
|---|---|---|---|---|---|
| rec_20261120_112708, 56 m | 0.87 / 0.87 m | 11.50 / 0.49 m | 0.29 / 0.28 m (0.5 %) | 1, 0, 0 / 1, 0, 0 | 28.8 / 32.0 s |
| rec_20261121_120344, 70 m | 0.83-0.92 m | 8.91 / 10.95 m | crash / 0.06 m (0.1 %) | 1, 1 loop, 1 / 2, 1 merge, 2 | 29.5 / 29.4 s |
| rec_20261121_124946, 102 m | 3.04-3.14 m | not clean | 1.87 / 13.63 m | **9** / **98** maps | 26.4 / 27.2 s |
| rec_20261121_132942, 74 m | 1.93-2.40 m | 1.84 / 3.94 m | 1.54 / 1.96 m (2.1-2.8 %) | 2, 0, 2 / 1, 0, 0 | 26.5 / 27.0 s |

- The live pose jumps 4-10 m in the ~10 s between IMU init and VIBA 2 (37-39 s). Before that, the
  trajectory has the wrong scale: a Sim3 fit of A_112708_a's live pose to OpenVINS gives scale 0.25. The
  jump is random: 11.50 vs 0.49 m from the same data. After it, the live pose runs parallel to
  OpenVINS. The live numbers are mostly this jump, not drift.
- Final trajectories beat OpenVINS on rec_20261120_112708 (0.28 vs 0.87 m) and rec_20261121_120344 when
  the loop closed (0.06 m), and tie it on rec_20261121_132942. Loops closed in only 2 of 8 runs (1 loop,
  1 merge), both on rec_20261121_120344.
- rec_20261121_124946 fragments (9 and 98 maps) in its dark stretch (raw grey 18-23 at 30-50 s); not clean.
- Shutdown still segfaulted once (A_120344_a, after its loop closure, despite the PreSave patch), so
  that run has no Atlas and no `traj.txt`.

**Test B**: localisation only, stereo without IMU (a laptop map gets single image pairs), against a saved
Atlas, scored with `reloc_score.py`. Modes:
- every: each 15 Hz frame relocalised on its own;
- 2 Hz / 1 Hz: the same at that rate, JPEG quality 90 before CLAHE (as for wfb-ng keyframes);
- cont: ORB tracks between relocalisations.

Forward: map A_132942_a (its loop never closed: 1.84 m live / 1.54 m final drift), query
rec_20261121_120344 (recorded 86 min earlier, same route and mark). Reverse: map A_120344_b (closed by
the merge, final 0.06 m), query rec_20261121_132942. Repeats were bit-identical (every, 2 Hz and cont
each ran twice forward). Walking is ~100 s of each recording.

| map -> query | mode | localised all / walking | walking fixes, gap median / max | on the mark: end-start / start-map's start |
|---|---|---|---|---|
| 132942 -> 120344 | every | 42 / 16 % | 243, 0.1 / 11.1 s | 0.01 / 0.02 m |
| | every, 2000 features, FAST 12/5 | 43 / 18 % | 271, 0.1 / 11.3 s | 0.01 / 0.01 m |
| | 2 Hz q90 | 42 / 9 % | 18, 1.1 / 44.2 s | 0.01 / 0.01 m |
| | 1 Hz q90 | 32 / 11 % | 10, 2.1 / 29.7 s | 0.03 / 0.03 m |
| | cont | 78 / 64 % | 970, 0.1 / 8.1 s | 0.41 / 0.39 m (drifts between relocalisations) |
| 132942 -> itself | every / cont | 69 / 50 % and 99 / 99 % | | |
| 120344 -> 132942 | every | 52 / 13 % | 188, 0.1 / 15.3 s | 0.02 / 0.01 m |
| | 2 Hz q90 | 40 / 8 % | 14, 3.2 / 21.3 s | 0.02 / 0.02 m |
| | 1 Hz q90 | 44 / 7 % | 6, 2.1 / 36.9 s | 0.02 / 0.01 m |
| | cont | crashed on frame 2 | | |
| 120344 -> itself | every | 65 / 50 % | 764, 0.1 / 5.7 s | |

- **On the mark the fixes repeat to 1-3 cm** in both directions: end vs start of the query, and query vs
  the map recording's own start. When the view matches, the map position is repeatable.
- **While walking, only 7-18 % of frames relocalise across sessions** (48-52 % against their own map).
  The failure is place recognition, not geometry: the best keyframe shares a median of 6 BoW matches with
  a cross-session walking frame, and PnP is only tried from 15. Own images get 15-17. More features
  (2000, FAST 12/5) gave 18 % instead of 16 %. In 10 s windows (forward, every): 39-58 % in the first
  30 s (still, then starting off; mean gyro <= 0.15 rad/s), 2-26 % while walking (0.30-0.58 rad/s), and
  90-100 % back on the mark.
- At the wfb-ng rates that leaves 14-18 fixes (2 Hz) or 6-10 (1 Hz) per ~100 s walk, with gaps of 21-44 s.
  OpenVINS would still run open-loop for 20-40 s at a time.
- **The map must be loop-closed.** The unclosed map holds the start area twice (at its origin and where
  its drifted end put it). 12 of 217 fixes on the mark (forward), and 51 of 235 against its own map, land
  0.35-1.8 m off. Compared with OpenVINS's motion over 0.5-3 s, 7.1 % of fix pairs disagree by > 0.5 m
  (max 1.85 m). With the closed map: 0 of 226 fixes on the mark are off by > 0.3 m, and pairs agree to
  p99 0.22 m (max 0.41 m).
- Residual to the SE3-fitted OpenVINS path is median 0.12-0.78 m, with 1 fix > 3 m (3.06 m, reverse).
  That residual is OpenVINS's own drift (1-3 %), not ground truth. There is no AprilGrid in these
  recordings, so `ov_vs_target.py` does not apply.
- cont on the reverse map crashed after the first relocalisation. That map is IMU-initialised, so
  stereo-only tracking reaches ORB-SLAM3's inertial pose optimisation with no IMU data. Per-frame
  relocalisation never gets there. Not patched.

Verdict: not worth building as it stands. Fixes are centimetre-repeatable where the view matches the
map, but too rare mid-walk: at 1-2 Hz, 6-18 fixes per 100 s, with 20-44 s gaps in which OpenVINS drifts
0.4-1 m anyway. The map also has to be checked for loop closure before use: stock ORB-SLAM3 closed 2 of
8 loops, and one Atlas save crashed. Both sessions were 86 min apart under the same lamps, so another
day would likely be worse. Three things could change the verdict: a map built over several walks
(multi-session), keyframes from the drone's own viewpoints, or a better place-recognition front end. The
limit measured here is cross-session BoW matching (6 vs 15 needed), not PnP or latency.
