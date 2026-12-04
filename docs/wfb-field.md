# Field tests over wfb-ng: belly camera, live VIO, start/stop recording

For walks far from the desk (>100 m), where Wi-Fi and the USB cable can't reach. The bench's
RTL8812EU and the laptop's USB RTL8812 (`wlxfc23cd178638`) form a wfb-ng link that carries the
belly-camera video and an IP tunnel. The laptop window `real/laptop/bench_gui.py` uses that tunnel
to drive VIO and the recording. Set up 2026-11-21.

```
Jetson (drone side)                                         laptop (ground)
belly cam -> belly_cam.sh (HW MJPEG dec + H.264 3 Mbit/s) -> wfb_tx port 0x00 ~~> wfb_rx -> UDP 5600 -> bench_gui.py video
VIO container ir_tap.py (raw left IR) -> bench_ctl.py HW H.264 1 Mbit/s -> tunnel -> UDP 5601 -> bench_gui.py IR panel
bench_ctl.py :8093, ssh  <-> wfb_tun 10.5.0.2 <-> tx 0x20 / rx 0xa0 ~~> wfb_tun 10.5.0.1 <-> bench_gui.py control
vio_bench.sh (OpenVINS, started by bench_ctl.py)
```

## Run it

**Desktop icon "Bench Field Test"** (`~/Desktop/bench-field.desktop` -> `real/laptop/field_start.sh`), with the
Jetson on the micro-USB cable. It waits up to 90 s for the Jetson to boot. It sets the Jetson clock from the
laptop if it is > 2 s off (Jetson sudo password; skipped while VIO runs, because a clock jump resets OpenVINS). It
starts any Jetson service that is down, starts the laptop end (laptop sudo password), waits for
10.5.0.2 to answer over the radio, and opens the window. Then press 1 Apply. Tested 2026-11-21: clock
17 s off -> 0.03 s, link and window up in ~15 s plus the password prompts.

The same by hand, at the desk with the cable in:

1. Jetson services are installed and enabled at boot (`wfb-link`, `belly-cam`, `bench-ctl`;
   `sudo bash ~/drone_ws/scripts/install_wfb.sh`, once). Check them with `ssh jetson systemctl status wfb-link belly-cam bench-ctl`.
2. Laptop end: starts by itself when the radio is plugged in (or is in at boot) once
   `sudo real/laptop/install_wfb_gs_autostart.sh` has run (2026-12-03; a udev rule on the radio's driver
   pulls in `wfb-gs.service`, `systemctl status wfb-gs`). Without it: `sudo real/laptop/wfb_gs.sh start`
   (after each laptop boot; `stop` gives the card back
   to NetworkManager, `status` prints the link stats). It runs a supervisor that every 2 s puts a
   replugged or reset radio back in monitor mode and restarts dead wfb processes. Replugging the
   radio on 2026-11-21 had killed wfb_rx/tx and left the link dead; with the supervisor, the card
   was back 4 s after it reappeared.
   **Wi-Fi fallback** (no wfb radio, 2026-12-03): the Jetson's wfb card (`wlan0`, RTL8812EU; the old
   RTL8821CU dongle is gone) can join the laptop's Wi-Fi as a client instead. Over the cable, once:
   `ssh -t jetson "sudo systemctl stop wfb-link && sudo nmcli dev set wlan0 managed yes && sleep 4 && sudo nmcli con up Mikudayo ifname wlan0"`
   (profiles B4-520, B4-520 5G and Mikudayo are saved). Lasts until the Jetson reboots (wfb-link takes the card
   back). For good: `ssh -t jetson "sudo systemctl disable wfb-link && sudo bash ~/drone_ws/scripts/wifi_mode.sh wifi"`
   (also reloads the driver with normal Wi-Fi power settings; done 2026-12-03 with the laptop radio broken).
   Back to the radio: `sudo systemctl enable wfb-link && sudo bash ~/drone_ws/scripts/wifi_mode.sh wfb`. bench_ctl then also answers its own Wi-Fi /24; the laptop tools find the Jetson there through
   `real/laptop/jetson_link.py` (address cached in `~/.cache/bench-field/jetson_wifi` from bench_ctl's
   /status, ssh with the cable's host key). No belly video on this link. Measured 2026-12-03 on Mikudayo
   (5745 MHz): ping 4-35 ms, Jetson 10.118.80.181.
3. `python3 real/laptop/bench_gui.py`. "Control link" turns green ("radio") once the tunnel
   answers. It falls back to the cable (orange) if the radio is not up.
4. Leave exposure on **auto** (the default, rs_ir_pub.py's controller) or pick a fixed preset, press
   **1 Apply** and watch "IR brightness" (from the raw image): mean grey 40-140 and < 1 % saturated is
   green. Under the hall lamps auto sits at its 12000 us / gain 248 limit with mean ~45-48: fine. The
   "D430" line shows the exposure and gain in use. Hold the bench still until OpenVINS says "tracking".
5. Pull the cable. **2 Start recording** and hold still: the window says "STARTING RECORDER" until
   the Jetson sees data in the bag (1.5-6 s: on rec_20261121_092048 it took 6.0 s, so only 2.2 s of
   stillness made it into the bag), then counts 5 s. Go stays off until then. Then **3 Go** and walk.
   Back on the taped mark, **4 Stop at start** and hold still for 3 s. Then **5 Stop recording**.
6. Cable back in: **Copy last recording to laptop** (rsync to `data_bench/`), then the usual
   check / replay / score ([bench-vio.md](bench-vio.md)). `marks.csv` holds the button times
   (unix time, label: start, go, back, stop). `meta.json` holds the exposure and calibration.

The Jetson runs the walk by itself: when the radio drops, VIO and the recording continue, and the window
catches up when the link returns. The recording stops on its own after "max s" (default 900 s, ~8 GB at
9 MB/s), at < 3 GB free disk, or at < 300 MB free memory. Over the radio, ssh works too:
`ssh -o HostName=10.5.0.2 -o HostKeyAlias=neifui-desktop.local jetson`.

## Settings and why

| Setting | Value | Why |
|---|---|---|
| Channel | 165 (5825 MHz), 20 MHz | non-DFS. At the lab on 2026-11-21, 149-161 and 36-48 each had 5-6 networks and 165 had none. Change both ends: `/etc/default/wfb-link` on the Jetson, `wfb_gs.sh start --channel N` |
| MCS / STBC / LDPC | 1 / 1 / 1 | ~13 Mbit/s on air, long range; both cards have 2 antennas |
| Video FEC | 8/12 | wfb-ng default for video |
| Tunnel FEC | 1/2 | every packet twice: small and adds no latency |
| IR preview | left IR 640x480 grey @ 15 after CLAHE -> H.264 1 Mbit/s through the tunnel (UDP 5601) | 2 Mbit/s on air with the tunnel's FEC 1/2; the first version fetched a JPEG every 1.5 s over HTTP (choppy). CLAHE (since 2026-11-21) as OpenVINS does it (pyrDown to 320x240, clip 10, 8x8 tiles, back up): the raw IR is linear and looked too dark to judge although OpenVINS saw the detail. ir_tap.py 11 % of a core (21 % with CLAHE at full size); `--raw` for the real brightness. ir_tap.py slices the pixels out of the serialized message (no deserialize), and nvvidconv takes no GRAY8, so videoconvert -> I420 first: ~6 % of a core |
| Belly camera | 1280x720 MJPEG @ 30 -> H.264 3 Mbit/s, I-frame every 0.5 s | 4.5 Mbit/s on air with FEC, ~35 % of the channel, room for the tunnel |
| Link id | 7669 | the same on both ends |
| Keys | laptop `~/.config/wfb/{gs,drone}.key`, Jetson `~/wfb/drone.key` | made 2026-11-21 by `wfb_keygen`; not in git |

**Bandwidth, measured 2026-11-21.** All four USB-A ports share one 480 Mbit hub, and the D430 is the device that
starves when the bus fills (~37 MB/s, [jetson.md](jetson.md)):

| Device | USB load |
|---|---|
| D430 IR pair + depth, 640x480 @ 15 | 18.4 MB/s |
| Belly camera MJPEG 1280x720 @ 30 | ~1.1 MB/s indoors (640x480: 0.4 MB/s); bright detailed ground maybe 2-3 MB/s |
| wfb radio (video + tunnel) | < 1 MB/s (Wi-Fi was capped at 8 MB/s) |

With VIO, depth and the belly stream all running, `rs_ir_pub.py` reported 15.0 Hz with 0 drops and
0 stalls. The Nano's hardware blocks do the decode and encode (`nvv4l2decoder mjpeg=1`,
`nvv4l2h264enc`), which costs ~11 % of one core. OpenVINS used ~50 % of a core.

**Link at the desk, 2026-11-21** (radios ~1 m apart): video 417-437 packets/s, RSSI -15 to -18 dBm, 0-4
lost per second and recovered by FEC; tunnel ping 2.4-15 ms (mean 5.7 ms); a bench_ctl `/status` takes ~1.2 s
over the radio. The GUI ran the full sequence over the radio alone: Start, Go, Stop at start, Stop.
That produced 25 s and 0.18 GB with marks at 7.9 / 13.9 / 19.9 s. The recorder writes its first message ~1.5 s after
Start, which is why the start countdown is 5 s.

**Exposure, 2026-11-21, indoor hall, daytime:**

| Camera | Setting | Result |
|---|---|---|
| D430 IR (gain 160) | 3000 us | mean grey 31 (too dark) |
| D430 IR (gain 160) | 5000 us | mean 39, 0.6 % saturated |
| D430 IR (gain 160) | 8000 us | mean 52, 0.95 % saturated: use this indoors |
| Belly camera | auto exposure (aperture priority) | mean 84, nothing clipped |

Since the evening of 2026-11-21 the default is auto (rs_ir_pub.py's controller): outdoors it took
3000 us x gain 80 by hand that afternoon, the lamp-lit hall 12000 us x 248 (docs/bench-vio.md). The
fixed presets stay for comparisons.

`belly_cam.sh` sets auto exposure, auto white balance (the camera came up with it off at 5600 K,
so the hall looked green) and 50 Hz anti-flicker at every start, using `~/bin/v4l2-ctl` (v4l-utils
unpacked by hand, no sudo).

## Pieces

- `real/jetson/wfb_drone.sh` (root, `wfb-link.service`): puts the card in monitor mode with
  wfb-ng's power options (reloads the driver if needed), then runs the video tx, the tunnel tx/rx and
  `wfb_tun`. Logs go to `/run/wfb/*.log`. Back to Wi-Fi: `sudo bash wifi_mode.sh wifi` (until the next boot), or
  `sudo systemctl disable wfb-link`.
- `real/jetson/belly_cam.sh` (`belly-cam.service`): camera -> RTP H.264 on UDP 5602. For a desk test
  over the cable, run it with `BELLY_HOST=192.168.55.100 BELLY_PORT=5600`.
- `real/jetson/bench_ctl.py` (`bench-ctl.service`, :8093): starts VIO (`vio_bench.sh --view "--reset-dist 0"`,
  because vio_view's 30 m reset would cut a long walk), records, writes marks, reports status. It answers only
  10.5.0.x, 192.168.55.x and localhost.
- `real/laptop/wfb_gs.sh`: the laptop end. `real/laptop/wfb_build_jetson.sh` builds wfb-ng on the Jetson
  without internet (fetches the three -dev .debs from ports.ubuntu.com, checks them against the
  Jetson's apt index, applies `real/jetson/wfb_gcc7.patch`, copies the key).
- `real/laptop/bench_gui.py`: the window.

## Open

- Not yet tested at range. Before trusting a long walk, check the rssi and lost packets at
  100 m and more. TX power is 10 dBm per path since 2026-11-21 (`WFB_TXPOWER=1000` in
  wfb_drone.sh): at the driver default of 16 dBm the module felt hot on the bench and the driver's
  `thermal_state` read 82 C; 10 min after dropping to 10 dBm it read 74 C (uncalibrated estimate).
  For a range test, raise it in `/etc/default/wfb-link`.
- OpenVINS tracks at 7.5 Hz, not 15. Poses come every 0.133 s (ros2 topic hz, 2026-11-21) because
  `track_frequency: 15.0` equals the camera rate, so a frame that arrives a hair early is skipped.
  This affects every live run and replay so far. A value of 20 would track every frame (more CPU);
  that needs its own replay comparison.
- The Jetson's clock is not synced (RTC reads 2000, no internet). On 2026-11-21 it was 19 h behind. It was set
  from the laptop with `ssh -t jetson "sudo date -u -s @$(date -u +%s)"`, which left it ~17 s behind (the
  laptop time is read before the password is typed). Recording names use this clock. Set it
  **before** Apply: the jump reset the running OpenVINS.
- **Still-bench drift at the desk, 2026-11-21, 8000 us**: after ~5 min of ZUPT, OpenVINS left its
  zero-velocity state (disparity 0.71 of 0.75), drifted quadratically to ~100 m in ~65 s, and was reset by
  vio_view's 5 m/s check. The re-initialised run then wandered 0.5-0.6 m while still. IMU timing is unchanged by the
  belly camera and radio: /fmu_imu stamp spacing median 5.00 ms, p99 5.8 ms, no gaps (5.6 ms on
  rec_20261120_112708). Suspects: the plastic bag close in front of the D430 (also in the belly view) and
  people moving in the hall. Before a field walk: clear the view, Apply, and check the still bench holds
  within ~0.1 m for 2 min.
- After init, a still bench shows "initialised, still": OpenVINS publishes no pose during its zero-velocity
  updates, and the path starts when the bench moves.
