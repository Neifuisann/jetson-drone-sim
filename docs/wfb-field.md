# Field tests over wfb-ng: belly camera, live VIO, start/stop recording

For walks far from the desk (>100 m), where Wi-Fi and the USB cable can't reach. The bench's
RTL8812EU and the laptop's USB RTL8812 (`wlxfc23cd178638`) form a wfb-ng link that carries the
belly-camera video and an IP tunnel. The laptop window `real/laptop/bench_gui.py` uses that tunnel
to drive VIO and the recording. Set up 2026-11-21.

```
Jetson (drone side)                                         laptop (ground)
belly cam -> belly_cam.sh (HW MJPEG dec + H.264 2 Mbit/s) -> wfb_tx port 0x00 ~~> wfb_rx -> UDP 5600 -> bench_gui.py video
VIO container ir_tap.py (raw left IR) -> bench_ctl.py HW H.264 0.6 Mbit/s -> tunnel -> UDP 5601 -> bench_gui.py IR panel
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

1. Jetson services are installed and enabled at boot (`belly-cam`, `bench-ctl`, and `wfb-link` only in wfb mode:
   the radio is the Jetson's Wi-Fi AP by default since 2026-12-09, below;
   `sudo bash ~/drone_ws/scripts/install_wfb.sh`, once). Check them with `ssh jetson systemctl status wfb-link belly-cam bench-ctl`.
2. Laptop end: starts by itself when the radio is plugged in (or is in at boot) once
   `sudo real/laptop/install_wfb_gs_autostart.sh` has run (2026-12-03; a udev rule on the radio's driver
   pulls in `wfb-gs.service`, `systemctl status wfb-gs`). Without it: `sudo real/laptop/wfb_gs.sh start`
   (after each laptop boot; `stop` gives the card back
   to NetworkManager, `status` prints the link stats). It runs a supervisor that every 2 s puts a
   replugged or reset radio back in monitor mode and restarts dead wfb processes. Replugging the
   radio on 2026-11-21 had killed wfb_rx/tx and left the link dead; with the supervisor, the card
   was back 4 s after it reappeared.
   **The Jetson is the Wi-Fi AP** (default since 2026-12-09; replaces the laptop AP below as the first choice):
   the Jetson's RTL8812EU hosts `DroneJetson5G` (5 GHz ch 149, WPA2, same password as DroneLink5G from
   `real/wifi.env`), Jetson fixed at `10.43.0.1/24`, NetworkManager shared mode hands out `10.43.0.x`.
   The network lives on the drone and comes up at every boot with no laptop around, and any laptop or phone can join.
   - Driver: svpcom/rtl8812eu ships with `CONFIG_AP_MODE = n` (`iw list` showed managed + monitor only). Rebuilt with
     `CONFIG_AP_MODE = y` in `~/drv/8812eu-ap` on 2026-12-09 (6 min at `nice -n 19 make -j3` beside VIO); the old build
     stays in `~/drv/8812eu` (back: `sudo SRC=/home/neifui/drv/8812eu bash ~/drone_ws/scripts/install_8812eu.sh`).
   - Jetson: `sudo bash ~/drone_ws/scripts/wifi_mode.sh ap [--try 900]` (or from the laptop
     `real/laptop/wifi_ap.sh jetson-ap`). It writes `ap` to `/etc/drone-wifi.mode`; `wifi-watchdog` then checks the AP
     every 20 s (5 s while down) and reloads the driver after 6 failed starts. `--try SEC` goes back to client
     Wi-Fi if no station joined within SEC s. `wifi_mode.sh wifi` / `join` / `wfb` turn the AP profile's autoconnect off.
   - Channel 149 (5745 MHz): non-DFS in VN (5735-5835 MHz, 30 dBm), so no 60 s radar wait. NetworkManager 1.10 +
     wpa_supplicant 2.6 run the AP at 20 MHz (no HT40/VHT settings there); hostapd would be needed for 80 MHz.
   - Laptop: `real/laptop/wifi_ap.sh join` (or `auto`: join if in view, else start the laptop AP). With
     `sudo real/laptop/wifi_ap.sh dual` (2026-12-09) the laptop adds a second client `wlp1s0d` (MT7922: 2 managed
     interfaces, up to 2 channels) and stays on its internet Wi-Fi at the same time; `drone-wifi-dual.service` re-adds it
     at boot. The drone profile has `never-default` + `ignore-auto-dns`, so the internet route is kept.
   - `jetson_link.py` reports it as `wifi_ap` at `10.43.0.1`; `bench_ctl.py` answers `10.43.0.x`.
   - **Measured 2026-12-09** (desk, ~1 m, laptop on Mikudayo + DroneJetson5G both on ch 149, VIO running): HT20 MCS 15
     144 Mbit/s both ways, -29 to -39 dBm, ping 0.87 / 1.25 / 10.0 ms (min/avg/max, 600 pings, 0 % loss), ssh copy
     6.9 MB/s Jetson -> laptop and 11.1 MB/s laptop -> Jetson. Range not walked yet; link-budget estimate 150-250 m line
     of sight (the laptop's internal antennas are the weak end).
   - **Two things wreck that latency (avg 33-48 ms, max 165-225 ms), both on the laptop:** (1) mt7921 runtime PM puts the
     laptop's station in 802.11 power save even with `power_save off`, so the Jetson's AP buffers its frames
     (`/proc/net/rtl88x2eu/wlan0/all_sta_info`: state 0x4005, sleepq_len 1). `wifi_ap.sh dual-up` (run by
     `drone-wifi-dual.service` at boot) writes 0 to `/sys/kernel/debug/ieee80211/phy0/mt76/runtime-pm` and `deep-sleep`.
     (2) An open GNOME Settings Wi-Fi page scans every channel every 15 s for 8 s (`iw event -t`); each scan takes the
     radio off channel 149. Keep Settings closed while flying.
   **Direct 5 GHz Laptop AP & Wi-Fi link** (fallback; no wfb radio, updated 2026-12-05): when the laptop's USB RTL8812EU
   radio is out of service, run a direct 1-hop 5 GHz AP (`DroneLink5G`, `10.42.0.1/24` shared DHCP,
   `Power save: off`) on the laptop's built-in MediaTek MT7922 (`wlp1s0`) instead of routing 2 hops through a
   phone hotspot (`Mikudayo` ch 149 had 100-500 ms DTIM/hairpin jitter with `Power save: on`):
   - Laptop AP up (default at boot & auto-started by `field_start.sh` / `flight_console.py`):
     `sudo real/laptop/wifi_ap.sh install-autostart` (one-time: enables `drone-wifi-ap.service`, which sets
     `iw reg set VN` at boot so 5 GHz works even in an empty outdoor field with zero nearby Wi-Fi beacons, brings
     up `DroneLink5G` at priority 100, and checks every 10 s to recover from any radio reset). Manual control:
     `real/laptop/wifi_ap.sh start` (sets `autoconnect=yes`, priority 100) and `real/laptop/wifi_ap.sh stop`
     (sets `autoconnect=no` + pauses watchdog until `start` or reboot; `uninstall-autostart` removes the service).
     **Measured 2026-12-05 on MT7922 (`wlp1s0`)**: Desktop Polkit allows `nmcli` without `sudo` and
     `802-11-wireless.powersave=2` turns `Power save: off` automatically. Without `sudo iw reg set VN`, cfg80211
     uses world regdomain `00` and lifts `no-IR` on 5 GHz channels with `BEACON_HINT` — ch `149` (5745 MHz)
     activated in 5 s non-root, while `drone-wifi-ap.service` / `sudo` unlocks ch `165` (5825 MHz) everywhere.
   - Jetson default connect & endless auto-retry: `real/laptop/wifi_ap.sh jetson-join` (once over the cable; syncs
     `wifi_mode.sh`/`wifi_cap.sh`/`wifi_watchdog.sh` and runs `sudo bash ~/drone_ws/scripts/wifi_mode.sh join`,
     which disables `wfb-link` at boot, saves `DroneLink5G` at `autoconnect-priority=100` with infinite retries +
     `powersave=2` + `iw dev wlan0 set power_save off`, auto-skips `wifi_cap.sh` on `5000M` USB 3, and enables
     `wifi-watchdog.service` polling every `5 s` while disconnected to clear NM 1.10 `"no-secrets"` blocks and
     auto-roam from lower-priority Wi-Fi onto `DroneLink5G` whenever VIO is idle).
   - **Measured live 2026-12-05 on `DroneLink5G` (ch 149, 5745 MHz)**: laptop `10.42.0.1/24` <-> Jetson
     `10.42.0.134/24`, `156.0 / 117.0 Mbit/s` (VHT-MCS 8/6, 2x2 MIMO), `-29 dBm`, `Power save: off` on both ends,
     `ping` `0.82 ms` min / `1.74 ms` avg / `4.14 ms` max (`0 %` packet loss; vs 4-35 ms idle / 100-500 ms DTIM
     spikes on the 2-hop `Mikudayo` phone hotspot).
   - Back to the wfb radio later: `ssh -t jetson "sudo systemctl enable wfb-link && sudo bash ~/drone_ws/scripts/wifi_mode.sh wfb"`.
   - **Wi-Fi password is not in git** (since 2026-12-07): `wifi_ap.sh` reads `AP_PSK`, else `DRONELINK_PSK` from
     `real/wifi.env` (git-ignored, `chmod 600`; copy `real/wifi.env.example` on a fresh clone). `jetson-join` passes
     it to the Jetson as an ssh argument, so the Jetson needs no file for that path. A manual
     `sudo bash wifi_mode.sh join` on the Jetson without a password argument reads `~/drone_ws/scripts/wifi.env`
     (copy it once: `scp real/wifi.env jetson:drone_ws/scripts/`); `sync.sh` does not copy it.
   - **Unicast Belly + IR video & HTTP/1.1 Keep-Alive over Wi-Fi / cable** (2026-12-05): `bench_ctl.py` runs
     `HTTP/1.1` with `TCP_NODELAY` on `:8093` and tracks the active polling client (`age < 10.0 s` on `/flight`,
     `/status`, `/vio`, stopping within 10 s if the console closes). Whenever `/sys/class/net/wfb-tun` is absent,
     `belly_cam.sh` defaults to `1200 kbit/s` (`2000 kbit/s` on wfb) and `bench_ctl.py`'s `belly_relay()` forwards
     `127.0.0.1:5602` RTP H.264 unicast to `<client>:5600` (closing `:5602` immediately if `wfb-tun` appears), while
     `ir_encoder()` sends live IR H.264 (`600 kbit/s` on Wi-Fi, `1000 kbit/s` on cable/wfb) to `<client>:5601`.
     `jetson_link.py` discovers `10.42.0.x` automatically from NetworkManager's dnsmasq leases / ARP (priority:
     cable `192.168.55.1` > wfb `10.5.0.2` > 5G AP `10.42.0.x` > cached Wi-Fi IP).
3. `python3 real/laptop/bench_gui.py`. "Control link" turns green ("radio") once the tunnel
   answers. It falls back to the cable (orange) if the radio is not up.
4. Leave exposure on **auto** (the default, rs_ir_pub.py's clean-frame ROI controller + log LUT) and
   **dots** checked (30 fps alternating projector on USB 3, 14 ms exposure cap), or pick a fixed preset /
   untick **dots** for passive 15 fps, press **1 Apply** and watch "IR brightness": mean grey 40-140 and
   < 1 % saturated is green. The "D430" line shows the exposure and gain in use. Hold the bench still
   until OpenVINS says "tracking".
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
| Channel | 165 (5825 MHz), 20 MHz | non-DFS. At the lab on 2026-11-21, 149-161 and 36-48 each had 5-6 networks and 165 had none. Change both ends: `/etc/default/wfb-link` on the Jetson, `/etc/default/wfb-gs` on the laptop (`WFB_CHANNEL=N`) |
| MCS / GI / STBC / LDPC | 3 / short / 1 / 1 | 28.9 Mbit/s raw. Video + tunnel fill ~41 % of the channel (computed); at MCS 1 it is ~70 % |
| Video FEC | 8/12 with `wfb_tx -T 1` (since 2026-12-24; before: 4/6 without `-T`) | see "FEC and MCS" below |
| Tunnel FEC | 1/2 | every packet twice, adds no wait. The tunnel carried 1.5 Mbit/s on 2026-12-23, so ~3 Mbit/s before headers on air |
| TX power | 10 dBm per path, down to 5 dBm when the card reads 85 C or more | heat guard in `wfb_drone.sh`, log `/run/wfb/radio.log` |
| IR preview | left IR 640x480 grey @ 15 -> H.264 0.6 Mbit/s through the tunnel (UDP 5601), 1 slice, I-frame every 0.5 s | 1.2 Mbit/s on air with the tunnel's FEC 1/2 (1 Mbit/s until 2026-12-24); since 2026-12-04 `rs_ir_pub.py` publishes log tone-mapped IR directly so `vio_bench.sh` passes `--raw` to `ir_tap.py` (skipping CLAHE, saving ~8 % of a Nano core; CLAHE stays active only with `--no-tone-map`). ir_tap.py slices the pixels out of the serialized message (no deserialize), and nvvidconv takes no GRAY8, so videoconvert -> I420 first: ~6 % of a core |
| Belly camera | 1280x720 MJPEG @ 30 -> H.264 2 Mbit/s, 1 slice, I-frame every 0.27 s | 3 Mbit/s on air with FEC (3 Mbit/s and 0.5 s until 2026-12-24: 4.5 on air, ~23 % of the channel at MCS 3, computed). See "Video settings" |
| Link id | 7669 | the same on both ends |
| Keys | laptop `~/.config/wfb/{gs,drone}.key`, Jetson `~/wfb/drone.key` | made 2026-11-21 by `wfb_keygen`; not in git |

**What must be the same on both ends:** channel, 20 MHz, link id, keys. The receiver learns the FEC from the session
packet (sent every second) and the MCS from each packet, so those may differ. `wfb_gs.sh status` says when nothing
arrives, when packets cannot be decrypted, and when the Jetson sends another MCS or FEC than `wfb_drone.sh` in this
repo says. `test_wfb_link.py` checks that the defaults of the two scripts agree.

### Video settings

Since 2026-12-24, laptop bench `real/laptop/video_bench.py`: 14.5 s of flown belly video, x264 in place of the Nano's encoder, the real receiver.
Belly: 2000 kbit/s on wfb (was 3000), 1200 on Wi-Fi, I-frame every 8 frames (was 15), one slice per picture.

**No slices on the Nano.** 8 slices per picture spoil only a strip when a packet is lost, and gave most of the gain in the table below, but NVIDIA's encoder loses memory with them (encoder -> fakesink alone does it):

| Belly encoder on the Jetson, 30 s each, 2026-12-24 | Memory growth |
|---|---|
| 1 slice, I-frame every 15 or every 8 | 0.06-0.07 MB/s |
| 4 slices (12 rows each) | 0.87 MB/s |
| 8 slices (6 rows each) | 1.3 MB/s |
| IR encoder, 4 slices | 0.26 MB/s |

After 26 min the belly encoder held 1.9 GB, the Nano swapped, load 13-15, the D430 dropped off USB once and VIO restarted several times. Without slices: 2800 MB free and flat. The pre-flight now has a "Jetson memory" line.

Table: old settings -> 8 slices, I-frame every 8, 2000 kbit/s. With one slice the freezes are longer than its right-hand numbers.

| Packets lost, bursts of 4 | Pictures/s | Longest freeze | Delay, 95 % value (link included, camera and screen not) |
|---|---|---|---|
| 0 % | 30 -> 30 | 62 -> 58 ms | 43 -> 35 ms |
| 1 % | 26.8 -> 29.7 | 505 -> 214 ms | 45 -> 36 ms |
| 3 % | 21.8 -> 29.3 | 554 -> 214 ms | 98 -> 41 ms |
| 5 % | 17.8 -> 28.6 | 554 -> 212 ms | 198 -> 45 ms |

- Tested and rejected: intra refresh (needs 2.4 s to heal), a jitterbuffer (no use when packets keep their order), 4 decoder threads (+98 ms).
- `BELLY_SLICE_ROWS=6` turns the slices back on, for tests only. `belly_cam.sh` then tries them on 10 test pictures first and goes back to one slice when the encoder refuses them or the pipeline keeps ending: the same pipeline feeds the floor tracker used in flight.
- Old settings: `BELLY_GOP=15`, `BELLY_KBPS=3000` in `/etc/default/wfb-link`. **Old lines there win over the new defaults.**
- On Wi-Fi and cable the packets go through a process of their own (`bench_ctl.py --relay-child`); inside `bench_ctl.py` a 70 % Python load delayed a frame by up to 35 ms, now 1 ms (laptop).

### FEC and MCS

**Measured** from the laptop's receiver log of 2026-12-23 (47.6 min with packets, MCS 3, FEC 4/6): median signal
-53 dBm, SNR 33 dB, 1.1 % of the video packets lost on air, 19 packets/min still lost after FEC, in 10 % of the
seconds. The loss was not a weak signal: above -45 dBm it was 45 packets/min, between -65 and -55 dBm 12 packets/min.
It comes in bursts, which 4/6 (2 repairable packets) cannot cover. Every lost packet can freeze the picture until the
next I-frame (up to 0.5 s). Loss was also higher while the laptop sent more (0.34 % at 5 packets/s up, 1.8 % above
70 packets/s); that is a correlation, probably both ends sending at once.

**Simulated** (`real/laptop/wfb_fec_sim.py`, 15 min x 2 seeds, loss fitted to that log; not measured on the radio):

| Video FEC, `-T`, MCS | airtime with tunnel | freezes/min, calm / bad part | frame delay p50 / p95 / p99, calm |
|---|---|---|---|
| 4/6, off, 3 (old) | 38 % | 1.8 / 14.2 | 6.2 / 30 / 36 ms |
| 4/6, 1 ms, 3 | 40 % | 1.9 / 15.0 | 5.2 / 28 / 35 ms |
| 8/12, off, 3 | 38 % | 1.1 / 8.5 | 6.3 / 33 / 37 ms |
| **8/12, 1 ms, 3 (default)** | 41 % | 1.2 / 9.7 | 4.1 / 28 / 35 ms |
| 8/16, 1 ms, 3 | 50 % | 0.8 / 5.7 | p95 38 ms |
| 8/12, 1 ms, 1 | 69 % | 2.3 / 12.8 | p95 58, p99 77 ms |
| 8/12, 1 ms, 4 | 31 % | 1.2 / 9.4 | 3.1 / 20 / 26 ms |

- The gain depends on how long the bursts are, which a log with one line per second does not show: 16 % fewer freezes
  with 8 ms bursts, about 50 % fewer with 1.5 ms bursts.
- The same loss played through the real `wfb_tx` and `wfb_rx` (`--real 150 --channel bad`, video only, no radio,
  2.5 min each): 4/6 had 14.8 freezes/min without `-T` and 16.4 with it, 8/12 had 7.2 and 8.4. Frame delay p50 went from
  7.6 to 5.1 ms (old against new default). 2.5 min is short: 7.2 and 8.4 are not a real difference.
- `wfb_tx -T 1` closes a FEC block 1 ms after the last packet of a frame. Without it a packet lost at the end of a
  frame waits for the next frame, 33 ms. Checked with the real `wfb_tx`/`wfb_rx` in `test_wfb_link.py`.
- p95 is the airtime of the I-frame. Smaller I-frames shorten it, FEC does not.
- Back to the old FEC, in `/etc/default/wfb-link` on the Jetson: `WFB_VIDEO_K=4`, `WFB_VIDEO_N=6`, `WFB_VIDEO_T=0`,
  then `sudo systemctl restart wfb-link`.

**Outside, 100 m and more (simulated and estimated, not flown):** start with the defaults. Below about -72 dBm (`status`
says "weak") use `WFB_MCS=1`, `WFB_GI=long` and `BELLY_KBPS=1500` (59 % airtime, p95 32 ms, simulated). Do not keep
3000 kbit/s at MCS 1 with a long GI: 75 % airtime, the driver queue overflows and the picture freezes 29 times/min.
Each MCS step is worth about 3 dB. Raise `WFB_TXPOWER` only with air over the card's heatsink.

### Link check

`python3 real/laptop/wfb_stats.py` prints good / weak / bad / off with the reason and what to do (`--watch`: every
second). In Python: `from wfb_stats import link_quality`. The dBm and dB limits are estimates for MCS 3.

**5-minute measurement**, when the radio is up (Jetson in wfb mode, belly video running):

1. `python3 real/laptop/wfb_stats.py --watch` in one terminal; it must show the MCS and FEC you expect (no "not synced").
2. `ping -i 0.2 -c 300 10.5.0.2` (60 s): note loss, avg, max.
3. Jetson: `cat /run/wfb/radio.log | tail -n 3` (temperature, power, `driver_drops`). Note `driver_drops`.
4. 2 min with the bench still, then `python3 real/laptop/wfb_stats.py --report --last 120`: note "lost on air" and
   "lost after FEC".
5. The same 2 min with the old FEC (the three lines above). Same place, same minute if possible; do both twice, because
   on 2026-12-23 the loss after FEC changed 7-fold between sessions.
6. `driver_drops` again. If it grew, the driver threw packets away because its 64-packet queue was full: lower
   `BELLY_KBPS`.

### When the link dies

Both ends look at the card every 2 s. On 2026-12-23 the laptop's card was dead for 140 s (18:43:49-18:46:09) in monitor
mode on the right channel while it refused every packet, and only a replug helped. Now three stats lines in a row with
nothing sent count as dead. The laptop sets the card up again, and the next time switches its USB port off and on. The
Jetson restarts `wfb-link`, from the third start in a row with a driver reload. One dead process is started again
alone. Tested with a fake card only (`test_wfb_link.py`), not yet on a real one.

Sources: [wfb-ng wiki](https://github.com/svpcom/wfb-ng/wiki), [wfb-ng releases](https://github.com/svpcom/wfb-ng/releases),
[troubleshooting](https://github.com/svpcom/wfb-ng/wiki/Troubleshooting) (the card needs its own 5 V supply and a short
shielded cable), [OpenIPC adaptive-link](https://github.com/OpenIPC/adaptive-link) (8/12 in all its profiles),
[rtl8812eu driver](https://github.com/svpcom/rtl8812eu).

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
  `wfb_tun`, watches the card and its temperature. Logs go to `/run/wfb/*.log`. Back to Wi-Fi: `sudo bash wifi_mode.sh wifi` (until the next boot), or
  `sudo systemctl disable wfb-link`.
- `real/jetson/belly_cam.sh` (`belly-cam.service`): camera -> RTP H.264 on UDP `127.0.0.1:5602` (`2000 kbit/s`
  when `wfb-tun` exists, `1200 kbit/s` on Wi-Fi / cable where `bench_ctl.py` `belly_relay()` forwards it to
  `<client>:5600`). Since 2026-12-12 it also records the camera's own MJPEG frames to
  `~/drone_ws/data/belly/belly_<stamp>_<n>.mkv`, 60 s per file, newest 30 files kept (`1.5 MB/s` measured at the
  bench, so `~2.7 GB`), for testing belly-camera optical flow offline. `BELLY_REC=0` turns it off; no recording
  under 4 GB free. Copy a flight off over the cable before 30 more minutes of camera time:
  `scp jetson:drone_ws/data/belly/belly_<stamp>_* data_bench/belly/`. Line it up with the FC log by yaw rate;
  the Jetson clock can be off.
- `real/jetson/bench_ctl.py` (`bench-ctl.service`, `:8093` `HTTP/1.1` keep-alive + `TCP_NODELAY`): starts VIO
  (`vio_bench.sh --view "--reset-dist 0"`, because vio_view's 30 m reset would cut a long walk), records, writes
  marks, reports `/status` (including `"lidar_maps"`), relays belly + IR video to the active polling client
  (`age < 10.0 s`), and answers `10.5.0.x`, `192.168.55.x`, `10.42.0.x`, `127.x` and `wlan0`'s `/24`.
- `real/laptop/wifi_ap.sh`: 1-hop 5 GHz NetworkManager AP (`DroneLink5G`, ch 165, `10.42.0.1/24`, `power_save off`)
  on `wlp1s0`, plus `jetson-join` to provision `wlan0`.
- `real/laptop/wfb_gs.sh`: the laptop end; own settings in `/etc/default/wfb-gs`. `real/laptop/wfb_stats.py`: link verdict and
  report. `real/laptop/wfb_fec_sim.py`: FEC/MCS comparison. `real/laptop/wfb_build_jetson.sh` builds wfb-ng on the Jetson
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
