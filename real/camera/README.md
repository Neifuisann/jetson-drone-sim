# Pi Camera Module 3: capture against vibration, stream over the LAN

`cam_stream.py` runs on the Raspberry Pi 5 (user `duonganthinh`; copy in `~/drone_cam/`). It
captures at 120 fps and sends 30 of those frames a second as MJPEG over HTTP.

Watch it over the Ethernet cable at **http://10.42.0.27:8000/** (WiFi, slower: 192.168.0.27).

Tested on the Pi 5 (Nov 15, Debian 13, libcamera 0.8, picamera2 0.3.37): steady 120.0 fps
capture, 30 fps sent, no dropped frames, about 35% of one CPU core, about 50 KB per frame
(roughly 12 Mbit/s on the network). The camera reported exposure 994 us, gain 8.0 and lens 0.50
dioptres, as set.

The 120 fps mode reads only the centre 3072x1728 of the sensor (2x2 binned), so the view
narrows from about 66x41 degrees to about 47x28. The 2304x1296 mode keeps the full view but tops
out at 56 fps (the script would need `SENSOR_MODE` changed and `--fps 56` or lower).

| Setting | Value | Why |
|---|---|---|
| Sensor mode | 1536x864 @ 120 fps (binned) | Reads the sensor out fastest, so less rolling-shutter wobble |
| Exposure | 1 ms fixed (`--exposure-us`) | Props shake the frame at 100-245 Hz (log sess014): 4-10 ms per cycle. 1 ms freezes it; auto exposure picks 10-30 ms and smears it |
| Gain | 8 fixed (`--gain`, 1-16; 0 = auto) | Makes up for the short exposure. Noisier, but sharp |
| Focus | autofocus off, lens at 2 m = 0.5 dioptres (`--focus-m`) | Stops the lens hunting. Sharp from about 1.4 to 3.6 m |
| Sent | 1 of every 4 frames (`--send-every`), the sharpest (`--pick`) | 30 fps on the network; a frame caught mid-shake is skipped |

## Wired link

The laptop's USB Ethernet port (`enx98fc84e3c257`, profile `pi-shared`) is 10.42.0.1. The Pi's
`eth0` (profile `aruco-direct-lan`) has 10.42.0.27 added next to its old 192.168.7.2 (added Nov 15
with `sudo nmcli con mod aruco-direct-lan +ipv4.addresses 10.42.0.27/24`; it survives reboots).

Measured Nov 15, same stream (1536x864, about 50 KB per frame), lag = Pi capture to laptop
receive, from the `X-Timestamp` header each frame carries, clocks NTP-synced (offset 15 ms
measured and removed):

| Link | Frames received | Lag median / p95 / max | Ping |
|---|---|---|---|
| Cable (1 Gbit/s) | 29.3 of 30 fps | 23 / 35 / 66 ms | 0.3 ms, no loss |
| WiFi (both ends about -70 dBm, via the router) | 14.9 of 30 fps | 93 / 224 / 362 ms | 9-113 ms, 10% loss |

Over WiFi the old script queued the frames the link could not carry, so the picture fell further
behind every second. Now the Pi skips a frame for a viewer that has not taken the previous one
yet (the `skipped` count in the status line): a slow link gets fewer frames, never older ones.

## Run

On the Pi (Raspberry Pi OS Bookworm or later, with `python3-picamera2`, which brings
`simplejpeg`):

```bash
python3 ~/drone_cam/cam_stream.py
```

Normally it runs as the boot service below. Only one program can open the camera, so stop the
service before running the script by hand (`sudo systemctl stop drone-cam`).

## Start at boot

`drone-cam.service` starts the stream at every boot with the settings above (the script's
defaults), restarts it if it crashes, and prints a status line to the system log once a minute.
It declares a conflict with `aruco-mission` and `aruco-recorder`, which also use the camera:
starting either of them stops the stream, and starting the stream stops them.

Install (copy the files to the Pi, then one command that asks for the Pi's password):

```bash
scp real/camera/cam_stream.py real/camera/drone-cam.service duonganthinh@10.42.0.27:drone_cam/
```

```bash
ssh -t duonganthinh@10.42.0.27 'pkill -f "^python3 cam_stream.py"; sudo install -m 644 ~/drone_cam/drone-cam.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now drone-cam'
```

Then, on the Pi:

| Action | Command |
|---|---|
| Status and recent log | `systemctl status drone-cam` |
| Follow the log | `journalctl -u drone-cam -f` |
| Restart after updating `cam_stream.py` | `sudo systemctl restart drone-cam` |
| Stop now / turn off at boot | `sudo systemctl stop drone-cam` / `sudo systemctl disable drone-cam` |

To change a setting for the service, add it to the `ExecStart=` line in
`/etc/systemd/system/drone-cam.service` (for example `--gain 12`), then
`sudo systemctl daemon-reload && sudo systemctl restart drone-cam`.

Then on the laptop open `http://10.42.0.27:8000/` in a browser. The raw stream is
`http://10.42.0.27:8000/stream.mjpg` (works in VLC and `cv2.VideoCapture`), and one frame is
`/snapshot.jpg`.

Every 2 s the Pi prints the real capture rate, the sent rate, and the exposure, gain and lens
position the camera reports. Check that capture stays near 120 fps and the lens near 0.50.

## Tuning

- Image too dark: raise `--gain` up to 16 first, then `--exposure-us` (2000 is still fine).
  Above about 3000 the blur comes back.
- Image too bright outdoors: `--gain 1`, or `--gain 0` to let gain follow the light.
- Too much WiFi bandwidth: `--size 960x540`, or `--quality 60`, or `--send-every 8` (15 fps).
- Fixed short exposure under mains lighting (LED/fluorescent) can show light/dark bands or
  flicker. Use daylight, or try `--fps 50 --send-every 2 --exposure-us 10000` (one half-cycle
  of 50 Hz mains) to confirm the cause, then go back to short.
