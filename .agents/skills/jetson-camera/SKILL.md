---
name: jetson-camera
description: Show the Jetson's RealSense D430 camera (left IR image + depth map) in a browser. Use when the user asks to see, view, open or check the Jetson camera, depth camera or RealSense stream.
---

# View the Jetson camera in the browser

The Jetson Nano (`ssh jetson`, 192.168.55.1 over USB) has a RealSense D430 (USB 8086:0ad4).
A boot service already owns it: `~/ps4cam-drone-depth/realsense_depth.py` (848x480 @ 60 fps),
which writes preview JPEGs while a viewer is watching. `ps4cam_stream.py` serves those as MJPEG.

**Do not open `/dev/video0`/`video1` directly** (OpenCV, gst, v4l2): the camera is busy and the
probe hangs. Not to be confused with the Pi camera (10.42.0.27:8000, see real/camera/README.md).

## Steps

1. Check reachability: `timeout 8 ssh -o ConnectTimeout=4 jetson 'pgrep -af realsense_depth'`.
   If the depth process is missing, the boot service hasn't started (or the camera isn't plugged in).
2. If `curl -s -m 2 http://localhost:8080/` already answers, skip to step 3. Otherwise start the
   tunnel + server with Bash `run_in_background: true`:
   ```bash
   ssh -q -o ExitOnForwardFailure=yes -L 8080:localhost:8080 jetson 'kill $(cat /tmp/jetson-camera.pid 2>/dev/null) 2>/dev/null; sleep 0.5; echo $$ > /tmp/jetson-camera.pid; exec python3 -u ps4cam-drone-depth/ps4cam_stream.py'
   ```
   The pid file matters: when the local ssh dies, the remote server keeps running (no TTY,
   no hangup) and a plain restart fails with `Address already in use`. Never `pkill -f` a pattern
   that also appears in your own command line; it kills the shell running it.
   A `bind [::1]:8080: Cannot assign requested address` line is harmless (IPv4 works).
   Ready line: `Depth preview on http://127.0.0.1:8080`.
3. Open `http://localhost:8080` in the built-in browser pane (`mcp__Claude_Browser__navigate`)
   and take a screenshot to confirm frames arrive (overlay shows cam/depth fps, exposure, nearest distance).
   The projector alternates on/off: the left panel is the clean IR frame (projector off, what VIO
   sees), `ir N fps grey G` its rate and mean grey (target ~70); depth runs at half the camera fps.
4. Stopping the background ssh stops the preview only; depth keeps running on the Jetson.

The user also has a double-click launcher doing the same: `~/Desktop/jetson-camera.sh`
(and `jetson-camera.desktop`), which opens their default browser.
