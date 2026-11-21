#!/bin/bash
# Belly camera (150 deg UVC, icSpring 32e6:9221, looking straight down) -> H.264 RTP on UDP
# 127.0.0.1:5602 -> wfb_drone.sh's video wfb_tx -> laptop UDP 5600 (bench_gui.py, or
#   gst-launch-1.0 udpsrc port=5600 caps="application/x-rtp,media=video,encoding-name=H264,payload=96" \
#     ! rtph264depay ! avdec_h264 ! videoconvert ! autovideosink sync=false ).
# Runs as the user (belly-cam.service from install_wfb.sh, or by hand). Retries when the camera is
# unplugged. Settings, override in /etc/default/wfb-link or the environment:
#   BELLY_SIZE=1280x720 BELLY_FPS=30  the camera's MJPEG mode. Measured 2026-11-21 at the desk:
#                    ~1.1 MB/s on USB (640x480: 0.4 MB/s). The camera shares the Nano's single
#                    480 Mbit hub with the D430 (18.4 MB/s, IR pair + depth @ 15) and the radio;
#                    the bus starves the D430 above ~37 MB/s (docs/jetson.md), so this leaves
#                    >15 MB/s of room. Bright, detailed ground makes bigger JPEGs: 2-3 MB/s at most.
#   BELLY_KBPS=3000  H.264 rate. wfb at MCS 1 / 20 MHz carries ~13 Mbit/s on air; 3 Mbit/s video
#                    with FEC 8/12 = 4.5 Mbit/s leaves room for the tunnel (VIO view, control).
#   BELLY_GOP=15     I-frame every 0.5 s: after a lost packet the picture recovers within 0.5 s.
# Decode and encode are on the Nano's hardware blocks (nvv4l2decoder mjpeg, nvv4l2h264enc):
# ~11 % of one core, nothing taken from OpenVINS.
# Camera controls, set at each start (needs ~/bin/v4l2-ctl, unpacked from v4l-utils by hand):
#   auto exposure (aperture priority): indoor hall 2026-11-21 mean grey 84, nothing clipped;
#   auto white balance ON: the camera came up with it off at 5600 K (green under the hall lights);
#   power line 50 Hz (Vietnam mains) against flicker indoors.
#   BELLY_HOST=192.168.55.100 sends over the USB cable to the laptop instead (desk tests).
[ -f /etc/default/wfb-link ] && . /etc/default/wfb-link
V4L2CTL=${V4L2CTL:-$HOME/bin/v4l2-ctl}
HOST=${BELLY_HOST:-127.0.0.1}
SIZE=${BELLY_SIZE:-1280x720}
FPS=${BELLY_FPS:-30}
KBPS=${BELLY_KBPS:-3000}
GOP=${BELLY_GOP:-15}
PORT=${BELLY_PORT:-5602}
W=${SIZE%x*}; H=${SIZE#*x}
while true; do
  DEV=${BELLY_DEV:-$(ls /dev/v4l/by-id/usb-icSpring_icspring_camera_*-video-index0 2>/dev/null | head -1)}
  if [ -z "$DEV" ] || [ ! -e "$DEV" ]; then echo "belly camera not found, retrying"; sleep 3; continue; fi
  [ -x "$V4L2CTL" ] && "$V4L2CTL" -d "$DEV" -c exposure_auto=3,white_balance_temperature_auto=1,power_line_frequency=1 \
    || echo "camera controls not set (no $V4L2CTL)"
  echo "belly camera $DEV ${W}x${H} @ $FPS -> H.264 $KBPS kbit/s -> udp $HOST:$PORT"
  gst-launch-1.0 -q v4l2src device="$DEV" do-timestamp=true \
    ! image/jpeg,width=$W,height=$H,framerate=$FPS/1 ! jpegparse ! nvv4l2decoder mjpeg=1 \
    ! nvvidconv ! "video/x-raw(memory:NVMM),format=NV12" \
    ! nvv4l2h264enc bitrate=$((KBPS * 1000)) control-rate=1 iframeinterval=$GOP idrinterval=$GOP \
        insert-sps-pps=true preset-level=1 maxperf-enable=1 \
    ! h264parse config-interval=-1 ! rtph264pay pt=96 mtu=1400 config-interval=-1 \
    ! udpsink host=$HOST port=$PORT sync=false async=false
  echo "pipeline ended ($?), restarting in 2 s"
  sleep 2
done
