#!/bin/bash
# Belly camera (150 deg UVC, icSpring 32e6:9221, looking straight down) -> H.264 RTP on UDP
# 127.0.0.1:5602 ->
#   - wfb mode (wfb-tun present): wfb_drone.sh's video wfb_tx -> laptop UDP 5600
#   - Wi-Fi / cable mode (wfb-tun absent): bench_ctl.py belly_relay() forwards 127.0.0.1:5602
#     unicast to (active_client_ip, 5600) while the laptop console polls (/flight, /status, /vio).
# Runs as the user (belly-cam.service from install_wfb.sh, or by hand). Retries when the camera is
# unplugged. Settings, override in /etc/default/wfb-link or the environment:
#   BELLY_SIZE=1280x720 BELLY_FPS=30  the camera's MJPEG mode. Measured 2026-11-21 at the desk:
#                    ~1.1 MB/s on USB (640x480: 0.4 MB/s). Bright, detailed ground makes bigger
#                    JPEGs: 2-3 MB/s at most.
#   BELLY_KBPS       H.264 rate on wfb-ng (/sys/class/net/wfb-tun present): default 3000 kbit/s
#                    (wfb at MCS 1 / 20 MHz carries ~13 Mbit/s on air; 3 Mbit/s + FEC 8/12 = 4.5 Mbit/s).
#   BELLY_KBPS_WIFI  H.264 rate when wfb-tun is absent (Wi-Fi / cable): default 1200 kbit/s
#                    (1.2 Mbit/s belly + 0.6 Mbit/s IR keeps total video airtime <= 1.8 Mbit/s for
#                    jitter-free 5 Hz HUD; separate from BELLY_KBPS so /etc/default/wfb-link's
#                    BELLY_KBPS=3000 does not override Wi-Fi).
#   BELLY_GOP=15     I-frame every 0.5 s: after a lost packet or fresh client connect, picture recovers <= 0.5 s.
# Decode and encode are on the Nano's hardware blocks (nvv4l2decoder mjpeg, nvv4l2h264enc):
# ~11 % of one core, nothing taken from OpenVINS.
# Camera controls, set at each start (needs ~/bin/v4l2-ctl, unpacked from v4l-utils by hand):
#   auto exposure (aperture priority): indoor hall 2026-11-21 mean grey 84, nothing clipped;
#   auto white balance ON: the camera came up with it off at 5600 K (green under the hall lights);
#   power line 50 Hz (Vietnam mains) against flicker indoors.
#   BELLY_HOST=192.168.55.100 BELLY_PORT=5600 sends directly over the USB cable (desk override).
# Recording (2026-12-12, docs/wfb-field.md, journal 2026-12_sensor-fusion): the camera's own MJPEG frames, untouched, are also written to
# ~/drone_ws/data/belly/ as 60 s Matroska segments, so belly-camera optical flow can be tested offline on a
# real flight against the PB04 and the lidar. The 1.2-3 Mbit/s H.264 stream is too compressed for that: fine
# floor specks are what the tracker follows. It is a ring: the newest BELLY_REC_FILES segments stay.
#   BELLY_REC=1          0 turns recording off.
#   BELLY_REC_DIR        default ~/drone_ws/data/belly
#   BELLY_REC_SEG=60     seconds per file. A cut power loses at most the open segment's index, and Matroska
#                        files stay readable when cut short (mp4 would not).
#   BELLY_REC_FILES=30   files kept (30 min, 2-6 GB at the measured 1.1-3 MB/s); older ones are deleted,
#                        also those of earlier runs. Copy a flight off before flying 30 more minutes.
#   BELLY_REC_MIN_GB=4   no recording when less than this is free on the data disk (39 GB free 2026-12-12).
# The recording branch sits behind a leaky queue: a slow SD card drops recorded frames, never the live video.
# Each start writes belly_<stamp>.txt with the Jetson's wall clock and uptime at launch; frame times in the
# files count from that launch. The Jetson clock can be off (no RTC), so line a recording up with the FC log
# by its yaw rate (the image rotates with yaw) rather than by the clock.
# Optical flow (2026-12-12, docs/vio-px4.md "Belly camera velocity"): the decoded picture is also scaled to grey
# 640x360 on the hardware converter and served on 127.0.0.1:BELLY_FLOW_PORT (GDP over TCP, 7 MB/s on loopback;
# not shmsink: logind's RemoveIPC deletes the user's /dev/shm files when the last SSH session ends, which cut
# the tracker off on the first bench test 2026-12-12); belly_flow.py (started here, restarted
# when it exits) tracks the floor and sends the motion to pos_supervisor.py, which sends a velocity to the FC.
#   BELLY_FLOW=1         0 turns the flow branch and belly_flow.py off (the FC then just gets no belly velocity).
#   BELLY_FLOW_PORT=5612
#   BELLY_FLOW_SIZE=640x360  the size belly_calib.json was fitted at; 6.5 ms per frame on one Nano core.
#   BELLY_FLOW_FPS=15    frames tracked per second. With the full flight stack running (OpenVINS starting, lidar,
#                        depth, supervisor) the Nano had 10 % CPU idle; tracking all 30 fps took it to 3 %
#                        (bench 2026-12-12), 15 fps halves that. Outputs go to the FC at 8 Hz anyway.
#   BELLY_PAD_SHM=1      RTH/landing-gated A3 precision-pad detector publishing .pad_fix.json (0 to disable).
# The branch sits behind a 1-buffer leaky queue: a busy tracker drops flow frames, never the live video.
[ -f /etc/default/wfb-link ] && . /etc/default/wfb-link
[ -f /home/neifui/drone_ws/wfb.env ] && . /home/neifui/drone_ws/wfb.env
V4L2CTL=${V4L2CTL:-$HOME/bin/v4l2-ctl}
HOST=${BELLY_HOST:-127.0.0.1}
SIZE=${BELLY_SIZE:-1280x720}
FPS=${BELLY_FPS:-30}
GOP=${BELLY_GOP:-15}
PORT=${BELLY_PORT:-5602}
W=${SIZE%x*}; H=${SIZE#*x}
REC=${BELLY_REC:-1}
REC_DIR=${BELLY_REC_DIR:-$HOME/drone_ws/data/belly}
REC_SEG=${BELLY_REC_SEG:-60}
REC_FILES=${BELLY_REC_FILES:-30}
REC_MIN_GB=${BELLY_REC_MIN_GB:-4}
FLOW=${BELLY_FLOW:-1}
FLOW_PORT=${BELLY_FLOW_PORT:-5612}
FLOW_SIZE=${BELLY_FLOW_SIZE:-640x360}
FLOW_FPS=${BELLY_FLOW_FPS:-15}
PAD_SHM=${BELLY_PAD_SHM:-1}
FW=${FLOW_SIZE%x*}; FH=${FLOW_SIZE#*x}
HERE=$(cd "$(dirname "$0")" && pwd)
flow_branch() {
  [ "$FLOW" = 1 ] || return 0
  echo "d. ! queue leaky=downstream max-size-buffers=1 ! nvvidconv ! video/x-raw,format=GRAY8,width=$FW,height=$FH" \
       "! videorate drop-only=true ! video/x-raw,framerate=$FLOW_FPS/1 ! gdppay ! tcpserversink host=127.0.0.1 port=$FLOW_PORT sync=false async=false"
}
if [ "$FLOW" = 1 ] && [ -f "$HERE/belly_flow.py" ]; then
  PAD_ARG=""
  [ "$PAD_SHM" = 1 ] && PAD_ARG="--pad-shm"
  # one tracker for the life of this script; flock keeps a second copy (service restart) from starting
  (setsid flock -n /run/lock/belly_flow.lock sh -c "while true; do python3 '$HERE/belly_flow.py' --port '$FLOW_PORT' \
      --size '$FLOW_SIZE' $PAD_ARG; sleep 2; done" </dev/null >/run/lock/belly_flow.log 2>&1 &)
fi
rec_branch() {
  # prints the tee branch that records, or nothing
  [ "$REC" = 1 ] || return 0
  mkdir -p "$REC_DIR" || return 0
  # keep the newest REC_FILES - 1 segments of earlier runs (this run's splitmuxsink only counts its own)
  ls -1t "$REC_DIR"/belly_*.mkv 2>/dev/null | tail -n +"$REC_FILES" | xargs -r rm -f
  ls -1t "$REC_DIR"/belly_*.txt 2>/dev/null | tail -n +"$REC_FILES" | xargs -r rm -f
  local free_gb
  free_gb=$(df -P "$REC_DIR" | awk 'NR==2 {print int($4 / 1048576)}')
  if [ "${free_gb:-0}" -lt "$REC_MIN_GB" ]; then
    echo "belly recording off: ${free_gb} GB free < ${REC_MIN_GB} GB" >&2
    return 0
  fi
  local stamp
  stamp=$(date +%Y%m%d_%H%M%S)
  printf 'wall %s\nuptime %s\nsize %s fps %s seg_s %s\n' "$(date +%s.%N)" "$(cut -d' ' -f1 /proc/uptime)" \
    "$SIZE" "$FPS" "$REC_SEG" > "$REC_DIR/belly_${stamp}.txt"
  echo "t. ! queue leaky=downstream max-size-buffers=0 max-size-bytes=0 max-size-time=2000000000" \
       "! splitmuxsink muxer=matroskamux location=$REC_DIR/belly_${stamp}_%04d.mkv" \
       "max-size-time=$((REC_SEG * 1000000000)) max-files=$REC_FILES"
}
while true; do
  if [ -e /sys/class/net/wfb-tun ]; then
    KBPS=${BELLY_KBPS:-3000}
  else
    KBPS=${BELLY_KBPS_WIFI:-1200}
  fi
  DEV=${BELLY_DEV:-$(ls /dev/v4l/by-id/usb-icSpring_icspring_camera_*-video-index0 2>/dev/null | head -1)}
  if [ -z "$DEV" ] || [ ! -e "$DEV" ]; then echo "belly camera not found, retrying"; sleep 3; continue; fi
  [ -x "$V4L2CTL" ] && "$V4L2CTL" -d "$DEV" -c exposure_auto=3,white_balance_temperature_auto=1,power_line_frequency=1 \
    || echo "camera controls not set (no $V4L2CTL)"
  RECB=$(rec_branch)
  FLOWB=$(flow_branch)
  echo "belly camera $DEV ${W}x${H} @ $FPS -> H.264 $KBPS kbit/s -> udp $HOST:$PORT${RECB:+, recording to $REC_DIR}"
  # shellcheck disable=SC2086  # RECB is a list of gst-launch words
  # The tee sits before jpegparse: jpegparse cannot read this camera's JPEG header and then drops width and
  # height from its caps, which matroskamux refuses (not-negotiated, 2026-12-12); nvv4l2decoder does not care.
  # No -e: after an error, gst-launch -e waits for an EOS that never comes and the loop never restarts.
  gst-launch-1.0 -q v4l2src device="$DEV" do-timestamp=true \
    ! image/jpeg,width=$W,height=$H,framerate=$FPS/1 ! tee name=t \
    t. ! queue leaky=downstream max-size-buffers=1 ! jpegparse ! nvv4l2decoder mjpeg=1 ! tee name=d \
    d. ! queue leaky=downstream max-size-buffers=1 ! nvvidconv ! "video/x-raw(memory:NVMM),format=NV12" \
    ! nvv4l2h264enc bitrate=$((KBPS * 1000)) control-rate=1 iframeinterval=$GOP idrinterval=$GOP \
        insert-sps-pps=true preset-level=1 maxperf-enable=1 \
    ! h264parse config-interval=-1 ! rtph264pay pt=96 mtu=1400 config-interval=-1 \
    ! udpsink host=$HOST port=$PORT sync=false async=false \
    $RECB $FLOWB
  echo "pipeline ended ($?), restarting in 2 s"
  sleep 2
done
