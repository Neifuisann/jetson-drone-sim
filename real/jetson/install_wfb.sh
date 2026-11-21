#!/bin/bash
# Install the wfb-ng field link on the Jetson (docs/wfb-field.md). Run on the Jetson once:
#   sudo bash ~/drone_ws/scripts/install_wfb.sh            (installs, enables at boot, starts now)
#   sudo bash ~/drone_ws/scripts/install_wfb.sh --no-boot  (starts now, not at boot)
#
# Before: wfb-ng built in ~/wfb/src and ~/wfb/drone.key copied (real/laptop/wfb_build_jetson.sh does both).
# Installs:
#   /usr/local/bin/wfb_{tx,rx,tun,keygen,tx_cmd}
#   wfb-link.service   root, wfb_drone.sh: card to monitor mode, channel, video + IP tunnel
#                      (Jetson 10.5.0.2). Takes the RTL8812EU away from Wi-Fi.
#   belly-cam.service  user, belly_cam.sh: belly camera -> H.264 -> the video stream
#   bench-ctl.service  user, bench_ctl.py: HTTP control for bench_gui.py on :8093
#   /etc/default/wfb-link  channel, MCS, camera settings (kept if it exists)
# Enabled at boot by default: the bench may lose power far from the desk (it did once,
# 2026-11-20), and the link must come back without the cable. Back to normal Wi-Fi until the next
# boot: sudo bash wifi_mode.sh wifi; for good: sudo systemctl disable wfb-link.
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
U=${SUDO_USER:-neifui}
H=$(getent passwd "$U" | cut -d: -f6)
S=$H/drone_ws/scripts
for b in wfb_tx wfb_rx wfb_tun wfb_keygen wfb_tx_cmd; do
  [ -x "$H/wfb/src/$b" ] || { echo "missing $H/wfb/src/$b: run real/laptop/wfb_build_jetson.sh on the laptop"; exit 1; }
  install -m 755 "$H/wfb/src/$b" /usr/local/bin/$b
done
[ -f "$H/wfb/drone.key" ] || { echo "missing $H/wfb/drone.key"; exit 1; }

[ -f /etc/default/wfb-link ] || cat > /etc/default/wfb-link <<'EOF'
# wfb-ng field link (wfb_drone.sh, belly_cam.sh). The laptop must use the same channel/link id.
WFB_CHANNEL=165
WFB_MCS=1
WFB_LINK_ID=7669
BELLY_SIZE=1280x720
BELLY_FPS=30
BELLY_KBPS=3000
EOF

cat > /etc/systemd/system/wfb-link.service <<EOF
[Unit]
Description=wfb-ng link: belly video + IP tunnel 10.5.0.2 (wfb_drone.sh)
After=network.target

[Service]
ExecStart=/bin/bash $S/wfb_drone.sh
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

cat > /etc/systemd/system/belly-cam.service <<EOF
[Unit]
Description=Belly camera -> H.264 RTP udp 5602 (belly_cam.sh)
After=wfb-link.service

[Service]
User=$U
ExecStart=/bin/bash $S/belly_cam.sh
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

cat > /etc/systemd/system/bench-ctl.service <<EOF
[Unit]
Description=Bench control HTTP :8093 for bench_gui.py (bench_ctl.py)
After=docker.service

[Service]
User=$U
ExecStart=/usr/bin/python3 -u $S/bench_ctl.py
Restart=always
RestartSec=3
# the VIO container and recorder it starts must outlive a restart of this service
KillMode=process

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
if [ "$1" != "--no-boot" ]; then systemctl enable wfb-link belly-cam bench-ctl; fi
systemctl restart wfb-link belly-cam bench-ctl
sleep 4
systemctl --no-pager --lines=3 status wfb-link belly-cam bench-ctl | grep -E "●|Active|wfb link|belly|bench_ctl"
