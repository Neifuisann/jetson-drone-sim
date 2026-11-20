#!/usr/bin/env bash
# Laptop side of the bench VIO: desktop icon ~/Desktop/bench-vio.desktop runs this in a terminal.
# Starts OpenVINS on the Jetson (vio_bench.sh, unless already running), tunnels the viewer
# (vio_view.py, port 8091) and opens http://localhost:8091. Close the window or Ctrl+C to stop:
# VIO stops and the Jetson's boot depth service (ps4cam realsense_start.py) is started again,
# so the "Jetson Camera" icon works afterwards.
#
# Routes, best first: the Jetson's Wi-Fi IP (asked from the Jetson itself, cached), then
# jetson-wifi (mDNS name), then the USB cable (ssh jetson). Not mDNS first: the Jetson announces
# neifui-desktop.local on every interface, and with the cable in it resolves to the cable's
# 192.168.55.1, so the "Wi-Fi" tunnel ran over USB and died when the cable was pulled
# (2026-11-17). The tunnel is re-opened on whatever route works whenever it drops.
PORT=8091
URL="http://localhost:$PORT"
CACHE=~/.cache/bench-vio
mkdir -p "$CACHE"
SSH_OPTS=(-o ConnectTimeout=4 -o BatchMode=yes -o ServerAliveInterval=2 -o ServerAliveCountMax=3)

# route name -> ssh options / destination
route_opts() { [ "$1" = wifi-ip ] && echo "-o HostName=$(cat "$CACHE/wifi_ip" 2>/dev/null) -o HostKeyAlias=neifui-desktop.local"; }
route_dest() { [ "$1" = wifi-ip ] && echo jetson-wifi || echo "$1"; }
jssh() { local r=$1; shift; ssh "${SSH_OPTS[@]}" $(route_opts "$r") "$(route_dest "$r")" "$@"; }

# best working route; learns (and caches) the Jetson's Wi-Fi IP over any route that works
pick_route() {
	local r ip
	[ -s "$CACHE/wifi_ip" ] && jssh wifi-ip true 2>/dev/null && { echo wifi-ip; return 0; }
	for r in jetson-wifi jetson; do
		ip=$(jssh "$r" "ip -4 -o addr show wlan0 | awk '{print \$4}' | cut -d/ -f1" 2>/dev/null) || continue
		if [ -n "$ip" ]; then
			echo "$ip" > "$CACHE/wifi_ip"
			jssh wifi-ip true 2>/dev/null && { echo wifi-ip; return 0; }
		fi
		echo "$r"
		return 0
	done
	return 1
}
describe() { case "$1" in wifi-ip) echo "Wi-Fi ($(cat "$CACHE/wifi_ip"))" ;; jetson-wifi) echo "Wi-Fi (mDNS)" ;; *) echo "USB cable" ;; esac; }

ROUTE=$(pick_route)
if [ -z "$ROUTE" ]; then
	echo "Can't reach the Jetson (Wi-Fi: ssh jetson-wifi, USB cable: ssh jetson). Is it on?"
	read -r -p "Press Enter to close" _
	exit 1
fi
echo "Jetson reachable over $(describe "$ROUTE")"
[ "$ROUTE" = jetson ] && echo "  (no Wi-Fi route: unplugging the cable will cut the viewer until Wi-Fi is back)"

if jssh "$ROUTE" 'docker ps -q -f name=drone-ros-vio' | grep -q .; then
	echo "VIO already running on the Jetson"
else
	echo "Starting VIO. Keep the bench STILL for the first ~3 s after the page says 'initialising'."
	jssh "$ROUTE" 'cd ~/drone_ws && (setsid sh -c "./vio_bench.sh > data/vio_live.log 2>&1" </dev/null >/dev/null 2>&1 &)'
fi

# tunnel, re-opened on the best route each time it drops
# Each loop runs its ssh in the background and waits, so TERM from cleanup (or HUP from closing the
# window) interrupts the wait and the trap takes the ssh down with the loop (killing the ssh first
# let the loop open a new one, which then held the port).
tunnel_loop() {
	local r
	trap 'pkill -P $BASHPID 2>/dev/null; exit 0' TERM HUP
	while true; do
		r=$(pick_route) || { sleep 2; continue; }
		echo "[viewer link over $(describe "$r")]"
		ssh "${SSH_OPTS[@]}" $(route_opts "$r") -q -N -o ExitOnForwardFailure=yes \
			-L "127.0.0.1:$PORT:localhost:$PORT" "$(route_dest "$r")" 2>/dev/null &
		wait $!
		echo "[viewer link lost, reconnecting...]"
		sleep 1
	done
}
# the OpenVINS messages worth seeing, also re-attached after a drop
log_loop() {
	local r
	trap 'pkill -P $BASHPID 2>/dev/null; exit 0' TERM HUP
	while true; do
		r=$(pick_route) || { sleep 2; continue; }
		jssh "$r" 'tail -n 0 -F ~/drone_ws/data/vio_live.log' 2>/dev/null |
			grep --line-buffered -E "\[init\]: successful|failed static|diverg|ERROR|Traceback|Error|VIO RESET|OPENVINS EXITED" &
		wait $!
		sleep 1
	done
}

LOOP_PIDS=()
TUNNEL=0
if ! curl -s -m 2 -o /dev/null "$URL/state.json"; then
	tunnel_loop &
	LOOP_PIDS+=($!)
	TUNNEL=1
fi

cleanup() {
	trap - EXIT INT TERM HUP
	echo
	echo "Stopping VIO on the Jetson and restarting its depth camera service..."
	for p in "${LOOP_PIDS[@]}"; do kill "$p" 2>/dev/null; done
	local r
	r=$(pick_route) || { echo "Jetson unreachable: VIO keeps running there."; exit 0; }
	jssh "$r" 'docker stop -t 5 drone-ros-vio >/dev/null 2>&1;
		pgrep -f "^/usr/bin/python3.6 /home/neifui/ps4cam-drone-depth/realsense_start.py" >/dev/null ||
		(setsid sh -c "/usr/bin/python3.6 /home/neifui/ps4cam-drone-depth/realsense_start.py >> /home/neifui/.cache/ps4cam/launcher.log 2>&1" </dev/null >/dev/null 2>&1 &)'
	exit 0
}
trap cleanup EXIT INT TERM HUP

echo -n "Waiting for the viewer"
for _ in $(seq 90); do
	curl -s -m 1 -o /dev/null "$URL/state.json" && break
	echo -n "."
	sleep 1
done
echo
if ! curl -s -m 2 -o /dev/null "$URL/state.json"; then
	echo "Viewer did not come up. Last lines of the Jetson log:"
	jssh "$ROUTE" 'tail -20 ~/drone_ws/data/vio_live.log'
	read -r -p "Press Enter to close" _
	exit 1
fi
[ "$TUNNEL" = 0 ] && echo "(viewer port already open here: another Bench VIO window or a manual tunnel provides it)"
echo "Opening $URL"
xdg-open "$URL" >/dev/null 2>&1
echo "VIO is running. Close this window or press Ctrl+C to stop it."
echo "---- OpenVINS messages (init, errors) ----"
log_loop &
LOOP_PIDS+=($!)
wait
