#!/usr/bin/env bash
# Laptop side of the bench VIO: desktop icon ~/Desktop/bench-vio.desktop runs this in a terminal.
# Starts OpenVINS on the Jetson (vio_bench.sh, unless already running), tunnels the viewer
# (vio_view.py, port 8091) and opens http://localhost:8091. Close the window or Ctrl+C to stop:
# VIO stops and the Jetson's boot depth service (ps4cam realsense_start.py) is started again,
# so the "Jetson Camera" icon works afterwards. Reaches the Jetson over Wi-Fi (ssh jetson-wifi),
# else over the USB cable (ssh jetson).
PORT=8091
URL="http://localhost:$PORT"
HOST=
for h in jetson-wifi jetson; do
	if ssh -o ConnectTimeout=4 -o BatchMode=yes "$h" true 2>/dev/null; then HOST=$h; break; fi
done
if [ -z "$HOST" ]; then
	echo "Can't reach the Jetson (Wi-Fi: ssh jetson-wifi, USB cable: ssh jetson). Is it on?"
	read -r -p "Press Enter to close" _
	exit 1
fi
echo "Jetson reachable as '$HOST'"

STARTED=0
if ssh "$HOST" 'docker ps -q -f name=drone-ros-vio' | grep -q .; then
	echo "VIO already running on the Jetson"
else
	echo "Starting VIO. Keep the bench STILL for the first ~3 s after the page says 'initialising'."
	ssh "$HOST" 'cd ~/drone_ws && (setsid sh -c "./vio_bench.sh > data/vio_live.log 2>&1" </dev/null >/dev/null 2>&1 &)'
	STARTED=1
fi

SSH_PID=
if ! curl -s -m 2 -o /dev/null "$URL/state.json"; then
	ssh -q -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
		-L "127.0.0.1:$PORT:localhost:$PORT" "$HOST" &
	SSH_PID=$!
fi

cleanup() {
	trap - EXIT INT TERM HUP
	echo
	echo "Stopping VIO on the Jetson and restarting its depth camera service..."
	[ -n "$SSH_PID" ] && kill "$SSH_PID" 2>/dev/null
	ssh -o ConnectTimeout=4 "$HOST" 'docker stop -t 5 drone-ros-vio >/dev/null 2>&1;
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
	ssh "$HOST" 'tail -20 ~/drone_ws/data/vio_live.log'
	read -r -p "Press Enter to close" _
	exit 1
fi
echo "Opening $URL"
xdg-open "$URL" >/dev/null 2>&1
echo "VIO is running. Close this window or press Ctrl+C to stop it."
echo "---- OpenVINS messages (init, errors) ----"
# keep the window busy with the useful part of the log; Ctrl+C / closing -> cleanup
ssh "$HOST" 'tail -n 0 -F ~/drone_ws/data/vio_live.log' 2>/dev/null |
	grep --line-buffered -E "\[init\]: successful|failed static|diverg|ERROR|Traceback|Error" &
wait
