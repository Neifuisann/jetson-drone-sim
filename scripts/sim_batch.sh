#!/usr/bin/env bash
# Fly several headless sim cases at the same time, one PX4 instance + Gazebo server each.
#
#   scripts/sim_batch.sh <out_dir> <cases_file> [max_parallel]
#
# Each line of <cases_file> is one run:
#   <name> <world> <PARAM=value> [PARAM=value ...]
# A SIM_MODEL=<gz model> entry is not a PX4 param: it flies that case on another Gazebo model
# (e.g. SIM_MODEL=gz_tl_y032_quad), so model variants can run side by side in one batch.
# e.g.
#   notch_1  indoor_1k  SIM_VIB_GYR=0.14 SIM_VIB_FSCL=1.25 SIM_VIB_H2=1.2 IMU_GYRO_NF0_FRQ=115
#
# Every run starts from a fresh parameter set (the x500_full airframe defaults), gets its own
# PX4 instance number N (MAVLink API port 14540+N, Gazebo partition sim_batch_N), flies
# scripts/posctl_flight_test.py, and leaves <out_dir>/<name>.ulg and <name>.log.
# NAV_DLL_ACT=0 is always set (no ground station needed). Instance 0 is left free for
# scripts/sim.sh. Lines starting with # are skipped.
#
# Environment overrides (defaults: the x500_full drone and its Position-mode test flight):
#   SIM_BATCH_BUILD      optional isolated build with its own rootfs (RTH v1.18)
#   SIM_BATCH_AUTOSTART  airframe number, e.g. 4052 for the Kakute H7 drone (default 4050)
#   SIM_BATCH_MODEL      Gazebo model, e.g. gz_kakute_quad (default gz_x500_full)
#   SIM_BATCH_FLIGHT     flight script in scripts/ (default posctl_flight_test.py)
#   SIM_BATCH_TOPICS     logger_topics.txt to install in each instance (default: PX4's own list)
# The flight script gets SIM_BATCH_INSTANCE, SIM_BATCH_WORLD and SIM_BATCH_MODEL in its environment
# (kakute_push_test.py needs them to find its Gazebo partition, world and model).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:?usage: $0 <out_dir> <cases_file> [max_parallel]}"
CASES="${2:?usage: $0 <out_dir> <cases_file> [max_parallel]}"
MAXPAR="${3:-4}"
B="${SIM_BATCH_BUILD:-$ROOT/PX4-Autopilot/build/px4_sitl_default}"
AUTOSTART="${SIM_BATCH_AUTOSTART:-4050}"
SIMMODEL="${SIM_BATCH_MODEL:-gz_x500_full}"
FLIGHT="${SIM_BATCH_FLIGHT:-posctl_flight_test.py}"
TOPICS="${SIM_BATCH_TOPICS:-}"
mkdir -p "$OUT"

# Same reason as scripts/sim.sh: keep ROS's bundled Gazebo out of the way.
strip_ros() { printf '%s' "${1:-}" | tr ':' '\n' | { grep -v -e '^/opt/ros/' -e "^$ROOT/ros2_ws/" || true; } | paste -sd: -; }
PATH="$(strip_ros "$PATH")"
LD_LIBRARY_PATH="$(strip_ros "${LD_LIBRARY_PATH:-}")"
export PATH LD_LIBRARY_PATH
unset ROS_DISTRO AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH GZ_CONFIG_PATH

kill_instance() { # stop PX4 instance $1 and the Gazebo server in its partition
	local i=$1 pid
	"$B/bin/px4-shutdown" --instance "$i" >/dev/null 2>&1 || true
	sleep 2
	for pid in $(pgrep -f "^gz sim" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=sim_batch_$i"; then
			kill "$pid" 2>/dev/null; sleep 1; kill -9 "$pid" 2>/dev/null
		fi
	done
	for pid in $(pgrep -f "^$B/bin/px4 -i $i " || true); do kill -9 "$pid" 2>/dev/null; done
}

run_case() { # run_case <instance> <name> <world> <params...>
	local i=$1 name=$2 world=$3; shift 3
	local wd="$B/rootfs/$i" log="$OUT/$name.log"
	local model="$SIMMODEL" kv0
	local -a pp=()
	for kv0 in "$@"; do  # SIM_MODEL=<gz model> on a case line overrides SIM_BATCH_MODEL for that case
		if [[ "$kv0" == SIM_MODEL=* ]]; then model="${kv0#SIM_MODEL=}"; else pp+=("$kv0"); fi
	done
	set -- "${pp[@]}"
	kill_instance "$i"
	rm -rf "$wd"; mkdir -p "$wd"; : > "$log"
	if [[ -n "$TOPICS" ]]; then
		# PX4 links <instance>/etc to the build's etc, but keeps a real directory if one exists:
		# mirror the build's etc with links and add our own logging/logger_topics.txt.
		mkdir -p "$wd/etc/logging"
		local e
		for e in "$B/etc"/*; do [[ "$(basename "$e")" == logging ]] || ln -s "$e" "$wd/etc/$(basename "$e")"; done
		if [[ -d "$B/etc/logging" ]]; then for e in "$B/etc/logging"/*; do [[ -e "$e" ]] && ln -s "$e" "$wd/etc/logging/"; done; fi
		cp "$TOPICS" "$wd/etc/logging/logger_topics.txt"
	fi
	(
		set +u  # gz_env.sh appends to variables that may be unset
		# shellcheck disable=SC1091
		. "$B/rootfs/gz_env.sh"
		export GZ_PARTITION="sim_batch_$i" GZ_IP=127.0.0.1 HEADLESS=1
		export PX4_SYS_AUTOSTART="$AUTOSTART" PX4_SIM_MODEL="$model" PX4_GZ_WORLD="$world"
		exec "$B/bin/px4" -i "$i" -d
	) >> "$log" 2>&1 &  # append: the batch notes below go to the same file
	local px4_pid=$!
	local p="$B/bin/px4-param"
	for _ in $(seq 1 180); do "$p" --instance "$i" show -q SYS_AUTOSTART >/dev/null 2>&1 && break; sleep 1; done
	sleep 10  # airframe defaults are applied during start-up; set ours after them
	local kv
	for kv in NAV_DLL_ACT=0 "$@"; do
		"$p" --instance "$i" set "${kv%%=*}" "${kv#*=}" >/dev/null 2>&1 || echo "[batch] could not set $kv" >> "$log"
	done
	for kv in "$@"; do
		echo "[batch] $kv -> $("$p" --instance "$i" show -q "${kv%%=*}" 2>/dev/null)" >> "$log"
	done
	SIM_BATCH_CASE="$name" SIM_BATCH_OUT="$OUT" SIM_BATCH_INSTANCE="$i" SIM_BATCH_WORLD="$world" SIM_BATCH_MODEL="$model" \
		timeout 2400 python3 "$ROOT/scripts/$FLIGHT" "udpin:0.0.0.0:$((14540 + i))" > "$OUT/$name.flight.log" 2>&1
	echo "flight exit $?" >> "$OUT/$name.flight.log"
	sleep 3
	kill_instance "$i"
	wait "$px4_pid" 2>/dev/null
	local ulg
	ulg=$(find "$wd/log" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
	if [[ -n "$ulg" ]]; then cp "$ulg" "$OUT/$name.ulg"; fi
	echo "[batch] $name (instance $i): $(tail -2 "$OUT/$name.flight.log" | head -1)"
}

declare -A busy=()  # instance -> pid
while read -r name world params; do
	[[ -z "${name:-}" || "$name" == \#* ]] && continue
	# wait for a free slot
	while true; do
		for inst in "${!busy[@]}"; do
			kill -0 "${busy[$inst]}" 2>/dev/null || unset "busy[$inst]"
		done
		(( ${#busy[@]} < MAXPAR )) && break
		sleep 2
	done
	for inst in $(seq 1 "$MAXPAR"); do [[ -z "${busy[$inst]:-}" ]] && break; done
	# shellcheck disable=SC2086
	run_case "$inst" "$name" "$world" $params &
	busy[$inst]=$!
	echo "[batch] started $name on instance $inst"
	sleep 5  # stagger start-ups
done < "$CASES"
wait
echo "[batch] all done"
