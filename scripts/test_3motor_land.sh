#!/usr/bin/env bash
# Sequential, resource-isolated E2E SITL harness for PX4 3-motor emergency spinning landing.
#
# Defaults enforce strict isolation on this 15 GiB RAM laptop:
#   ROS_DOMAIN_ID=44 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=px4_3mot GZ_IP=127.0.0.1
#   UXRCE_PORT=8894 PX4_UXRCE_DDS_PORT=8894 PX4_INSTANCE=0
#   PX4_SYS_AUTOSTART=4052 PX4_SIM_MODEL=gz_t810_loaded_full PX4_GZ_WORLD=indoor HEADLESS=1
#
# Usage:
#   scripts/test_3motor_land.sh --list [--tier tier4]
#   scripts/test_3motor_land.sh --dry-run --tier tier4
#   scripts/test_3motor_land.sh --unit-test
#   scripts/test_3motor_land.sh --offline-only --out-dir logs/3motor_land/m4_dryrun
#   scripts/test_3motor_land.sh --tier tier4 --case T4_HOVER_M1_1p8m_s1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-44}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export GZ_PARTITION="${GZ_PARTITION:-px4_3mot}"
export GZ_IP="${GZ_IP:-127.0.0.1}"
export UXRCE_PORT="${UXRCE_PORT:-8894}"
export PX4_UXRCE_DDS_PORT="${PX4_UXRCE_DDS_PORT:-$UXRCE_PORT}"
export PX4_INSTANCE="${PX4_INSTANCE:-0}"
export PX4_SYS_AUTOSTART="${PX4_SYS_AUTOSTART:-4052}"
export PX4_SIM_MODEL="${PX4_SIM_MODEL:-gz_t810_loaded_full}"
export PX4_GZ_WORLD="${PX4_GZ_WORLD:-indoor}"
export HEADLESS="${HEADLESS:-1}"
export PX4_UXRCE_DDS_NS="${PX4_UXRCE_DDS_NS-}"

TIERS=()
CASES=()
DO_LIST=0
DO_DRY_RUN=0
DO_OFFLINE_ONLY=0
DO_UNIT_TEST=0
ALLOW_PRE_M3=0
NO_OBSERVER_CAM=0
WORLD_OVERRIDE=""
OUT_DIR="$ROOT/logs/3motor_land/run_$(date -u +%Y%m%d_%H%M%S)"
PASS_ARGS=()

require_arg() {
	if [[ $# -lt 2 || -z "${2:-}" ]]; then
		echo "Missing value for $1" >&2
		exit 2
	fi
}

while [[ $# -gt 0 ]]; do
	OPT="$1"
	HAS_EQ=0
	VAL=""
	if [[ "$OPT" == --*=* ]]; then
		HAS_EQ=1
		VAL="${OPT#*=}"
		OPT="${OPT%%=*}"
	fi
	case "$OPT" in
		--tier)
			if [[ "$HAS_EQ" == 1 ]]; then require_arg "$OPT" "$VAL"; TIERS+=("$VAL"); PASS_ARGS+=(--tier "$VAL"); shift
			else require_arg "$OPT" "${2:-}"; TIERS+=("$2"); PASS_ARGS+=(--tier "$2"); shift 2; fi
			;;
		--case)
			if [[ "$HAS_EQ" == 1 ]]; then require_arg "$OPT" "$VAL"; CASES+=("$VAL"); PASS_ARGS+=(--case "$VAL"); shift
			else require_arg "$OPT" "${2:-}"; CASES+=("$2"); PASS_ARGS+=(--case "$2"); shift 2; fi
			;;
		--list) DO_LIST=1; PASS_ARGS+=(--list); shift ;;
		--dry-run) DO_DRY_RUN=1; PASS_ARGS+=(--dry-run); shift ;;
		--offline-only) DO_OFFLINE_ONLY=1; PASS_ARGS+=(--offline-only); shift ;;
		--unit-test) DO_UNIT_TEST=1; PASS_ARGS+=(--unit-test); shift ;;
		--out-dir)
			if [[ "$HAS_EQ" == 1 ]]; then require_arg "$OPT" "$VAL"; OUT_DIR="$VAL"; shift
			else require_arg "$OPT" "${2:-}"; OUT_DIR="$2"; shift 2; fi
			;;
		--allow-pre-m3-fallback) ALLOW_PRE_M3=1; PASS_ARGS+=(--allow-pre-m3-fallback); shift ;;
		--world)
			if [[ "$HAS_EQ" == 1 ]]; then require_arg "$OPT" "$VAL"; WORLD_OVERRIDE="$VAL"; export PX4_GZ_WORLD="$VAL"; PASS_ARGS+=(--world "$VAL"); shift
			else require_arg "$OPT" "${2:-}"; WORLD_OVERRIDE="$2"; export PX4_GZ_WORLD="$2"; PASS_ARGS+=(--world "$2"); shift 2; fi
			;;
		--no-observer-cam) NO_OBSERVER_CAM=1; PASS_ARGS+=(--no-observer-cam); shift ;;
		--offline-ulog)
			if [[ "$HAS_EQ" == 1 ]]; then require_arg "$OPT" "$VAL"; DO_OFFLINE_ONLY=1; PASS_ARGS+=(--offline-ulog "$VAL"); shift
			else require_arg "$OPT" "${2:-}"; DO_OFFLINE_ONLY=1; PASS_ARGS+=(--offline-ulog "$2"); shift 2; fi
			;;
		--t-fail)
			if [[ "$HAS_EQ" == 1 ]]; then require_arg "$OPT" "$VAL"; PASS_ARGS+=(--t-fail "$VAL"); shift
			else require_arg "$OPT" "${2:-}"; PASS_ARGS+=(--t-fail "$2"); shift 2; fi
			;;
		--fail-motor)
			if [[ "$HAS_EQ" == 1 ]]; then require_arg "$OPT" "$VAL"; PASS_ARGS+=(--fail-motor "$VAL"); shift
			else require_arg "$OPT" "${2:-}"; PASS_ARGS+=(--fail-motor "$2"); shift 2; fi
			;;
		-h|--help)
			python3 "$ROOT/scripts/test_3motor_land.py" --help
			exit 0
			;;
		*)
			echo "Unknown option: $1" >&2
			exit 2
			;;
	esac
done

PY_DRIVER="$ROOT/scripts/test_3motor_land.py"

# Non-SITL modes: never start Gazebo or PX4
if [[ "$DO_LIST" == 1 || "$DO_DRY_RUN" == 1 || "$DO_UNIT_TEST" == 1 || "$DO_OFFLINE_ONLY" == 1 ]]; then
	exec python3 "$PY_DRIVER" "${PASS_ARGS[@]}" --out-dir "$OUT_DIR"
fi

# =============================================================================
# Live SITL Mode: Global 1-SITL RAM Safety Guard + Partition-Scoped Cleanup
# =============================================================================
PX4_BUILD="$ROOT/PX4-Autopilot/build/px4_sitl_default"
PX4_BIN="$PX4_BUILD/bin"
AGENT="$ROOT/install/agent/bin/MicroXRCEAgent"

if pgrep -f "[g]z sim" >/dev/null 2>&1 || pgrep -f "px4_sitl_default/bin/[p]x4" >/dev/null 2>&1; then
	echo "ERROR: Refusing to launch SITL — another [g]z sim or px4 process is already running on this host." >&2
	exit 1
fi
[[ -x "$PX4_BIN/px4" ]] || { echo "ERROR: PX4 binary not found at $PX4_BIN/px4" >&2; exit 1; }
[[ -x "$AGENT" ]] || { echo "ERROR: MicroXRCEAgent not found at $AGENT" >&2; exit 1; }

strip_ros() {
	printf '%s' "${1:-}" | tr ':' '\n' | { grep -v -E '^/opt/ros/|/ros2_ws(/|$)' || true; } | paste -sd: -
}

AGENT_PID=""
PX4_PID=""

kill_partition_procs() {
	local pid
	for pid in $(pgrep -f "[g]z sim" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill "$pid" 2>/dev/null || true
		fi
	done
	for _ in 1 2 3 4 5 6; do
		local found=0
		for pid in $(pgrep -f "[g]z sim" || true); do
			if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
				found=1; break
			fi
		done
		[[ "$found" == 0 ]] && break
		sleep 0.5
	done
	for pid in $(pgrep -f "[g]z sim" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill -9 "$pid" 2>/dev/null || true
		fi
	done
	for pid in $(pgrep -f "px4_sitl_default/bin/[p]x4" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill -9 "$pid" 2>/dev/null || true
		fi
	done
	for pid in $(pgrep -f "[M]icroXRCEAgent udp4 -p ${UXRCE_PORT}( |$)" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill "$pid" 2>/dev/null || true
		fi
	done
}

cleanup() {
	timeout 5 "$PX4_BIN/px4-shutdown" --instance "$PX4_INSTANCE" >/dev/null 2>&1 || true
	if [[ -n "${PX4_PID:-}" ]] && kill -0 "$PX4_PID" 2>/dev/null; then
		kill "$PX4_PID" 2>/dev/null || true
		sleep 1
		kill -9 "$PX4_PID" 2>/dev/null || true
	fi
	if [[ -n "${AGENT_PID:-}" ]] && kill -0 "$AGENT_PID" 2>/dev/null; then
		kill "$AGENT_PID" 2>/dev/null || true
	fi
	kill_partition_procs
	AGENT_PID=""
	PX4_PID=""
}
trap cleanup EXIT INT TERM HUP

mkdir -p "$OUT_DIR"

# Run any offline/host cases matching the selection first (do not abort live suite if pre-M3/host pending)
python3 "$PY_DRIVER" "${PASS_ARGS[@]}" --offline-only --out-dir "$OUT_DIR" || true

# Enumerate live SITL cases (with paired baseline dependencies auto-prepended)
mapfile -t LIVE_CASES < <(python3 "$PY_DRIVER" "${PASS_ARGS[@]}" --print-live-case-ids)
if [[ "${#LIVE_CASES[@]}" -eq 0 ]]; then
	echo "[test_3motor_land] No live SITL cases matched selection."
	python3 "$PY_DRIVER" --merge-summaries --out-dir "$OUT_DIR"
	exit $?
fi

for CID in "${LIVE_CASES[@]}"; do
	CASE_WORLD="${WORLD_OVERRIDE:-$(python3 "$PY_DRIVER" --print-case-world "$CID")}"
	export PX4_GZ_WORLD="$CASE_WORLD"
	echo "[test_3motor_land] === Starting live case: $CID (world=$CASE_WORLD, partition=$GZ_PARTITION) ==="
	if pgrep -f "[g]z sim" >/dev/null 2>&1 || pgrep -f "px4_sitl_default/bin/[p]x4" >/dev/null 2>&1; then
		echo "ERROR: Stray SITL process detected before $CID; aborting." >&2
		exit 1
	fi

	CASE_DIR="$OUT_DIR/$CID"
	mkdir -p "$CASE_DIR"
	WD="$PX4_BUILD/rootfs/$PX4_INSTANCE"
	rm -rf "$WD"
	mkdir -p "$WD/etc/logging" "$WD/log"

	# Mirror build etc/ and install custom <75-char logger_topics.txt
	for e in "$PX4_BUILD/etc"/*; do
		[[ "$(basename "$e")" == "logging" ]] || ln -s "$e" "$WD/etc/$(basename "$e")"
	done
	if [[ -d "$PX4_BUILD/etc/logging" ]]; then
		for e in "$PX4_BUILD/etc/logging"/*; do
			[[ -e "$e" ]] && ln -s "$e" "$WD/etc/logging/"
		done
	fi
	rm -f "$WD/etc/logging/logger_topics.txt"
	python3 "$PY_DRIVER" --print-logger-topics > "$WD/etc/logging/logger_topics.txt"

	# Launch MicroXRCEAgent and PX4 SITL in a ROS-stripped environment
	(
		set +u
		PATH="$(strip_ros "$PATH")"
		LD_LIBRARY_PATH="$ROOT/install/agent/lib:$(strip_ros "${LD_LIBRARY_PATH:-}")"
		export PATH LD_LIBRARY_PATH
		unset ROS_DISTRO AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH GZ_CONFIG_PATH
		export GZ_PARTITION GZ_IP ROS_DOMAIN_ID ROS_LOCALHOST_ONLY UXRCE_PORT PX4_UXRCE_DDS_PORT
		exec "$AGENT" udp4 -p "$UXRCE_PORT"
	) > "$CASE_DIR/agent.log" 2>&1 &
	AGENT_PID=$!

	(
		set +u
		PATH="$(strip_ros "$PATH")"
		LD_LIBRARY_PATH="$(strip_ros "${LD_LIBRARY_PATH:-}")"
		export PATH LD_LIBRARY_PATH
		unset ROS_DISTRO AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH GZ_CONFIG_PATH
		# shellcheck disable=SC1091
		source "$PX4_BUILD/rootfs/gz_env.sh"
		export GZ_PARTITION GZ_IP HEADLESS PX4_SYS_AUTOSTART PX4_SIM_MODEL PX4_GZ_WORLD
		export PX4_UXRCE_DDS_PORT PX4_UXRCE_DDS_NS
		export PX4_PARAM_SDLOG_PROFILE=139
		export PX4_PARAM_UXRCE_DDS_SYNCT=0
		export PX4_PARAM_NAV_DLL_ACT=0
		if [[ "$ALLOW_PRE_M3" == 1 ]]; then
			export PX4_PARAM_SYS_FAILURE_EN=1
		fi
		cd "$PX4_BUILD/rootfs"
		exec "$PX4_BIN/px4" -i "$PX4_INSTANCE" -d
	) > "$CASE_DIR/sitl.log" 2>&1 &
	PX4_PID=$!

	READY=0
	for _ in $(seq 1 90); do
		if grep -q "Startup script returned successfully" "$CASE_DIR/sitl.log" 2>/dev/null \
			&& "$PX4_BIN/px4-param" --instance "$PX4_INSTANCE" show -q SIM_VIB_H2 >/dev/null 2>&1; then
			READY=1
			break
		fi
		kill -0 "$PX4_PID" 2>/dev/null || break
		sleep 1
	done
	if [[ "$READY" != 1 ]]; then
		echo "[test_3motor_land] ERROR: PX4 SITL failed to boot for $CID (see $CASE_DIR/sitl.log)" >&2
		cleanup
		python3 "$PY_DRIVER" --record-live-failure "$CID" --flight-rc 1 --out-dir "$OUT_DIR" \
			--reason "PX4 SITL failed to boot (see sitl.log)" || true
		continue
	fi
	sleep 2

	LIVE_ARGS=(--run-live-case "$CID" --out-dir "$OUT_DIR" --instance "$PX4_INSTANCE" \
		--mav-url "udpin:0.0.0.0:$((14540 + PX4_INSTANCE))" --world "$CASE_WORLD")
	[[ "$ALLOW_PRE_M3" == 1 ]] && LIVE_ARGS+=(--allow-pre-m3-fallback)
	[[ "$NO_OBSERVER_CAM" == 1 ]] && LIVE_ARGS+=(--no-observer-cam)

	FLIGHT_RC=0
	(
		if [[ -f "$ROOT/scripts/env.sh" ]]; then
			set +u
			# shellcheck disable=SC1091
			source "$ROOT/scripts/env.sh"
			set -u
		fi
		export GZ_PARTITION GZ_IP ROS_DOMAIN_ID ROS_LOCALHOST_ONLY
		python3 "$PY_DRIVER" "${LIVE_ARGS[@]}"
	) > "$CASE_DIR/flight.log" 2>&1 || FLIGHT_RC=$?

	# Flush logger and stop this SITL instance cleanly before reading .ulg
	timeout 5 "$PX4_BIN/px4-logger" --instance "$PX4_INSTANCE" stop >/dev/null 2>&1 || true
	sleep 1
	cleanup

	ULG_SRC="$(find "$WD/log" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
	ULG_ARGS=()
	if [[ -n "$ULG_SRC" && -f "$ULG_SRC" ]]; then
		cp "$ULG_SRC" "$CASE_DIR/$CID.ulg"
		ULG_ARGS=(--ulog "$CASE_DIR/$CID.ulg")
	fi

	if [[ "$FLIGHT_RC" == 2 ]]; then
		echo "[test_3motor_land] $CID -> PRE_M3_PARAM_MISSING"
	elif [[ "$FLIGHT_RC" != 0 ]]; then
		echo "[test_3motor_land] FAIL: $CID live runner exited with rc=$FLIGHT_RC" >&2
		python3 "$PY_DRIVER" --record-live-failure "$CID" --flight-rc "$FLIGHT_RC" \
			--out-dir "$OUT_DIR" "${ULG_ARGS[@]}" || true
	elif [[ -f "$CASE_DIR/$CID.ulg" ]]; then
		python3 "$PY_DRIVER" --score-case "$CID" --ulog "$CASE_DIR/$CID.ulg" --out-dir "$OUT_DIR" || true
		if [[ ! -f "$CASE_DIR/summary.json" ]]; then
			python3 "$PY_DRIVER" --record-live-failure "$CID" --flight-rc 1 \
				--out-dir "$OUT_DIR" "${ULG_ARGS[@]}" --reason "--score-case did not write summary.json" || true
		fi
	else
		echo "[test_3motor_land] FAIL: no .ulg produced for $CID (rc=$FLIGHT_RC)" >&2
		python3 "$PY_DRIVER" --record-live-failure "$CID" --flight-rc 0 \
			--out-dir "$OUT_DIR" --reason "no .ulg produced (rc=0)" || true
	fi
done

MERGE_RC=0
python3 "$PY_DRIVER" --merge-summaries --out-dir "$OUT_DIR" || MERGE_RC=$?
echo "[test_3motor_land] Finished live SITL run set in $OUT_DIR (rc=$MERGE_RC)"
exit "$MERGE_RC"
