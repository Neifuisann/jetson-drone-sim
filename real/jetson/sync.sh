#!/bin/bash
# Copy the build context from this repo to the Jetson (ssh host "jetson")
# and optionally build the image there:
#   real/jetson/sync.sh [--check|--build|--vio]
# JETSON_HOST=neifui@10.5.0.2 real/jetson/sync.sh   same over the wfb-ng radio or Wi-Fi (field, cable out; the
#   flight console's Sync fix does this by itself). Scripts only: --build over the radio takes far too long.
# --check   run local pre-sync validation only (Python 3.6 syntax/AST, bash -n, JSON, OpenVINS YAML), no SSH.
# All rsync transfers use --delay-updates and consolidated file lists so a mid-transfer link drop never leaves
# half-written scripts on the Jetson.
set -euo pipefail

MODE=""
if [ $# -gt 1 ]; then
	echo "usage: $0 [--check|--build|--vio]" >&2
	exit 1
fi
case "${1:-}" in
""|--check|--build|--vio) MODE="${1:-}" ;;
*) echo "usage: $0 [--check|--build|--vio]" >&2; exit 1 ;;
esac

J=${JETSON_HOST:-jetson}
SO=${JETSON_SSH_OPTS:-}   # e.g. "-o HostKeyAlias=192.168.55.1" over Wi-Fi (real/laptop/jetson_link.py)
SO_ARR=()
if [ -n "$SO" ]; then
	read -r -a SO_ARR <<< "$SO"
fi
RSYNC_SSH=(ssh "${SO_ARR[@]}")
RSYNC_RSH=$(printf '%q ' "${RSYNC_SSH[@]}")
RSYNC_RSH=${RSYNC_RSH% }

jssh() {
	# shellcheck disable=SC2029  # callers pass single-quoted remote command strings
	ssh "${SO_ARR[@]}" "$J" "$@"
}

jrsync() {
	rsync -e "$RSYNC_RSH" -a --delay-updates "$@"
}

cd "$(dirname "$0")/../.."

# Files synced to ~/drone_ws/
ROOT_FILES=(
	real/jetson/Dockerfile
	real/jetson/run.sh
	real/jetson/setup_lidar_pins.sh
	real/jetson/vio_bench.sh
	real/jetson/replay_jetson.sh
)

# Files synced to ~/drone_ws/scripts/ (single atomic --delay-updates rsync batch).
# PX4 (Kakute) side: docs/vio-px4.md + docs/lidar-loc.md; scan_loc.py is the lidar map library (numpy only).
# Boot without UPS (docs/jetson.md "Boot and power loss"): harden_boot.sh installs vio-autostart.service.
# RL policy shadow mode (docs/rl-policy.md): rl_policy_np.py + rl_shadow.py (+ optional real/jetson/rl_policy.npz).
SCRIPT_FILES=(
	scripts/px4_imu_to_ros.py
	real/loopclose/scan_loc.py
	real/loopclose/gauss_odom.py
	real/jetson/ydlidar_s2.py
	real/jetson/scan_view.py
	real/jetson/fc_mavlink_imu.py
	real/jetson/flight_physics.py
	real/jetson/home_anchor.py
	real/jetson/trail_anchor.py
	real/jetson/gps_place.py
	real/jetson/rs_ir_pub.py
	real/jetson/rs_usb_check.py
	real/jetson/rs_alt_ae_probe.py
	real/jetson/realsense_ir_check.py
	real/jetson/setup_wifi_dongle.sh
	real/jetson/install_8821cu.sh
	real/jetson/install_8812eu.sh
	real/jetson/wifi_mode.sh
	real/jetson/wifi_watchdog.sh
	real/jetson/wifi_cap.sh
	real/jetson/vio_view.py
	real/jetson/vio_watchdog.py
	real/jetson/vio_mavlink.py
	real/jetson/depth_obstacle.py
	real/jetson/depth_capture.py
	real/jetson/belly_flow.py
	real/jetson/belly_vel.py
	real/jetson/belly_calib.json
	real/jetson/px4_cdr.py
	real/jetson/vio_px4.py
	real/jetson/pos_supervisor.py
	real/jetson/xy_fusion.py
	real/jetson/visual_reloc.py
	real/jetson/obstacle_px4.py
	real/jetson/people_track.py
	real/jetson/lidar_loc.py
	real/jetson/imu_health.py
	real/jetson/nav_primitives.py
	real/jetson/rth.py
	real/jetson/pad.py
	real/jetson/pad_check.py
	real/jetson/landing_vision.py
	real/jetson/offboard_exec.py
	real/jetson/mission_nav.py
	real/jetson/offboard_node.py
	real/jetson/fc_tcp_relay.py
	real/jetson/lidar_check.py
	real/jetson/cam_tilt_check.py
	real/jetson/wfb_drone.sh
	real/jetson/belly_cam.sh
	real/jetson/bench_ctl.py
	real/jetson/ir_tap.py
	real/jetson/ir_ram_rec.py
	real/jetson/install_wfb.sh
	real/jetson/drone_set_clock.sh
	real/jetson/install_clock.sh
	real/jetson/vio_autostart.py
	real/jetson/vio_start_timing.py
	real/jetson/vio_cpu.py
	real/jetson/vio_depth_check.py
	real/jetson/vio-autostart.service
	real/jetson/drone-gpu-clock.service
	real/jetson/harden_boot.sh
	real/jetson/rl_policy_np.py
	real/jetson/rl_shadow.py
)

# Python & build files under real/jetson/gpu/ (validated for Python 3.6 + zero pymavlink,
# and synced to both ~/drone_ws/gpu/ and ~/drone_ws/scripts/gpu/ so Docker /scripts imports
# `from gpu import accel` directly and real/jetson/gpu/Dockerfile.gpu's `COPY scripts/gpu` works cleanly).
GPU_PY_FILES=(
	real/jetson/gpu/__init__.py
	real/jetson/gpu/accel.py
	real/jetson/gpu/vpi_backend.py
	real/jetson/gpu/selftest.py
)
GPU_REQUIRED_FILES=(
	real/jetson/gpu/Makefile
	real/jetson/gpu/CMakeLists.txt
	real/jetson/gpu/include/drone_gpu_api.h
	real/jetson/gpu/build_native.sh
)

validate_local() {
	local f
	local py_files=()
	local sh_files=()
	for f in "${ROOT_FILES[@]}" "${SCRIPT_FILES[@]}" "${GPU_PY_FILES[@]}" "${GPU_REQUIRED_FILES[@]}"; do
		if [ ! -f "$f" ]; then
			echo "sync.sh: missing local file: $f" >&2
			return 1
		fi
		case "$f" in
		*.py) py_files+=("$f") ;;
		*.sh) sh_files+=("$f") ;;
		esac
	done
	for f in "${sh_files[@]}"; do
		bash -n "$f"
	done
	python3 - "${py_files[@]}" <<'PY'
import ast
import io
import json
import os
import sys
import tokenize

errors = []
for path in sys.argv[1:]:
    try:
        with tokenize.open(path) as fh:
            src = fh.read()
        tree = ast.parse(src, filename=path, feature_version=(3, 6))
        compile(tree, path, "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                for alias in node.names:
                    if alias.name == "annotations":
                        errors.append("%s:%d: from __future__ import annotations requires Python 3.7+" % (path, node.lineno))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "pymavlink":
                        errors.append("%s:%d: pymavlink is not installed on the Jetson" % (path, node.lineno))
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] == "pymavlink":
                    errors.append("%s:%d: pymavlink is not installed on the Jetson" % (path, node.lineno))
        # Reject Python 3.8+ f-string debug specifiers (f"{x=}") that ast.parse(3, 6) accepts on Python 3.12+
        fstr_depth = 0
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        f_start = getattr(tokenize, "FSTRING_START", None)
        f_end = getattr(tokenize, "FSTRING_END", None)
        for idx, tok in enumerate(toks):
            if f_start is not None and tok.type == f_start:
                fstr_depth += 1
            elif f_end is not None and tok.type == f_end:
                fstr_depth = max(0, fstr_depth - 1)
            elif fstr_depth > 0 and tok.type == tokenize.OP and tok.string == "=":
                nxt = toks[idx + 1] if idx + 1 < len(toks) else None
                if nxt is not None and nxt.type == tokenize.OP and nxt.string in ("}", "!", ":"):
                    errors.append("%s:%d: f-string '=' debug specifier requires Python 3.8+" % (path, tok.start[0]))
    except (OSError, SyntaxError, tokenize.TokenError) as exc:
        errors.append("%s: %s" % (path, exc))

try:
    with open("real/jetson/belly_calib.json", "r", encoding="utf-8") as fh:
        cal = json.load(fh)
    if not isinstance(cal, dict):
        errors.append("real/jetson/belly_calib.json: top-level JSON must be an object")
except (OSError, ValueError) as exc:
    errors.append("real/jetson/belly_calib.json: %s" % exc)

ov_cfg = "real/openvins_bench/estimator_config.yaml"
if os.path.isfile(ov_cfg):
    try:
        import cv2
        fs = cv2.FileStorage(ov_cfg, 0)
        root = fs.root()
        bad = [k for k in root.keys() if root.getNode(k).type() in (5, 6)]
        fs.release()
        if bad:
            errors.append("%s: OpenCV FileStorage parsed scalar keys as map/seq (colon in comment?): %s" % (ov_cfg, bad))
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        errors.append("%s: %s" % (ov_cfg, exc))

if errors:
    for err in errors:
        print("sync.sh pre-check FAIL: %s" % err, file=sys.stderr)
    sys.exit(1)
PY
}

validate_local
if [ "$MODE" = "--check" ]; then
	echo "sync.sh --check: OK (${#ROOT_FILES[@]} root, ${#SCRIPT_FILES[@]} scripts, ${#GPU_PY_FILES[@]} gpu py validated for Python 3.6 / bash / JSON)"
	exit 0
fi

jssh 'mkdir -p ~/drone_ws/src ~/drone_ws/scripts ~/drone_ws/scripts/gpu ~/drone_ws/gpu ~/drone_ws/pylib ~/drone_ws/firmware'
if [ -d ros2_ws/src/px4_msgs ]; then jrsync --delete --exclude build --exclude .git ros2_ws/src/px4_msgs "$J":~/drone_ws/src/; fi
if [ -d Micro-XRCE-DDS-Agent ]; then jrsync --delete --exclude build --exclude .git Micro-XRCE-DDS-Agent "$J":~/drone_ws/; fi
jrsync "${ROOT_FILES[@]}" "$J":~/drone_ws/

EXTRA_SCRIPTS=()
if [ -f real/jetson/rl_policy.npz ]; then EXTRA_SCRIPTS+=(real/jetson/rl_policy.npz); fi
jrsync "${SCRIPT_FILES[@]}" "${EXTRA_SCRIPTS[@]}" "$J":~/drone_ws/scripts/

# Sync GPU acceleration sources & Python 3.6 package (preserve Jetson-built *.so binaries)
# to both ~/drone_ws/gpu/ (host build location) and ~/drone_ws/scripts/gpu/ (mounted at /scripts/gpu inside Docker).
jrsync --exclude '*.so' --exclude '*.o' --exclude '__pycache__' --exclude 'build' real/jetson/gpu/ "$J":~/drone_ws/gpu/
jrsync --exclude '*.so' --exclude '*.o' --exclude '__pycache__' --exclude 'build' real/jetson/gpu/ "$J":~/drone_ws/scripts/gpu/
# C++ versions of the hot NumPy loops, built and checked on the Nano. Until 2026-12-30 they were never built there and the nodes ran NumPy.
jssh 'cd drone_ws/scripts/gpu && ./build_native.sh' || echo "WARNING: no native kernels on the Jetson, the nodes use NumPy (slower, same results)"

# Flashing from the Jetson needs pyserial (pure Python, from this laptop) and PX4's px_uploader.py
if [ -d /usr/lib/python3/dist-packages/serial ]; then jrsync /usr/lib/python3/dist-packages/serial "$J":~/drone_ws/pylib/; fi
if [ -f PX4-Autopilot/Tools/px_uploader.py ]; then jrsync PX4-Autopilot/Tools/px_uploader.py "$J":~/drone_ws/firmware/; fi
jrsync --exclude kalibr_imucam_chain.yaml real/openvins_bench "$J":~/drone_ws/

if [ "$MODE" = "--build" ]; then
	jssh 'cd ~/drone_ws && docker build -t drone-ros:humble .'
fi
# --vio: OpenVINS image (drone-ros:vio) on top of drone-ros:humble, see Dockerfile.vio.
# It carries release/1.17 px4_msgs: run real/jetson/px4_msgs_update.sh <PX4 tree> afterwards for the FC's own.
# OpenVINS source = the repo's pinned checkout minus the Jazzy header patch (Humble has no
# cv_bridge.hpp); ov_data/ov_eval/docs left out. Ceres 2.0.0 from GitHub, cached in ~/drone_ws.
if [ "$MODE" = "--vio" ]; then
	tmp=$(mktemp -d)
	trap 'rm -rf "$tmp"' EXIT
	rsync -a --exclude .git --exclude build --exclude ov_data --exclude ov_eval --exclude docs \
		--exclude 'Dockerfile_*' ros2_ws/src/open_vins "$tmp/"
	(cd "$tmp/open_vins" && patch -R -p1 -s < "$OLDPWD/sim/patches/open_vins-jazzy-headers.patch")
	jssh 'mkdir -p ~/drone_ws/ov_src ~/drone_ws/px4_imu_cpp'
	jrsync --delete "$tmp/open_vins" "$J":~/drone_ws/ov_src/
	jssh 'test -f ~/drone_ws/ceres-solver-2.0.0.tar.gz' || {
		curl -fsSL -o "$tmp/ceres-solver-2.0.0.tar.gz" https://github.com/ceres-solver/ceres-solver/archive/refs/tags/2.0.0.tar.gz
		mv "$tmp/ceres-solver-2.0.0.tar.gz" /tmp/ceres-solver-2.0.0.tar.gz
		jrsync /tmp/ceres-solver-2.0.0.tar.gz "$J":~/drone_ws/
	}
	jrsync real/jetson/px4_imu_to_ros.cpp "$J":~/drone_ws/px4_imu_cpp/
	jssh 'cat > ~/drone_ws/px4_imu_cpp/CMakeLists.txt << "EOF"
cmake_minimum_required(VERSION 3.8)
project(px4_imu_cpp)
set(CMAKE_CXX_STANDARD 17)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(px4_msgs REQUIRED)
add_executable(px4_imu_to_ros px4_imu_to_ros.cpp)
ament_target_dependencies(px4_imu_to_ros rclcpp sensor_msgs px4_msgs)
EOF'
	jrsync real/jetson/Dockerfile.vio "$J":~/drone_ws/
	jssh 'cd ~/drone_ws && docker build -f Dockerfile.vio -t drone-ros:vio .'
fi
