#!/usr/bin/env bash
# scripts/rth_batch.sh OUT [parallel] -- 2 slots for 12 laptop threads.
# Use only the patched v1.18 SITL binary. Stage the sim airframe in a
# private copy so neither PX4 checkout nor an existing rootfs is edited.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:?specify a new output folder}")
[[ "${2:-2}" == 1 || "${2:-2}" == 2 ]] || { echo "Use 1 or 2 slots" >&2; exit 2; }
src="$HOME/src/px4_v118_test"
build="$src/build/px4_sitl_test"
test -x "$build/bin/px4"
git -C "$src" describe --tags | grep '^v1.18'
grep -q 'rep->current.valid && !_navigator->get_land_detected' "$src/src/modules/navigator/takeoff.cpp"
if [[ -e "$out" ]]; then echo "Use a fresh output directory" >&2; exit 2; fi
python3 - <<'PY'
import socket
try:
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.bind(('127.0.0.1',0))
except OSError as e:
    raise SystemExit('SITL needs Gazebo UDP discovery on loopback. '+str(e))
PY
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$out" "$work/rootfs"
cp -a "$build/bin" "$build/etc" "$work/"
cp PX4-Autopilot/ROMFS/px4fmu_common/init.d-posix/airframes/4050_gz_x500_full "$work/etc/init.d-posix/airframes/"
cp "$build/rootfs/gz_env.sh" "$work/rootfs/"
python3 scripts/rth_world.py "$out/worlds"
cat >>"$work/rootfs/gz_env.sh" <<EOF

export PX4_GZ_MODELS="$PWD/sim/models"
export PX4_GZ_WORLDS="$out/worlds"
export GZ_SIM_RESOURCE_PATH="$PWD/sim/models:$out/worlds:\$GZ_SIM_RESOURCE_PATH"
export PX4_GZ_MODEL_POSE="0,0,0.28,0,0,1.570796327"
export PX4_PARAM_EKF2_OF_CTRL=1
export PX4_PARAM_COM_RC_IN_MODE=1
EOF
export SIM_BATCH_BUILD="$work" SIM_BATCH_MODEL=gz_rth_quad SIM_BATCH_FLIGHT=rth_gz.py
export SIM_BATCH_AUTOSTART=4050 OPENBLAS_NUM_THREADS=1
git -C "$src" describe --tags --dirty > "$out/version.txt"
sha256sum "$build/bin/px4" >> "$out/version.txt"
bash scripts/sim_batch.sh "$out" "$out/worlds/cases.txt" "${2:-2}"
python3 scripts/rth_score.py "$out"
