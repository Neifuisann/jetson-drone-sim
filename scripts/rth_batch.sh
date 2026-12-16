#!/usr/bin/env bash
# scripts/rth_batch.sh OUT [parallel=2] [cases=core] [reps=3]
#
# Run real PX4 v1.18 + Gazebo Harmonic RTH SITL verification.
# Stages the patched v1.18 SITL binary + tracked sim/airframes/4050_gz_x500_full
# into a private tmpdir and launches px4 with explicit -s / -w / etc args so
# the staged copy is actually used (even from git worktrees where PX4-Autopilot
# is absent). Strips ROS paths so ROS's bundled Gazebo never collides.
#
# Build discovery order:
#   1. $PX4_V118_BUILD (if set)
#   2. /dev/shm/px4_v118_build
#   3. $HOME/src/px4_v118_test/build/px4_sitl_test
#   4. $HOME/src/px4_v118_test/build/px4_sitl_default
#
# Cases presets:
#   core  -> clear,blocked,wall,blank,dark,table
#   full  -> core + blocked_crumbs,multi_obs,table_path,takeover,hb_loss
#   or pass any explicit comma-separated case list (e.g. clear,blocked,takeover)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

out=$(realpath -m "${1:?specify a new output folder}")
maxpar="${2:-2}"
cases_arg="${3:-core}"
reps="${4:-3}"
[[ "$maxpar" == 1 || "$maxpar" == 2 ]] || { echo "Use 1 or 2 slots" >&2; exit 2; }
if [[ -e "$out" ]]; then echo "Use a fresh output directory" >&2; exit 2; fi

case "$cases_arg" in
  core) cases_csv="clear,blocked,wall,blank,dark,table" ;;
  full) cases_csv="clear,blocked,wall,blank,dark,table,blocked_crumbs,multi_obs,table_path,takeover,hb_loss" ;;
  *)    cases_csv="$cases_arg" ;;
esac

src="$HOME/src/px4_v118_test"
build="${PX4_V118_BUILD:-}"
if [[ -z "$build" ]]; then
  for cand in /dev/shm/px4_v118_build "$src/build/px4_sitl_test" "$src/build/px4_sitl_default"; do
    if [[ -x "$cand/bin/px4" ]]; then build="$cand"; break; fi
  done
fi
[[ -n "$build" && -x "$build/bin/px4" ]] || {
  echo "No PX4 v1.18 SITL binary found (set PX4_V118_BUILD or build in /dev/shm/px4_v118_build)" >&2
  exit 1
}
git -C "$src" describe --tags | grep -q '^v1.18'
grep -q 'rep->current.valid && !_navigator->get_land_detected' "$src/src/modules/navigator/takeoff.cpp"

airframe="$ROOT/sim/airframes/4050_gz_x500_full"
test -f "$airframe"

python3 - <<'PY'
import socket
try:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(('127.0.0.1', 0))
except OSError as e:
    raise SystemExit('SITL needs Gazebo UDP discovery on loopback. ' + str(e))
PY

# Strip ROS paths so ROS's bundled Gazebo does not shadow Harmonic.
strip_ros() { printf '%s' "${1:-}" | tr ':' '\n' | { grep -v -e '^/opt/ros/' -e "^$ROOT/ros2_ws/" || true; } | paste -sd: -; }
PATH="$(strip_ros "$PATH")"
LD_LIBRARY_PATH="$(strip_ros "${LD_LIBRARY_PATH:-}")"
export PATH LD_LIBRARY_PATH
unset ROS_DISTRO AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH GZ_CONFIG_PATH

work=$(mktemp -d /tmp/rth_v118_stage.XXXXXX)
cleanup() {
  for i in 1 2; do kill_instance "$i" || true; done
  rm -rf -- "$work"
}
kill_instance() {
  local i=$1 pid
  "$work/bin/px4-shutdown" --instance "$i" >/dev/null 2>&1 || true
  sleep 1
  for pid in $(pgrep -f "^gz sim" || true); do
    if [[ -r "/proc/$pid/environ" ]] && tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=sim_batch_$i"; then
      kill "$pid" 2>/dev/null || true; sleep 1; kill -9 "$pid" 2>/dev/null || true
    fi
  done
  for pid in $(pgrep -f "^$work/bin/px4 -i $i " || true); do kill -9 "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

mkdir -p "$out" "$work/rootfs"
cp -a "$build/bin" "$build/etc" "$work/"
cp "$airframe" "$work/etc/init.d-posix/airframes/4050_gz_x500_full"
if [[ -f "$build/rootfs/gz_env.sh" ]]; then
  cp "$build/rootfs/gz_env.sh" "$work/rootfs/gz_env.sh"
else
  : > "$work/rootfs/gz_env.sh"
fi

python3 "$ROOT/scripts/rth_world.py" "$out/worlds" --cases "$cases_csv" --reps "$reps"
# Safety (#50): never stream Gazebo GstCameraSystem RTP H.264 to UDP 5600/5601
# (would collide with real flight_console.py belly video if the user is flying).
nogst_cfg="$work/rootfs/server_nogst.config"
if [[ -f /dev/shm/px4_v118_server_nogst.config ]]; then
  cp /dev/shm/px4_v118_server_nogst.config "$nogst_cfg"
else
  python3 - "$src/Tools/simulation/gz/server.config" "$nogst_cfg" <<'PY'
import sys, xml.etree.ElementTree as ET
src_p, dst_p = sys.argv[1], sys.argv[2]
tree = ET.parse(src_p)
plugins = tree.getroot().find('plugins')
if plugins is not None:
    for p in list(plugins):
        if 'GstCamera' in (p.attrib.get('filename', '') + p.attrib.get('name', '')):
            plugins.remove(p)
tree.write(dst_p)
PY
fi

cat >>"$work/rootfs/gz_env.sh" <<EOF

export PX4_GZ_MODELS="$ROOT/sim/models"
export PX4_GZ_WORLDS="$out/worlds"
export GZ_SIM_RESOURCE_PATH="$ROOT/sim/models:$out/worlds:\$GZ_SIM_RESOURCE_PATH"
export PX4_GZ_SERVER_CONFIG="$nogst_cfg"
export GZ_SIM_SERVER_CONFIG_PATH="$nogst_cfg"
export PX4_GZ_MODEL_POSE="0,0,0.28,0,0,1.570796327"
export PX4_PARAM_EKF2_OF_CTRL=1
export PX4_PARAM_COM_RC_IN_MODE=1
export PX4_PARAM_COM_OF_LOSS_T=1.0
export PX4_PARAM_COM_OBL_RC_ACT=0
export PX4_PARAM_MAN_OVERRIDE_SPD=1.0
EOF

git -C "$src" describe --tags --dirty > "$out/version.txt"
sha256sum "$build/bin/px4" >> "$out/version.txt"

run_case() {
  local i=$1 name=$2 world=$3
  local wd="$work/rootfs/$i" log="$out/$name.log"
  kill_instance "$i"
  rm -rf "$wd"; mkdir -p "$wd/log" "$wd/eeprom"; : > "$log"
  (
    set +u
    # shellcheck disable=SC1091
    . "$work/rootfs/gz_env.sh"
    export GZ_PARTITION="sim_batch_$i" GZ_IP=127.0.0.1 HEADLESS=1
    export PX4_SYS_AUTOSTART=4050 PX4_SIM_MODEL=gz_rth_quad PX4_GZ_WORLD="$world"
    exec "$work/bin/px4" -i "$i" -d -s "etc/init.d-posix/rcS" -w "$wd" "$work/etc"
  ) >> "$log" 2>&1 &
  local px4_pid=$!
  local p="$work/bin/px4-param"
  for _ in $(seq 1 120); do "$p" --instance "$i" show -q SYS_AUTOSTART >/dev/null 2>&1 && break; sleep 1; done
  sleep 8
  "$p" --instance "$i" set NAV_DLL_ACT 0 >/dev/null 2>&1 || true
  "$p" --instance "$i" set COM_OF_LOSS_T 1.0 >/dev/null 2>&1 || true
  "$p" --instance "$i" set COM_OBL_RC_ACT 0 >/dev/null 2>&1 || true
  "$p" --instance "$i" set MAN_OVERRIDE_SPD 1.0 >/dev/null 2>&1 || true
  SIM_BATCH_BUILD="$work" SIM_BATCH_CASE="$name" SIM_BATCH_OUT="$out" \
    SIM_BATCH_INSTANCE="$i" SIM_BATCH_WORLD="$world" SIM_BATCH_MODEL=gz_rth_quad \
    GZ_SIM_SERVER_CONFIG_PATH="$nogst_cfg" OPENBLAS_NUM_THREADS=1 \
    timeout 600 python3 "$ROOT/scripts/rth_gz.py" > "$out/$name.flight.log" 2>&1
  local rc=$?
  echo "flight exit $rc" >> "$out/$name.flight.log"
  sleep 2
  kill_instance "$i"
  wait "$px4_pid" 2>/dev/null || true
  local ulg
  ulg=$(find "$wd/log" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)
  if [[ -n "$ulg" ]]; then cp "$ulg" "$out/$name.ulg"; fi
  echo "[rth_batch] $name (inst $i, rc=$rc): $(tail -2 "$out/$name.flight.log" | head -1)"
}

declare -A busy=()
while read -r name world; do
  [[ -z "${name:-}" || "$name" == \#* ]] && continue
  while true; do
    for inst in "${!busy[@]}"; do
      kill -0 "${busy[$inst]}" 2>/dev/null || unset "busy[$inst]"
    done
    (( ${#busy[@]} < maxpar )) && break
    sleep 2
  done
  for inst in $(seq 1 "$maxpar"); do [[ -z "${busy[$inst]:-}" ]] && break; done
  run_case "$inst" "$name" "$world" &
  busy[$inst]=$!
  echo "[rth_batch] started $name ($world) on slot $inst"
  sleep 4
done < "$out/worlds/cases.txt"
wait
echo "[rth_batch] all cases complete"

if [[ "$cases_arg" == "core" || "$cases_arg" == "full" ]] && [[ "$reps" == "3" ]]; then
  python3 "$ROOT/scripts/rth_score.py" "$out"
else
  python3 "$ROOT/scripts/rth_score.py" "$out" --subset
fi
