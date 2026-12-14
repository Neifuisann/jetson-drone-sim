#!/usr/bin/env bash
# Run many scripts/kakute_tko_sih.py cases at the same time (PX4 SIH, no Gazebo), one PX4 instance each.
#
#   scripts/kakute_tko_sih_batch.sh <out_dir> <cases_file> [max_parallel]
#
# Each line of <cases_file> is one run: <name> [kakute_tko_sih.py options] [PARAM=value ...]
#   e.g.  j8_a  --vel-noise 0.06  MPC_JERK_AUTO=8 MPC_TKO_SPEED=0.7
# Leaves <out_dir>/<name>.ulg and <name>.log. Instances 1..max_parallel are used (MAVLink 14541..).
# Default parallel 3: SIH runs in real time, and on a 4-core machine a 4th instance starts to slip
# (2026-12-14, cloud VM). Lines starting with # are skipped. PX4 tree: $PX4_DIR (default ~/src/px4).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:?usage: $0 <out_dir> <cases_file> [max_parallel]}"
CASES="${2:?usage: $0 <out_dir> <cases_file> [max_parallel]}"
MAXPAR="${3:-3}"
PX4_DIR="${PX4_DIR:-$HOME/src/px4}"
mkdir -p "$OUT"

mapfile -t LINES < <(grep -v '^\s*#' "$CASES" | grep -v '^\s*$')
declare -A BUSY=()
i=0
for line in "${LINES[@]}"; do
    # wait for a free instance
    while :; do
        for n in $(seq 1 "$MAXPAR"); do
            pid="${BUSY[$n]:-}"
            if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
                inst=$n
                break 2
            fi
        done
        sleep 1
    done
    read -r name args <<<"$line"
    echo "$(date +%T) start $name on instance $inst"
    # shellcheck disable=SC2086
    python3 "$ROOT/scripts/kakute_tko_sih.py" --px4 "$PX4_DIR" --instance "$inst" --out "$OUT/$name.ulg" $args \
        >"$OUT/$name.log" 2>&1 &
    BUSY[$inst]=$!
    i=$((i + 1))
    sleep 2
done
wait
echo "$(date +%T) done, $i runs"
grep -H RESULT "$OUT"/*.log
