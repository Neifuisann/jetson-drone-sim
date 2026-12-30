#!/usr/bin/env bash
# real/laptop/pad_check.sh [A3|A4] [--right 0] [--forward 0] -- 60 s disarmed, with live VIO and
# belly_flow already up. Use a private temporary folder on the Jetson so
# no running script is replaced. Keep JSONL on the Jetson and mirror locally.
set -euo pipefail
cd "$(dirname "$0")/../.."
size=${1:-A3}
shift || true
opts=""
for a in "$@"; do [[ "$a" =~ ^[-a-z0-9.]+$ ]] || exit 2; opts="$opts $a"; done
[[ "$size" == A3 || "$size" == A4 ]] || exit 2
target=$(python3 real/laptop/jetson_link.py --ssh) || { echo "No Jetson link"; exit 1; }
read -ra dest <<<"$target"
mkdir -p data_bench/pad_checks
log="data_bench/pad_checks/$(date +%Y%m%d_%H%M%S)_$size.log"
tar -C real/jetson -cf - pad.py pad_check.py belly_calib.json | ssh "${dest[@]}" "set -e; d=\$(mktemp -d); cd \"\$d\"; tar xf -; timeout 75 nice -n 5 python3 -u pad_check.py $size$opts" | tee "$log"
echo "$log"
