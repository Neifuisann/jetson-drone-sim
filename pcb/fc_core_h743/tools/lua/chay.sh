#!/bin/bash
# Vẽ lại lớp in lụa: chay.sh <bo vào> <bo ra>. Không đụng dây, pad, vị trí linh kiện. Khoảng 25 giây.
# sau.py: nhãn mặt sau sát mép bo, mũi tên, PWR/ERR/ARM, nhãn microSD. ten.py: tên linh kiện, một cỡ, một hướng. khe.py: đo khe hở chữ với pad.
set -e; D=$(cd "$(dirname "$0")"; pwd); export PYTHONPATH=$D/..:$D PYTHONDONTWRITEBYTECODE=1; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
python3 "$D/sau.py" "$1" "$W/a.kicad_pcb" | grep -E "chạm lỗ|sát nhau"
python3 "$D/ten.py" "$W/a.kicad_pcb" "$2" .55
python3 "$D/khe.py" "$2"
