#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
p=$1
if [[ ${2:-} == route ]]; then
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/grid.so"; rmdir "$tmp"' EXIT
    g++ -std=c++17 -O3 -shared -fPIC tools/grid.cpp -o "$tmp/grid.so"
    export ESC_GRID="$tmp/grid.so"
fi
/usr/bin/python3 tools/build.py "$@"
kicad-cli sch erc "$p/$p.kicad_sch" -o "$p/erc.rpt"
kicad-cli pcb drc "$p/$p.kicad_pcb" --schematic-parity --refill-zones --save-board -o "$p/drc.rpt"
