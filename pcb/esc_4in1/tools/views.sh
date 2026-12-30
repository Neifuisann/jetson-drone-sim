#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p views
for board in esc power; do
    for side in top bottom; do
        kicad-cli pcb render --side "$side" --width 1400 --height 1050 --zoom 1.18 --quality basic -o "views/${board}_$side.png" "$board/$board.kicad_pcb" > /dev/null
    done
done
