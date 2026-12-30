#!/bin/bash
# Xuất Gerber, kiểm lại từ Gerber, PDF, BOM rồi gói để đặt. Dùng: goi.sh
set -e; cd "$(dirname "$0")"; T=$PWD; R=$T/..; O=$R/outputs/dat_hang; X=$(mktemp -d); mkdir -p "$O" "$X/g"; cd "$R"
kicad-cli pcb export gerbers --layers F.Cu,In1.Cu,In2.Cu,B.Cu,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts --no-x2 --subtract-soldermask --use-drill-file-origin -o "$X/g" esc_1ch.kicad_pcb >/dev/null
kicad-cli pcb export drill --format excellon --drill-origin plot --excellon-units mm --excellon-separate-th -o "$X/g/" esc_1ch.kicad_pcb >/dev/null
kicad-cli sch export netlist -o "$X/n.net" esc_1ch.kicad_sch >/dev/null
cp esc_1ch.kicad_pcb "$X/j.kicad_pcb"; cp esc_1ch.kicad_pro "$X/j.kicad_pro"; cp tools/jlcpcb.kicad_dru "$X/j.kicad_dru"
(cd "$T/kiem"; NET=$X/n.net GER=$X/g PCB=$R/esc_1ch.kicad_pcb PYTHONDONTWRITEBYTECODE=1 python3 gnet.py > "$X/gnet.txt") &
(kicad-cli pcb drc --severity-all --schematic-parity -o "$X/a.rpt" esc_1ch.kicad_pcb | grep Found; kicad-cli sch erc --severity-all -o "$X/e.rpt" esc_1ch.kicad_sch | grep Found; kicad-cli pcb drc --severity-all -o "$X/j.rpt" "$X/j.kicad_pcb" >/dev/null; echo "JLC:" $(grep -oE '^\[[a-z_]+\]' "$X/j.rpt" | sort | uniq -c)) &
kicad-cli sch export pdf -o "$O/so_do_nguyen_ly.pdf" esc_1ch.kicad_sch >/dev/null
(cd tools; PYTHONDONTWRITEBYTECODE=1 python3 bom.py "$O" | grep ==) & wait
cat "$X/gnet.txt"; rm -f "$O"/*gerber.zip; (cd "$X/g"; rm -f *.gbrjob; zip -q "$O/Machimito_ESC_1ch_v0.1_gerber.zip" *); unzip -l "$O"/*gerber.zip | tail -14; rm -r "$X"
