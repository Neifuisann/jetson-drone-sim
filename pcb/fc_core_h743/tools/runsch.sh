set -e
S=/tmp/claude-1000/s/685193980933/scratchpad; P=/home/neifui/Desktop/jetson/pcb/fc_core_h743; cd $S/gen
python3 sch.py
cd $P; kicad-cli sch erc --severity-all --format json -o outputs/schematic/erc.json fc_core_h743.kicad_sch | tail -2
python3 - <<'P'
import json
j=json.load(open('outputs/schematic/erc.json'))
for s in j['sheets']:
    for v in s['violations']: print(v['severity'],v['type'],v['description'][:80],[ (i['description'][:60],i['pos']) for i in v['items']][:2])
P
kicad-cli sch export netlist --format kicadsexpr -o $S/new.net fc_core_h743.kicad_sch
kicad-cli sch export pdf -o $S/sch.pdf fc_core_h743.kicad_sch >/dev/null; pdftoppm -r 140 -png $S/sch.pdf $S/sch
