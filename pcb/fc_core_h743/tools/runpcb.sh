S=/tmp/claude-1000/s/685193980933/scratchpad; P=/home/neifui/Desktop/jetson/pcb/fc_core_h743; cd $S/gen
if [ "$1" != post ]; then PEN=${PEN:-4,150,25} VC=${VC:-10} TMAX=${TMAX:-90} PCBOUT=$S/alt/r.kicad_pcb python3 route.py || exit 1; fi
cp $S/alt/r.kicad_pcb $P/fc_core_h743.kicad_pcb; cp $S/pro.bak $P/fc_core_h743.kicad_pro; python3 fill.py; cp $S/pro.bak $P/fc_core_h743.kicad_pro; cd $P
kicad-cli pcb drc --severity-all --schematic-parity --format json -o outputs/pcb/drc.json fc_core_h743.kicad_pcb | tail -4
python3 - <<'P'
import json,collections
j=json.load(open('outputs/pcb/drc.json')); c=collections.Counter()
for k in('violations','unconnected_items','schematic_parity'):
    for v in j[k]:
        c[(k,v['severity'],v['type'])]+=1
        if c[(k,v['severity'],v['type'])]<=6: print(k[:6],v['severity'],v['type'],v['description'][:90],[(i['description'][:50],round(i['pos']['x']-100,2),round(i['pos']['y']-60,2)) for i in v['items']])
print(dict(c))
P
