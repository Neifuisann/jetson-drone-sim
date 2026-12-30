S=/tmp/claude-1000/s/685193980933/scratchpad; cd $S/gen; mkdir -p $S/alt; T=${1:-90}
i=0; for q in "4,150,25 10" "2.5,80,12 12" "5,120,30 11" "3.5,200,25 9"; do set -- $q; i=$((i+1)); PEN=$1 VC=$2 TMAX=$T PCBOUT=$S/alt/a$i.kicad_pcb python3 route.py > $S/alt/a$i.log 2>&1 & done; wait
for i in 1 2 3 4; do echo "$i $(grep -h '^vong\|^lam gon\|^TRUOT\|Error' $S/alt/a$i.log | cut -c1-150 | tr '\n' ' ')"; done
