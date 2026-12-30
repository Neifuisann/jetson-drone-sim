cd /tmp/claude-1000/s/685193980933/scratchpad/sim; mkdir -p log
for n in PM_5V +5V 5V_PER VBUS_CONN VBUS 3V3_SENS; do timeout 100 python3 ir.py $1 0.1 $n $2 > log/ir_$2_$n.txt 2>&1 & done
for n in +3.3V GND; do timeout 100 python3 ir.py $1 0.2 $n $2 > log/ir_$2_$n.txt 2>&1 & done; wait; cat log/ir_$2_*.txt
