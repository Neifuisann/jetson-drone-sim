#!/bin/bash
# Voxelize the final clamp STLs and compare them with v4 in the same plate+clamp model.
# Detached run (survives the Claude session): writes report.log and stress_report.json here.
cd "$(dirname "$0")/../.."
C=results/topo_check
export OMP_NUM_THREADS=4
L=~/.local/lib/cadpy
rm -f $C/stress_report.json; PYTHONPATH=$L:. python3 voxelize.py results/topo_problem_0.5.npz out/arm_clamp_A.stl $C/v4.npz
for v in 9.5 11; do
  PYTHONPATH=$L:. python3 voxelize.py results/topo_problem_0.5.npz out/topo_$v/arm_clamp_A.stl $C/topo_$v.npz
done
PYTHONPATH=/home/neifui/Desktop/jetson/rl/.torch python3 topo_gpu.py results/topo_problem_0.5.npz \
  --report $C/v4.npz $C/topo_9.5.npz $C/topo_11.npz --fe32 --tol 1e-6 --out $C
echo REPORT_DONE
# detailed P2 tetrahedral FEA of the 9.5 part (rigid-plate supports, like the v2/v3/v4 runs)
PYTHONPATH=$L:. python3 clamp_fea.py out/topo_9.5/arm_clamp_A.stl topo9.5 0.9 2>&1 | grep -v -i "warn\|C_CONTIGUOUS"
echo FEA_DONE
