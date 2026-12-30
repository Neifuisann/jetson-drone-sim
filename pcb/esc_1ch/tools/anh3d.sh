#!/bin/bash
# Ảnh 3D hai kiểu hàn từ cùng một bo. Dùng: anh3d.sh <thư mục ra>
set -e; cd "$(dirname "$0")/.."; O=$1; mkdir -p "$O"
python3 - <<'P'
import pcbnew
for n,flip in(('esc',True),('pdb',False)):
    b=pcbnew.LoadBoard('esc_1ch.kicad_pcb')
    for f in b.GetFootprints():
        if f.IsFlipped()==flip: f.Models().clear()
    pcbnew.SaveBoard('.tam_%s.kicad_pcb'%n,b,True)
P
r(){ kicad-cli pcb render --quality high --background opaque -w 1600 --height 1600 "${@:3}" -o "$O/$2.png" .tam_$1.kicad_pcb >/dev/null; }
r esc esc_mat_tren --side top & r pdb pdb_mat_duoi --side bottom & wait
r esc esc_3d --side top --rotate "-40,0,35" --perspective & r pdb pdb_3d --side bottom --rotate "-40,0,-35" --perspective & wait
rm -f .tam_*
