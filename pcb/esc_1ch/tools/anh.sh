#!/bin/bash
# anh.sh <ra.png> <lớp,lớp> [lật]: ảnh lớp bo để xem nhanh
D=$(mktemp -d); kicad-cli pcb export pdf --mode-single --exclude-value ${3:+--mirror} --layers "$2,Edge.Cuts" -o $D/a.pdf ${BO:-../esc_1ch.kicad_pcb} >/dev/null 2>&1; pdftoppm -r ${DPI:-700} -png -singlefile $D/a.pdf $D/a
python3 - $D/a.png $1 <<'P'
import sys; from PIL import Image,ImageChops
i=Image.open(sys.argv[1]).convert('RGB'); b=ImageChops.difference(i,Image.new('RGB',i.size,'white')).getbbox(); i.crop(b).save(sys.argv[2])
P
rm -r $D
