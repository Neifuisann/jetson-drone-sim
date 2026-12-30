S=/tmp/claude-1000/s/685193980933/scratchpad; P=/home/neifui/Desktop/jetson/pcb/fc_core_h743; cd $S; mkdir -p v
one(){ kicad-cli pcb export pdf --mode-single -l "$2" --theme _builtin_default -o v/$1.pdf $P/fc_core_h743.kicad_pcb >/dev/null 2>&1; pdftoppm -r 600 -x 2362 -y 1228 -W 1819 -H 1300 -png -singlefile v/$1.pdf v/$1; }
one F F.Cu,F.Mask,F.Silkscreen,Edge.Cuts & one Fc F.Cu,Edge.Cuts & one B B.Cu,Edge.Cuts & one G In1.Cu,Edge.Cuts & one PW In2.Cu,Edge.Cuts &
kicad-cli pcb render --side top -w 1800 --height 1400 --quality high -o v/top.png $P/fc_core_h743.kicad_pcb >/dev/null & 
kicad-cli pcb render --side bottom -w 1800 --height 1400 -o v/bot.png $P/fc_core_h743.kicad_pcb >/dev/null &
kicad-cli pcb render --rotate "-40,0,25" --perspective -w 1800 --height 1300 --quality high -o v/iso.png $P/fc_core_h743.kicad_pcb >/dev/null &
wait; ls -la v/*.png
