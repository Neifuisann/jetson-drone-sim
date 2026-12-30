
import pcbnew
P='/home/neifui/Desktop/jetson/pcb/fc_core_h743/fc_core_h743.kicad_pcb'
b=pcbnew.LoadBoard(P); pcbnew.ZONE_FILLER(b).Fill(b.Zones()); pcbnew.SaveBoard(P,b)
