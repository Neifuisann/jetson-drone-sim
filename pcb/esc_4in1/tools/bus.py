#!/usr/bin/python3
"""Isolated internal sheet estimates only. No outer-layer sharing or barrel losses.
A or B supplies the whole load. All four ESC pad groups tied at an ideal load.
Contact callback: True=source, False=return, None=ignore that via group.
"""
import pcbnew as pcb
from copper import solve

board=pcb.LoadBoard('power/power.kicad_pcb')
vias=[v for v in board.GetTracks() if isinstance(v,pcb.PCB_VIA)]
tests=[
    ('SUM',pcb.In2_Cu,'A',lambda x,y: True if x<20 else False if 35<=x<=42 else None),
    ('SUM',pcb.In2_Cu,'B',lambda x,y: True if x>57 else False if 35<=x<=42 else None),
    ('BUS',pcb.In3_Cu,'both',lambda x,y: True if 31<=y<=35 else False if 41<=y<=46 else None),
    ('GND',pcb.In1_Cu,'A',lambda x,y: True if y>48 else False if x<9 and 31<y<37 else None),
    ('GND',pcb.In1_Cu,'B',lambda x,y: True if y>48 else False if x>68 and 18<y<24 else None)]
print('Net,pack,layer,squares_200um,squares_125um,R_70um_mOhm_20C,W_70um_20C_at_100A,W_70um_20C_at_280A')
for net,layer,pack,contact in tests:
    zone,=[z for z in board.Zones() if z.IsOnLayer(layer) and z.GetNetname()=='/'+net]
    squares=[solve(zone,vias,s,layer=layer,contact=contact) for s in (.2,.125)]
    r=squares[-1]*1.724e-8/70e-6
    print(net,pack,board.GetLayerName(layer),*(round(x,4) for x in (*squares,r*1000,r*100**2,r*280**2)),sep=',',flush=True)
