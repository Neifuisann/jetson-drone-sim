import pcbnew,math
S='/tmp/claude-1000/s/685193980933/scratchpad/'; b=pcbnew.LoadBoard(S+'t10/dr1/fc_core_h743.kicad_pcb'); mm=1e6; xy=lambda p:(p.x/mm-100,p.y/mm-60)
f=b.FindFootprintByReference('J15'); f.SetField('MPN','MiSD-PP-9P-V2'); f.GetField('MPN').SetVisible(False)
for g in f.GraphicalItems():
    if g.GetLayer()==pcbnew.F_CrtYd:
        for get,st in((g.GetStart,g.SetStart),(g.GetEnd,g.SetEnd)):
            x,y=xy(get()); y=29.2+max(-8.42,min(8.42,y-29.2)); st(pcbnew.VECTOR2I(int((x+100)*mm),int((y+60)*mm)))
def stray(x,y,r=.6): 
    k=0
    for t in list(b.GetTracks()):
        if t.GetNetname()=='+3.3V' and max(math.dist(xy(t.GetStart()),(x,y)),math.dist(xy(t.GetEnd()),(x,y)))<r and (t.GetClass()=='PCB_VIA' or t.GetLayer()==pcbnew.F_Cu): b.Delete(t); k+=1
    return k
print('xoa',stray(9.75,34.4,.45),stray(14.5,35.15,.4),stray(62.0,25.05,.5)); pcbnew.ZONE_FILLER(b).Fill(b.Zones()); b.Save(S+'f10/a.kicad_pcb')
