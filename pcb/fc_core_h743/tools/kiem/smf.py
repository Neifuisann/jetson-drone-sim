import pcbnew
f='new/fc_core_h743.kicad_pcb'; b=pcbnew.LoadBoard(f); mm=1e6
for r in('D1','D2','D8'):
    o=b.FindFootprintByReference(r); n=pcbnew.FootprintLoad('new/libs/fc_core.pretty','D_SMF_hep'); N=[p for p in n.Pads()]
    print(r,o.GetPosition().x/mm-100,o.GetPosition().y/mm-60,o.GetOrientationDegrees(),[(g.GetLayerName(),) for g in o.GraphicalItems()][:0],[(p.GetNumber(),p.GetSize().x/mm,p.GetSize().y/mm) for p in o.Pads()])
    # giữ nguyên chữ, thuộc tính, đường nối; chỉ thay hình học bằng hình của D_SMF
    n.SetPosition(o.GetPosition()); n.SetOrientation(o.GetOrientation())
    for p in o.Pads():
        q=[x for x in N if x.GetNumber()==p.GetNumber()][0]; p.SetShape(q.GetShape()); p.SetSize(q.GetSize()); p.SetRoundRectRadiusRatio(q.GetRoundRectRadiusRatio()); p.SetPosition(q.GetPosition())
    for g in list(o.GraphicalItems()): 
        if g.GetClass()!='PCB_TEXT' or g.GetLayer()==pcbnew.F_Fab: o.Delete(g)
    for g in list(n.GraphicalItems()): o.Add(g.Duplicate(False) if g.Duplicate.__doc__ and 'bool' in g.Duplicate.__doc__ else g.Duplicate())
    o.SetFPID(pcbnew.LIB_ID('fc_core','D_SMF_hep')); o.SetLibDescription(n.GetLibDescription()); o.SetKeywords(n.GetKeywords())
pcbnew.ZONE_FILLER(b).Fill(b.Zones()); b.Save(f)
