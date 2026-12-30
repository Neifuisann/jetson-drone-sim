# xóa dây cụt do DRC chỉ ra, lặp tới khi hết; dừng nếu làm hở lưới
import pcbnew,json,subprocess,sys; f,o=sys.argv[1:3]; b=pcbnew.LoadBoard(f)
for k in range(8):
    b.BuildConnectivity(); pcbnew.ZONE_FILLER(b).Fill(b.Zones()); b.Save(o)
    subprocess.run(['kicad-cli','pcb','drc','--severity-all','--format','json','-o','/tmp/claude-1000/s/685193980933/scratchpad/t6/dd.json',o],capture_output=True); j=json.load(open('/tmp/claude-1000/s/685193980933/scratchpad/t6/dd.json'))
    ids={i['uuid'] for v in j['violations'] if v['type'] in('track_dangling','via_dangling') for i in v['items']}; print(k,'cut',len(ids),'ho',len(j['unconnected_items'])); assert not j['unconnected_items']
    if not ids: break
    for t in list(b.GetTracks()):
        if t.m_Uuid.AsString() in ids and t.GetClass()!='PCB_VIA':
            ot=[u for u in b.GetTracks() if u.GetNetname()==t.GetNetname() and u.m_Uuid.AsString()!=t.m_Uuid.AsString()]; tc=lambda e:any(u.HitTest(e,1000) and (u.GetClass()=='PCB_VIA' or u.GetLayer()==t.GetLayer()) for u in ot) or any(p.HitTest(e) for p in b.GetPads() if p.GetNetname()==t.GetNetname())
            on=[e for u in ot for e in(u.GetStart(),u.GetEnd()) if (u.GetClass()=='PCB_VIA' or u.GetLayer()==t.GetLayer()) and t.HitTest(e,-60000)]; se=[t.GetStart(),t.GetEnd()]; fr=[k for k in(0,1) if not tc(se[k])]
            if len(fr)==1 and on:
                g=se[1-fr[0]]; e=max(on,key=lambda e:(e.x-g.x)**2+(e.y-g.y)**2)
                if (e.x-g.x)**2+(e.y-g.y)**2>1e10: print('  cat ngan',t.GetNetname(),round(t.GetLength()/1e6,2)); (t.SetEnd if fr[0] else t.SetStart)(e); continue
        if t.m_Uuid.AsString() in ids: print('  xoa',t.GetNetname(),round(t.GetLength()/1e6,2)); b.Delete(t)
