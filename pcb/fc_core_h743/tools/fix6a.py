# v0.6: chống tĩnh điện + lọc nhiễu ở mọi cổng, một IC chọn nguồn, bớt điện trở. Sửa trên bo v0.5 đã đi dây.
import sys; SRC,DST=sys.argv[1:3]; S='/tmp/claude-1000/s/685193980933/scratchpad/'; sys.argv=['x',S+'new.net']; exec(open(S+'net.py').read())
import pcbnew,numpy as np,heapq,math,time
mm=1e6; V=lambda x,y:pcbnew.VECTOR2I(int(round((x+100)*mm)),int(round((y+60)*mm))); b=pcbnew.LoadBoard(SRC); F,B=pcbnew.F_Cu,pcbnew.B_Cu; LIB='/home/neifui/Desktop/jetson/pcb/fc_core_h743/libs/fc_core.pretty'
raw=parse(open(S+'new.net').read()); C={g(c,'ref')[0][1]:c for c in g(g(raw,'components')[0],'comp')}; pn={(r,p):k for k,v in nets.items() for r,p,_ in v}
xy=lambda p:(p.x/mm-100,p.y/mm-60); isv=lambda t:t.GetClass()=='PCB_VIA'
def net(n):
    q=b.FindNet(n)
    if q is None: q=pcbnew.NETINFO_ITEM(b,n); b.Add(q)
    return q
def fields(f,c):
    f.SetValue(g(c,'value')[0][1]); f.SetPath(pcbnew.KIID_PATH('/'+g(c,'tstamps')[0][1])); f.SetSheetname('Root'); f.SetSheetfile('fc_core_h743.kicad_sch')
    for ff in g((g(c,'fields') or [[]])[0],'field'):
        nm=ff[1][1]
        if nm in('Datasheet','Description') or(nm=='LCSC' and len(ff)>2): f.SetField(nm,ff[2] if len(ff)>2 else ''); f.GetField(nm).SetVisible(False)
T=-90; D=90      # cổng cạnh trên: chân vào quay lên; cạnh dưới: chân vào quay xuống
NEW={'U24':(14.0,12.95,0),
 'U13':(37.4,3.0,T),'U14':(44.7,3.1,T),'U15':(26.1,2.7,T),'U16':(29.3,3.0,T),'U18':(53.4,3.2,T),'U22':(16.6,5.0,T),'U23':(60.0,-0.9,180),
 'U17':(57.9,37.6,D),'U19':(33.5,36.4,D),'U20':(44.0,36.6,D),'U21':(26.3,36.2,D),'D6':(68.5,10.32,180),'D7':(68.5,19.03,180),'R31':(66.87,16.2,90),'D8':(48.6,-0.5,-90),
 'FB2':(18.3,-0.4,180),'C39':(17.3,1.9,0),'C49':(22.85,8.0,-90),'RN1':(61.2,23.9,0),'RN2':(18.7,33.6,90)}
EX=dict(a.split('=') for a in sys.argv[2:]) if 0 else {}
have={f.GetReference():f for f in b.GetFootprints()}
drop=[r for r in have if r not in C or r in NEW]; assert set(C)-set(have)<=set(NEW),set(C)-set(have)-set(NEW)
for r in drop: b.Delete(have[r])
for r,(x,y,a) in NEW.items():
    l,n=g(C[r],'footprint')[0][1].split(':'); f=pcbnew.FootprintLoad(LIB if l=='fc_core' else '/usr/share/kicad/footprints/'+l+'.pretty',n); f.SetFPID(pcbnew.LIB_ID(l,n)); f.SetReference(r); fields(f,C[r]); b.Add(f); f.SetPosition(V(x,y)); f.SetOrientationDegrees(a); f.Value().SetVisible(False)
fps={f.GetReference():f for f in b.GetFootprints()}
# đồng cũ sau điện trở 1k bị bỏ: đổi tên lưới sang phía MCU
REN={'/PM_VOLTAGE':'/BATT_V','/PM_CURRENT':'/BATT_I','/ESC1_CUR':'/BATT2_I','/ESC2_CUR':'/ESC2_I'}
for t in b.GetTracks():
    if t.GetNetname() in REN: t.SetNet(net(REN[t.GetNetname()]))
for r,c in C.items():
    fields(fps[r],c)
    for p in fps[r].Pads():
        k=pn.get((r,p.GetNumber()))
        if k and p.GetNetname()!=k: p.SetNet(net(k))
pads=[p for f in fps.values() for p in f.Pads()]
P=lambda r,n:next(xy(p.GetPosition()) for p in fps[r].Pads() if p.GetNumber()==n)
def seg(n,pts,w,l=F):
    for a,c in zip(pts,pts[1:]):
        if math.dist(a,c)<1e-3: continue
        t=pcbnew.PCB_TRACK(b); t.SetStart(V(*a)); t.SetEnd(V(*c)); t.SetWidth(int(w*mm)); t.SetLayer(l); t.SetNet(net(n)); b.Add(t)
def via(n,x,y,d=.5): v=pcbnew.PCB_VIA(b); v.SetPosition(V(x,y)); v.SetWidth(int(d*mm)); v.SetDrill(int(.3*mm)); v.SetNet(net(n)); b.Add(v)
def rip(n,box,layers=(F,),vias=False):      # gỡ đoạn dây chạm vào hộp
    x0,y0,x1,y1=box; bb=pcbnew.BOX2I(V(x0,y0),pcbnew.VECTOR2L(int((x1-x0)*mm),int((y1-y0)*mm))); k=0
    for t in list(b.GetTracks()):
        if t.GetNetname()==n and ((isv(t) and vias) or (not isv(t) and t.GetLayer() in layers)) and t.HitTest(bb,False,0): b.Delete(t); k+=1
    return k
# ---------- gỡ dây cũ từ đầu cắm tới via (hoặc điểm cắt) đầu tiên
for n,bx in (('M1',(39.3,-4,41,1.9)),('M2',(38.2,-4,39.5,4.2)),('M3',(37.5,-4,38.3,5.4)),('M4',(34.9,-4,37,5.5)),('BATT2_I',(42.0,-4,43.3,1.9)),('ESC_TLM',(26,-4,34.5,5.5)),('ESC_TLM',(38.9,-4,42,3.7)),
  ('ESC2_I',(27.3,-4,33.5,3.2)),('M5',(24.8,-4,25.6,3.5)),('M6',(23.4,-4,24.5,.8)),('M7',(22.3,-4.3,29.8,8.6)),('M8',(21,-4,22.8,-1.2)),('TELEM1_TX',(39.5,-4.3,55,4.4)),('TELEM1_RX',(50.2,-4,53.6,2)),
  ('I2C2_SCL',(60.5,-4,65,1.6)),('I2C2_SDA',(57.3,-4,64,1.5)),('RC_TX',(13,-4,18.4,8.6)),('RC_RX',(12,-4,12.8,1.9)),('GPS_TX',(42.7,38.5,60,43.3)),('GPS_RX',(55.4,35.3,61.2,42.2)),('I2C1_SCL',(62,36.2,62.5,42.2)),
  ('I2C1_SDA',(63.3,38.5,63.7,42.2)),('TELEM2_TX',(36.8,38,37.2,42.2)),('TELEM2_RX',(38,39,38.4,42.2)),('TELEM3_TX',(43.5,41.8,48.5,43.3)),('TELEM3_RX',(49.3,39.8,49.7,42.2)),('UART4_TX',(25.5,41,25.9,42.2)),('UART4_RX',(26.7,41,27.1,42.2)),
  ('BATT_I',(4.8,11,16.6,12.5)),('BATT_V',(4.8,12.3,16.6,13.8)),('VBAT_ESC',(45,-3.2,47.6,3.4))): rip('/'+n,bx)
rip('/5V_PER',(18,-.5,20.4,-.1),(),True); rip('GND',(15.3,.8,17.2,3.0),(F,),True); print('via cu duoi U16',rip('GND',(28.7,2.7,29.3,3.3),(F,),True))
for n in('CAN1_H','CAN1_L','CAN2_H','CAN2_L'): rip('/'+n,(66,2,72.6,20.5))
rip('/BATT_I',(16,12,17,12.6),(),True); rip('/BATT_V',(16,13.3,17,13.9),(),True)
for n in('TELEM2_TX','TELEM2_RX','TELEM3_TX','UART4_TX','UART4_RX'):   # dây chạy thẳng tới MCU: chỉ giữ đoạn chéo dưới y = cut
    pass
print('da go day cu; via/duong con:',len(list(b.GetTracks())))
# ---------- vùng đồng
def zone(n,pts,pri=4):
    z=pcbnew.ZONE(b); z.SetLayer(F); z.SetNet(net(n)); o=z.Outline(); o.NewOutline()
    for p in pts: q=V(*p); o.Append(q.x,q.y)
    z.SetAssignedPriority(pri); z.SetLocalClearance(int(.2*mm)); z.SetMinThickness(int(.2*mm)); z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL); z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS); b.Add(z)
def rezone(n,pts):
    z=[z for z in b.Zones() if z.GetNetname()==n and z.GetLayer()==F and not z.GetIsRuleArea()][0]; o=z.Outline(); o.RemoveAllContours(); o.NewOutline()
    for p in pts: q=V(*p); o.Append(q.x,q.y)
rezone('/5V_PER',[(15.45,-1.0),(17.9,-1.0),(17.9,.6),(17.1,.6),(17.1,2.8),(15.6,2.8),(15.6,.2),(15.45,.2)]); zone('/5V_F',[(18.75,-1.0),(20.95,-1.0),(20.95,2.8),(19.5,2.8),(19.5,.55),(18.75,.55)])
via('/5V_PER',15.75,-.3,.6); via('/5V_PER',16.45,-.3,.6)
exec(open(S+'gen/r6.py').read())
