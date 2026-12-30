# v0.6: chống tĩnh điện + lọc nhiễu ở mọi cổng, một IC chọn nguồn, bớt điện trở. Sửa trên bo v0.5 đã đi dây.
import sys; SRC,DST=sys.argv[1:3]; S='/tmp/claude-1000/s/685193980933/scratchpad/'; sys.argv=['x',S+'new9.net']; exec(open(S+'net.py').read())
import pcbnew,numpy as np,heapq,math,time
mm=1e6; V=lambda x,y:pcbnew.VECTOR2I(int(round((x+100)*mm)),int(round((y+60)*mm))); b=pcbnew.LoadBoard(SRC); F,B=pcbnew.F_Cu,pcbnew.B_Cu; LIB='/tmp/claude-1000/s/685193980933/scratchpad/w9/libs/fc_core.pretty'
raw=parse(open(S+'new9.net').read()); C={g(c,'ref')[0][1]:c for c in g(g(raw,'components')[0],'comp')}; pn={(r,p):k for k,v in nets.items() for r,p,_ in v}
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
import json; NEW={k:tuple(v) for k,v in json.load(open(S+'gen/new10.json')).items()}
EX=dict(a.split('=') for a in sys.argv[2:]) if 0 else {}
REDO=['U24']
have={f.GetReference():f for f in b.GetFootprints()}
OP=[xy(have[r].GetPosition()) for r in NEW if r in have]
drop=[r for r in have if r not in C or r in NEW]; assert set(C)-set(have)<=set(NEW),set(C)-set(have)-set(NEW)
OLDB=[(p.GetNetname(),p.GetBoundingBox()) for r in drop for p in have[r].Pads()]; ends=[]
for t in list(b.GetTracks()):     # cuống GND / 3,3 V / 5 V của linh kiện sắp dời
    if not isv(t) and t.GetLayer()==F and any(n==t.GetNetname() and (q.Contains(t.GetStart()) or q.Contains(t.GetEnd())) for n,q in OLDB) and t.GetNetname() in('GND','+3.3V'): ends+=[(t.GetNetname(),t.GetStart()),(t.GetNetname(),t.GetEnd())]; b.Delete(t)
for t in list(b.GetTracks()):
    if isv(t) and t.GetNetname()=='+3.3V' and any(n=='+3.3V' and t.HitTest(e) for n,e in ends) and not any(not isv(k) and k.GetNetname()=='+3.3V' and (t.HitTest(k.GetStart()) or t.HitTest(k.GetEnd())) for k in b.GetTracks()): b.Delete(t)
for r in drop: b.Delete(have[r])
for r,(x,y,a) in NEW.items():
    l,n=g(C[r],'footprint')[0][1].split(':'); f=pcbnew.FootprintLoad(LIB if l=='fc_core' else '/usr/share/kicad/footprints/'+l+'.pretty',n); f.SetFPID(pcbnew.LIB_ID(l,n)); f.SetReference(r); fields(f,C[r]); b.Add(f); f.SetPosition(V(x,y)); f.SetOrientationDegrees(a); f.Value().SetVisible(False)
fps={f.GetReference():f for f in b.GetFootprints()}
# đồng cũ sau điện trở 1k bị bỏ: đổi tên lưới sang phía MCU
REN={}
for t in b.GetTracks():
    if t.GetNetname() in REN: t.SetNet(net(REN[t.GetNetname()]))
for r,c in C.items():
    fields(fps[r],c)
    for p in fps[r].Pads():
        k=pn.get((r,p.GetNumber()))
        if k and p.GetNetname()!=k: p.SetNet(net(k))
pads=[p for f in fps.values() for p in f.Pads()]
q0=[xy(p.GetPosition()) for p in fps['J15'].Pads() if p.GetNumber()=='1'][0]; assert math.dist(q0,(61.95,26.95))<.01,q0
def zone(n,pts):
    z=[z for z in b.Zones() if z.GetNetname()==n and z.GetAssignedPriority()>=3 and z.GetLayer()==F]; assert len(z)==1; o=z[0].Outline(); o.RemoveAllContours(); o.NewOutline()
    for x,y in pts: o.Append(V(x,y))
zone('VBUS',[(8.1,15.65),(11.65,15.65),(11.65,17.9),(17.7,17.9),(17.7,18.8),(15.85,18.8),(15.85,19.9),(11.9,19.9),(11.9,19.3),(8.1,19.3)])
zone('/VBUS_CONN',[(6.95,23.95),(8.9,23.95),(9.35,23.4),(9.0,21.9),(8.1,21.2),(8.1,20.0),(11.65,20.0),(11.65,22.6),(10.0,24.55),(6.95,24.6)])
zone('/5V_F',[(18.75,-1),(20.95,-1),(20.95,.9),(22.75,.9),(22.75,2.8),(19.25,2.8),(19.25,.55),(18.75,.55)])
zp=[z for z in b.Zones() if z.GetNetname()=='+5V' and z.GetLayer()==F][0].Outline(); q=[xy(zp.Outline(0).CPoint(i)) for i in range(zp.Outline(0).PointCount())]; q=[p for p in q if not(22.1<p[0]<24.1 and .9<p[1]<4)]; zone('+5V',q)
for t in list(b.GetTracks()):     # GND / 3,3 V cố định nằm sát chân hoặc lỗ mới
    if t.GetNetname() not in('GND','+3.3V'): continue
    rt=(t.GetWidth(F) if isv(t) else t.GetWidth())/2
    for r in NEW:
        hit=False
        for p in fps[r].Pads():
            npth=p.GetNumber()=='' ; 
            if p.GetNetname()==t.GetNetname() and not npth and not isv(t): continue
            if not isv(t) and t.GetLayer()!=F and not npth: continue
            bb=p.GetBoundingBox(); bb.Inflate(int(.21*mm)); 
            if t.HitTest(bb,False,0): hit=True; break
        if hit: b.Delete(t); break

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

OLDP={r:xy(have[r].GetPosition()) for r in ()}
for t in list(b.GetTracks()):      # GND cũ của 12 bộ lọc: dây từ chân 9 ra via
    if t.GetNetname()=='GND' and not isv(t) and any(math.dist(xy(e),q)<.25 for q in OP for e in(t.GetStart(),t.GetEnd())): b.Delete(t)
for z in list(b.Zones()):
    if z.GetZoneName().startswith('LUOI_'): b.Delete(z)
b_=[t for t in b.GetTracks() if t.GetNetname()=='GND' and not isv(t) and 12<xy(t.GetStart())[0]<16 and 11<xy(t.GetStart())[1]<15]
print('day GND quanh U24',[(xy(t.GetStart()),xy(t.GetEnd())) for t in b_])
GNDP='''
for r in TP:
    a,c=P(r,'3'),P(r,'8'); x,y=(a[0]+c[0])/2,(a[1]+c[1])/2; L=math.dist(a,c); ux,uy=(c[0]-a[0])/L,(c[1]-a[1])/L; lockseg('GND',[a,c],.25); m=0
    for e in(.93,-.93,.85,-.85,1.,-1.06,-1.,1.1,-1.1,1.2,1.3,-1.3,1.6,-1.6,1.9,-1.9,2.2,-2.2):
        q=(round(x+ux*e,3),round(y+uy*e,3)); blk,vb=hard('GND')
        if m<2 and not vb[int(round((q[0]-X0)/G)),int(round((q[1]-Y0)/G))]: clearvia(*q,'GND'); lockseg('GND',[c if e>0 else a,q],.25); addvia('GND',*q,False); m+=1
        if m==1 and e<=-.85: break
        if m==2: break
    print('GND',r,m)
'''
GNDP=GNDP+'''
for r in TP:            # kênh bỏ trống: nối hai chân cùng kênh cho đúng sơ đồ
    for a,c in(('1','10'),('2','9'),('4','7'),('5','6')):
        n=[p.GetNetname() for p in fps[r].Pads() if p.GetNumber()==a][0]
        if n.startswith('unconnected'): lockseg(n,[P(r,a),P(r,c)],.15)
'''
GNDP+='''
for r,k in(('C44','1'),('C44','2'),('C45','1'),('C45','2'),('RN1','5'),('RN1','8'),('R22','1'),('R22','2'),('R23','1'),('R23','2'),('SW2','2'),('J15','4'),('J15','6'),('J15','SH')):
    if [p.GetNetname() for p in fps[r].Pads() if p.GetNumber()==k][0] in('GND','+3.3V'): fan(r,k)
lockseg('+3.3V',[P('RN1',k) for k in '5678'],.25)
'''
q=open(S+'gen/r6.py').read().replace("'CAN|_CS$","'BOOT0|GPS|I2C1|CAN|_CS$"); i=q.index("for r,k in(('C49'"); j=q.index('LN=[n for n in nets'); j0=q.index("print('go vi cham"); i2=q.index("q=P('C49'"); exec(q[:i2].replace("=='TPD4F003'","=='TPD4E05U06'").split('for r in TP:')[0]+GNDP+q[j0:])
