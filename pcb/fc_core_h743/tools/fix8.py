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
NEW={'SW2':(12.4,33.6,0)}
EX=dict(a.split('=') for a in sys.argv[2:]) if 0 else {}
REDO=['U24']
have={f.GetReference():f for f in b.GetFootprints()}
drop=[r for r in have if r not in C or r in NEW]; assert set(C)-set(have)<=set(NEW),set(C)-set(have)-set(NEW)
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
rip('/BOOT0',(10,36,14.9,36.7)); print('3V3 cu',[(xy(t.GetStart()),xy(t.GetEnd()),t.GetClass()) for t in b.GetTracks() if t.GetNetname()=='+3.3V' and t.HitTest(pcbnew.BOX2I(V(8,36.8),pcbnew.VECTOR2L(int(9*mm),int(2.6*mm))),False,0)]); rip('+3.3V',(8,36.8,15.6,39.4),(F,),True)
b_=[t for t in b.GetTracks() if t.GetNetname()=='GND' and not isv(t) and 12<xy(t.GetStart())[0]<16 and 11<xy(t.GetStart())[1]<15]
print('day GND quanh U24',[(xy(t.GetStart()),xy(t.GetEnd())) for t in b_])
q=open(S+'gen/r6.py').read(); i=q.index("for r,k in(('C49'"); j=q.index('LN=[n for n in nets'); j0=q.index("print('go vi cham"); i2=q.index("q=P('C49'"); exec(q[:i2]+"fan('SW2','2')\n"+q[j0:])
