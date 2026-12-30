"""Lớp chữ của bo ESC rời: nhãn cổng, tên chân, tên linh kiện một cỡ một hướng. python3 chu.py <vào> <ra>. Chỉ thêm lụa."""
import sys,os,math,random,itertools; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../../fc_core_h743/tools')
import pcbnew; from art import *; from motif import spark,note,scene,leek,cup,carrot,sticker
from cast import *
SRC,DST=sys.argv[1:3]; b=pcbnew.LoadBoard(SRC); mm=pcbnew.ToMM; OX,OY,L,W_=100,60,34,35; F,B=pcbnew.F_SilkS,pcbnew.B_SilkS
for g in list(b.GetDrawings()):
    if g.GetLayer() in(F,B): b.Delete(g)
for f in b.Footprints():
    r=f.GetReference(); keep=r[0] in 'UD' or r=='J20'
    for g in list(f.GraphicalItems()):
        if g.GetLayer() in(F,B) and not keep: f.Delete(g)
bb=lambda q:(mm(q.GetLeft())-OX,mm(q.GetTop())-OY,mm(q.GetRight())-OX,mm(q.GetBottom())-OY); hit=lambda a,c,m:a[0]<c[2]+m and c[0]<a[2]+m and a[1]<c[3]+m and c[1]<a[3]+m
HARD={F:[],B:[]}; BODY={}; VIA=[(mm(t.GetPosition().x)-OX,mm(t.GetPosition().y)-OY) for t in b.GetTracks() if t.GetClass()=='PCB_VIA']
for f in b.Footprints():
    s=F if f.GetLayer()==pcbnew.F_Cu else B; r=f.GetReference(); a=[bb(p.GetBoundingBox()) for p in f.Pads()]; HARD[s]+=[(q,.1) for q in a]
    fab=[bb(g.GetBoundingBox()) for g in f.GraphicalItems() if g.GetLayer() in(pcbnew.F_Fab,pcbnew.B_Fab) and g.GetClass()=='PCB_SHAPE']
    if fab: q=(min(x[0] for x in fab),min(x[1] for x in fab),max(x[2] for x in fab),max(x[3] for x in fab)); HARD[s].append((q,.06)); a.append(q)
    HARD[s]+=[(bb(g.GetBoundingBox()),.12) for g in f.GraphicalItems() if g.GetLayer()==s]
    BODY[r]=(s,(min(x[0] for x in a),min(x[1] for x in a),max(x[2] for x in a),max(x[3] for x in a)))
for d in b.GetDrawings():
    if d.GetLayer()==pcbnew.B_Mask: HARD[B].append((bb(d.GetBoundingBox()),.1))
def new(l): a=Art(); a.M=[(1,0,0,1,OX,OY)]; a.lay=l; return a
def put(a):
    p=pcbnew.SHAPE_POLY_SET(a.p); p.Simplify(); HARD[a.lay].append((bb(a.p.BBox()),.14)); p.Fracture()
    for i in range(p.OutlineCount()): q=pcbnew.SHAPE_POLY_SET(); q.AddOutline(p.Outline(i)); s=pcbnew.PCB_SHAPE(b,pcbnew.SHAPE_T_POLY); s.SetPolyShape(q); s.SetFilled(True); s.SetWidth(0); s.SetLayer(a.lay); b.Add(s)
def ok(l,q,m=0): return q[0]>.35 and q[1]>.35 and q[2]<L-.35 and q[3]<W_-.35 and not any(hit(q,o,g+m) for o,g in HARD[l])
def draw(l,x,y,fn,ang=0):
    a=new(l)
    with a.at(x,y,1,ang if l==F else ang,1 if l==F else -1): fn(a)
    return a
def place(ten,l,x,y,fn,ang=0,R=0,must=True,them=()):
    if them:
        for z in [(x,y,fn,ang,R),*them]:
            r=place(ten,l,z[0],z[1],z[2],z[3],z[4],False)
            if r: return r
        print('KHÔNG đặt được',ten); return
    """đặt giữa khung chữ tại x,y; nếu vướng thì dò dần ra trong bán kính R"""
    q=bb(draw(l,0,0,fn,ang).p.BBox()); c=((q[0]+q[2])/2,(q[1]+q[3])/2); w,h=(q[2]-q[0])/2,(q[3]-q[1])/2
    for d in sorted({(round(i*.1,1),round(j*.1,1)) for i in range(int(-R*10),int(R*10)+1) for j in range(int(-R*10),int(R*10)+1)},key=lambda t:t[0]**2+t[1]**2):
        X,Y=x+d[0],y+d[1]
        if ok(l,(X-w,Y-h,X+w,Y+h)): put(draw(l,X-c[0],Y-c[1],fn,ang)); return X,Y
    if must: print('KHÔNG đặt được',ten,'rộng %.1f cao %.1f'%(2*w,2*h))
T=lambda t,h=.85,fat=.045,**k:(lambda a:a.text(t,0,0,h,fat=fat,**k)); P=lambda t,ic,h=1.7:(lambda a:badge(a,0,0,t,ic,h))
# ---- mặt trên
place('MOTOR',F,2.85,11.8,P('MOTOR',ic_prop,1.15),R=.6); place('trang trí',F,2.85,23.2,lambda a:(note(a,-1.5,0,.75,True),spark(a,0,0,.6),note(a,1.5,0,.75)),R=.5,must=False)
place('BAT-',F,30.9,12.4,P('BAT  -',ic_bolt,1.35),R=1.); place('BAT+',F,30.9,22.7,P('BAT +',ic_bolt,1.35),R=1.)
for t,y in(('SIG',15.),('GND',17.5),('TLM',20.)): place(t,F,31.0,y,T(t,.8),90,R=.9)
u=b.FindFootprintByReference('J9')
for p,t in zip(sorted(u.Pads(),key=lambda p:p.GetNumber()),('3V3','GND','DIO','CLK')): q=p.GetPosition(); place('SWD '+t,F,mm(q.x)-OX,mm(q.y)-OY+1.25,T(t,.8,maxw=1.3),R=.25)
place('Machimito',F,19.3,31.6,T('Machimito',1.5,.09),90,R=2.2)
# ---- mặt dưới
place('PIN-',B,8.,7.6,P('BAT  -',ic_bolt,1.7),R=1.); place('PIN+',B,3.,34.2,P('BAT +',ic_bolt,1.5),R=.1,must=False) or place('PIN+',B,8.6,33.6,P('BAT +',ic_bolt,1.7),R=2.2)
place('ra -',B,24.3,5.9,P('ESC  -',ic_prop,1.3),R=1.5); place('ra +',B,24.3,29.4,P('ESC +',ic_prop,1.3),R=1.5)
f=b.FindFootprintByReference('J20')
for p in f.Pads():
    k=p.GetNumber()
    if k!='MP': q=p.GetPosition(); t=['BAT','GND','CUR','TLM','M1','M2','M3','M4'][int(k)-1]; place('FC '+t,B,6.66,mm(q.y)-OY,T(t,.8,.04,maxw=1.5),R=.15)
place('FC',B,2.7,11.,P('FC',ic_link,1.4),R=.8,must=False)
for x,t in((8.4,'SIG'),(10.1,'GND'),(11.8,'TLM')): place('cột '+t,B,x,9.7,T(t,.8,.04,maxw=1.5),R=.4)
for i,k in enumerate('4321'): place('hàng '+k,B,12.95,11.0+2.4*i,T(k,1.1,.07),R=.3)
place('tên bo',B,22.5,10.4,T('Machimito',2.,.12),R=4); place('dòng phụ',B,22.5,12.6,T('ESC 1CH  4S  v0.1',.95,.05),R=3)
place('hình',B,22.6,16.6,lambda a:(sticker(a,-3.3,0,1.9,leek,.5),sticker(a,1.2,0,1.9,cup,.62),spark(a,-1.05,-1.6,.45)),R=3,must=False)
# ---- tên linh kiện: cùng cỡ, cùng hướng; ủ nhiệt trên các vị trí ứng viên
TW,TH=.52,.76; nm=[r for r in BODY if r[0] in 'QRCUD']+['J9']; C={}
def dims(r,l):
    t=pcbnew.PCB_TEXT(b); t.SetText(r); t.SetTextSize(pcbnew.VECTOR2I(int(TW*1e6),int(TH*1e6))); t.SetTextThickness(120000); t.SetLayer(l); t.SetPosition(pcbnew.VECTOR2I(0,0)); s=pcbnew.SHAPE_POLY_SET(); t.TransformShapeToPolygon(s,l,0,5000,pcbnew.ERROR_INSIDE); q=s.BBox(); return mm(q.GetWidth())/2,mm(q.GetHeight())/2
gap=lambda q,o:math.hypot(max(o[0]-q[2],q[0]-o[2],0),max(o[1]-q[3],q[1]-o[3],0))
for r in nm:
    l,q=BODY[r]; w,h=dims(r,l); o=[]; cx,cy=(q[0]+q[2])/2,(q[1]+q[3])/2
    for x in [q[0]-2.5-w+i*.1 for i in range(int((q[2]-q[0]+5+2*w)/.1)+1)]:
        for y in [q[1]-2.-h+i*.1 for i in range(int((q[3]-q[1]+4+2*h)/.1)+1)]:
            z=(x-w,y-h,x+w,y+h); g=gap(z,q)
            if g>2.2 or not ok(l,z): continue
            oth=min(gap(z,BODY[k][1]) for k in BODY if k!=r and BODY[k][0]==l and k[0]!='J'); v=sum(z[0]-.1<a<z[2]+.1 and z[1]-.1<c<z[3]+.1 for a,c in VIA); al=min(abs(x-cx),abs(y-cy))
            o.append((1.5*g+.5*al+(0 if oth>g+.1 else 5*(g-oth+.15))+.25*v,z))
    o.sort(); C[r]=(l,o[:900])
no=[r for r in nm if not C[r][1]]; print('không có chỗ:',no); nm=[r for r in nm if C[r][1]]; best=None; import numpy as np
Z={r:np.array([k[1] for k in C[r][1]]) for r in nm}; K={r:np.array([k[0] for k in C[r][1]]) for r in nm}; adj={r:[k for k in nm if k!=r and C[k][0]==C[r][0]] for r in nm}
def vec(r,S):
    v=K[r].copy(); z=Z[r]
    for k in adj[r]: q=Z[k][S[k]]; v+=30*((z[:,0]<q[2]+.13)&(q[0]<z[:,2]+.13)&(z[:,1]<q[3]+.04)&(q[1]<z[:,3]+.04))
    return v
for sd in range(4):
    R=np.random.default_rng(sd); S={r:0 for r in nm}; N=90
    for it in range(N):
        t=1.5*(1-it/N)**2+.01
        for r in R.permutation(nm): v=vec(r,S); S[r]=int(np.argmin(v+t*R.gumbel(size=len(v))*-1))
    v=sum(K[r][S[r]]+.5*(vec(r,S)[S[r]]-K[r][S[r]]) for r in nm)
    if best is None or v<best[0]: best=(v,dict(S))
S=best[1]; dung=[(r,k) for r in nm for k in nm if r<k and C[r][0]==C[k][0] and hit(C[r][1][S[r]][1],C[k][1][S[k]][1],.03)]; print('tổng',round(best[0],1),'chồng nhau:',dung)
for r in nm:
    l,o=C[r]; z=o[S[r]][1]; f=b.FindFootprintByReference(r); t=f.Reference(); t.SetVisible(True); t.SetLayer(l); t.SetKeepUpright(False); t.SetTextSize(pcbnew.VECTOR2I(int(TW*1e6),int(TH*1e6))); t.SetTextThickness(120000); t.SetTextAngleDegrees(0); t.SetMirrored(l==B); t.SetHorizJustify(0); t.SetVertJustify(0)
    t.SetPosition(pcbnew.VECTOR2I(0,0)); s=pcbnew.SHAPE_POLY_SET(); t.TransformShapeToPolygon(s,l,0,5000,pcbnew.ERROR_INSIDE); q=s.BBox(); t.SetPosition(pcbnew.VECTOR2I(int((z[0]+z[2])/2*1e6+OX*1e6-q.Centre().x),int((z[1]+z[3])/2*1e6+OY*1e6-q.Centre().y)))
for r in nm: HARD[C[r][0]].append((C[r][1][S[r]][1],.12))
place('ESC 70A',F,20.6,31.,T('ESC 70A',.95,.05),90,R=2.)
for f in b.GetFootprints():      # hình 3D cho FET và shunt (KiCad không có sẵn)
    k={'Q':'TDSON8','R19':'R_3920'}.get(f.GetReference() if f.GetReference()=='R19' else f.GetReference()[0])
    if k: m=pcbnew.FP_3DMODEL(); m.m_Filename='${KIPRJMOD}/libs/esc.3dshapes/%s.wrl'%k; f.Models().clear(); f.Models().append(m)
pcbnew.SaveBoard(DST,b,True)
