# Vẽ lại toàn bộ lớp in lụa của bo có sẵn. Không đụng dây, via, pad, linh kiện.
import sys; SRC,DST=sys.argv[1:3]   # đọc trước: place.py có sửa sys.argv
import pcbnew,numpy as np
from cast import *
from motif import scene
from silk import PORTS
b=pcbnew.LoadBoard(SRC); mm=pcbnew.ToMM; OX,OY,W,H,Y0=100,60,77,55,-8; F,B=pcbnew.F_SilkS,pcbnew.B_SilkS
V=lambda x,y:pcbnew.VECTOR2I(int((x+OX)*MM),int((y+OY)*MM))
for g in list(b.GetDrawings()):
    if g.GetLayer() in(F,B): b.Delete(g)
fps={f.GetReference():f for f in b.GetFootprints()}
bx=lambda i:(mm(i.GetLeft())-OX,mm(i.GetTop())-OY,mm(i.GetRight())-OX,mm(i.GetBottom())-OY)
occ=[]
def new(lay): a=Art(); a.M=[(1,0,0,1,OX,OY)]; a.lay=lay; return a
def box(a): q=a.p.BBox(); return bx(q)
ALL=[]
def put(a,name=None,o=True):
    ALL.append((name,a.lay,pcbnew.SHAPE_POLY_SET(a.p)))
    """thêm hình vào bo, gom thành một nhóm có tên"""
    p=pcbnew.SHAPE_POLY_SET(a.p); p.Simplify(); p.Fracture(); G=pcbnew.PCB_GROUP(b); G.SetName(name or 'hinh'); b.Add(G)
    for i in range(p.OutlineCount()):
        q=pcbnew.SHAPE_POLY_SET(); q.AddOutline(p.Outline(i)); s=pcbnew.PCB_SHAPE(b,pcbnew.SHAPE_T_POLY); s.SetPolyShape(q); s.SetFilled(True); s.SetWidth(0); s.SetLayer(a.lay); b.Add(s); G.AddItem(s)
    if o and a.lay==F: occ.append(box(a))
hit=lambda q,m=.08:any(q[0]<o[2]+m and o[0]<q[2]+m and q[1]<o[3]+m and o[1]<q[3]+m for o in occ)
for r,f in fps.items():
    for p in f.Pads(): occ.append(bx(p.GetBoundingBox()))
    for g in f.GraphicalItems():
        if g.GetLayer()==F: occ.append(bx(g.GetBoundingBox()))
    q=bx(f.GetCourtyard(pcbnew.F_CrtYd).BBox()); occ.append((q[0]+.25,q[1]+.25,q[2]-.25,q[3]-.25))
side=lambda x,y:min((('T',y-Y0),('B',Y0+H-y),('L',x),('R',W-x)),key=lambda t:t[1])[0]
ICON=dict(POWER1=ic_bolt,ESC1=ic_prop,ESC2=ic_prop,GPS=ic_pin,TELEM1=ic_wave,TELEM2=ic_wave,TELEM3=ic_wave,RC=ic_joy,I2C=ic_link,CAN1=ic_can,CAN2=ic_can,UART4=ic_chat,DEBUG=ic_bug,microSD=ic_card)
SHOW={'POWER1':'POWER'}
# 1. nhãn từng chân, hai mặt
ports=[]
for r,(nm,pl) in PORTS.items():
    f=fps[r]; c=f.GetPosition(); cx,cy=mm(c.x)-OX,mm(c.y)-OY; sd=side(cx,cy); ports.append((nm,cx,cy,sd,bool(pl)))
    for lay in(F,B):
        for k,t in enumerate(pl):
            q=[p for p in f.Pads() if p.GetNumber()==str(k+1)][0].GetPosition(); x,y=mm(q.x)-OX,mm(q.y)-OY; w=min(textw(t,.8,.04),1.92); e=1.02+w/2; mx=1 if lay==F else -1
            a=new(lay); X,Y={'T':(x,y+e),'B':(x,y-e),'L':(x+e,y),'R':(x-e,y)}[sd]
            with a.at(X,Y,1,(-90*mx if sd in'TB' else 0),mx): a.text(t,0,0,.8,fat=.04,maxw=1.92)
            put(a,'PIN:'+t)
# 2. mũi tên hướng bay mặt trên: máy bay giấy, chữ FRONT, đầu nhọn chỉ +X
def heading(a,x,y,h,back=False,t='FRONT'):   # luôn chỉ về +X; mặt sau thì lật riêng chữ
    with a.at(x,y,1,0):
        tw=textw(t,h*.52,.05); L=tw+h*2.15
        a.rrect(-L/2,-h/2,L/2-h*.55,h/2,h*.46); a.poly([(L/2-h*.75,-h*.82),(L/2+h*.28,0),(L/2-h*.75,h*.82)]); a.poly([(L/2-h,-h/2),(L/2-h*.7,-h/2),(L/2-h*.7,h/2),(L/2-h,h/2)])
        with a.at(-L/2+h*.72,0,h*.40,-14): 
            q=_p=Art(); q.M=list(a.M); plane(q); a.p.BooleanSubtract(q.p)
        
        with a.at(-L/2+h*1.28+tw/2,0,1,0,-1 if back else 1): a.text(t,0,0,h*.52,True,'c',.05)
def slot(mk,cands,name):
    size={}   # khung hình chỉ phụ thuộc cỡ và góc: đo một lần, sau đó tịnh tiến
    for c in cands:
        c=tuple(float(v) for v in c); k=c[2:4]
        if k not in size: a=new(F); mk(a,0,0,*c[2:]); size[k]=box(a)
        z=size[k]; q=(z[0]+c[0],z[1]+c[1],z[2]+c[0],z[3]+c[1])
        if q[0]>.4 and q[1]>Y0+.4 and q[2]<W-.4 and q[3]<Y0+H-.4 and not hit(q): a=new(F); mk(a,*c); put(a,name); return c[:4]
    print('KHONG CO CHO:',name)
grid=lambda x0,y0,dx,dy,s=.15:sorted(((x0+u,y0+v) for u in np.arange(-dx,dx+.01,s) for v in np.arange(-dy,dy+.01,s)),key=lambda p:abs(p[0]-x0)+abs(p[1]-y0))
def tri(a,x,y,h):   # tam giác đặc, mũi nhọn chỉ +X (hướng bay)
    a.poly([(x-h*.46,y-h/2),(x+h*.54,y),(x-h*.46,y+h/2)])
print('HUONG BAY',slot(lambda a,x,y,h:tri(a,x,y,h),[(x,y,h) for h in np.arange(6,2.9,-.25) for x,y in grid(56.2,26.8,3.5,2)],'HUONG BAY'))
# 3. nút và đèn: chữ trơn cùng cỡ, đúng tâm
def fix(name,mk,x,y):
    a=new(F); mk(a,x,y); q=box(a); bad=hit(q,.05) or q[0]<.4 or q[2]>W-.4; print(name,'DUNG HINH KHAC' if bad else 'ok',[round(v,2) for v in q]); put(a,name)
def ctr(r): q=bx(fps[r].GetCourtyard(pcbnew.F_CrtYd).BBox()); return (q[0]+q[2])/2,(q[1]+q[3])/2,q
s2=ctr('SW2')
fix('BOOT',lambda a,x,y:a.text('BOOT',x,y,.75,fat=.045),s2[0],s2[2][1]-.55)
for t,ic,x in(('PWR',ic_bolt,16.8),('ERR',ic_oops,18.7),('ARM',ic_prop,20.6)):
    a=new(F)
    with a.at(x,31.65,1,-90): a.text(t,0,0,.8,fat=.04)
    with a.at(x,29.7,.62): ic(a,False)
    put(a,t)
# 4. tên cổng: cùng cạnh thì cùng cỡ, cùng cao độ, đúng tâm đầu cắm
P={n:(cx,cy,sd) for n,cx,cy,sd,pl in ports}
SZ={}
def row(names,ys,hs,ang=0,vert=False,tol=.6,same=False):
    """cùng h và cùng cao độ cho cả hàng; mỗi nhãn lệch dọc cạnh tối đa tol mm, càng gần tâm càng tốt"""
    T_=[0]+[sg*v for v in np.arange(.1,tol+.01,.1) for sg in(1,-1)]; best=None
    for h in hs:
        for y in ys:
            A=[]
            for n in names:
                for t in T_:
                    if (n,h) not in SZ: a=new(F); badge(a,0,0,SHOW.get(n,n),ICON[n],h,ang); SZ[n,h]=box(a)
                    X,Y=(y,P[n][1]+t) if vert else (P[n][0]+t,y); z=SZ[n,h]
                    if not hit((z[0]+X,z[1]+Y,z[2]+X,z[3]+Y),.05): A.append((n,X,Y,t)); break
                    if t==T_[-1] and h==hs[-1] and y==ys[len(ys)//2]: print('  ket',n,[tuple(round(v,1) for v in o) for o in occ if z[0]+X-t<o[2] and o[0]<z[2]+X-t and z[1]+Y<o[3] and o[1]<z[3]+Y])
                else: break
            if len(A)==len(names):
                k=sum(abs(c[3]) for c in A)
                if best is None or k<best[0]-.01: best=(k,A,y)
        if best:
            for n,X,Y,t in best[1]: a=new(F); badge(a,X,Y,SHOW.get(n,n),ICON[n],h,ang); put(a,'CONG:'+n)
            print('hang',names,'h',h,'vi tri',round(float(best[2]),2),'lech tam',[round(float(t),1) for n,X,Y,t in best[1]]); return h,float(best[2])
    print('KHONG DU CHO HANG',names); return None
T=row(['RC','ESC2','ESC1','TELEM1','I2C'],np.arange(-.2,2.4,.05),(1.35,))
HH=T[0] if T else 1.4
Bt=row(['UART4','TELEM2','TELEM3','GPS'],np.arange(38.4,37.9,-.01),(HH,),tol=.4)
row(['CAN1','CAN2'],np.arange(68.5,65,-.1),(HH,),-90,True,1.2)
def one(n,cands,t=None,ic=None):
    print(n,slot(lambda a,x,y,h:badge(a,x,y,t or SHOW.get(n,n),ic or ICON[n],h),cands,('CONG:' if n in P else '')+n))
Hs=[HH]
q=bx(fps['J2'].GetCourtyard(pcbnew.F_CrtYd).BBox()); wd=lambda t,h:h*.32+h*.86+h*.12+textw(t,h*.56,.05)+h*.42
one('POWER1',[(q[0]+wd('POWER',h)/2+.1+u,q[3]+h/2+.2+v,h) for h in Hs for v in(0,.2,.4,.6) for u in(0,.2,.4)])
q1=bx(fps['J1'].GetCourtyard(pcbnew.F_CrtYd).BBox()); print('J1',q1)
one('USB-C',[(max(.6,q[0])+wd('USB-C',h)/2+u,q1[3]+h/2+.2+v,h) for h in Hs for v in(0,.2,.4,.6) for u in(0,.2)],'USB-C',ic_plug)
q=bx(fps['J15'].GetCourtyard(pcbnew.F_CrtYd).BBox()); print('J15',q)
one('microSD',[((q[0]+q[2])/2+u,q[3]+h/2+.15+v,h) for h in Hs for v in(0,.15,.3) for u in(0,.5,1,1.5)])
one('DEBUG',[(P['DEBUG'][0]+u,Bt[1] if Bt else 38.25,h) for h in Hs for u in(0,-.1,-.2,-.3,-.4,-.5,-.6,-.8)])   # cùng hàng với UART4, TELEM, GPS
print('ten bo',slot(lambda a,x,y,h:a.text('Machimito',x,y,h,fat=.07),[(x,y,h) for h in(1.8,1.65,1.5,1.3,1.15,1.0) for x,y in grid(8.5,3.4,5,3,.2)],'TEN BO'))
# 5. mặt sau: tên cổng, hình trang trí, mũi tên hướng bay
for nm,cx,cy,sd,pl in ports:
    d=7.7 if pl else 8; X,Y={'T':(cx,cy+d),'B':(cx,cy-d),'L':(cx+d,cy),'R':(cx-d,cy)}[sd]; a=new(B); X-=2.5*(nm=='I2C')   # tránh nhãn CAN1
    with a.at(X,Y,1,0 if sd in'TB' else -90,-1): badge(a,0,0,SHOW.get(nm,nm),ICON[nm],2.1)
    put(a,'CONG:'+nm)
a=new(B)
with a.at(38.6,19.6,1,0,-1): scene(a)
put(a,'TRANG TRI')
a=new(B)
with a.at(38.6,6.6,1,0,-1): a.text('Machimito',0,0,2.2,fat=.13); a.text('H743 v0.9',0,2.4,.9,fat=.05)
put(a,'TEN BO SAU')
a=new(B); tri(a,38.6,32.2,5)
put(a,'HUONG BAY SAU')
# 6. ký hiệu linh kiện: xếp lại quanh hình mới
hid=[]
for r in sorted(fps,key=lambda r:-fps[r].GetCourtyard(pcbnew.F_CrtYd).BBox().GetWidth()):
    f=fps[r]; t=f.Reference()
    if r[0]=='H': t.SetVisible(False); continue
    if r[0]=='J' or r[:2]=='SW': t.SetLayer(pcbnew.F_Fab); continue
    t.SetLayer(F); t.SetTextSize(pcbnew.VECTOR2I(int(.8*MM),int(.8*MM))); t.SetTextThickness(int(.12*MM)); c=bx(f.GetCourtyard(pcbnew.F_CrtYd).BBox()); cx,cy=(c[0]+c[2])/2,(c[1]+c[3])/2; best=None
    for an in(0,90):
        t.SetTextAngleDegrees(an); t.SetPosition(V(cx,cy)); q=bx(t.GetBoundingBox()); w,h=q[2]-q[0],q[3]-q[1]
        for e in(0,.15,.3,.45):
            for sx,sy in((0,-1),(0,1),(1,0),(-1,0)):
                for sl in(0,):
                    x=cx+(sx*((c[2]-c[0])/2+w/2+e-.12) if sx else sl); y=cy+(sy*((c[3]-c[1])/2+h/2+e-.12) if sy else sl); q=(x-w/2,y-h/2,x+w/2,y+h/2); k=e+abs(sl)*.3+(.1 if an else 0)
                    if q[0]<.6 or q[1]<Y0+.6 or q[2]>W-.6 or q[3]>Y0+H-.6 or hit(q,.1): continue
                    if best is None or k<best[0]: best=(k,an,x,y,q)
    if best: t.SetTextAngleDegrees(best[1]); t.SetPosition(V(best[2],best[3])); occ.append(best[4])
    else: t.SetLayer(pcbnew.F_Fab); t.SetTextAngleDegrees(0); t.SetPosition(V(cx,cy)); hid.append(r)
for lay in(F,B):   # chồng chữ: phần giao nhau thật giữa các hình, ký hiệu và nét linh kiện cùng mặt
    L=[(n,p) for n,l,p in ALL if l==lay]
    for r,f in fps.items():
        for g in [f.Reference()]*(f.Reference().GetLayer()==lay and f.Reference().IsVisible())+[g for g in f.GraphicalItems() if g.GetLayer()==lay]:
            q=pcbnew.SHAPE_POLY_SET(); g.TransformShapeToPolygon(q,lay,0,5000,pcbnew.ERROR_INSIDE); L.append(('net '+r if g is not f.Reference() and g.GetClass()!='PCB_FIELD' else 'chu '+r,q))
    c=[]
    for i,(n,p) in enumerate(L):
        for m,q in L[i+1:]:
            if n[4:]==m[4:] and n[:4]=='net ': continue
            if not p.BBox().Intersects(q.BBox()): continue
            t=pcbnew.SHAPE_POLY_SET(p); t.BooleanIntersection(q)
            if t.Area()>1e8: c.append((n,m,round(t.Area()/1e12,3)))
    print('CHONG',b.GetLayerName(lay),len(L),'hinh:',c)
print('F.Fab',len(hid),hid); pcbnew.SaveBoard(DST,b)
