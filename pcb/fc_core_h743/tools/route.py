import heapq,math,numpy as np,sys,re,os,time
from place import *
POWER={'VBUS','VBUS_CONN','PM_5V','+5V','SW','5V_PER','VBAT_ESC'}
b,N,fps=build()
for k in list(N): N[k.lstrip('/')]=N[k]
nets={k.lstrip('/'):v for k,v in nets.items()}
F,B=pcbnew.F_Cu,pcbnew.B_Cu; mm=pcbnew.ToMM
G=.1; NX,NY=int(W/G)+1,int(H/G)+1
XX,YY=np.meshgrid(np.arange(NX)*G,np.arange(NY)*G+Y0,indexing='ij')
RM=1.1; ITEMS={}; JOB=[None]
class Sh(list):   # chỉ giữ cửa sổ quanh hình để tính nhanh
    def append(self,t):
        ls,n,d,k=t; m=d<RM; I=np.flatnonzero(m.any(1)); J=np.flatnonzero(m.any(0))
        if len(I)==0: return
        w=(slice(I[0],I[-1]+1),slice(J[0],J[-1]+1)); super().append((ls,n,d[w].astype(np.float32).copy(),k,w,JOB[0]))
shapes=Sh()  # (layers,net,data,kind,window)
def add_seg(ls,net,x0,y0,x1,y1,r_,k):
    m=RM+r_; i0=max(0,int((min(x0,x1)-m)/G)); i1=min(NX,int((max(x0,x1)+m)/G)+2); j0=max(0,int((min(y0,y1)-m-Y0)/G)); j1=min(NY,int((max(y0,y1)+m-Y0)/G)+2)
    if i0>=i1 or j0>=j1: return
    w=(slice(i0,i1),slice(j0,j1)); X_,Y_=XX[w],YY[w]; dx,dy=x1-x0,y1-y0; L=dx*dx+dy*dy; t=np.clip(((X_-x0)*dx+(Y_-y0)*dy)/L,0,1) if L else 0
    list.append(shapes,(ls,net,np.maximum(np.hypot(X_-x0-t*dx,Y_-y0-t*dy)-r_,0).astype(np.float32),k,w,JOB[0]))
def rect_d(x0,y0,x1,y1): return np.hypot(np.maximum(np.maximum(x0-XX,XX-x1),0),np.maximum(np.maximum(y0-YY,YY-y1),0))
def seg_d(x0,y0,x1,y1,r):
    dx,dy=x1-x0,y1-y0; L=dx*dx+dy*dy; t=np.clip(((XX-x0)*dx+(YY-y0)*dy)/L,0,1) if L else 0
    return np.maximum(np.hypot(XX-x0-t*dx,YY-y0-t*dy)-r,0)
def poly_d(pts):
    from matplotlib.path import Path
    ins=Path(pts).contains_points(np.c_[XX.ravel(),YY.ravel()]).reshape(XX.shape)
    d=np.full(XX.shape,9.)
    for a,c in zip(pts,pts[1:]+pts[:1]): d=np.minimum(d,seg_d(*a,*c,0))
    d[ins]=0; return d
for r,f in fps.items():
    for p in f.Pads():
        bb=p.GetBoundingBox(); R=(mm(bb.GetLeft())-OX,mm(bb.GetTop())-OY,mm(bb.GetRight())-OX,mm(bb.GetBottom())-OY)
        th=p.GetAttribute() in(pcbnew.PAD_ATTRIB_PTH,pcbnew.PAD_ATTRIB_NPTH)
        shapes.append(((0,1) if th else (0,),p.GetNetname().lstrip('/') or '#%s.%s'%(r,p.GetNumber()),rect_d(*R),'npth' if p.GetAttribute()==pcbnew.PAD_ATTRIB_NPTH else 'pad'))
def track(net,pts,w=.2,lay=F):
    for a,c in zip(pts,pts[1:]):
        if a==c: continue
        t=pcbnew.PCB_TRACK(b); t.SetStart(V(*a)); t.SetEnd(V(*c)); t.SetWidth(FromMM(w)); t.SetLayer(lay); t.SetNet(N[net]); b.Add(t); ITEMS.setdefault(JOB[0],[]).append(t)
        add_seg((0,) if lay==F else (1,),net,*a,*c,w/2,'trk')
def via(net,x,y,d=None,h=.3):
    d=d or (.6 if JOB[0] is None else .5)
    v=pcbnew.PCB_VIA(b); v.SetPosition(V(x,y)); v.SetWidth(FromMM(d)); v.SetDrill(FromMM(h)); v.SetNet(N[net]); b.Add(v); ITEMS.setdefault(JOB[0],[]).append(v)
    add_seg((0,1),net,x,y,x,y,d/2,'via')
def zone(net,lays,pts,prio=0,clr=.2,solid=False,name=''):
    z=pcbnew.ZONE(b); ls=pcbnew.LSET()
    for l in lays: ls.AddLayer(l)
    z.SetLayerSet(ls); z.SetNet(N[net]); o=z.Outline(); o.NewOutline()
    for p in pts: o.Append(V(*p))
    z.SetAssignedPriority(prio); z.SetLocalClearance(FromMM(clr)); z.SetMinThickness(FromMM(.2)); z.SetThermalReliefGap(FromMM(.25)); z.SetThermalReliefSpokeWidth(FromMM(.3))
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL if solid else pcbnew.ZONE_CONNECTION_THERMAL); z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
    if name: z.SetZoneName(name)
    b.Add(z)
    if prio>0:
        for l in lays: shapes.append(((0,) if l==F else (1,),net,poly_d(pts),'zone'))
    return z
rc=lambda x0,y0,x1,y1:[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
# ---- mảng đồng nguồn lớp trên
zone('VBUS_CONN',[F],[(6.95,23.95),(8.9,23.95),(9.35,23.4),(9.35,21.1),(11.15,21.1),(11.15,23.3),(10.0,24.55),(6.95,24.6)],3,solid=True)
zone('VBUS',[F],[(9.35,17.9),(17.7,17.9),(17.7,18.8),(15.85,18.8),(15.85,19.9),(9.35,19.9)],3,solid=True)
zone('PM_5V',[F],[(4.2,8.45),(7.6,8.45),(8.05,8.9),(17.7,8.9),(17.7,9.85),(16.0,9.85),(14.4,10.6),(6.2,10.6),(6.0,10.35),(4.2,10.35)],3,solid=True)
zone('+5V',[F],[(18.3,9.3),(19.4,9.3),(19.4,3.9),(22.2,3.9),(22.2,1.0),(24.0,1.0),(24.0,3.9),(25.1,3.9),(25.1,7.4),(21.6,7.4),(21.6,13.8),(22.1,13.8),(22.1,15.4),(21.6,15.4),(21.6,17.0),(22.7,17.0),(22.7,17.75),(21.4,17.75),(20.6,19.05),(18.3,19.05),(18.3,18.4),(19.4,18.4),(19.4,9.98),(18.3,9.98)],3,solid=True)
zone('SW',[F],[(26.0,6.75),(28.0,6.75),(28.2,6.3),(29.25,6.3),(29.25,7.8),(28.2,7.8),(28.0,7.35),(26.0,7.35)],4,solid=True)
zone('+3.3V',[F],rc(31.1,5.9,40.3,7.85),3,solid=True)
zone('+3.3VA',[F],rc(43.0,14.2,43.95,19.8),3,solid=True)
for x,y in ((38.3,6.4),(39.1,6.4),(39.9,6.4),(38.3,7.3),(39.1,7.3),(39.9,7.3)): via('+3.3V',x,y)
for x in (35.4,37.8): via('GND',x,9.0)
for a,c in (((17.16,10.3),(15.9,10.45)),((17.16,19.35),(16.35,19.3)),((45.4,22.4),(45.4,21.1)),((47.6,24.1),(49.1,24.1)),((46.36,25.9),(47.4,25.9)),((48.58,20.7),(49.7,20.7))):
    track('GND',[a,c],.25); via('GND',*c)
# ---- 5V cho thiết bị ngoài: vòng 1 mm ở lớp dưới, mỗi cổng một via
zone('5V_PER',[F],rc(17.75,-.75,20.95,2.8),3,solid=True)
for x in (18.2,19.2,20.2): via('5V_PER',x,-.3)
track('5V_PER',[(69.3,17.075),(69.3,.7),(68.3,-.3),(12.3,-.3),(11.3,.7),(11.3,38.3),(12.3,39.3),(58.475,39.3)],1.0,B)
for j_,k_ in (('J11',1),('J7',1),('J12',1),('J10',1),('J8',1),('J9',1),('J6',1),('J13',1),('J14',1)):
    q_=[p for p in fps[j_].Pads() if p.GetNumber()=='1'][0].GetPosition(); x,y=mm(q_.x)-OX,mm(q_.y)-OY
    e_=(69.3,y) if j_ in('J13','J14') else (x,-.3 if y<20 else 39.3)
    via('5V_PER',*e_); track('5V_PER',[e_,(x,y)],.5)
# ---- USB (cặp vi sai 90 ohm: rộng 0.30, khe 0.20)
track('USB_CONN_DM',[(7.69,26.0),(6.6,26.0),(6.6,27.0),(7.69,27.0)])
track('USB_CONN_DP',[(7.69,26.5),(8.85,26.5),(8.85,27.5),(7.69,27.5)])
track('USB_CONN_DM',[(7.69,26.0),(9.3,26.0),(9.8,26.5),(12.4,26.5),(13.1,25.8),(14.36,25.8)],.3)
track('USB_CONN_DP',[(8.85,27.0),(12.4,27.0),(13.1,27.7),(14.36,27.7)],.3)
track('USB_DM',[(16.64,25.8),(18.2,25.8),(18.9,26.5),(25.33,26.5)],.3)
track('USB_DP',[(16.64,27.7),(18.2,27.7),(18.9,27.0),(25.33,27.0)],.3)
track('GND',[(14.36,26.75),(13.3,26.75)],.4); via('GND',13.3,26.75)
track('VBUS',[(16.64,26.75),(17.7,26.75)],.4); via('VBUS',17.7,26.75)
track('VBUS_CONN',[(7.69,29.2),(9.4,29.2)],.5); via('VBUS_CONN',9.4,29.2); via('VBUS_CONN',9.4,24.2)
track('VBUS_CONN',[(9.4,29.2),(9.4,24.2)],.8,B)
track('CC1',[(7.69,25.5),(10.0,25.5),(10.69,25.0)]); track('CC2',[(7.69,28.5),(10.4,28.5),(10.69,28.7)])
# ---- buck
track('+5V',[(26.64,8.95),(25.5,8.95),(25.5,7.05),(24.36,7.05)])
track('FB',[(24.36,8.95),(24.36,10.6)]); track('FB',[(23.71,10.6),(24.89,10.6)])
track('+3.3V',[(25.91,10.6),(32.3,10.6),(32.8,10.1),(32.8,7.5)])
track('GND',[(26.64,8.0),(27.5,8.0),(27.9,8.35)],.4); via('GND',27.9,8.35); via('GND',28.75,8.5); track('GND',[(27.9,8.35),(28.75,8.5)],.4)
for x,y in ((27.5,4.5),(27.5,5.3)): via('GND',x,y); track('GND',[(26.45,4.9),(27.5,y)],.4)
# ---- thạch anh
track('HSE_IN',[(40.67,23.5),(44.0,23.5),(44.6,24.1),(45.4,24.1),(45.4,25.9)])
track('HSE_OUT',[(40.67,23.0),(44.1,23.0),(44.35,23.25),(46.75,23.25),(47.6,22.4),(47.62,20.7)])
# ---- MCU: tụ lọc, VCAP, VDDA
track('VCAP1',[(28,15.33),(28,13.7),(28.3,13.4)],.3); track('VCAP2',[(25.33,28),(23.7,28),(23.38,28.3)],.3)
track('+3.3V',[(27,15.33),(27,14.1),(26.6,13.68)],.3); track('+3.3V',[(38.5,15.33),(38.5,14.1),(38.9,13.68)],.3)
track('+3.3V',[(40.67,24),(42.0,24),(42.62,24.6)],.3); track('+3.3V',[(40.67,26.5),(42.62,26.5)],.3)
track('+3.3V',[(25.33,29),(24.3,29),(23.68,29.62),(23.68,29.8)],.3); track('+3.3V',[(39,30.67),(39,32.0),(39.2,32.27)],.3)
track('+3.3VA',[(40.67,19.5),(43.2,19.5)],.3); track('+3.3VA',[(40.67,19.0),(43.2,19.0)],.3)
for a,c in (((40.67,24.5),(39.1,24.5)),((40.67,20),(39.1,20)),((39,15.33),(39,16.45)),((27.5,15.33),(27.5,16.9)),((25.33,28.5),(26.9,28.5)),((38.5,30.67),(38.5,29.1))):
    track('GND',[a,c],.3); via('GND',*c)
# ---- IMU: nguồn riêng, vùng cấm đồng dưới thân chip
track('+5V',[(24.55,4.9),(24.55,2.9)],.5); via('+5V',24.55,2.9)
track('+5V',[(24.55,2.9),(26.6,.85),(42.0,.85),(43.7,2.55),(43.7,6.6)],.5,B); via('+5V',43.7,6.6)
track('+5V',[(43.7,6.6),(43.7,8.05)],.4); track('+5V',[(42.88,8.05),(44.36,8.05)],.4)
track('3V3_SENS',[(46.64,8.05),(48.12,8.05),(48.12,9.4),(52.9,9.4),(53.52,10.0),(53.52,14.25)],.3)
track('3V3_SENS',[(53.52,14.25),(52.16,14.25)],.3); track('3V3_SENS',[(53.21,10.9),(53.52,10.9)],.3)
track('3V3_SENS',[(53.52,14.25),(53.52,15.5),(53.1,15.92),(50.5,15.92),(50.5,14.41)],.25)
track('GND',[(49.84,13.25),(48.9,13.5)],.25); track('GND',[(49.84,13.75),(48.9,13.5)],.25); via('GND',48.9,13.5)
track('GND',[(51,14.41),(51.25,15.2)],.25); track('GND',[(51.5,14.41),(51.25,15.2)],.25); via('GND',51.25,15.2)
kz=pcbnew.ZONE(b); kz.SetIsRuleArea(True); kz.SetLayer(F); kz.SetDoNotAllowTracks(True); kz.SetDoNotAllowVias(True); kz.SetDoNotAllowZoneFills(True); kz.SetDoNotAllowPads(False); kz.SetDoNotAllowFootprints(False)
kz.SetZoneName('IMU_KEEPOUT'); ko=kz.Outline(); ko.NewOutline()
for p in rc(50.3,12.98,51.7,14.02): ko.Append(V(*p))
b.Add(kz); shapes.append(((0,),'#KO',rect_d(50.3,12.98,51.7,14.02),'zone'))
# vùng cấm quanh thạch anh
KO=(rect_d(43.95,19.9,49.4,26.7)<=0)
ADCKO=(rect_d(33.3,9.6,42,14.4)<=0)
USBKO=(rect_d(9.6,25.6,24.3,27.8)<=0)
edge=np.minimum(np.minimum(XX,W-XX),np.minimum(YY-Y0,Y0+H-YY))
corner=np.zeros(XX.shape,bool)
for cx,cy in((3,Y0+3),(W-3,Y0+3),(3,Y0+H-3),(W-3,Y0+H-3)):
    q=((XX<3) if cx==3 else (XX>W-3))&((YY<cy) if cy==Y0+3 else (YY>cy)); corner|=q&(np.hypot(XX-cx,YY-cy)>3-.6)
HOLES=[(4,-4),(73,-4),(4,43),(73,43)]
def masks(net,w,vd=None,soft=None):
    vd=vd or (.6 if soft is None else .5)
    if soft is not None: soft_p=np.zeros((2,NX,NY),bool); soft_v=np.zeros((NX,NY),bool)
    blk=np.zeros((2,NX,NY),bool); vb=np.zeros((NX,NY),bool)
    for ls,n,d,k,w_,jb in shapes:
        if soft is not None and n!=net and jb is not None:
            c=.21 if (net in POWER or n in POWER) else .16
            for l in ls: soft_p[l][w_]|=d<c+w/2
            soft_v[w_]|=d<c+vd/2; continue
        if n==net:
            if k=='via' : vb[w_]|=d<.32   # lỗ-lỗ
            if k=='pad': vb[w_]|=d<.3 if len(ls)==1 else d<.4  # không đặt via trên pad
            continue
        c=.21 if (net in POWER or n in POWER or k in('npth','zone')) else .16
        for l in ls: blk[l][w_]|=d<c+w/2
        vb[w_]|=d<c+vd/2
    e=(edge<.4+w/2)|corner; blk|=e; vb|=(edge<.4+vd/2)|corner
    for hx,hy in HOLES: 
        h=np.hypot(XX-hx,YY-hy); blk|=h<3.3+w/2; vb|=h<3.3+vd/2
    if not net.startswith('USB') and net not in('CC1','CC2','GND'): blk[0]|=USBKO
    if net[:3] in('SPI','IMU') : blk[0]|=ADCKO
    if net not in('HSE_IN','HSE_OUT'): blk|=KO; vb|=KO
    return (blk,vb) if soft is None else (blk,vb,soft_p,soft_v)
D8=[(1,0,1),(-1,0,1),(0,1,1),(0,-1,1),(1,1,1.4143),(1,-1,1.4143),(-1,1,1.4143),(-1,-1,1.4143)]
import ctypes
_L=ctypes.CDLL(S+'gen/astar.so'); _L.astar.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*5+[ctypes.c_int]+[ctypes.c_void_p]*2+[ctypes.c_float]*2+[ctypes.c_void_p]
Z2=np.zeros((2,NX,NY),np.float32); Z1=np.zeros((NX,NY),np.float32); OUT=np.zeros(2*NX*NY,np.int32)
def astar(starts,goal,blk,vb,viac=12,maxc=1e9,pen=None,penv=None):
    gi=np.flatnonzero(goal.any((0,2))); gj=np.flatnonzero(goal.any((0,1)))
    if len(gi)==0: return None
    ii=np.arange(NX)[:,None]; jj=np.arange(NY)[None,:]
    a=np.maximum(np.maximum(gi[0]-ii,ii-gi[-1]),0); c_=np.maximum(np.maximum(gj[0]-jj,jj-gj[-1]),0)
    hh=(np.maximum(a,c_)+.4142*np.minimum(a,c_)).astype(np.float32,order='C'); hh=np.ascontiguousarray(hh)
    st=np.array([s_[0]*NX*NY+s_[1]*NY+s_[2] for s_ in starts],np.int32); g=lambda m:np.ascontiguousarray(m).ctypes.data
    B_,V_,G_=[np.ascontiguousarray(m.astype(np.uint8)) for m in(blk,vb,goal)]; P_=np.ascontiguousarray(Z2 if pen is None else pen,dtype=np.float32); PV_=np.ascontiguousarray(Z1 if penv is None else penv,dtype=np.float32)
    n=_L.astar(NX,NY,g(B_),g(V_),g(P_),g(PV_),g(st),len(st),g(G_),g(hh),viac,maxc,OUT.ctypes.data)
    return [(int(q)//(NX*NY),(int(q)%(NX*NY))//NY,int(q)%NY) for q in OUT[:n][::-1]] or None
def emit(net,p,w):
    pt=lambda s:(round(s[1]*G,3),round(s[2]*G+Y0,3)); i=0
    while i<len(p)-1:
        if p[i][0]!=p[i+1][0]: via(net,*pt(p[i])); i+=1; continue
        dv=(p[i+1][1]-p[i][1],p[i+1][2]-p[i][2]); j=i+1
        while j<len(p)-1 and p[j+1][0]==p[j][0] and (p[j+1][1]-p[j][1],p[j+1][2]-p[j][2])==dv: j+=1
        track(net,[pt(p[i]),pt(p[j])],w,F if p[i][0]==0 else B); i=j
def cells(x,y,ls): return [(l,int(round(x/G)),int(round((y-Y0)/G))) for l in ls]
def padpos(ref,num):
    k=1 if str(num).endswith('b') else 0; q=[p for p in fps[ref].Pads() if p.GetNumber()==str(num).rstrip('b')][k]; c=q.GetPosition(); return mm(c.x)-OX,mm(c.y)-OY
fails=[]
def connect(net,pads,w=.2,pre=0):
    """nối lần lượt từng pad vào cây đã có của net"""
    pads=[(r,str(p)) for r,p in pads]
    x,y=padpos(*pads[0]); root=cells(x,y,(0,1) if fps[pads[0][0]].Pads()[0].GetAttribute()==pcbnew.PAD_ATTRIB_PTH else (0,))
    tree=set(root)
    if pre:   # chỉ lấy phần đồng thật sự liền với pad đầu tiên
        S_=seeds(net); st_=[c for c in S_ if any(c[0]==r_[0] and abs(c[1]-r_[1])<=1 and abs(c[2]-r_[2])<=1 for r_ in root)]; tree|=set(st_)
        V_={(int(round((mm(t.GetPosition().x)-OX)/G)),int(round((mm(t.GetPosition().y)-OY-Y0)/G))) for t in b.GetTracks() if t.GetNetname().lstrip('/')==net and t.GetClass()=='PCB_VIA'}
        while st_:
            l,i_,j_=st_.pop()
            nb=[(l,i_+a_,j_+b_) for a_ in(-1,0,1) for b_ in(-1,0,1)]+([(1-l,i_,j_)] if (i_,j_) in V_ else [])
            for c in nb:
                if c in S_ and c not in tree: tree.add(c); st_.append(c)
    for r,p in pads[1:]:
        x,y=padpos(r,p); ls=(0,1) if fps[r].Pads()[0].GetAttribute()==pcbnew.PAD_ATTRIB_PTH else (0,)
        ok=None
        for ww in (w,.15):
            blk,vb=masks(net,ww); st=cells(x,y,ls)
            for s in st+list(root): blk[s]=False
            # cho phép ra khỏi pad của chính net
            goal=np.zeros_like(blk)
            for s in tree: goal[s]=True
            ok=astar(st,goal,blk,vb)
            if ok: break
        if not ok: fails.append((net,r,p)); print('FAIL',net,r,p,st,'free F/B near',[(~blk[l][st[0][1]-12:st[0][1]+13,st[0][2]-12:st[0][2]+13]).sum() for l in(0,1)],'vb',(~vb[st[0][1]-12:st[0][1]+13,st[0][2]-12:st[0][2]+13]).sum()); continue
        emit(net,ok,ww); a=ok[0]; track(net,[(x,y),(a[1]*G,(a[2]*G+Y0))],ww,F if a[0]==0 else B) if (abs(x-a[1]*G)+abs(y-(a[2]*G+Y0)))>1e-3 else 0
        e=ok[-1]
        if e in root:
            X,Y=padpos(*pads[0])
            if abs(X-e[1]*G)+abs(Y-(e[2]*G+Y0))>1e-3: track(net,[(e[1]*G,(e[2]*G+Y0)),(X,Y)],ww,F if e[0]==0 else B)
        tree|=set(ok)
done=0
def fan(ref,p):
    global done
    net=p.GetNetname().lstrip('/'); c=p.GetPosition(); x,y=mm(c.x)-OX,mm(c.y)-OY; w=.3
    blk,vb=masks(net,w); st=cells(x,y,(0,))[0]; blk[st]=False
    free=~vb&~blk[0]; goal=np.zeros_like(blk); goal[0]=free
    # đã có via cùng net gần đó thì dùng chung
    for ls,n,d,k,w_,jb in shapes:
        if n==net and k=='via': goal[0][w_]|=d<.05
    q=astar([st],goal,blk,np.ones_like(vb),maxc=45)
    if not q: fails.append((net,ref,p.GetNumber())); return
    emit(net,q,w); a=q[0]; track(net,[(x,y),(a[1]*G,(a[2]*G+Y0))],w)
    e=q[-1]
    if free[e[1],e[2]]: via(net,e[1]*G,(e[2]*G+Y0))
    done+=1
def esc(net,mcu,imu,s=None):
    track(net,mcu); via(net,*mcu[-1]); track(net,imu); via(net,*imu[-1])
    (a,c),(x,y)=mcu[-1],imu[-1]; track(net,[(a,c),(round(x-(c-y),3),c),(x,y)],.2,B)
def seeds(net):
    o=set()
    for t in b.GetTracks():
        if t.GetNetname().lstrip('/')!=net: continue
        if t.GetClass()=='PCB_VIA':
            q_=t.GetPosition(); o|={(l,int(round((mm(q_.x)-OX)/G)),int(round((mm(q_.y)-OY-Y0)/G))) for l in(0,1)}; continue
        p,q=t.GetStart(),t.GetEnd(); l=0 if t.GetLayer()==F else 1; n=max(1,int(t.GetLength()/5e4))
        for k in range(n+1): o.add((l,int(round((mm(p.x+(q.x-p.x)*k/n)-OX)/G)),int(round((mm(p.y+(q.y-p.y)*k/n)-OY-Y0)/G))))
    return o
# lối thoát nhóm ADC trước (tụ lọc sát chân), rồi mới tới SPI
track('BATT_I',[(36,15.33),(36,16.4),(35.9,16.5)]); via('BATT_I',35.9,16.5); track('BATT_I',[(35.9,16.5),(36.8,15.6),(36.8,12)],.2,B); via('BATT_I',36.8,12)
track('BATT_I',[(36.8,12),(36.41,11.61),(36.2,11.61)]); track('BATT_I',[(36,15.33),(36,14.5),(36.2,14.3),(36.2,13.68)])
esc('SPI1_MOSI',[(36.5,15.33),(36.5,17.25),(36.4,17.35)],[(50.5,12.59),(50.5,11.9),(49.9,11.3),(47.6,11.3)])
esc('SPI1_MISO',[(37,15.33),(37,18),(36.9,18.1)],[(49.84,12.75),(47.95,12.75)])
esc('SPI1_SCK',[(37.5,15.33),(37.5,18.65),(37.3,18.85)],[(51,12.59),(51,10.6)])
# ---- IMU 2
cx,cy=54,22; q=lambda *p:[(round(cx+x,3),round(cy+y,3)) for x,y in p]
track('3V3_SENS',q((1.2625,-.5),(1.7,-.5),(1.9,-.7),(3.02,-.7)),.25)
track('GND',q((1.2625,-1),(1.65,-1),(2.15,-1.5)),.2); via('GND',*q((2.15,-1.5))[0])
track('GND',q((1.2625,0),(1.9,0),(2.2,-.1)),.2); via('GND',*q((2.2,-.1))[0])
track('GND',q((1.2625,1),(1.2625,2.35)),.25); via('GND',*q((1.2625,2.35))[0])
kz=pcbnew.ZONE(b); kz.SetIsRuleArea(True); kz.SetLayer(F); kz.SetDoNotAllowTracks(True); kz.SetDoNotAllowVias(True); kz.SetDoNotAllowZoneFills(True); kz.SetDoNotAllowPads(False); kz.SetDoNotAllowFootprints(False)
kz.SetZoneName('IMU2_KEEPOUT'); ko=kz.Outline(); ko.NewOutline()
for p in rc(cx-.8,cy-1.5,cx+.8,cy+1.5): ko.Append(V(*p))
b.Add(kz); shapes.append(((0,),'#KO',rect_d(cx-.8,cy-1.5,cx+.8,cy+1.5),'zone'))
# ---- khí áp kế, la bàn
def keep(name,x0,y0,x1,y1):
    kz=pcbnew.ZONE(b); kz.SetIsRuleArea(True); kz.SetLayer(F); kz.SetDoNotAllowTracks(True); kz.SetDoNotAllowVias(True); kz.SetDoNotAllowZoneFills(True); kz.SetDoNotAllowPads(False); kz.SetDoNotAllowFootprints(False)
    kz.SetZoneName(name); ko=kz.Outline(); ko.NewOutline()
    for p in rc(x0,y0,x1,y1): ko.Append(V(*p))
    b.Add(kz); shapes.append(((0,),'#KO',rect_d(x0,y0,x1,y1),'zone'))
keep('MAG_KEEPOUT',49.5-.7,33-.7,49.5+.7,33+.7); keep('BARO_KEEPOUT',56-.35,33-.35,56+.35,33+.35)
track('Net-(U9-CAP)',[(49.75,31.725),(49.75,29.95)],.3)
track('GND',[(55.5,33.762),(55.5,34.35),(55.3,34.65)],.25); via('GND',55.3,34.65)
track('GND',[(49.25,31.725),(49.25,31.35),(48.9,31)],.25); via('GND',48.9,31)
connect('VBUS',[('C1',1),('U4',3)],.3); connect('PM_5V',[('R5',1),('U3',3)],.3)
connect('VBUS',[('C1',1),('R3',1)],.3)
# via VBUS của U2
blk,vb=masks('VBUS',.4)
sx_=cells(17.7,26.75,(0,1)); x,y=padpos('C1',1); g_=np.zeros_like(blk)
for s in cells(x,y,(0,)): g_[s]=True; blk[s]=False
p=astar(sx_,g_,blk,vb); print('U2 vbus',bool(p)); emit('VBUS',p,.4) if p else fails.append('U2')
if p: e=p[-1]; track('VBUS',[(e[1]*G,(e[2]*G+Y0)),(x,y)],.4)
# ---- nối GND và 3.3V xuống lớp trong
manual={('U1',n) for n in('10','19','26','49','74','99','11','27','50','75','100','6')}|{('U2','2'),('U5','2'),('C7','2'),('U6','2'),('U6','3'),('U6','6'),('U6','7'),('U3','2'),('U4','2'),('Y1','2'),('Y1','4'),('C23','2'),('C24','2'),('C8','1'),('C9','1'),('R10','1'),('L1','2')}
manual|={('U8',k) for k in '2467'}|{('U10','3'),('U9','11')}
# ---- mọi dây tín hiệu còn lại: đi, gỡ dây cản, đi lại cho tới khi hết xung đột
for a_ in((('J13',1),('C40',1),('U11',3)),(('J14',1),('C42',1),('U12',3))): connect('5V_PER',list(a_),.3,pre=1)
via('GND',21.0,21.0)
FIRST={'I2C4_SDA':[('U10',4),('U9',16),('R21',2),('U1',60)],'I2C4_SCL':[('U10',2),('U9',1),('R20',2),('U1',59)],'NRST':[('U1',14),('C25',1),('R13',2),('SW1',2),('SW1','2b')],'BOOT0':[('U1',94),('R14',1),('SW2',1),('SW2','1b')]}
JOBS={}   # mã -> (lưới, danh sách pad, rộng); fan: pad đơn, cần một via xuống lớp trong
for n in nets:
    if n in('GND','+3.3V') or n.startswith('unconnected') or n.startswith('Net-(U') or (n in POWER and n!='VBAT_ESC') or n[:3] in('HSE','VCA','USB','CC1','CC2','FB') or n=='+3.3VA': continue
    q_=[(r_,str(p_)) for r_,p_,_ in nets[n]]
    if len(q_)<2: continue
    q_.sort(key=lambda t:(t[0]!='U1',t[0][0] not in 'CR',t[0]))
    if n=='3V3_SENS': q_.sort(key=lambda t:(t[0]!='U7',math.dist(padpos(*t),padpos('U7',5))))
    JOBS[n]=(n,FIRST.get(n,q_),.25 if n=='3V3_SENS' else .15)
for r,f in fps.items():
    for k_,p in enumerate(f.Pads()):
        n=p.GetNetname().lstrip('/')
        if n in('GND','+3.3V') and p.GetAttribute()==pcbnew.PAD_ATTRIB_SMD and (r,p.GetNumber()) not in manual: JOBS['via:%s.%s.%d'%(r,p.GetNumber(),k_)]=(n,p,.3)
print('viec',len(JOBS)); hist=np.zeros((2,NX,NY),np.float32)
def rip(j_):
    for t in ITEMS.pop(j_,[]): b.Remove(t)
    shapes[:]=[q for q in shapes if q[5]!=j_]
MAN={n:seeds(n) for n in {v[0] for v in JOBS.values()} if n not in('GND','+3.3V')}   # đồng cố định của từng lưới
MVIA={n:{(int(round((mm(t.GetPosition().x)-OX)/G)),int(round((mm(t.GetPosition().y)-OY-Y0)/G))) for t in b.GetTracks() if t.GetClass()=='PCB_VIA' and t.GetNetname().lstrip('/')==n} for n in MAN}
def blob(net,st):
    S_=MAN[net]; o=set(st); q=[c for c in S_ if any(c[0]==a_[0] and abs(c[1]-a_[1])<=1 and abs(c[2]-a_[2])<=1 for a_ in st)]; o|=set(q)
    while q:
        l,i_,j_=q.pop()
        for c in [(l,i_+a_,j_+c_) for a_ in(-1,0,1) for c_ in(-1,0,1)]+([(1-l,i_,j_)] if (i_,j_) in MVIA[net] else []):
            if c in S_ and c not in o: o.add(c); q.append(c)
    return o
def hits(net,ok,w):
    h=set(); A_=np.array(ok); iv=np.zeros(len(ok),bool); ch=np.flatnonzero(A_[1:,0]!=A_[:-1,0]); iv[ch]=True; iv[ch+1]=True; lo,hi=A_[:,1:].min(0),A_[:,1:].max(0)
    for ls,n,d,k,w_,jb in shapes:
        if jb is None or (n==net and k!='via'): continue
        i0,j0=w_[0].start,w_[1].start
        if i0>hi[0] or j0>hi[1] or w_[0].stop<=lo[0] or w_[1].stop<=lo[1]: continue
        a_,c_=A_[:,1]-i0,A_[:,2]-j0; I=np.flatnonzero((a_>=0)&(c_>=0)&(a_<d.shape[0])&(c_<d.shape[1]))
        if not len(I): continue
        dd=d[a_[I],c_[I]]; c0=.21 if (net in POWER or n in POWER) else .16
        bad_=((np.isin(A_[I,0],ls))&(dd<c0+w/2))|(iv[I]&(dd<c0+.25)) if n!=net else iv[I]&(dd<.32)&(dd>=0)
        if bad_.any():
            h.add(jb)
            for q in A_[I[bad_]]: hist[q[0],max(0,q[1]-2):q[1]+3,max(0,q[2]-2):q[2]+3]+=.4
    return h
WS=(.15,.2,.25,.3); CNT={w:np.zeros((2,NX,NY),np.int16) for w in WS}; CV=np.zeros((NX,NY),np.int16); HARD={}; OWN={}
def count(j_,sg):   # cộng / trừ vùng cấm mềm của một việc
    if sg>0: OWN[j_]=[q for q in shapes if q[5]==j_]
    for ls,n,d,k,w_,jb in OWN.get(j_,[]):
        c=.21 if n in POWER else .16
        for w in WS:
            m=(d<c+w/2)
            for l in ls: CNT[w][l][w_]+=sg*m
        CV[w_]+=sg*(d<c+.25)
    if sg<0: OWN.pop(j_,None)
def fmask(net,w):
    if (net,w) not in HARD:
        keep_=shapes[:]; shapes[:]=[q for q in keep_ if q[5] is None]; HARD[net,w]=masks(net,w,soft=1)[:2]; shapes[:]=keep_
    blk,vb=HARD[net,w]; return blk.copy(),vb,CNT[w]>0,CV>0
def tail(net,x,y,c,w):
    if abs(x-c[1]*G)+abs(y-(c[2]*G+Y0))>1e-3: track(net,[(x,y),(c[1]*G,c[2]*G+Y0)],w,F if c[0]==0 else B)
lay=lambda r_:(0,1) if fps[r_].Pads()[0].GetAttribute()==pcbnew.PAD_ATTRIB_PTH else (0,)
def do(j_,PEN):
    """đi dây một việc; trả về tập việc bị đè, None nếu bế tắc"""
    net,pads,w0=JOBS[j_]; H_=set()
    if j_.startswith('via:'):
        c=pads.GetPosition(); x,y=mm(c.x)-OX,mm(c.y)-OY; st=cells(x,y,(0,))
        for w in(w0,.2):
            blk,vb,sp,sv=fmask(net,w); blk[st[0]]=False; goal=np.zeros_like(blk); goal[1]=~vb
            ok=astar(st,goal,blk,vb,viac=2,maxc=220,pen=sp*PEN+hist*sp,penv=sv*PEN*3)
            if ok: break
        if not ok: return None
        H_=hits(net,ok,w); emit(net,ok,w); tail(net,x,y,ok[0],w); return H_
    X,Y=padpos(*pads[0]); root=cells(X,Y,lay(pads[0][0])); tree=blob(net,root)
    for r_,p_ in pads[1:]:
        x,y=padpos(r_,p_); st=cells(x,y,lay(r_)); sb=blob(net,st)
        if sb&tree: tree|=sb; continue
        for w in(w0,.15):
            blk,vb,sp,sv=fmask(net,w)
            for s_ in sb|set(root): blk[s_]=False
            goal=np.zeros_like(blk)
            for s_ in tree: goal[s_]=True
            ok=astar(sorted(sb),goal,blk,vb,viac=VC,pen=sp*PEN+hist*sp,penv=sv*PEN*3)
            if ok: break
        if not ok: return None
        H_|=hits(net,ok,w); emit(net,ok,w)
        if ok[0] in st: tail(net,x,y,ok[0],w)
        if ok[-1] in root: tail(net,X,Y,ok[-1],w)
        tree|=set(ok)|sb
    return H_
def size(j_):
    if j_.startswith('via:'): return -1
    q=[padpos(*a_) for a_ in JOBS[j_][1]]; return max(abs(a_[0]-c_[0])+abs(a_[1]-c_[1]) for a_ in q for c_ in q)
PA_,PR_,PM_=[float(v) for v in os.environ.get('PEN','2.5,80,12').split(',')]; VC=float(os.environ.get('VC','12'))
Q_=sorted(JOBS,key=size); it=0; T0=time.time(); dead=[]; cnt={}
while Q_ and time.time()-T0<float(os.environ.get('TMAX','60')):
    n=Q_.pop(0); it+=1; count(n,-1); rip(n); JOB[0]=n; cnt[n]=cnt.get(n,0)+1; h_=do(n,min(PM_,PA_+it/PR_)); JOB[0]=None
    if h_ is None: rip(n); dead.append(n); print('BE TAC',n); continue
    count(n,1)
    for m_ in h_:
        count(m_,-1); rip(m_)
        if m_ not in Q_: Q_.append(m_)
if not Q_:   # đi lại từng dây khi các dây khác đứng yên: ngắn hơn, ít via hơn
    hist[:]=0; LEN=lambda:(round(sum(t.GetLength() for t in b.GetTracks())/1e6),sum(t.GetClass()=='PCB_VIA' for t in b.GetTracks())); a0=LEN(); VC=20
    for k_ in range(2):
        for n in sorted(JOBS,key=size,reverse=True):
            if n.startswith('via:'): continue
            old=[q for q in shapes if q[5]==n]; it_=ITEMS.get(n,[]); count(n,-1); ITEMS[n]=[]; shapes[:]=[q for q in shapes if q[5]!=n]
            JOB[0]=n; h_=do(n,400); JOB[0]=None
            if h_ is None or h_:   # không gọn hơn được: trả lại dây cũ
                rip(n); shapes.extend(old); ITEMS[n]=it_
            else:
                for t in it_: b.Remove(t)
            count(n,1)
    print('lam gon: mm, via',a0,'->',LEN())
import pickle; pickle.dump((hist,Q_,dead),open(os.environ.get('PCBOUT','/tmp/x')+'.hist','wb'))
print('vong',it,'con cho',len(Q_),Q_[:30],round(time.time()-T0),'s; hay bi go',sorted(((v,k) for k,v in cnt.items()),reverse=True)[:12]); fails+=dead+Q_
print('TRUOT',fails)
# ---- via khâu GND
blk,vb=masks('GND',.3); n=0
for x in np.arange(2,W-1,4.5):
    for y in np.arange(Y0+2,Y0+H-1,4.5):
        best=None
        for dx in np.arange(-1,1.01,.2):
            for dy in np.arange(-1,1.01,.2):
                i,j=int(round((x+dx)/G)),int(round((y+dy-Y0)/G))
                if 0<=i<NX and 0<=j<NY and not vb[i,j] and (best is None or abs(dx)+abs(dy)<best[0]): best=(abs(dx)+abs(dy),i*G,j*G+Y0)
        if best: via('GND',best[1],best[2]); n+=1
print('stitch',n)
Rb=[]
for cx,cy,a0 in((W-3,Y0+3,-90),(W-3,Y0+H-3,0),(3,Y0+H-3,90),(3,Y0+3,180)):
    for k in range(0,91,10): t=math.radians(a0+k); Rb.append((cx+2.6*math.cos(t),cy+2.6*math.sin(t)))
zone('GND',[F],Rb,name='GND_TOP'); zone('GND',[pcbnew.In1_Cu],Rb,name='GND_PLANE'); zone('+3.3V',[pcbnew.In2_Cu],Rb,name='3V3_PLANE'); zone('GND',[B],Rb,name='GND_BOT')
OUTF=os.environ.get('PCBOUT',P+'fc_core_h743.kicad_pcb')
import pickle; pickle.dump([(t.GetClass(),t.GetNetname(),t.GetLayer(),t.GetStart().x,t.GetStart().y,t.GetEnd().x,t.GetEnd().y,t.GetWidth() if t.GetClass()!='PCB_VIA' else t.GetWidth(F),t.GetDrillValue() if t.GetClass()=='PCB_VIA' else 0) for t in b.GetTracks()],open(OUTF+'.trk','wb'))
import silk; silk.run(b,fps,V)
pcbnew.SaveBoard(OUTF,b)

f=OUTF; t=open(f).read()
cu=lambda n,h:'(layer "%s" (type "copper") (thickness %s))'%(n,h)
di=lambda k,ty,h,e:'(layer "dielectric %d" (type "%s") (thickness %s) (material "FR4") (epsilon_r %s) (loss_tangent 0.02))'%(k,ty,h,e)
st='(stackup (layer "F.SilkS" (type "Top Silk Screen")) (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01)) '+cu('F.Cu',.035)+di(1,'prepreg',.2104,4.4)+cu('In1.Cu',.0152)+di(2,'core',1.065,4.6)+cu('In2.Cu',.0152)+di(3,'prepreg',.2104,4.4)+cu('B.Cu',.035)+' (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01)) (layer "B.SilkS" (type "Bottom Silk Screen")) (copper_finish "ENIG") (dielectric_constraints no))'
assert '(setup' in t and '(stackup' not in t
open(f,'w').write(t.replace('(setup','(setup '+st,1))
