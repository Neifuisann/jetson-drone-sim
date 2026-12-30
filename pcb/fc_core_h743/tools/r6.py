# bộ đi dây bổ sung: nối các đảo đồng còn rời của từng lưới, gỡ đúng đoạn cản rồi đi lại
import ctypes,re,os
_L=ctypes.CDLL(S+'gen/astar.so'); _L.astar.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*5+[ctypes.c_int]+[ctypes.c_void_p]*2+[ctypes.c_float]*2+[ctypes.c_void_p]
G=.1; X0,Y0,W,H=0.,-8.,77.,55.; NX,NY=int(W/G)+1,int(H/G)+1; WT=.15; VD=.5
XX,YY=np.meshgrid(X0+np.arange(NX)*G,Y0+np.arange(NY)*G,indexing='ij'); OUT=np.zeros(2*NX*NY,np.int32)
PW={'VBUS','/VBUS_CONN','/PM_5V','+5V','/SW','/5V_PER','/5V_F','/SNUB_PM'}; PLANE={'GND','+3.3V'}
HARDN=PW|PLANE|{'+3.3VA','/HSE_IN','/HSE_OUT','/VCAP1','/VCAP2','/FB','/USB_DP','/USB_DM','/USB_CONN_DP','/USB_CONN_DM','/CC1','/CC2','Net-(U9-CAP)','Net-(C46-Pad1)','/OR_ST'}
def win(x0,y0,x1,y1,m): return (slice(max(0,int((x0-m-X0)/G)),min(NX,int((x1+m-X0)/G)+2)),slice(max(0,int((y0-m-Y0)/G)),min(NY,int((y1+m-Y0)/G)+2)))
def dseg(w,x0,y0,x1,y1): 
    X,Y=XX[w],YY[w]; dx,dy=x1-x0,y1-y0; L=dx*dx+dy*dy; t=np.clip(((X-x0)*dx+(Y-y0)*dy)/L,0,1) if L else 0; return np.hypot(X-x0-t*dx,Y-y0-t*dy)
def shape(t):        # -> (lớp, lưới, cửa sổ, khoảng cách tới mép)
    a,c=xy(t.GetStart()),xy(t.GetEnd()); r=(t.GetWidth(F) if isv(t) else t.GetWidth())/2/mm; w=win(min(a[0],c[0]),min(a[1],c[1]),max(a[0],c[0]),max(a[1],c[1]),1.+r); return ((0,1) if isv(t) else ((0,) if t.GetLayer()==F else (1,)),t.GetNetname(),w,dseg(w,*a,*c)-r)
clr=lambda n:.21 if n in PW else .16
hb=np.zeros((2,NX,NY),bool); hv=np.zeros((NX,NY),bool); lock={}       # vật cứng theo lưới: lưu danh sách để loại chính lưới
PADS=[]
for p in pads:
    q=p.GetBoundingBox(); x0,y0=xy(q.GetPosition()); x1,y1=xy(q.GetEnd()); w=win(x0,y0,x1,y1,1.); d=np.hypot(np.maximum(np.maximum(x0-XX[w],XX[w]-x1),0),np.maximum(np.maximum(y0-YY[w],YY[w]-y1),0)); th=p.GetDrillSize().x>0
    PADS.append(((0,1) if th else (0,),p.GetNetname() or '#',w,d,p.GetAttribute()==pcbnew.PAD_ATTRIB_NPTH))
from matplotlib.path import Path
ZN=[]
for z in b.Zones():
    ko=z.GetIsRuleArea()
    if not ko and z.GetAssignedPriority()==0: continue
    o=z.Outline().Outline(0); pts=[xy(o.CPoint(i)) for i in range(o.PointCount())]; a=np.array(pts); w=win(*a.min(0),*a.max(0),1.); d=np.full(XX[w].shape,9.)
    for u,v in zip(pts,pts[1:]+pts[:1]): d=np.minimum(d,dseg(w,*u,*v))
    d[Path(pts).contains_points(np.c_[XX[w].ravel(),YY[w].ravel()]).reshape(d.shape)]=0; ZN.append(((0,),'#KO' if ko else z.GetNetname(),w,d,False))
base=np.zeros((2,NX,NY),bool); bv=np.zeros((NX,NY),bool); edge=np.minimum(np.minimum(XX,W-XX),np.minimum(YY-Y0,Y0+H-YY)); cor=np.zeros((NX,NY),bool)
for cx,cy in((3,Y0+3),(W-3,Y0+3),(3,Y0+H-3),(W-3,Y0+H-3)): cor|=((XX<3) if cx==3 else (XX>W-3))&((YY<cy) if cy==Y0+3 else (YY>cy))&(np.hypot(XX-cx,YY-cy)>2.4)
base|=(edge<.5)|cor; bv|=(edge<.65)|cor
for hx,hy in((4,-4),(73,-4),(4,43),(73,43)): h=np.hypot(XX-hx,YY-hy); base|=h<3.4; bv|=h<3.6
RE=lambda x0,y0,x1,y1:(XX>=x0)&(XX<=x1)&(YY>=y0)&(YY<=y1)
KO=RE(43.95,19.9,49.4,26.7); base|=KO; bv|=KO; base[0]|=RE(9.6,25.6,24.3,27.8); bv|=RE(9.6,25.6,24.3,27.8)
IT={}       # id -> (track, lớp, lưới, cửa sổ, d, mềm?)
nid=[0]; SM=np.zeros((2,NX,NY),np.int16); SV=np.zeros((NX,NY),np.int16); cnt={}
gtr=[t for t in b.GetTracks() if t.GetNetname()=='GND' and not isv(t)]
def stitch(t): 
    q=t.GetPosition(); return t.GetNetname()=='GND' and isv(t) and not any(k.HitTest(q,int(.05*mm)) for k in gtr) and not any(p.HitTest(q) for p in pads if p.GetNetname()=='GND')
def put(t,soft=None):
    l,n,w,d=shape(t); s=(n not in HARDN or stitch(t)) if soft is None else soft; nid[0]+=1; IT[nid[0]]=(t,l,n,w,d,s)
    c=clr(n)
    for k in l: cnt.setdefault((n,s),[np.zeros((2,NX,NY),np.int16),np.zeros((NX,NY),np.int16)])[0][k][w]+=d<c+WT/2
    cnt.setdefault((n,s),[np.zeros((2,NX,NY),np.int16),np.zeros((NX,NY),np.int16)])[1][w]+=d<c+VD/2
    return nid[0]
def drop(i):
    t,l,n,w,d,s=IT.pop(i); c=clr(n)
    for k in l: cnt[n,s][0][k][w]-=d<c+WT/2
    cnt[n,s][1][w]-=d<c+VD/2; b.Delete(t)
for t in list(b.GetTracks()): put(t)
PC={}
def hard(net):
    blk=base.copy(); vb=bv.copy()
    for l,n,w,d,np_ in PADS+ZN:
        c=.25 if np_ else (.16 if n!='#KO' else .03) if n not in PW and net not in PW else .21
        if n==net and n!='#':
            if (l,n,w,d,np_) and len(l)==1 and d.min()==0 and not any(z[3] is d for z in ZN): vb[w]|=d<.32
            continue
        for k in l: blk[k][w]|=d<c+WT/2
        vb[w]|=d<c+VD/2
    for (n,s),(m,v) in cnt.items():
        if n!=net and not s: blk|=m>0; vb|=v>0
    for i,(t,l,n,w,d,s) in IT.items():
        if n==net and isv(t): vb[w]|=d<.31
    if net[1:4] in('SPI','IMU'): blk[0]|=RE(33.3,9.6,42,14.4)
    return blk,vb
def cellsof(x0,y0,x1,y1,l):
    n=max(1,int(math.hypot(x1-x0,y1-y0)/.05)); return {(l,int(round((x0+(x1-x0)*k/n-X0)/G)),int(round((y0+(y1-y0)*k/n-Y0)/G))) for k in range(n+1)}
def islands(net):        # đảo đồng: pad + dây + via, kề nhau khi đầu mút nằm trong vật kia
    A=[]                  # (lớp set, x0,y0,x1,y1, bán kính, kind, obj)
    for p in pads:
        if p.GetNetname()==net: q=xy(p.GetPosition()); A.append(({0,1} if p.GetDrillSize().x else {0},*q,*q,0,'pad',p))
    for i,(t,l,n,w,d,s) in IT.items():
        if n==net: A.append((set(l),*xy(t.GetStart()),*xy(t.GetEnd()),(t.GetWidth(F) if isv(t) else t.GetWidth())/2/mm,'t',(i,t)))
    n=len(A); par=list(range(n))
    def fd(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    def pd(px,py,a):
        if a[6]=='pad': q=a[7].GetBoundingBox(); u,v=xy(q.GetPosition()); r,s=xy(q.GetEnd()); return max(u-px,px-r,v-py,py-s,0)
        x0,y0,x1,y1=a[1:5]; dx,dy=x1-x0,y1-y0; L=dx*dx+dy*dy; t=min(1,max(0,((px-x0)*dx+(py-y0)*dy)/L)) if L else 0; return max(0,math.hypot(px-x0-t*dx,py-y0-t*dy)-a[5])
    for i in range(n):
        for j in range(n):
            if i!=j and A[i][0]&A[j][0] and (pd(A[i][1],A[i][2],A[j])<.02 or pd(A[i][3],A[i][4],A[j])<.02): par[fd(i)]=fd(j)
    g={}
    for i in range(n): g.setdefault(fd(i),[]).append(A[i])
    return list(g.values())
def cells(isl):
    o=set()
    for l,x0,y0,x1,y1,r,k,_ in isl:
        for q in l: o|=cellsof(x0,y0,x1,y1,q)
    return o
def snap(isl,c):          # điểm thật trên đảo gần ô c nhất
    X,Y=X0+c[1]*G,Y0+c[2]*G; bst=(9,None)
    for l,x0,y0,x1,y1,r,k,_ in isl:
        if c[0] not in l: continue
        dx,dy=x1-x0,y1-y0; L=dx*dx+dy*dy; t=min(1,max(0,((X-x0)*dx+(Y-y0)*dy)/L)) if L else 0; q=(x0+t*dx,y0+t*dy); bst=min(bst,(math.hypot(X-q[0],Y-q[1]),q))
    return bst[1]
def astar(st,goal,blk,vb,pen,penv,viac):
    gi=np.flatnonzero(goal.any((0,2))); gj=np.flatnonzero(goal.any((0,1))); ii=np.arange(NX)[:,None]; jj=np.arange(NY)[None,:]; a=np.maximum(np.maximum(gi[0]-ii,ii-gi[-1]),0); c=np.maximum(np.maximum(gj[0]-jj,jj-gj[-1]),0)
    ar=[np.ascontiguousarray(m,dtype=t) for m,t in((blk,np.uint8),(vb,np.uint8),(pen,np.float32),(penv,np.float32),([q[0]*NX*NY+q[1]*NY+q[2] for q in st],np.int32),(goal,np.uint8),(np.maximum(a,c)+.4142*np.minimum(a,c),np.float32))]
    p=[m.ctypes.data for m in ar]; n=_L.astar(NX,NY,p[0],p[1],p[2],p[3],p[4],len(st),p[5],p[6],viac,1e9,OUT.ctypes.data); return [(int(q)//(NX*NY),int(q)%(NX*NY)//NY,int(q)%NY) for q in OUT[:n][::-1]]
hist=np.zeros((2,NX,NY),np.float32)
def new(kind,*a): 
    n0=set(id(t) for t in ()) ; seg(*a) if kind=='s' else via(*a)
def addseg(n,a,c,l):
    if math.dist(a,c)<.004: return
    t=pcbnew.PCB_TRACK(b); t.SetStart(V(*a)); t.SetEnd(V(*c)); t.SetWidth(int(WT*mm)); t.SetLayer((F,B)[l]); t.SetNet(net(n)); b.Add(t); put(t,True)
def addvia(n,x,y,soft=True): v=pcbnew.PCB_VIA(b); v.SetPosition(V(x,y)); v.SetWidth(int(VD*mm)); v.SetDrill(int(.3*mm)); v.SetNet(net(n)); b.Add(v); put(v,soft)
def do(n,PEN,strict=False):
    """nối hai đảo của lưới n; trả về các lưới bị gỡ đoạn, None nếu bế tắc, False nếu đã liền"""
    I=islands(n)
    I=[i for i in I if any(a[6]=='pad' for a in i)] if len(I)>1 else I
    if len(I)<2: return False
    I.sort(key=len); src=I[0]; oth=[a for i in I[1:] for a in i]; blk,vb=hard(n); st=cells(src); go=cells(oth)
    sm=np.zeros((2,NX,NY),np.float32); sv=np.zeros((NX,NY),np.float32)
    for (m,s),(q,v) in cnt.items():
        if s and m!=n: sm+=q>0; sv+=v>0
    if strict: blk|=sm>0; vb=vb|(sv>0)
    for c in st|go: blk[c]=False
    goal=np.zeros_like(blk)
    for c in go: goal[c]=True
    p=astar(sorted(st),goal,blk,vb,np.minimum(sm,2)*PEN+hist*(sm>0),np.minimum(sv,2)*PEN*2,14)
    if not p: return None
    PT=lambda c:(round(X0+c[1]*G,3),round(Y0+c[2]*G,3)); A=np.array(p); hit=set(); iv=np.zeros(len(p),bool); ch=np.flatnonzero(A[1:,0]!=A[:-1,0]); iv[ch]=True; iv[ch+1]=True
    for i,(t,l,m,w,d,s) in IT.items():
        if m==n or not s: continue
        a,c=A[:,1]-w[0].start,A[:,2]-w[1].start; k=np.flatnonzero((a>=0)&(c>=0)&(a<d.shape[0])&(c<d.shape[1]))
        if not len(k): continue
        q=d[a[k],c[k]]; bad=(np.isin(A[k,0],l)&(q<clr(m)+WT/2))|(iv[k]&(q<clr(m)+VD/2))
        if bad.any():
            hit.add(i)
            for u in A[k[bad]]: hist[u[0],max(0,u[1]-2):u[1]+3,max(0,u[2]-2):u[2]+3]+=HI_
    nn_={IT[i][2] for i in hit}
    for i in hit: drop(i)
    a,z=snap(src,p[0]),snap(oth,p[-1]); addseg(n,a,PT(p[0]),p[0][0]); i=0
    while i<len(p)-1:
        if p[i][0]!=p[i+1][0]: addvia(n,*PT(p[i])); i+=1; continue
        dv=(p[i+1][1]-p[i][1],p[i+1][2]-p[i][2]); j=i+1
        while j<len(p)-1 and p[j+1][0]==p[j][0] and (p[j+1][1]-p[j][1],p[j+1][2]-p[j][2])==dv: j+=1
        addseg(n,PT(p[i]),PT(p[j]),p[i][0]); i=j
    addseg(n,PT(p[-1]),z,p[-1][0]); return nn_-PLANE
nis=lambda n:len([i for i in islands(n) if any(a[6]=='pad' for a in i)])
def prune(n):             # bỏ các đầu dây cụt
    k=0
    while True:
        it=[(i,v) for i,v in IT.items() if v[2]==n and v[5]]; al=[v for v in IT.values() if v[2]==n]; kill=[]
        for i,(t,l,_,w,d,s) in it:
            ends=[t.GetPosition()] if isv(t) else [t.GetStart(),t.GetEnd()]; touch=lambda e,ls:sum(1 for v in al if v[0].m_Uuid.AsString()!=t.m_Uuid.AsString() and set(v[1])&ls and v[0].HitTest(e,1000))+sum(1 for p in pads if p.GetNetname()==n and p.HitTest(e) and (0 in ls or p.GetDrillSize().x))
            if isv(t): bad=sum(1 for q in(0,1) if touch(ends[0],{q})-0>0)<2
            else: bad=any(touch(e,set(l))==0 for e in ends)
            if bad: kill.append(i)
        if not kill: return k
        c0=nis(n); k0=k
        for i in kill:
            v=IT.pop(i); c=nis(n); IT[i]=v
            if c<=c0: drop(i); k+=1
        if k==k0: return k
# ---------- GND / 3,3 V cho linh kiện mới
def fan(r,num,rmax=2.2,w=.3):
    k=0
    for p in fps[r].Pads():
        if p.GetNumber()!=num: continue
        x,y=xy(p.GetPosition()); n=p.GetNetname(); blk,vb=hard(n)
        for (m,s),(q,v) in cnt.items():
            if m!=n: blk|=q>0; vb|=v>0
        R=np.hypot(XX-x,YY-y); ok=~vb&~blk[0]&(R<rmax); goal=np.zeros_like(blk); goal[0]=ok; c=(0,int(round((x-X0)/G)),int(round((y-Y0)/G))); blk[c]=False; blk[1]=True
        if not ok.any(): print('KHONG CO CHO VIA',r,num,n); continue
        q=astar([c],goal,blk,np.ones_like(vb),np.zeros_like(hist),np.zeros((NX,NY)),14)
        if not q: print('KHONG RA DUOC',r,num,n); continue
        e=(X0+q[-1][1]*G,Y0+q[-1][2]*G); pt=[(x,y)]+[(X0+u[1]*G,Y0+u[2]*G) for u in q]; i0=len(list(b.GetTracks()))
        for a,z in zip(pt,pt[1:]):
            if math.dist(a,z)>.004: t=pcbnew.PCB_TRACK(b); t.SetStart(V(*a)); t.SetEnd(V(*z)); t.SetWidth(int(w*mm) if min(p.GetSize().x,p.GetSize().y)>.3*mm else int(.2*mm)); t.SetLayer(F); t.SetNet(net(n)); b.Add(t); put(t,False)
        addvia(n,*e,False); k+=1
    return k
def lockseg(n,pts,w):
    for a,c in zip(pts,pts[1:]): t=pcbnew.PCB_TRACK(b); t.SetStart(V(*a)); t.SetEnd(V(*c)); t.SetWidth(int(w*mm)); t.SetLayer(F); t.SetNet(net(n)); b.Add(t); put(t,False)
def clearvia(x,y,n):      # gỡ dây mềm cản một via cố định
    for i,(t,l,m,w,d,s) in list(IT.items()):
        if not s or m==n: continue
        a,c=int(round((x-X0)/G))-w[0].start,int(round((y-Y0)/G))-w[1].start
        if 0<=a<d.shape[0] and 0<=c<d.shape[1] and d[a,c]<clr(m)+VD/2: drop(i)
def sweep(o):            # o: danh sách (lớp, lưới, cửa sổ, d)
    k=0
    for i,(t,l,n,w,d,s) in list(IT.items()):
        if not s: continue
        for L_,m,u,e in o:
            if m==n or not set(L_)&set(l): continue
            a0,a1=max(w[0].start,u[0].start),min(w[0].stop,u[0].stop); c0,c1=max(w[1].start,u[1].start),min(w[1].stop,u[1].stop)
            if a0>=a1 or c0>=c1: continue
            if (d[a0-w[0].start:a1-w[0].start,c0-w[1].start:c1-w[1].start]+e[a0-u[0].start:a1-u[0].start,c0-u[1].start:c1-u[1].start]).min()<max(clr(n),clr(m))+.03: drop(i); k+=1; break
    return k
newp=[id(p) for r in NEW for p in fps[r].Pads()]
sweep([q[:4] for p,q in zip(pads,PADS) if p.GetParentFootprint().GetReference() in NEW]); HARD0=set(IT)
TP=[r for r in NEW if C[r] and g(C[r],'value')[0][1]=='TPD4F003']
for r in TP:
    if r=='U14': lockseg('GND',[(44.7,3.1),(46.4,3.2)],.3); lockseg('GND',[(44.7,3.1),(43.4,3.1),(42.9,3.6)],.3); continue
    x,y=xy(fps[r].GetPosition()); a=NEW[r][2]%180; dx,dy=((1.05,0) if a==90 else (0,1.05)); m=0
    for s in(-1,1):
        for e in(1.05,1.15,1.3,1.5,1.8,2.1):
            q=(round(x+s*dx/1.05*e,3),round(y+s*dy/1.05*e,3)); blk,vb=hard('GND')
            if not vb[int(round((q[0]-X0)/G)),int(round((q[1]-Y0)/G))]: clearvia(*q,'GND'); lockseg('GND',[(x,y),q],.3); addvia('GND',*q,False); m+=1; break
    while m<2 and fan(r,'9',2.6,.3): m+=1
    if m<2: print('via GND',r,m)
q=P('C49','1'); lockseg('+5V',[q,(q[0],7.1)],.4)
for r,k in(('C49','2'),('D6','3'),('D7','3'),('D8','2'),('RN1','5'),('RN1','8'),('RN2','8'),('C39','2')): fan(r,k)
for r in('RN1','RN2'):
    q=[P(r,k) for k in ('5678' if r=='RN1' else '678')]; lockseg('+3.3V',q,.25)
print('go vi cham day co dinh',sweep([(v[1],v[2],v[3],v[4]) for i,v in IT.items() if i not in HARD0 and not v[5]]))
LN=[n for n in nets if n not in HARDN and not n.startswith('unconnected')]
for n in LN:
    if re.search('CAN|_CS$|NRST|SD_|3V3_SENS|LED|BATT|ESC2_I|VBUS_SENSE',n): prune(n)
pr=lambda n:(0 if n.endswith('_J') or n in('/PM_CURRENT','/PM_VOLTAGE','/ESC1_CUR','/ESC2_CUR') else 1,)
Q_=sorted([n for n in LN if len([i for i in islands(n) if any(a[6]=='pad' for a in i)])>1],key=lambda n:(pr(n),n)); print('luoi can noi',len(Q_),Q_)
PA_,PR_,PM_,HI_=[float(v) for v in os.environ.get('PEN','6,12,30,.5').split(',')]; T0=time.time(); it=0; dead=[]
while Q_ and time.time()-T0<float(os.environ.get('TMAX','50')):
    n=Q_.pop(0); it+=1; h=do(n,min(PM_,PA_+it/PR_))
    if h is None: dead.append(n); print('BE TAC',n); continue
    if h is False: continue
    Q_.append(n) if n not in Q_ else 0
    for m in h:
        if m not in Q_: Q_.append(m)
print('vong',it,'con',len(Q_),Q_[:12],'be tac',dead,round(time.time()-T0),'s')
for n in LN: prune(n)
nsoft=lambda n:[i for i,v in IT.items() if v[2]==n and v[5]]
cost=lambda ii:sum(2.5 if isv(IT[i][0]) else IT[i][0].GetLength()/mm for i in ii)
def tidy(n):              # đi lại cả lưới khi các lưới khác đứng yên; giữ nếu ngắn hơn
    ii=nsoft(n); c0=cost(ii); sv=[(isv(IT[i][0]),xy(IT[i][0].GetStart()),xy(IT[i][0].GetEnd()),IT[i][0].GetLayer(),IT[i][0].GetWidth(F) if isv(IT[i][0]) else IT[i][0].GetWidth()) for i in ii]
    for i in ii: drop(i)
    ok=False
    for _ in range(12):
        h=do(n,0,True)
        if h is False: ok=True; break
        if h is None: break
    if ok and cost(nsoft(n))<c0-.3: return c0-cost(nsoft(n))
    for i in nsoft(n): drop(i)
    for v,a,c,l,w in sv:
        if v: t=pcbnew.PCB_VIA(b); t.SetPosition(V(*a)); t.SetWidth(w); t.SetDrill(int(.3*mm))
        else: t=pcbnew.PCB_TRACK(b); t.SetStart(V(*a)); t.SetEnd(V(*c)); t.SetWidth(w); t.SetLayer(l)
        t.SetNet(net(n)); b.Add(t); put(t,True)
    return 0
if not Q_:
    T1=time.time(); hist[:]=0; o=sorted([n for n in LN if nsoft(n)],key=lambda n:-cost(nsoft(n))); c0=sum(cost(nsoft(n)) for n in LN); k=0
    for n in o*2:
        if time.time()-T1>float(os.environ.get('TT','14')): break
        tidy(n); k+=1
    print('lam gon %d luoi: %.0f -> %.0f'%(k,c0,sum(cost(nsoft(n)) for n in LN)))
def last(n):              # mẩu dây thừa: bỏ mẩu 0,01 mm, dây cụt, via mồ côi, đảo không có chân
    for i in [i for i,v in IT.items() if v[2]==n and not isv(v[0]) and v[0].GetLength()<.02*mm]: drop(i)
    zs=[z for z in b.Zones() if z.GetNetname()==n and z.GetLayer()==F and z.GetAssignedPriority()>0]; k=0; orp=set()
    if n not in PLANE:
        for I in islands(n):
            if not any(a[6]=='pad' for a in I):
                for a in I:
                    if a[7][0] in IT and not any(z.Outline().Contains(V(a[1],a[2])) for z in zs): drop(a[7][0]); k+=1
    while True:
        al=[(i,v) for i,v in IT.items() if v[2]==n]; bad=[]
        for i,v in al:
            if isv(v[0]): continue
            for e in(v[0].GetStart(),v[0].GetEnd()):
                if not(any(j!=i and set(u[1])&set(v[1]) and u[0].HitTest(e,1000) for j,u in al) or any(p.GetNetname()==n and p.HitTest(e) and(0 in v[1] or p.GetDrillSize().x) for p in pads) or any(z.Outline().Contains(e) for z in zs)): bad.append(i); break
        c0=nis(n) if n not in PLANE else 0; d=0
        for i in bad:
            v=IT.pop(i); c=nis(n) if n not in PLANE else 0; IT[i]=v
            if c<=c0: orp|={j for j,u in al if j in IT and isv(u[0]) and any(u[0].HitTest(e,1000) for e in(v[0].GetStart(),v[0].GetEnd()))}; drop(i); k+=1; d+=1
        if not d: break
    for j in orp:
        if j in IT and not any(i!=j and v[2]==n and IT[j][0].HitTest(e,1000) for i,v in IT.items() for e in(v[0].GetStart(),v[0].GetEnd())) and not any(p.GetNetname()==n and p.HitTest(IT[j][0].GetPosition()) for p in pads): drop(j); k+=1
    return k
print('mau thua',{n:k for n in LN+['+3.3V'] for k in [last(n)] if k})
print('luoi ho:',[n for n in LN if nis(n)>1],'via',sum(isv(t) for t in b.GetTracks()))
# via khâu GND: bù chỗ đã gỡ
ng=0
blk,vb=hard('GND')
for (m,s),(q,v) in cnt.items():
    if m!='GND': vb|=v>0
gv=[xy(t.GetPosition()) for t in b.GetTracks() if isv(t) and t.GetNetname()=='GND']; g0=np.array(gv)
for x in np.arange(2,W-1,3.0):
    for y in np.arange(Y0+2,Y0+H-1,3.0):
        if np.hypot(*(np.array(gv)-(x,y)).T).min()<2.4: continue
        R=np.where(vb,99,np.hypot(XX-x,YY-y)); i=np.unravel_index(R.argmin(),R.shape)
        if R[i]<1.2: q=(X0+i[0]*G,Y0+i[1]*G); via('GND',*q); gv.append(q); ng+=1
print('via khau them',ng)
for z in b.Zones(): z.UnFill()
pcbnew.ZONE_FILLER(b).Fill(b.Zones()); pcbnew.SaveBoard(DST,b)
