# Sắp tên linh kiện mặt trên: một cỡ, một hướng, tối ưu cả bo cùng lúc (quy hoạch nguyên)
import pcbnew,numpy as np,math,sys,time,json
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
SRC,DST=sys.argv[1:3]; TW=float(sys.argv[3]) if len(sys.argv)>3 else .7; TH=.8; ST=.12
b=pcbnew.LoadBoard(SRC); mm=1e6; F=pcbnew.F_SilkS; X0,Y0,X1,Y1=0,-8,77,47
bx=lambda i:(i.GetLeft()/mm-100,i.GetTop()/mm-60,i.GetRight()/mm-100,i.GetBottom()/mm-60); fps={f.GetReference():f for f in b.GetFootprints()}
R=[r for r in fps if r[0] not in 'HJ' and r[:2]!='SW']
def poly(g,l=F): q=pcbnew.SHAPE_POLY_SET(); g.TransformShapeToPolygon(q,l,0,5000,pcbnew.ERROR_INSIDE); return bx(q.BBox())
# vật cản cứng: pad, thân linh kiện, nét lụa sẵn có
hard=[]; body={}
for r,f in fps.items():
    fab=[bx(g.GetBoundingBox()) for g in f.GraphicalItems() if g.GetLayer()==pcbnew.F_Fab and g.GetClass()=='PCB_SHAPE']; pads=[bx(p.GetBoundingBox()) for p in f.Pads()]
    a=fab+pads if r[0]!='J' else fab; a=a or pads
    if not a: continue
    B=(min(q[0] for q in a),min(q[1] for q in a),max(q[2] for q in a),max(q[3] for q in a)); body[r]=B
    fb=fab or pads; hard.append((r,'than',(min(q[0] for q in fb),min(q[1] for q in fb),max(q[2] for q in fb),max(q[3] for q in fb)),.6 if r=='J15' else .05))
    for p in pads: hard.append((r,'pad',p,.015 if r=='RN2' else .04 if r in('D3','D4','D5') else .08))
    for g in f.GraphicalItems():
        if g.GetLayer()==F: hard.append((r,'net',poly(g),.15 if r[0]!='D' else .1))
for g in b.GetDrawings():
    if g.GetLayer()==F: hard.append((None,'hinh',bx(g.GetBoundingBox()),.16))
HB=np.array([(q[0]-m,q[1]-m,q[2]+m,q[3]+m) for _,_,q,m in hard])
vias=np.array([(t.GetPosition().x/mm-100,t.GetPosition().y/mm-60) for t in b.GetTracks() if t.GetClass()=='PCB_VIA'])
BR=[r for r in body if r[0]!='H']; BB=np.array([body[r] for r in BR])
def gap(q,A): dx=np.maximum(np.maximum(A[:,0]-q[2],q[0]-A[:,2]),0); dy=np.maximum(np.maximum(A[:,1]-q[3],q[1]-A[:,3]),0); return np.hypot(dx,dy)
SIZ={}; HEP={'R24':.92,'R25':.92,'C40':.92}      # cột chật cạnh U18: bóp ngang 8 %
def prep(r):
    t=fps[r].Reference(); t.SetLayer(F); t.SetVisible(True); t.SetKeepUpright(False); t.SetTextSize(pcbnew.VECTOR2I(int(TW*HEP.get(r,1)*mm),int(TH*mm))); t.SetTextThickness(int(ST*mm)); t.SetTextAngleDegrees(0); t.SetHorizJustify(0); t.SetVertJustify(0); t.SetPosition(pcbnew.VECTOR2I(100*10**6,60*10**6)); SIZ[r]=poly(t); return t
def cost(r,q,k,e,s,skip=(),soft=1.):
    if r in('D3','D4','D5') and (k!='T' or abs(s)>.31): return None      # tên đèn: ngay trên đèn
    if q[0]<X0+.5 or q[1]<Y0+.5 or q[2]>X1-.5 or q[3]>Y1-.5: return None
    if ((HB[:,0]<q[2])&(HB[:,2]>q[0])&(HB[:,1]<q[3])&(HB[:,3]>q[1])).any(): return None
    g=gap(q,BB); own=g[IX[r]]; g[IX[r]]=99
    for o in skip: g[IX[o]]=99
    oth=g.min(); v=((vias[:,0]>q[0]-.12)&(vias[:,0]<q[2]+.12)&(vias[:,1]>q[1]-.12)&(vias[:,1]<q[3]+.12)).sum()
    return 1.2*e+.85*abs(s)*soft+(0 if own<.13 and oth>own+.1 else 8*max(0,own-oth+.06))+{'R':0,'L':.03,'T':.06,'B':.1}[k]+.6*v,own,oth
IX={r:i for i,r in enumerate(BR)}; G=lambda r:(SIZ[r][2]-SIZ[r][0],SIZ[r][3]-SIZ[r][1])
def spot(r,k,e,s):
    w,h=G(r); c=body[r]; cx,cy=(c[0]+c[2])/2,(c[1]+c[3])/2
    x,y={'R':(c[2]+e+w/2,cy+s),'L':(c[0]-e-w/2,cy+s),'T':(cx+s,c[1]-e-h/2),'B':(cx+s,c[3]+e+h/2)}[k]; return x,y,(x-w/2,y-h/2,x+w/2,y+h/2)
def cands(r):
    if r=='U1':      # góc trống giữa hai hàng chân, sát góc trên trái của chip
        w,h=G(r); o=[]
        for x in np.arange(24.6,25.8,.05):
            for y in np.arange(14.8,15.9,.05):
                q=(x-w/2,y-h/2,x+w/2,y+h/2)
                if ((HB[:,0]<q[2]+.05)&(HB[:,2]>q[0]-.05)&(HB[:,1]<q[3]+.05)&(HB[:,3]>q[1]-.05))[NU1].any(): continue
                v=((vias[:,0]>q[0]-.12)&(vias[:,0]<q[2]+.12)&(vias[:,1]>q[1]-.12)&(vias[:,1]<q[3]+.12)).sum(); o.append((abs(x-25.2)+abs(y-15.4)+v,{r:(x,y,q,0,1)}))
        o.sort(key=lambda t:t[0]); return o[:40]
    w,h=G(r); c=body[r]; o=[]
    for k in 'RLTB':
        L=(c[3]-c[1])/2+h/2+.3 if k in 'RL' else (c[2]-c[0])/2+w/2+.3
        for e in np.r_[.05,.085,np.arange(.12,2.4,.12)]:
            for s in np.arange(-math.floor(L/.15)*.15,L,.15):
                x,y,q=spot(r,k,e,s); z=cost(r,q,k,e,s)
                if z: o.append((z[0],{r:(x,y,q,z[1],z[2])}))
    o.sort(key=lambda t:t[0]); return o[:120]
# hàng/cột các linh kiện cùng cỡ đứng sát nhau
def clusters():
    dim={r:(round(body[r][2]-body[r][0],1),round(body[r][3]-body[r][1],1)) for r in R}; cc={r:((body[r][0]+body[r][2])/2,(body[r][1]+body[r][3])/2) for r in R}; out=[]
    for ax in(0,1):     # 0: hàng ngang, 1: cột dọc
        for lim in(1.6,2.6,4.2):
            seen=set()
            for r in sorted(R,key=lambda r:cc[r][ax]):
                if r in seen: continue
                g=[r]; 
                while 1:
                    n=[q for q in R if q not in g and dim[q]==dim[r] and abs(cc[q][1-ax]-cc[g[-1]][1-ax])<.25 and 0<cc[q][ax]-cc[g[-1]][ax]<lim]
                    if not n: break
                    g.append(min(n,key=lambda q:cc[q][ax]))
                seen|=set(g)
                if len(g)>1 and (ax,g) not in out: out.append((ax,g))
    return out,cc
def joint():
    CL,cc=clusters(); o=[]
    for ax,g in CL:
        full=g; subs=[g[i:j] for i in range(len(g)) for j in range(i+2,len(g)+1)]
        for m in subs:
            L=[]
            for k in 'RLTB':
                for e in np.r_[.05,.085,np.arange(.12,1.5,.12)]:
                    for s in np.arange(-.6,.61,.15):
                        S={}; t=0; ok=1
                        for r in m:
                            x,y,q=spot(r,k,e,s); z=cost(r,q,k,e,s,m)
                            if not z: ok=0; break
                            S[r]=(x,y,q,z[1],z[2]); t+=z[0]
                        if ok: 
                            Q_=[S[r][2] for r in m]; ok=all(a[2]+.2<=b_[0] or a[3]+.13<=b_[1] for a,b_ in zip(Q_,Q_[1:]))
                        if ok: L.append((t-.9*(len(m)-1)-(1.2 if m==full else 0),S))
                if ax==0 and k in 'TB':       # hàng quá sát: dàn chữ đều trên một dòng, giữ thứ tự
                    W=[G(r)[0] for r in m]; T=sum(W)+.3*(len(m)-1); mid=(cc[m[0]][0]+cc[m[-1]][0])/2; h=G(m[0])[1]
                    yb=min(body[r][1] for r in m) if k=='T' else max(body[r][3] for r in m)
                    for e in np.r_[.05,.085,np.arange(.12,1.5,.12)]:
                        for s in np.arange(-1.5,1.51,.15):
                            x=mid-T/2+s; S={}; t=0; ok=1; y=yb-e-h/2 if k=='T' else yb+e+h/2
                            for r,w in zip(m,W):
                                q=(x,y-h/2,x+w,y+h/2); z=cost(r,q,k,e,x+w/2-cc[r][0],m,.45)
                                if not z or abs(x+w/2-cc[r][0])>1.9: ok=0; break
                                S[r]=(x+w/2,y,q,z[1],z[2]); t+=z[0]; x+=w+.3
                            if ok: L.append((t-.75*(len(m)-1)-(1.2 if m==full else 0),S))
            L.sort(key=lambda t:t[0]); o+=L[:60]
    return o
t0=time.time(); NU1=np.ones(len(hard),bool)
for r in R: prep(r)
V=[c for r in R for c in cands(r)]; none=[r for r in R if not any(r in c[1] for c in V)]; nj=len(V); V+=joint(); n=len(V)
QR=[(i,r,p[2]) for i,(c,S) in enumerate(V) for r,p in S.items()]; Q=np.array([q for _,_,q in QR]); m=.075; ro=[];co=[];k=0
for a,r in enumerate(R):
    for i,rr,_ in QR:
        if rr==r: ro.append(k); co.append(i)
    ro.append(k); co.append(n+a); k+=1
eq=k; seen=set()
for i,(vi,r,q) in enumerate(QR):
    z=np.nonzero((Q[:,0]<q[2]+2*m)&(Q[:,2]>q[0]-2*m)&(Q[:,1]<q[3]+m)&(Q[:,3]>q[1]-m))[0]; GG={}
    for j in z:
        if QR[j][1]!=r and QR[j][0]!=vi: GG.setdefault(QR[j][1],set()).add(QR[j][0])
    for g in GG.values():
        key=(vi,frozenset(g))
        if key in seen: continue
        seen.add(key); ro.append(k); co.append(vi)
        for j in g: ro.append(k); co.append(j)
        k+=1
A=coo_matrix((np.ones(len(ro)),(ro,co)),shape=(k,n+len(R))).tocsr(); lo=np.r_[np.ones(eq),np.full(k-eq,-np.inf)]
s=milp(np.r_[[c for c,_ in V],np.full(len(R),12.)],constraints=LinearConstraint(A,lo,np.ones(k)),integrality=np.ones(n+len(R)),bounds=Bounds(0,1),options=dict(time_limit=70,mip_rel_gap=.01))
print('ứng viên',nj,'+ nhóm',n-nj,'ràng buộc',k,'%.0f s'%(time.time()-t0),s.message[:60]); miss=[r for a,r in enumerate(R) if s.x is None or s.x[n+a]>.5]; far=[]; grp=[]
for i in range(n):
    if s.x[i]>.5:
        if len(V[i][1])>1: grp.append('/'.join(V[i][1]))
        for r,(x,y,q,own,oth) in V[i][1].items():
            z=SIZ[r]; fps[r].Reference().SetPosition(pcbnew.VECTOR2I(int((100+x-(z[0]+z[2])/2)*mm),int((60+y-(z[1]+z[3])/2)*mm)))
            if own>.75 or own>oth+.05: far.append((r,round(own,2),round(oth,2)))
print('nhóm thẳng hàng',grp)
for r in miss: t=fps[r].Reference(); t.SetLayer(pcbnew.F_Fab); c=body[r]; t.SetPosition(pcbnew.VECTOR2I(int((100+(c[0]+c[2])/2)*mm),int((60+(c[1]+c[3])/2)*mm)))
print('có tên',len(R)-len(miss),'/',len(R),'| không có chỗ',len(miss),miss,'| không ứng viên nào',none); print('xa hoặc gần linh kiện khác hơn',len(far),far); [fps[r].Reference().Move(pcbnew.VECTOR2I(0,18000)) for r in('D3','D4','D5') if r not in miss]; b.Save(DST)      # đứng giữa khe RN2 và đèn
