# v0.5: sửa phần nguồn trên bo v0.4 đã đi dây. Không đụng dây khác.
import sys; SRC,DST=sys.argv[1:3]; S='/tmp/claude-1000/s/685193980933/scratchpad/'; sys.argv=['x',S+'new.net']; exec(open(S+'net.py').read())
import pcbnew,numpy as np,heapq,math
mm=1e6; V=lambda x,y:pcbnew.VECTOR2I(int(round((x+100)*mm)),int(round((y+60)*mm))); b=pcbnew.LoadBoard(SRC); F,B=pcbnew.F_Cu,pcbnew.B_Cu
raw=parse(open(S+'new.net').read()); C={g(c,'ref')[0][1]:c for c in g(g(raw,'components')[0],'comp')}; pn={(r,p):k for k,v in nets.items() for r,p,_ in v}
def net(n):
    q=b.FindNet(n)
    if q is None: q=pcbnew.NETINFO_ITEM(b,n); b.Add(q)
    return q
NEW={'R39':(8.3,6.95,90),'C47':(10.75,7.1,-90),'C48':(12.9,7.1,-90),'R37':(16.32,17.3,90),'R38':(15.8,23.2,0),'C46':(19.08,23.9,0)}
for t in list(b.GetTracks()):
    n=t.GetNetname(); s,e=t.GetStart(),t.GetEnd(); q=[round(v/mm-o,2) for v,o in((s.x,100),(s.y,60),(e.x,100),(e.y,60))]
    if n=='GND' and t.GetClass()=='PCB_VIA' and q[:2]==[10.2,7.5]: b.Delete(t)                       # nhường chỗ cho C47
    elif n=='VBUS' and t.GetClass()!='PCB_VIA' and t.GetLayer()==F and min(q[0],q[2])>=15.3 and max(q[0],q[2])>17 and max(q[1],q[3])<19.3: b.Delete(t)   # USB tới CE của U4: bỏ
def fields(f,c):
    f.SetValue(g(c,'value')[0][1]); f.SetPath(pcbnew.KIID_PATH('/'+g(c,'tstamps')[0][1])); f.SetSheetname('Root'); f.SetSheetfile('fc_core_h743.kicad_sch')
    for ff in g((g(c,'fields') or [[]])[0],'field'):
        nm=ff[1][1]
        if nm in('Datasheet','Description') or(nm=='LCSC' and len(ff)>2): f.SetField(nm,ff[2] if len(ff)>2 else ''); f.GetField(nm).SetVisible(False)
have={f.GetReference() for f in b.GetFootprints()}; assert set(C)-have==set(NEW),set(C)-have
for r,(x,y,a) in NEW.items():
    l,n=g(C[r],'footprint')[0][1].split(':'); f=pcbnew.FootprintLoad('/usr/share/kicad/footprints/'+l+'.pretty',n); f.SetFPID(pcbnew.LIB_ID(l,n)); f.SetReference(r); fields(f,C[r]); b.Add(f); f.SetPosition(V(x,y)); f.SetOrientationDegrees(a); f.Value().SetVisible(False)
fps={f.GetReference():f for f in b.GetFootprints()}
for r,c in C.items():
    fields(fps[r],c)
    for p in fps[r].Pads():
        k=pn.get((r,p.GetNumber()))
        if k and p.GetNetname()!=k: print('doi luoi',r,p.GetNumber(),p.GetNetname(),'->',k); p.SetNet(net(k))
P=lambda r,n:next((p.GetPosition().x/mm-100,p.GetPosition().y/mm-60) for p in fps[r].Pads() if p.GetNumber()==n)
def seg(n,pts,w,l=F):
    for a,c in zip(pts,pts[1:]):
        if math.dist(a,c)<1e-3: continue
        t=pcbnew.PCB_TRACK(b); t.SetStart(V(*a)); t.SetEnd(V(*c)); t.SetWidth(int(w*mm)); t.SetLayer(l); t.SetNet(net(n)); b.Add(t)
def via(n,x,y,d=.5): v=pcbnew.PCB_VIA(b); v.SetPosition(V(x,y)); v.SetWidth(int(d*mm)); v.SetDrill(int(.3*mm)); v.SetNet(net(n)); b.Add(v)
def items(skip):
    o=[]   # (lớp hoặc None=mọi lớp, x0,y0,x1,y1, nửa bề rộng) ; pad = hình chữ nhật
    for t in b.GetTracks():
        if t.GetNetname()==skip: continue
        s,e=t.GetStart(),t.GetEnd(); v=t.GetClass()=='PCB_VIA'; o.append((None if v else t.GetLayer(),s.x/mm-100,s.y/mm-60,e.x/mm-100,e.y/mm-60,(t.GetWidth(F) if v else t.GetWidth())/2/mm,v))
    p_=[(p,p.GetBoundingBox()) for f in fps.values() for p in f.Pads() if p.GetNetname()!=skip]
    return o,[(None if p.GetDrillSize().x else F,q.GetLeft()/mm-100,q.GetTop()/mm-60,q.GetRight()/mm-100,q.GetBottom()/mm-60) for p,q in p_]
def dist(X,Y,x0,y0,x1,y1):
    dx,dy=x1-x0,y1-y0; L=dx*dx+dy*dy; t=np.clip(((X-x0)*dx+(Y-y0)*dy)/L,0,1) if L else 0; return np.hypot(X-x0-t*dx,Y-y0-t*dy)
def clear(n,win,h=.05):
    x0,y0,x1,y1=win; X,Y=np.meshgrid(np.arange(x0,x1+h/2,h),np.arange(y0,y1+h/2,h)); D=np.full((2,)+X.shape,9.); DH=np.full(X.shape,9.); o,pd=items(n)
    for l,a,c,d,e,r,v in o:
        if max(a,d)<x0-2 or min(a,d)>x1+2 or max(c,e)<y0-2 or min(c,e)>y1+2: continue
        q=dist(X,Y,a,c,d,e)-r
        for k,L in enumerate((F,B)):
            if l in(None,L): D[k]=np.minimum(D[k],q)
    for t in b.GetTracks():
        if t.GetClass()=='PCB_VIA': q=t.GetPosition(); DH=np.minimum(DH,np.hypot(X-q.x/mm+100,Y-q.y/mm+60)-.3)
    for l,a,c,d,e in pd:
        if d<x0-2 or a>x1+2 or e<y0-2 or c>y1+2: continue
        q=np.hypot(np.maximum(np.maximum(a-X,X-d),0),np.maximum(np.maximum(c-Y,Y-e),0))
        for k,L in enumerate((F,B)):
            if l in(None,L): D[k]=np.minimum(D[k],q)
        DH=np.minimum(DH,q-.05 if l is None else 9)
    return X,Y,D,DH
def route(n,A,Bp,w,win,cl=.16,h=.05,vd=.5):
    X,Y,D,DH=clear(n,win,h); ok=D>=w/2+cl; vk=(D.min(0)>=vd/2+cl)&(DH>=.25); ny,nx=X.shape; ij=lambda p:(int(round((p[1]-win[1])/h)),int(round((p[0]-win[0])/h)))
    pc=np.zeros_like(X)                      # tránh đặt via trên pad của chính lưới
    for f in fps.values():
        for p in f.Pads(): q=p.GetBoundingBox(); vk&=~((X>q.GetLeft()/mm-100-.3)&(X<q.GetRight()/mm-100+.3)&(Y>q.GetTop()/mm-60-.3)&(Y<q.GetBottom()/mm-60+.3))
    s=(0,)+ij(A); e=(0,)+ij(Bp); G={s:0}; pr={}; Q=[(0,s)]; ok[0][s[1:]]=ok[0][e[1:]]=True
    H=lambda c:math.hypot(c[1]-e[1],c[2]-e[2])
    while Q:
        _,c=heapq.heappop(Q)
        if c==e: break
        l,y,x=c; g0=G[c]; N=[]
        for dy in(-1,0,1):
            for dx in(-1,0,1):
                yy,xx=y+dy,x+dx
                if (dy or dx) and 0<=yy<ny and 0<=xx<nx and ok[l,yy,xx]:
                    k=math.hypot(dy,dx); q=pr.get(c); 
                    if q and q[0]==l and (y-q[1],x-q[2])!=(dy,dx): k+=.6
                    N.append(((l,yy,xx),k))
        if vk[y,x]: N.append(((1-l,y,x),25))
        for m,k in N:
            if g0+k<G.get(m,1e9): G[m]=g0+k; pr[m]=c; heapq.heappush(Q,(g0+k+H(m),m))
    assert e in pr,('khong tim duoc duong',n,A,Bp)
    pth=[e]
    while pth[-1]!=s: pth.append(pr[pth[-1]])
    pth.reverse(); xy=lambda c:(win[0]+c[2]*h,win[1]+c[1]*h); run=[A]; l=0; L=0
    for i in range(1,len(pth)):
        a,c=pth[i-1],pth[i]
        if a[0]!=c[0]: run.append(xy(a)); seg(n,run,w,(F,B)[l]); via(n,*xy(a)); l=c[0]; run=[xy(a)]
        elif i+1==len(pth) or (pth[i+1][1]-c[1],pth[i+1][2]-c[2])!=(c[1]-a[1],c[2]-a[2]): run.append(xy(c))
    run.append(Bp); seg(n,run,w,(F,B)[l]); print('noi',n,'%.1f mm'%(G[e]*h),'via',sum(a[0]!=c[0] for a,c in zip(pth,pth[1:])))
# hãm vọt áp POWER: đường ngắn, rộng 1 mm
x,y=P('R39','1'); seg('/PM_5V',[(x,y),(x,9.3)],1.0); a,c,d=P('R39','2'),P('C47','1'),P('C48','1'); seg('/SNUB_PM',[a,(c[0],a[1])],1.0); seg('/SNUB_PM',[(c[0],a[1]),c],1.0); seg('/SNUB_PM',[c,d],1.0)
# hãm vọt áp USB
r=lambda q,w,win,A,Bp:route(q,A,Bp,w,win)
nm=[k for k,v in nets.items() if {('R38','2'),('C46','1')}<= {(a_,p_) for a_,p_,_ in v}][0]
q=P('C46','1'); seg(nm,[P('R38','2'),(q[0]-.3,P('R38','2')[1]),q],.6)
x,y=P('R38','1'); seg('VBUS',[(x,y),(x,21.8)],.5)
# OR_ST: CE của U4 -> R37 -> ST của U3
x,y=P('U4','3'); q=P('R37','2') if pn['R37','2'].endswith('OR_ST') else P('R37','1'); o=pn['U4','3']; v=P('R37','1') if q==P('R37','2') else P('R37','2'); print('R37: OR_ST',q,'VBUS',v)
route(o,(x,y),q,.15,(14,9,21,21)); route(o,q,P('U3','5'),.15,(14,9,22,22)); seg('VBUS',[v,(v[0],18.6)],.3)
# via GND: cạnh tụ mới và cạnh via đổi lớp của dây nhanh
def gnd_near(x,y,rmax,k=1,w=None,rmin=0):
    X,Y,D,DH=clear('GND',(x-rmax,y-rmax,x+rmax,y+rmax)); R=np.hypot(X-x,Y-y); ok=(D.min(0)>=.25+.17)&(DH>=.25)&(R<=rmax)&(R>=rmin)
    for f in fps.values():
        for p in f.Pads(): q=p.GetBoundingBox(); ok&=~((X>q.GetLeft()/mm-100-.3)&(X<q.GetRight()/mm-100+.3)&(Y>q.GetTop()/mm-60-.3)&(Y<q.GetBottom()/mm-60+.3))
    n=0
    while n<k and ok.any():
        R2=np.where(ok,R,99); i=np.unravel_index(R2.argmin(),R2.shape); p=(float(X[i]),float(Y[i])); via('GND',*p); w and seg('GND',[(x,y),p],w); ok&=np.hypot(X-p[0],Y-p[1])>=.6; n+=1
    return n
print('via GND canh tu moi:',[gnd_near(*P(c,'2'),1.9,2,.4) for c in('C47','C48','C46')])
gv=lambda:np.array([(t.GetPosition().x/mm-100,t.GetPosition().y/mm-60) for t in b.GetTracks() if t.GetClass()=='PCB_VIA' and t.GetNetname()=='GND'])
import re; n=0
for t in [t for t in b.GetTracks() if t.GetClass()=='PCB_VIA' and re.match('/(SPI1|SD_)',t.GetNetname())]:
    q=(t.GetPosition().x/mm-100,t.GetPosition().y/mm-60)
    if np.hypot(*(gv()-q).T).min()>1.3: n+=gnd_near(*q,1.3)
print('via GND them canh day nhanh:',n)
for z in b.Zones(): z.UnFill()
pcbnew.ZONE_FILLER(b).Fill(b.Zones()); pcbnew.SaveBoard(DST,b)
