# dựng lại mạch từ Gerber + khoan, so với netlist của sơ đồ
import re,cv2,numpy as np,pcbnew,collections,sys,math
from concurrent.futures import ThreadPoolExecutor as TP
import dump
K=100; X0,Y0=-1.0,-1.0; W,H=int(36*K),int(37*K); Z=__import__('os').environ['GER']+'/esc_1ch-'; SH=6; Q=K*(1<<SH)
P=lambda x,y:(int(round((x-X0)*Q)),int(round((36.0-y)*Q)))          # hàng 0 = y -50
MAC={}
def ras(f):
    t=open(Z+f).read(); im=np.zeros((H,W),np.uint8); ap={}; cur=None; x=y=0.; col=255; reg=False; pts=[]; un=set(); cnt=0; pend=[]
    def fill(p): cv2.fillPoly(im,[np.array([P(*q) for q in p],np.int32)],col,cv2.LINE_8,SH)
    def line(a,b,w): 
        n=max(1,int(round(w*K))); cv2.line(im,P(*a),P(*b),col,n,cv2.LINE_8,SH)
    def circ(c,r): cv2.circle(im,P(*c),int(round(r*Q)),col,-1,cv2.LINE_8,SH)
    for m in re.finditer(r'%([^%]*)%|([^*%]+)\*',t):
        e,c=m[1],m[2]
        if e:
            a=re.match(r'\s*AMFreePoly(\d+)',e)
            if a: MAC['FreePoly'+a[1]]=[float(v) for v in re.search(r'4,1,(\d+),([^$]*)',t[m.start():t.index('%',m.start()+1)].replace('\n',''))[2].split(',') if v.strip()]
            a=re.match(r'\s*ADD(\d+)([^,*]+),?([^*]*)',e)
            if a: ap[a[1]]=(a[2],[float(v) for v in a[3].split('X') if v])
            if e.startswith('LPD'): col=255
            if e.startswith('LPC'): col=0
            continue
        c=c.strip()
        if c.startswith('G04'): continue
        if c=='G36': reg=True; pts=[]; continue
        if c=='G37':
            if len(pts)>2: fill(pts)
            reg=False; pts=[]; continue
        if c in('G02','G03'): un.add(c)
        a=re.fullmatch(r'D(\d\d+)',c)
        if a: cur=ap[a[1]]; continue
        a=re.search(r'(?:X(-?\d+))?(?:Y(-?\d+))?(I-?\d+)?(J-?\d+)?D0([123])$',c)
        if not a: continue
        nx=int(a[1])/1e6 if a[1] else x; ny=int(a[2])/1e6 if a[2] else y
        if reg:
            if a[5]=='2':
                if len(pts)>2: fill(pts)
                pts=[]
            pts.append((nx,ny))
        elif a[5]=='1':
            if cur[0]!='C': un.add('line '+cur[0])
            line((x,y),(nx,ny),cur[1][0])
        elif a[5]=='3':
            n,v=cur; cnt+=1
            if n=='C': circ((nx,ny),v[0]/2)
            elif n=='R': fill([(nx+i*v[0]/2,ny+j*v[1]/2) for i,j in((-1,-1),(1,-1),(1,1),(-1,1))])
            elif n=='O':
                w,h=v[:2]; r=min(w,h)/2; dx,dy=w/2-r,h/2-r; line((nx-dx,ny-dy),(nx+dx,ny+dy),2*r)
            elif n=='RoundRect':
                q=[(nx+v[i],ny+v[i+1]) for i in(1,3,5,7)]; fill(q)
                for i in range(4): line(q[i],q[(i+1)%4],2*v[0])
            elif n in MAC:
                g=MAC[n]; th=math.radians(v[0] if v else 0); fill([(nx+x_*math.cos(th)-y_*math.sin(th),ny+x_*math.sin(th)+y_*math.cos(th)) for x_,y_ in zip(g[::2],g[1::2])])
            else: un.add(n)
        x,y=nx,ny
    return im,cnt,un
L=['F_Cu.gtl','In1_Cu.g1','In2_Cu.g2','B_Cu.gbl','F_Mask.gts','B_Mask.gbs','Edge_Cuts.gm1']
with TP(4) as ex: R=dict(zip(L,ex.map(ras,L)))
for l in L: print(l,'lóe',R[l][1],'phủ %.1f%%'%(R[l][0].mean()/2.55),'chưa hiểu',R[l][2] or '-')
cu=[R[l][0] for l in L[:4]]
d=open(Z+'PTH.drl').read(); T={a:float(b) for a,b in re.findall(r'^T(\d+)C([\d.]+)',d,re.M)}; holes=[]; cur=None
for ln in d.splitlines():
    a=re.fullmatch(r'T(\d+)',ln)
    if a: cur=T.get(a[1])
    a=re.fullmatch(r'X([-\d.]+)Y([-\d.]+)(?:G85X([-\d.]+)Y([-\d.]+))?',ln)
    if a: holes.append((float(a[1]),float(a[2]),float(a[3] or a[1]),float(a[4] or a[2]),cur))
lab=[]; off=0; n0=[]
for im in cu: n,l=cv2.connectedComponents(im,connectivity=4); l=l.astype(np.int32); l[l>0]+=off; off+=n; lab.append(l); n0.append(n-1)
print('lỗ mạ',len(holes),'cụm đồng mỗi lớp',n0)
par=list(range(off+1))
def fd(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
ring=[]
for x1,y1,x2,y2,dm in holes:       # thành lỗ mạ nối các lớp: xét vành đồng quanh mép lỗ
    s=set(); mm=None
    for k,l in enumerate(lab):
        w=[]
        for i in range(32):
            th=i*math.pi/16; r=dm/2+.03; px,py=P((x1+x2)/2 if x1==x2 and y1==y2 else (x1 if math.cos(th)*(x1-x2)>0 else x2),y1); 
            cx,cy=(x1,y1) if (math.cos(th)*(x1-x2)+math.sin(th)*(y1-y2))>=0 else (x2,y2); a,b=P(cx+r*math.cos(th),cy+r*math.sin(th)); w.append(l[b>>SH,a>>SH])
        c=collections.Counter(w); s|={q for q in c if q}
        if k in(0,3) and (0 in c or len(c)>1): ring.append((x1,y1,L[k],dict(c)))
    s=[fd(q) for q in s]
    for q in s[1:]: par[fd(q)]=fd(s[0])
print('lỗ thiếu vành ở lớp ngoài:',ring[:5],len(ring))
b=pcbnew.LoadBoard(__import__('os').environ['PCB']); mm=1e6; N=collections.defaultdict(set); C=collections.defaultdict(set); miss=[]; np_=0
for f in b.GetFootprints():
    r=f.GetReference()
    for p in f.Pads():
        if not p.GetNumber() or p.GetAttribute()==pcbnew.PAD_ATTRIB_NPTH: continue
        q=p.GetPosition(); a,c=P(q.x/mm-100,95-q.y/mm); lay=[i for i,x in enumerate((pcbnew.F_Cu,pcbnew.In1_Cu,pcbnew.In2_Cu,pcbnew.B_Cu)) if p.IsOnLayer(x)]
        net=dump.D.get(r,{}).get(p.GetNumber(),(0,None))[1]
        if net is None: miss.append((r,p.GetNumber())); continue
        for i in lay[:1]:
            v=lab[i][c>>SH,a>>SH]
            if not v and p.GetDrillSizeX():      # tâm pad rỗng: lấy vành
                sx=p.GetSize().x/2-6e4; an=p.GetOrientation().AsRadians(); a2,c2=P((q.x+sx*math.cos(an))/mm-100,95-(q.y-sx*math.sin(an))/mm); v=lab[i][c2>>SH,a2>>SH]
            if not v: miss.append((r,p.GetNumber(),'không có đồng')); continue
            np_+=1; N[net].add(fd(v)); C[fd(v)].add(net)
sch={x[1] for r in dump.D for x in dump.D[r].values()}
print('chân so',np_,'| net sơ đồ',len(sch),'net thấy trên Gerber',len(N),'| chân lạ/thiếu',miss)
print('HỞ MẠCH',[(n,len(v)) for n,v in N.items() if len(v)>1]); print('CHẬP',[v for v in C.values() if len(v)>1])
roots={fd(i) for l in lab for i in np.unique(l) if i}; print('cụm đồng mồ côi',len(roots-set(C)))
# khe hở thật giữa hai net trên từng lớp
lut=np.array([fd(i) for i in range(off+1)],np.int32)
def gap(k):
    l=lut[lab[k]]; l[lab[k]==0]=0; best=(9,)
    for w in range(1,31):        # nở dần từng 0,01 mm, tìm chỗ hai net chạm nhau
        g=l.astype(np.float32); ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*w+1,2*w+1)); mx=cv2.dilate(g,ker); g[l==0]=1e9; mn=cv2.erode(g,ker); z=(l==0)&(mn<1e8)&(mx!=mn)
        if z.any(): ys,xs=np.nonzero(z); return L[k],round(2*w/K,2),[(round(X0+xs[i]/K,2),round(ys[i]/K-1,2)) for i in range(0,len(xs),max(1,len(xs)//4))][:4]
with TP(4) as ex:
    for g in ex.map(gap,range(4)): print('khe hở nhỏ nhất (±0,02):',g)
