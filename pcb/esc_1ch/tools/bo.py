"""Dựng bo: đặt linh kiện, mảng đồng, via công suất, gọi day.cpp đi dây tín hiệu, đổ đồng.  python3 bo.py <thư mục tạm có file day>"""
import sys,os,subprocess,concurrent.futures as cf,pcbnew as pcb
import mach; from sodo import parts,uid,H,NAME
from mach import W,L,Y,VX,GX,FX,G,V,B as BUS,P as VG
WK=sys.argv[1]; OUT=H+'/../'+NAME+'.kicad_pcb'; F,BB,I1,I2=pcb.F_Cu,pcb.B_Cu,pcb.In1_Cu,pcb.In2_Cu; um=pcb.FromMM; mm=pcb.ToMM; OX,OY=100,60; LAY=[F,BB,I2]
Pt=lambda x,y:pcb.VECTOR2I(um(OX+x),um(OY+y)); PT=parts(); b=pcb.BOARD(); b.SetCopperLayerCount(4); b.GetDesignSettings().SetAuxOrigin(Pt(0,L and W)); b.GetDesignSettings().SetBoardThickness(um(1.6))
for l,n in((I1,'In1.Cu'),(I2,'In2.Cu')): b.SetLayerName(l,n)
nets={};fps={}
def net(n):
    if n not in nets: nets[n]=pcb.NETINFO_ITEM(b,n); b.Add(nets[n])
    return nets[n]
for r,p in PT.items():
    l,n=p.fp.split(':'); f=pcb.FootprintLoad(H+'/../libs/esc.pretty' if l=='esc' else f'/usr/share/kicad/footprints/{l}.pretty',n); assert f,p.fp
    f.SetFPID(pcb.LIB_ID(l,n)); f.SetReference(r); f.SetValue(p.name); f.Reference().SetVisible(False); f.Value().SetVisible(False); f.SetPath(pcb.KIID_PATH('/'+uid(r))); f.SetSheetname('Root'); f.SetSheetfile(NAME+'.kicad_sch')
    for k,v in(('LCSC',p.lcsc),('Ban_han','ESC (mặt trên)' if p.side=='F' else 'Chia nguồn (mặt dưới)')): f.SetField(k,v); [g.SetVisible(False) for g in f.GetFields() if g.GetName()==k]
    x,y,a=p.pos; b.Add(f); f.SetPosition(Pt(x,y))
    if p.side=='B': f.Flip(Pt(x,y),pcb.FLIP_DIRECTION_LEFT_RIGHT); f.Rotate(Pt(x,y),pcb.EDA_ANGLE(a,pcb.DEGREES_T))
    else: f.SetOrientationDegrees(a)
    assert {q.GetNumber() for q in f.Pads() if q.GetNumber()}==set(p.pins),(p,[q.GetNumber() for q in f.Pads()])
    for q in f.Pads():
        k=q.GetNumber()
        if not k: continue
        n=p.pins[k]; q.SetNet(net('/'+n if n else 'unconnected-(%s-%s-Pad%s)'%(r,p.names[k],k)))
        if r[0]=='Q' or p.fp.startswith('esc:Pad') and q.GetSizeX()>2e6 or '1206' in p.fp or '3920' in p.fp or 'SMB' in p.fp: q.SetLocalZoneConnection(pcb.ZONE_CONNECTION_FULL)
    fps[r]=f
N=lambda n:nets['/'+n]
# viền bo, góc bo 2 mm
r=2.; import math
def edge(s,*q):
    e=pcb.PCB_SHAPE(b,s); e.SetLayer(pcb.Edge_Cuts); e.SetWidth(um(.1)); (e.SetArcGeometry(*[Pt(*k) for k in q]) if len(q)==3 else (e.SetStart(Pt(*q[0])),e.SetEnd(Pt(*q[1])))); b.Add(e)
for a,c in(((r,0),(L-r,0)),((L,r),(L,W-r)),((L-r,W),(r,W)),((0,W-r),(0,r))): edge(pcb.SHAPE_T_SEGMENT,a,c)
d=r*(1-2**-.5)
for q in(((0,r),(d,d),(r,0)),((L-r,0),(L-d,d),(L,r)),((L,W-r),(L-d,W-d),(L-r,W)),((r,W),(d,W-d),(0,W-r))): edge(pcb.SHAPE_T_ARC,*q)
def zone(n,l,pts,pr=0,c=.2,name=''):
    z=pcb.ZONE(b); s=pcb.LSET(); s.AddLayer(l); z.SetLayerSet(s); z.SetNet(N(n)); o=z.Outline(); o.NewOutline(); [o.Append(Pt(*p)) for p in pts]
    z.SetAssignedPriority(pr); z.SetLocalClearance(um(c)); z.SetMinThickness(um(.2)); z.SetThermalReliefGap(um(.2)); z.SetThermalReliefSpokeWidth(um(.3)); z.SetPadConnection(pcb.ZONE_CONNECTION_THERMAL); z.SetIslandRemovalMode(pcb.ISLAND_REMOVAL_MODE_ALWAYS); z.SetZoneName(name or n); b.Add(z)
rc=lambda x,y,u,v:[(x,y),(u,y),(u,v),(x,v)]; E=.35; full=rc(E,E,L-E,W-E)
zone(G,F,full); zone(G,I1,full); zone(BUS,I2,full); zone(G,BB,full)
fix=[];ix={}   # hình cố định cho bộ đi dây
code={}; cd=lambda n:code.setdefault(n,len(code))
TK=[]
def track(n,a,c,l,w,add=True):
    t=pcb.PCB_TRACK(b); t.SetStart(Pt(*a)); t.SetEnd(Pt(*c)); t.SetWidth(um(w)); t.SetNet(N(n)); t.SetLayer(LAY[l]); b.Add(t)
    if add: fix.append((cd(n),1<<l,*a,*c,w/2,1))
def via(n,x,y,add=True):
    t=pcb.PCB_VIA(b); t.SetPosition(Pt(x,y)); t.SetWidth(um(.5)); t.SetDrill(um(.3)); t.SetNet(N(n)); b.Add(t)
    if add: fix.append((cd(n),7,x,y,x,y,.25,2)); return len(fix)-1
bd=lambda i:(Y[i-1]+Y[i])/2 if 0<i<6 else (E if i==0 else W-E)
rows=[fps['Q%d'%(2*i+1)].FindPadByNumber('1').GetNetname()[4:] for i in range(3)]; pw={}
for i,ph in enumerate(rows):
    yl,yh=Y[2*i],Y[2*i+1]; n='PH_'+ph; t,m,u=bd(2*i),bd(2*i+1),bd(2*i+2); g=.13
    zone(n,F,[(E,t+(g if i else 0)),(11.65,t+(g if i else 0)),(11.65,m-g),(7.95,m-g),(7.95,u-(g if i<2 else 0)),(E,u-(g if i<2 else 0))],3); zone(BUS,F,rc(8.15,m,17.35,u),2)
    track('GH_'+ph,(FX-2.825,yh+1.905),(VX,yh+1.905),0,.4); pw['GH_'+ph]=via('GH_'+ph,VX,round(yh+1.905,2))
    track('GL_'+ph,(FX+2.825,yl-1.905),(GX,yl-1.905),0,.4); pw['GL_'+ph]=via('GL_'+ph,GX,round(yl-1.905,2)); pw[n]=via(n,VX,round(yh+.6,2))
    for k,y in((G,yl),(BUS,yh)):
        for x in(GX,14.65,15.45,16.25,17.05):
            for d in(-.4,.4): via(k,x,round(y+d,2))
        for x,ds in((GX,(1.2,2.) if k==G else (-1.2,-2.,1.2)),(17.05,(-1.2,-2.,1.2,2.) if k==G else (-1.2,-2.,1.2))):
            for d in ds:
                if E+.3<y+d<W-E-.3 and not(i==2 and k==G and d>0): via(k,x,round(y+d,2))
zone(BUS,F,rc(27.9,23.5,L-E,W-E),1)
zone(BUS,F,rc(17.,31.8,28.2,W-E),4,name='BUS mép')
for i in range(5):
    for j in range(10):
        if (i,j) not in((4,0),): via(G,28.9+i,1.3+j)
        if (i,j) not in((4,9),): via(BUS,28.9+i if i else 29.05,W-10.3+j)
BP=[(12.5,7.),(28.6,7.),(28.6,17.4),(L-E,17.4),(L-E,W-E),(13.4,W-E),(13.4,28.6),(16.3,28.6),(16.3,27.1),(12.5,26.9),(12.5,22.5),(10.8,22.5),(10.8,20.1),(12.5,20.1)]
zone(BUS,BB,BP,2); zone('BRAW',BB,[(E,24.6),(6.3,24.6),(6.3,27.1),(8.1,27.1),(8.1,28.6),(11.,28.6),(11.,W-E),(E,W-E)],2)
zone(G,BB,rc(25.8,24.3,28.1,28.3),3,name='TVS')
for x in(26.9,27.65):
    for y in(24.65,27.95): via(G,x,y)
for r in('U1','U4'):
    c=fps[r].GetPosition(); x,y=mm(c.x)-OX,mm(c.y)-OY; q=.75 if r=='U1' else 1.
    for i in(-1,1):
        for j in(-1,1): via(G,round(x+i*q,2),round(y+j*q,2))
# mở lớp sơn mặt dưới để tráng thiếc hoặc hàn dây đồng trần làm thanh cái
HO=[(11.6,2.3,18.4,6.1),(22.4,.8,23.8,4.4),(27.7,1.2,29.6,4.4),(29.6,7.6,33.1,9.6),(22.4,30.6,23.8,34.2),(27.7,30.6,29.6,33.8),(29.6,25.4,33.1,27.4),(5.0,28.4,6.8,31.7),(17.4,30.6,18.5,34.2),(13.4,8.0,17.4,9.9),(13.4,19.4,17.4,21.3)]
for x,y,u,v in HO:
    e=pcb.PCB_SHAPE(b,pcb.SHAPE_T_RECT); e.SetStart(Pt(x,y)); e.SetEnd(Pt(u,v)); e.SetLayer(pcb.B_Mask); e.SetFilled(True); e.SetWidth(0); b.Add(e)
# ---- bài toán đi dây
pd={}
for r,f in fps.items():
    for q in f.Pads():
        bx=q.GetBoundingBox(); k=q.GetNumber(); n=q.GetNetname().lstrip('/') if k else pd and q.GetNetname().lstrip('/')
        if not k: continue
        fix.append((cd(n),1 if f.GetLayer()==F else 2,mm(bx.GetLeft())-OX,mm(bx.GetTop())-OY,mm(bx.GetRight())-OX,mm(bx.GetBottom())-OY,0,0)); 
        if q.GetShape()==pcb.PAD_SHAPE_CUSTOM: c=q.GetPosition(); z=q.GetSize(); a=q.GetOrientationDegrees()%180; w,h=(mm(z.x)/2,mm(z.y)/2) if a<45 else (mm(z.y)/2,mm(z.x)/2); fix.append((cd(n),1 if f.GetLayer()==F else 2,mm(c.x)-OX-w,mm(c.y)-OY-h,mm(c.x)-OX+w,mm(c.y)-OY+h,0,0))   # pad hình lạ: chỉ nối vào phần lõi
        pd.setdefault(n,[]).append((r,k,len(fix)-1,f.GetLayer()==F))
jobs=[]; PDB={'VBAT_S','CUR','TLM','M1','M2','M3','M4','IRAW','V3P','SHP','SHN'}
wd=lambda n:.35 if n[:2] in('GH','GL') else .3 if n[:2] in('PH','OH','OL') else .3 if n in(V,VG) else .25 if n[:2]=='VB' and n!='VBS' else .16 if n not in PDB else .2
for n,ps in pd.items():
    if n.startswith('unconnected') or n=='BRAW': continue
    if n in(G,BUS):
        for r,k,i,t in ps:
            p=PT[r]; big=r!='J7' and(r[0]=='Q' or p.fp.startswith('esc:Pad') or '1206' in p.fp and t or '3920' in p.fp or 'SMB' in p.fp or (r in('U1','U4') and p.names[k] in('EP','VSS')) or k=='MP')
            if big or(n==BUS and not t): continue
            jobs.append((n,.3 if r[0]!='U' or p.fp.endswith('SOT-89-3') else .25,1 if n==G else 2,(1,2.5,60) if t else (60,1,60),[i],f'{r}.{k}'))
        continue
    tg=[i for r,k,i,t in ps if not(r[0]=='Q' or n[:3]=='PH_' and r[0]=='J')]
    if n in pw: tg.append(pw[n])
    if len(tg)>1: jobs.append((n,wd(n),0,(3,1,1.2) if n in PDB else (1,3.2,1.2),tg,n))
ko=[(1,-1,x-.2,y-.2,u+.2,v+.2) for x,y,u,v in HO]+[(1,0,17,0,28.,5.6),(1,-1,0,27.2,7.2,W),(1,-1,0,28.55,11.1,W),(3,1,0,0,6.9,W),(2,1,0,0,6.9,W)]+[(3,-1,x,y,u,v) for x,y,u,v in HO if x<28 and y<20 or y>28]+[(2,0,0,0,5.5,W),(0,-1,0,0,17.3,W),(1,0,0,0,17.5,W),(3,0,0,0,17.4,W),(0,-1,28,0,L,11.5),(0,-1,27.8,23.4,L,W)]
rg=[(cd(G),.5,.5,L-.5,W-.5),(cd(BUS),17.7,17.8,33.4,W-.6),(cd(BUS),17.7,7.4,28.1,17.9)]
T=[f'{L} {W}',str(len(code)),' '.join('1' if n in PDB else '0' if n not in(G,BUS) else '2' for n in code),str(len(fix))]+[' '.join('%g'%round(v,4) for v in o) for o in fix]+[str(len(ko))]+[' '.join(map(str,k)) for k in ko]+[str(len(rg))]+[' '.join(map(str,k)) for k in rg]+[str(len(jobs))]
for n,w,p,lc,tg,_ in jobs: T.append(' '.join(map(str,[cd(n),w,1 if p else 0,*lc,len(tg),*tg])))
T='\n'.join(T); open(WK+'/day.txt','w').write(T)
def run(s):
    q=subprocess.run([WK+'/day',str(s),sys.argv[2] if len(sys.argv)>2 else '40'],input=T,capture_output=True,text=True); o=[l.split() for l in q.stdout.split('\n') if l]; bad=[int(l[1]) for l in o if l[0]=='F']; ln=sum(math.dist((float(l[3]),float(l[4])),(float(l[5]),float(l[6])))*(5 if l[2]=='1' and jobs[int(l[1])][0] not in PDB else 1)*(2 if jobs[int(l[1])][0][:2] in('GH','GL','OH','OL','PH') else 1) for l in o if l[0]=='T')+2*sum(l[0]=='V' for l in o); return (len(bad),ln),bad,o,q.stderr
with cf.ThreadPoolExecutor(8) as ex: R=sorted(ex.map(run,range(int(sys.argv[3]) if len(sys.argv)>3 else 16)),key=lambda r:r[0])
print([r[0] for r in R[:6]],'còn thiếu:',[jobs[k][5] for k in R[0][1]],len(jobs),'việc')
for l in R[0][2]:
    if l[0]=='T': track(jobs[int(l[1])][0],(float(l[3]),float(l[4])),(float(l[5]),float(l[6])),int(l[2]),float(l[7]),False)
    if l[0]=='V' and not any(t.GetClass()=='PCB_VIA' and t.GetNetname()=='/'+jobs[int(l[1])][0] and math.hypot(mm(t.GetPosition().x)-OX-float(l[2]),mm(t.GetPosition().y)-OY-float(l[3]))<.02 for t in b.GetTracks()): via(jobs[int(l[1])][0],float(l[2]),float(l[3]),False)
# via GND rải thêm ở vùng điều khiển
def dseg(px,py,x,y,u,v):
    dx,dy=u-x,v-y; t=((px-x)*dx+(py-y)*dy)/(dx*dx+dy*dy) if dx or dy else 0; t=min(1,max(0,t)); return math.hypot(px-x-t*dx,py-y-t*dy)
OB=[(o[0],*o[2:]) for o in fix]; gv=[]
for t in b.GetTracks():
    s,e=t.GetStart(),t.GetEnd(); q=(mm(s.x)-OX,mm(s.y)-OY,mm(e.x)-OX,mm(e.y)-OY); c=t.GetClass()=='PCB_VIA'; OB.append((cd(t.GetNetname()[1:]),*q,.25 if c else mm(t.GetWidth())/2,2 if c else 1))
    if c and t.GetNetname()=='/'+G: gv.append(q[:2])
def free(x,y):
    for n,a,c,u,v,r,k in OB:
        e=math.hypot(max(a-x,0,x-u),max(c-y,0,y-v)) if k==0 else dseg(x,y,a,c,u,v)-r
        if e<(.4 if n!=cd(G) else .1 if k==0 else .3 if k==2 else 0): return False
    return True
new=0
for i in range(0,81):
    for j in range(0,170):
        x,y=17.7+i*.2,.6+j*.2
        if x>L-.7 or y>31.4 or any(a-.3<x<u+.3 and c-.3<y<v+.3 for a,c,u,v in HO) or min(math.hypot(x-a,y-c) for a,c in gv)<1.5 or not free(x,y): continue
        via(G,round(x,2),round(y,2)); gv.append((x,y)); new+=1
print('via GND thêm',new)
SN=[(t,t.GetNetname()) for t in b.GetTracks()]; b.BuildConnectivity(); pcb.ZONE_FILLER(b).Fill(b.Zones()); pcb.SaveBoard(OUT,b)

bad=[(t.GetClass(),n,t.GetNetname(),mm(t.GetPosition().x)-OX,mm(t.GetPosition().y)-OY) for t,n in SN if t.GetNetname()!=n]; print('dây bị đổi net:',bad[:9])
