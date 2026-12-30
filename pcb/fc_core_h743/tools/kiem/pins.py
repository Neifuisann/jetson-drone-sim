import json,re,pcbnew,math,dump
b=pcbnew.LoadBoard('strict/fc_core_h743.kicad_pcb'); mm=1e6; u=.254; seen={}
def pins(r):
    o={}
    for s in r['dataStr']['shape']:
        if s.startswith('P~'):
            seg=s.split('^^'); no=seg[4].split('~')[4]; nm=seg[3].split('~')[4]; o[no]=nm
    return o
print('== tên chân: của ta | LCSC')
for f in sorted(b.GetFootprints(),key=lambda f:dump.kk(f.GetReference())):
    c=f.GetFieldText('LCSC') if f.HasField('LCSC') else ''; r=f.GetReference()
    if not c or c in seen or r[0] in 'RCF' or r[:2]=='FB': continue
    seen[c]=1; j=json.load(open('ee_%s.json'%c))['result']; p=pins(j); D=dump.D[r]
    print(r,c,j['title'],'|',' '.join('%s:%s|%s'%(k,re.sub(r'_[^_]*$','',D[k][0]) if k in D else '--',p.get(k,'--')) for k in sorted(set(p)|set(D),key=lambda k:(len(k),k))) if r!='U1' else [ (k,D[k][0],p.get(k)) for k in D if re.sub(r'_\d+$','',D[k][0]).replace('_C','').split('-')[0] not in (p.get(k) or '')])
print('== vị trí pad (so theo toạ độ, không theo tên)')
def ee(r):
    o=[]
    for s in r['packageDetail']['dataStr']['shape']:
        a=s.split('~')
        if a[0]=='PAD': o.append([a[8],float(a[2])*u,float(a[3])*u,float(a[4])*u,float(a[5])*u,float(a[11] or 0)])
        if a[0]=='HOLE': o.append(['H',float(a[1])*u,float(a[2])*u,2*float(a[3])*u,2*float(a[3])*u,0])
    return o
for ref in('J1','J7','J2','J4','RN1','D1','D8','F1','U3','D4','L1','C32','C5'):
    f=b.FindFootprintByReference(ref); E=ee(json.load(open('ee_%s.json'%f.GetFieldText('LCSC')))['result']); an=f.GetOrientation().AsRadians(); K=[]
    for p in f.Pads():
        q=p.GetPosition()-f.GetPosition(); x,y=q.x/mm,q.y/mm; t=(p.GetOrientation()-f.GetOrientation()).AsDegrees()%180; w,h=p.GetSize().x/mm,p.GetSize().y/mm; w,h=(h,w) if abs(t-90)<1 else (w,h); K.append((p.GetNumber() or 'H',x*math.cos(an)-y*math.sin(an),x*math.sin(an)+y*math.cos(an),w,h))
    best=None; bb=lambda P:((min(p[0] for p in P)+max(p[0] for p in P))/2,(min(p[1] for p in P)+max(p[1] for p in P))/2)
    for t in range(4):
        th=t*math.pi/2; R=[(e[0],e[1]*math.cos(th)-e[2]*math.sin(th),e[1]*math.sin(th)+e[2]*math.cos(th),*( (e[3],e[4]) if (t+int(round(e[5]/90)))%2==0 else (e[4],e[3]))) for e in E]
        a=bb([k[1:3] for k in K]); c=bb([k[1:3] for k in R]); m=[]
        for k in K: n=min(R,key=lambda r:math.hypot(r[1]-c[0]-k[1]+a[0],r[2]-c[1]-k[2]+a[1])); m.append((k,n,math.hypot(n[1]-c[0]-k[1]+a[0],n[2]-c[1]-k[2]+a[1])))
        e=max(q[2] for q in m)
        if best is None or e<best[0]: best=(e,t*90,m)
    print(ref,'số pad',len(K),len(E),'lệch lớn nhất %.2f xoay %d'%best[:2]); print('   ',' '.join('%s=%s(%.2f)%.2fx%.2f/%.2fx%.2f'%(k[0],n[0],d,k[3],k[4],n[3],n[4]) for k,n,d in best[2]))
