# so pad của bo với footprint EasyEDA/LCSC của đúng mã linh kiện
import json,csv,os,re,math,subprocess,pcbnew,itertools
from concurrent.futures import ThreadPoolExecutor as TP
b=pcbnew.LoadBoard('strict/fc_core_h743.kicad_pcb'); mm=1e6; G={}
for f in b.GetFootprints():
    c=f.GetFieldText('LCSC') if f.HasField('LCSC') else ''
    if c: G.setdefault((c,f.GetFPIDAsString()),[]).append(f)
def get(c):
    o='ee_%s.json'%c
    if not os.path.exists(o): subprocess.run(['curl','-s','-m','20','https://easyeda.com/api/products/%s/components?version=6.4.19.5'%c,'-o',o])
    try: return json.load(open(o))['result']
    except Exception: return None
with TP(6) as ex: J=dict(zip({k[0] for k in G},ex.map(get,{k[0] for k in G})))
u=.254
def ee(r):
    o=[]; 
    for s in r['packageDetail']['dataStr']['shape']:
        a=s.split('~')
        if a[0]=='PAD': o.append((a[8],float(a[2])*u,float(a[3])*u,float(a[4])*u,float(a[5])*u,float(a[11] or 0),a[1]))
        if a[0]=='HOLE': o.append(('H',float(a[1])*u,float(a[2])*u,2*float(a[3])*u,2*float(a[3])*u,0,'H'))
    return o
for (c,fp),fs in sorted(G.items(),key=lambda k:k[1][0].GetReference()):
    f=fs[0]; r=J.get(c); nm=','.join(x.GetReference() for x in fs[:3])+('..' if len(fs)>3 else '')
    if not r or not r.get('packageDetail'): print('?? ',nm,c,'không có footprint'); continue
    E=ee(r); an=f.GetOrientation().AsRadians(); K=[]
    for p in f.Pads():
        q=p.GetPosition()-f.GetPosition(); x,y=q.x/mm,q.y/mm; K.append((p.GetNumber() or ('H' if p.GetAttribute()==pcbnew.PAD_ATTRIB_NPTH else ''),x*math.cos(an)-y*math.sin(an),x*math.sin(an)+y*math.cos(an),p.GetSize().x/mm,p.GetSize().y/mm))
    kn={}; en={}
    for p in K: kn.setdefault(p[0],[]).append(p)
    for p in E: en.setdefault(p[0],[]).append(p)
    com=[n for n in kn if n in en and len(kn[n])==1==len(en[n]) and n not in('','H')]
    best=None
    for t in range(4):
        th=t*math.pi/2; ro=[(n,en[n][0][1]*math.cos(th)-en[n][0][2]*math.sin(th),en[n][0][1]*math.sin(th)+en[n][0][2]*math.cos(th)) for n in com]
        if not ro: break
        dx=sum(kn[n][0][1]-x for n,x,y in ro)/len(ro); dy=sum(kn[n][0][2]-y for n,x,y in ro)/len(ro); e=max(math.hypot(kn[n][0][1]-x-dx,kn[n][0][2]-y-dy) for n,x,y in ro)
        if best is None or e<best[0]: best=(e,t*90)
    ks=sorted(kn,key=str); only=[n for n in kn if n not in en],[n for n in en if n not in kn]
    sz='%.2fx%.2f / %.2fx%.2f'%(*sorted(K[0][3:5]),*sorted((E[0][3],E[0][4])))
    print('%s %-14s %-10s %-34s vs %-34s lệch tâm %s xoay %s | pad1 %s | tên khác %s'%('OK ' if best and best[0]<.2 and not only[0] else '>> ',nm,c,fp.split(':')[1][:34],r['packageDetail']['title'][:34],'%.2f'%best[0] if best else '-',best[1] if best else '-',sz,only if any(only) else ''))
