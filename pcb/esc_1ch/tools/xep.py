# chạy xep.cpp với nhiều cách gán pha/kênh, lấy cách tốt nhất -> vitri.json
import mach,pcbnew,subprocess,itertools,json,sys,os,concurrent.futures as cf
H=os.path.dirname(os.path.abspath(__file__)); WK=sys.argv[1]; IT=sys.argv[2] if len(sys.argv)>2 else '4000000'; MG=.0
LIB='/usr/share/kicad/footprints/'
def fp(n,_c={}):
    if n not in _c: l,k=n.split(':'); _c[n]=pcbnew.FootprintLoad(H+'/../libs/esc.pretty' if l=='esc' else LIB+l+'.pretty',k); assert _c[n],n
    return pcbnew.Cast_to_FOOTPRINT(_c[n].Duplicate(False)) if False else _c[n]
def geo(n,_c={}):
    if n in _c: return _c[n]
    f=fp(n); B=[];Q=[]
    for r in range(4):
        f.SetOrientationDegrees(90*r); ps=[p for p in f.Pads() if p.GetNumber()]; g=[p.GetBoundingBox() for p in f.Pads()]+[x.GetBoundingBox() for x in f.GraphicalItems() if x.GetLayer()==pcbnew.F_Fab and x.GetClass()=='PCB_SHAPE']
        m=1e6; e=float(os.environ.get('E',.3))*(1 if '0402' in n or '0603' in n else 1.7 if 'QFN' in n else 1.0)+(.75 if 'SWD' in n else 0); B.append((min(b.GetLeft() for b in g)/m-e,min(b.GetTop() for b in g)/m-e,max(b.GetRight() for b in g)/m+e,max(b.GetBottom() for b in g)/m+e)); Q.append([(p.GetNumber(),p.GetPosition().x/m,p.GetPosition().y/m) for p in ps])
    f.SetOrientationDegrees(0); _c[n]=(B,Q); return _c[n]
def text(rows,chan):
    P=mach.make(rows,chan); mv=[p for p in P.values() if p.pos is None]; ix={p.ref:i for i,p in enumerate(mv)}; nets=sorted({n for p in mv for n in p.pins.values() if n}); ni={n:i for i,n in enumerate(nets)}
    X0,Y0,X1,Y1=17.45,.35,mach.L-.35,mach.W-.35; ko=[(21.4,0,28,3.4),(17,24.8,18.4,35),(28,0,34,12.7),(28,mach.W-12.7,34,35),(30.3,13.7,34,21.3),(26.5,24.25,28.05,25.05),(26.5,27.55,28.05,28.35)]
    fx={n:[] for n in nets}
    for i,ph in enumerate(rows):
        fx.get('GH_'+ph,[]).append((mach.VX,mach.Y[2*i+1]+1.9)); fx.get('GL_'+ph,[]).append((mach.GX,mach.Y[2*i]-1.9)); fx['PH_'+ph].append((mach.VX,mach.Y[2*i+1]+.6))
    for n,x in((mach.V,22.45),('DIO',25.45),('CLK',26.95)):
        if n in fx: fx[n].append((x,1.5))
    for i,n in enumerate(('SIN','GND','TLO')): 
        if n in fx and n!='GND': fx[n].append((32.6,15+2.5*i))
    w={'GND':0,'BUS':.15,'V3':.35,'VG':.5}; o=[f'{X0} {Y0} {X1} {Y1}',str(len(ko))]+[' '.join(map(str,k)) for k in ko]+[str(len(nets))]
    for n in nets: o.append(' '.join(map(str,[w.get(n,1.6 if n[:2] in('OH','OL','VB') else 1.3 if n[0]=='G' else 1),len(fx[n])]+[c for q in fx[n] for c in q])))
    o.append(str(len(mv))); pi=[]
    for p in mv:
        B,Q=geo(p.fp); o.append(' '.join('%.3f'%c for b in B for c in b)); o.append(str(len(Q[0]))); pi.append({}); 
        for k in range(len(Q[0])): pi[-1].setdefault(Q[0][k][0],k); n=p.pins.get(Q[0][k][0]); o.append(' '.join([str(ni[n]) if n else '-1']+['%.3f %.3f'%Q[r][k][1:] for r in range(4)]))
    nr=[(ix[p.ref],pi[ix[p.ref]][str(a)],ix[u],pi[ix[u]][str(b)],w) for p in mv for a,u,b,w in p.near]; o.append(str(len(nr))); o+=[' '.join(map(str,q)) for q in nr]
    return '\n'.join(o),[p.ref for p in mv]
def run(a):
    t,refs,seed,it=a; r=subprocess.run([WK+'/xep',str(seed),it],input=t,capture_output=True,text=True).stdout.split('\n'); return [float(x) for x in r[0].split()],[tuple(map(float,l.split())) for l in r[1:1+len(refs)]]
if __name__=='__main__':
    PM=[''.join(p) for p in itertools.permutations('ABC')]; J=[(a,b)+text(a,b) for a in PM for b in PM]
    with cf.ThreadPoolExecutor(10) as ex:
        r=list(ex.map(run,[(t,f,int(os.environ.get('SD',1)),str(int(IT)//5)) for a,b,t,f in J])); o=sorted(range(len(J)),key=lambda i:r[i][0][0]); print('thử 36 cách:',[(J[i][0],J[i][1],r[i][0]) for i in o[:4]],'tệ nhất',r[o[-1]][0])
        T=[(i,s) for i in o[:4] for s in range(5)]; q=list(ex.map(run,[(J[i][2],J[i][3],s+10*int(os.environ.get('SD',1)),IT) for i,s in T])); k=min(range(len(T)),key=lambda k:q[k][0][0]); i=T[k][0]
    print('chọn hàng',J[i][0],'kênh',J[i][1],q[k][0],sorted(x[0][0] for x in q)[:6]); json.dump(dict(rows=J[i][0],chan=J[i][1],pos=dict(zip(J[i][3],q[k][1]))),open(WK+'/vitri.json','w'),indent=0)
