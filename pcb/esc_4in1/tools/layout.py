"""Predefined power regions, via arrays, and short signal routes."""
import ctypes as c, math,os,re
from collections import defaultdict
from __main__ import pcb, v, xy, mm, um, vec, F, B, parts

I,D=c.c_int,c.c_double
grid=c.CDLL(os.environ['ESC_GRID'])
grid.shape.argtypes=[I,I,D,D,D,D,D,I]
grid.viacheck.argtypes=[I,D,D,D,I]
grid.route.argtypes=[I,D,D,I,D,D,I,D,D,I,I,c.POINTER(D)]
buf=(D*12288)()
def layout(board,nets,fps,name):
    esc=name=='esc'
    sig=pcb.In5_Cu if esc else pcb.In4_Cu
    layers=[F,B,sig,pcb.In4_Cu]
    def code(n):return nets[n].GetNetCode() if n in nets else -1
    def rect(n,ls,x0,y0,x1,y1,prio=1,clear=.18):
        z=pcb.ZONE(board)
        l=pcb.LSET()
        for layer in ls:l.AddLayer(layer)
        z.SetLayerSet(l);z.SetNet(nets[n])
        o=z.Outline();o.NewOutline()
        for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1)):o.Append(v(x,y))
        z.SetAssignedPriority(prio);z.SetLocalClearance(um(clear));z.SetMinThickness(um(.185))
        z.SetPadConnection(pcb.ZONE_CONNECTION_FULL);z.SetIslandRemovalMode(pcb.ISLAND_REMOVAL_MODE_ALWAYS)
        board.Add(z)
    def track(n,a,b,l,w):
        if a==b:return
        t=pcb.PCB_TRACK(board);t.SetStart(v(*a));t.SetEnd(v(*b));t.SetWidth(um(w));t.SetNet(nets[n]);t.SetLayer(layers[l]);board.Add(t)
        grid.shape(code(n),1<<l,*a,*b,w/2,1)
    vias=defaultdict(list)
    def via(n,x,y,d=.4,h=.2,mask=7):
        if any(math.hypot(x-a,y-b)<.16 for a,b in vias[n]) and not esc:return True
        if not grid.viacheck(code(n),x,y,d/2,mask | (8 if mask!=1 else 0)):return False
        t=pcb.PCB_VIA(board);t.SetPosition(v(x,y));t.SetWidth(um(d));t.SetDrill(um(h));t.SetNet(nets[n]);board.Add(t)
        if mask!=7:
            t.SetViaType(pcb.VIATYPE_BLIND)
            t.SetLayerPair(*((F,pcb.In3_Cu) if mask==1 else (pcb.In4_Cu,B)))
        grid.shape(code(n),mask | (8 if mask!=1 else 0),x,y,x,y,d/2,2)
        vias[n].append((x,y))
        return True
    def route(n,a,b,w=.17,margin=4):
        half=esc and a[2]!=0 and b[2]!=0 and n not in (M,)
        mask=6 if half else 7
        m=grid.route(code(n),*a,*b,w,margin,6 if esc and a[2]!=0 and b[2]!=0 else 7,mask|8,buf)
        if not m and half and margin>=10 and b[2]>=0:
            # Last resort on the logic rail layer. Check V3 connectivity afterwards.
            m=grid.route(code(n),*a,*b,w,margin,14,14,buf)
        if not m:return False
        path=[(buf[3*i],buf[3*i+1],int(buf[3*i+2])) for i in range(m)]
        for (x,y,l),(u,t,z) in zip(path,path[1:]):
            if l!=z:
                if not via(n,x,y,mask=mask) and not any(math.dist((x,y),q)<.19 for q in vias[n]):print('via conflict',n,x,y)
            else:track(n,(x,y),(u,t),l,w)
        return True
    endpoints=defaultdict(list)
    for ref,fp in fps.items():
        for p in fp.Pads():
            if not p.GetNumber() and p.GetAttribute()!=pcb.PAD_ATTRIB_NPTH:continue
            x,y=xy(p.GetPosition())
            if ref.startswith('H'):
                grid.shape(-1,7,x,y,x,y,3.1,1);continue
            l=int(fp.GetLayer()==B)
            box=p.GetBoundingBox()
            a,b=xy(box.GetOrigin());dx,dy=mm(box.GetWidth()),mm(box.GetHeight())
            n=p.GetNetname().lstrip('/')
            grid.shape(code(n),1<<l,a,b,a+dx,b+dy,0,0)
            if n and not n.startswith('unconnected'):
                endpoints[n].append((ref,p.GetNumber(),(x,y,l)))
    G,M,V='GND','BUS','V3'
    # All heavy nets run in solid zones. All via-in-pad holes require fill and cap.
    def full(n,*ls):rect(n,ls,.35,.35,76.65,54.65,0)
    full(G,pcb.In1_Cu,B)
    full(M,pcb.In3_Cu)
    skipped=set()
    def bank(n,xx,yy,d=.6,h=.3,mask=7):
        return sum(via(n,round(x,3),round(y,3),d,h,mask) for x in xx for y in yy)
    if esc:
        full(G,pcb.In6_Cu)
        full(V,pcb.In4_Cu)
        full(M,F)
        # Take each gate to the rear routing layers before adding power arrays.
        for n,pts in endpoints.items():
            if not re.fullmatch('M[1-4]_G[HL][ABC]',n):continue
            r,k,(x,y,l)=pts[0]
            assert r[0]=='Q'
            def gate():
                for i in range(37):
                    for j in range(-i,i+1):
                        for a,b in ((j,i),(j,-i),(-i,j),(i,j)):
                            u,t=round(x+a/10,1),round(y+b/10,1)
                            if not grid.viacheck(code(n),u,t,.2,7):continue
                            if route(n,(x,y,0),(u,t,0),.24,1.8) and via(n,u,t):
                                pts[0]=(r,k,(u,t,2))
                                return
                print('gate launch failed',n)
            gate()
        for side in (0,1):
            def mirror(x,y):return (77-x,55-y) if side else (x,y)
            def area(n,l,x,y,u,t):
                a,b=mirror(x,y);j,k=mirror(u,t)
                rect(n,[l],min(a,j),min(b,k),max(a,j),max(b,k),2)
            for i in range(6):
                y=11.5+i*6.4
                phase=f'M{side*2+1+i//3}_{"ABC"[i%3]}'
                if not i:area(G,F,10.15,8.2,13.1,46.8)
                area(phase,F,13.33,y-3.02,22.58,y+3.02)
                area(phase,pcb.In2_Cu,.4,y-3.04,22.6,y+3.04)
                area(phase,F,.4,y-3.02,9.91,y+3.02)
                # A separate through connection picks up a switching node for the gate driver
                # and phase sense. Keep a copper corridor beside each group of blind vias.
                for xx in [20.6,19.9,18.8,17.75,16.7,15.2,14.5,20.1]:
                    if any(via(phase,*mirror(xx,y+dy)) for dy in [-.5,0,1,-1,1.4,-1.9,-2.4,2.5]):break
                # Phase terminal, low source, switching node and DC high side.
                for n,xx,yy in [(phase,[2.4,3.8,5.2,6.6,8.0,9.4],[y-2.4+1.2*k for k in range(5)]),
                    (G,[10.58,11.28,11.98,12.68],[y-2.53+.69*k for k in range(5)]),
                    (phase,[13.86,15.1,16.34,17.58,18.82,20.06,21.3],[y-2.4+1.2*k for k in range(5)]),
                    (M,[24.0,25.3,26.6,27.9,29.2],[y-2.3+1.15*k for k in range(5)])]:
                    cnt=bank(n,[mirror(x,0)[0] for x in xx],[mirror(0,t)[1] for t in yy],mask=1)
                    if cnt<10:print('review via bank',n,i,cnt)
            for y in (3.4,51.6):
                x,t=mirror(13,y)
                rect(G,[F],x-4,t-3,x+4,t+3,3)
        # Keep power copper free of signal traces. Gates may escape to a via at the edge of their pad.
        for n,pts in endpoints.items():
            for r,k,p in pts:
                if r.startswith('Q') and k!='4':skipped.add((r,k))
                if r.startswith('J') and parts[r].fp in ('Stack:Phase','Stack:Power'):
                    skipped.add((r,k))
                    if parts[r].fp=='Stack:Power':
                        x,y,_=p
                        bank(n,[x+j*.94 for j in range(-3,4)],[y+j*.94 for j in range(-2,3)])
    else:
        rect('BATA',[F,pcb.In2_Cu],.4,16.4,13.14,29.4)
        rect('BATA',[F,pcb.In2_Cu],9.2,29.3,13.14,39.6,2)
        rect('BATB',[F,pcb.In2_Cu],63.86,25.6,76.6,38.6)
        rect('BATB',[F,pcb.In2_Cu],63.86,15.4,67.8,25.7,2)
        rect('SUM',[pcb.In2_Cu],13.4,15.3,63.6,39.7)
        rect(M,[F],8.1,39.85,26.5,46.7)
        rect(M,[F],50.5,39.85,68.9,46.7)
        rect(M,[F],33,29.9,44,36.15)
        rect('SUM',[F],33,18.6,44,24.95)
        full(G,F)
        for i,s in enumerate('AB'):
            off=31*i
            rect('SUM',[F],13.45 if not i else 57.4,15.4,19.6 if not i else 63.55,39.5)
            rect('SW'+s,[F],20+off,7.45,23.8+off,8.55,4)
            rect('SW'+s,[F],21.22+off,5,23.9+off,11,5)
            rect('5'+s,[F],25.1+off,1,30.42+off,14.4,4)
            rect('5'+s,[sig],25.1+off,.65,36.8+off,14.4,4)
            for y in (1.8,3.2,5.6,7,8.7,10,12.5):
                bank('5'+s,[26.6+off,27.5+off,29+off],[y])
            for y in (2.6,13.4):
                rect(M,[F],16.8+off,y-1.55,18.95+off,y+1.55,4)
                bank(M,[17.5+off,18.2+off],[y-.8,y,y+.8])
            for j in range(4):
                y=18.5+6*j
                if i:y=55-y
                bank('SUM',[77-x if i else x for x in (14.8,16,17.2,18.4)],[y+q*1.06 for q in range(-2,3)])
                bank('BAT'+s,[77-x if i else x for x in (9.8,10.9,12.0)],[y+(-1 if i else 1)*t for t in (-2.35,-1.55,-.75,.05,.85)])
        for n,pts in endpoints.items():
            for r,k,(x,y,l) in pts:
                if r.startswith('Q') and k!='4' and r!='Q9':skipped.add((r,k))
                if r.startswith('J') and parts[r].fp in ('Stack:Power','Stack:Out'):
                    if n=='BRK':continue
                    span=1 if parts[r].fp=='Stack:Out' else 3
                    bank(n,[x+j*1.14 for j in range(-span,span+1)],[y+j*1.1 for j in range(-2,3)])
                    skipped.add((r,k))
                if r=='R1':
                    bank(n,[x+.85*i for i in range(-4,5)],[y+.85*i for i in range(-2,3)])
                    skipped.add((r,k))
        track("BRK",(34,43),(34,51.3),0,1.7)
        rect('BRK',[F],33.3,40,37.7,49,4)
        rect('BRK',[F],30,47.4,37.7,54.5,5)
        rect(M,[F],39,48,47,54.5,4)
        for x in (30.2,30.9,31.6):
            bank(G,[x],[41,41.8,42.6,43.4,44.2])
        # Sense from the two inside edges of the shunt pads, with no
        # intermediate via into the surrounding load-current planes.
        for n,x,y,z in [('SUM',39.45,26.3625,23.8),(M,39.45,28.6375,31.2)]:
            assert (38.5,z) in vias[n],(n,z)
            elbow=(x,z+.95*(1 if z<27 else -1))
            track(n,(x,y),elbow,1,.2)
            track(n,elbow,(38.5,z),1,.2)
            skipped.add(('U3','3' if n=='SUM' else '4'))
    # EP vias. Filled and copper capped, including thermal and high current arrays.
    for n,pts in endpoints.items():
        for r,k,(x,y,l) in pts:
            if k=='33' or (esc and r=='U1' and k=='9'):
                bank(G,[x-.6,x+.6],[y-.65,y+.65],.5,.25,6 if esc else 7)
                skipped.add((r,k))
    # Escape every other fine-pitch QFN pin to the first inner signal layer.
    # Alternate positions to avoid locking the adjacent pin into its pad.
    if esc:
        for n,pts in endpoints.items():
            for j,(r,k,(x,y,l)) in enumerate(pts):
                if not r.startswith('U') or r=='U1' or k=='33':continue
                xc,yc,_,_=parts[r].pos
                drv=parts[r].name.startswith('DRV')
                if n in (M,V,G):continue
                if drv:
                    if int(k) not in [5,7,10,12,14,17,20,26,28,30]:continue
                else:
                    if int(k) not in [4,6,8,10,13,15,18,20,23,29]:continue
                dx=0 if abs(x-xc)<2 else (1 if x>xc else -1)
                dy=0 if abs(y-yc)<2 else (1 if y>yc else -1)
                for ofs in (.35,0,.55,.75,.95,1.15):
                    a,b=round(x+dx*ofs,2),round(y+dy*ofs,2)
                    if not grid.viacheck(code(n),a,b,.2,6):continue
                    if route(n,(x,y,1),(a,b,1),.16,1.0) and via(n,a,b,mask=6):
                        pts[j]=(r,k,(a,b,2));break
    planes={G,M,V} if esc else {G,M,'SUM','BATA','BATB'}
    jobs=[]
    def plane(n,r,k,p):
        if not esc and any(math.hypot(p[0]-a,p[1]-b)<.23 for a,b in vias[n]):return
        for w in (.28,.18,.125):
            if route(n,p,(*p[:2],-1),w,3):return
        print('no plane',n,r,k)
    for n,pts in endpoints.items():
        active=[(r,k,p) for r,k,p in pts if (r,k) not in skipped]
        if n in planes:
            for r,k,p in active:
                # extra sense pins on PDB must join the correct island
                if not esc and n in ('SUM','BATA','BATB') and r!='U3':
                    nearest=min(vias[n],key=lambda q:math.dist(q,p[:2]))
                    jobs.append((0,n,p,(*nearest,0 if p[2]==0 else 2),.2));continue
                plane(n,r,k,p)
            continue
        if not esc and n in ('5A','5B'):
            for r,k,p in active:
                if r.startswith('L') or (r.startswith('C') and p[0]%31>27):continue
                x=p[0]
                if 25.1<x-(31 if n=='5B' else 0)<36.8 and p[1]<14:
                    plane(n,r,k,p);continue
                nearest=min(vias[n],key=lambda q:math.dist(q,p[:2]))
                jobs.append((1,n,p,(*nearest,2),.5 if r[0]=='J' else .26))
            continue
        if esc and re.fullmatch('M[1-4]_[ABC]',n):
            for r,k,p in active:
                nearest=vias[n][0]
                jobs.append((0 if r.startswith("U") else 4,n,p,(*nearest,2),.2 if r.startswith("U") else .15))
            continue
        if n=='BRK':continue
        if not active:continue
        points=[p for r,k,p in active]
        tree=[points.pop(0)]
        while points:
            dist,a,b=min((math.dist(a,b),a,b) for a in points for b in tree)
            points.remove(a);tree.append(a)
            priority,width=3,.14
            if '_G' in n or '_CP' in n or '_VCP' in n or '_DV' in n:priority,width=0,.25
            if n in ('SDA','SCL','CUR','TLM','VOL') or n in ('M1','M2','M3','M4'):priority=5 if esc else 2
            if esc and n.endswith(("_LA","_FLT","_HB","_LB")):priority=2
            if not esc and n in ('SCL','SDA','MAINB','SA4','SA3','SB3'):priority=0
            if n=="MAINB":priority=-1
            if n.startswith('SW'):priority,width=0,.38 if esc else .32
            if n.startswith(('BST','RB','REG','VCC')):priority,width=0,.22
            if n in ('V3','ORA','ORB','GATE','PUSH'):priority,width=1,.28
            jobs.append((priority,n,a,b,width))
    for pr,n,a,b,w in sorted(jobs,key=lambda q:(q[0],math.dist(q[2],q[3]))):
        if not any(route(n,a,b,width,margin) for width,margin in [(w,3),(w,10),(.15,6),(.125,10)]):
            print('open',n,a,b)
    if esc:
        # An escape can be redundant when the final path stays on B.Cu.
        inner=defaultdict(list)
        for t in board.GetTracks():
            if not isinstance(t,pcb.PCB_VIA) and t.GetLayer() in (sig,pcb.In4_Cu):
                inner[t.GetNetname()]+= [xy(t.GetStart()),xy(t.GetEnd())]
        for t in list(board.GetTracks()):
            if isinstance(t,pcb.PCB_VIA) and t.TopLayer()==pcb.In4_Cu and t.GetNetname() not in ('/GND','/V3'):
                if not any(math.dist(xy(t.GetPosition()),a)<.22 for a in inner[t.GetNetname()]):board.Remove(t)
    print(name,len(board.GetTracks()),'segments + vias',sum(map(len,vias.values())),'vias')
