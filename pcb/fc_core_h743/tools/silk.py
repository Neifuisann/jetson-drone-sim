
import pcbnew,numpy as np
from place import W,H,Y0
from pcbnew import FromMM
mm=pcbnew.ToMM; OX,OY=100,60
FX=[('RESET',12.4,30.35,.8,0),('BOOT',12.4,34.93,.8,0),('PWR',16.8,31.7,.8,90),('ERR',18.7,31.7,.8,90),('ARM',20.6,31.7,.8,90),
('USB-C',4.6,33.2,1.0,0),('FRONT',53.6,26.6,1.0,0),('FC CORE H743 v0.4',8.4,4.0,1.0,0)]
NP={'J2':(3.6,5.5,0),'J3':(6.6,38.4,0)}   # chỗ cố định khi tự tìm không ra
# tên cổng: (tên, x, y, góc); nhãn chân lấy theo thứ tự chân 1..n
PORTS={'J2':('POWER1',['5V','5V','CUR','VOL','GND','GND']),'J3':('DEBUG',['3V3','TX','RX','DIO','CLK','GND']),
'J4':('ESC1',['BAT','GND','CUR','TLM','M1','M2','M3','M4']),'J5':('ESC2',['NC','GND','CUR','TLM','M5','M6','M7','M8']),
'J6':('GPS',['5V','TX','RX','SCL','SDA','GND']),'J7':('TELEM1',['5V','TX','RX','GND']),'J8':('TELEM2',['5V','TX','RX','GND']),
'J9':('TELEM3',['5V','TX','RX','GND']),'J10':('UART4',['5V','TX','RX','GND']),'J11':('RC',['5V','TX','RX','GND']),'J12':('I2C',['5V','SCL','SDA','GND']),
'J13':('CAN1',['5V','H','L','GND']),'J14':('CAN2',['5V','H','L','GND']),'J15':('microSD',[])}
def run(b,fps,V):
    occ=[]
    def txt(t,x,y,s,a,lay=pcbnew.F_SilkS):
        q=pcbnew.PCB_TEXT(b); q.SetText(t); q.SetPosition(V(x,y)); q.SetTextSize(pcbnew.VECTOR2I(FromMM(s),FromMM(s))); q.SetTextThickness(FromMM(max(.12,s*.15))); q.SetTextAngleDegrees(a); q.SetLayer(lay)
        if lay==pcbnew.B_SilkS: q.SetMirrored(True)
        b.Add(q); return q
    bx=lambda i:(mm(i.GetLeft())-OX,mm(i.GetTop())-OY,mm(i.GetRight())-OX,mm(i.GetBottom())-OY)
    for t in FX: occ.append(bx(txt(*t).GetBoundingBox()))
    def side(x,y): return min((('T',y-Y0),('B',Y0+H-y),('L',x),('R',W-x)),key=lambda t:t[1])[0]
    names=[]
    for a_,c_ in(((56.3,26.6),(59.3,26.6)),((59.3,26.6),(58.5,26.0)),((59.3,26.6),(58.5,27.2))):   # mũi tên hướng +X của cảm biến
        g=pcbnew.PCB_SHAPE(b,pcbnew.SHAPE_T_SEGMENT); g.SetStart(V(*a_)); g.SetEnd(V(*c_)); g.SetLayer(pcbnew.F_SilkS); g.SetWidth(FromMM(.2)); b.Add(g); occ.append(bx(g.GetBoundingBox()))
    for r,(nm,pl) in PORTS.items():
        f=fps[r]; c=f.GetPosition(); cx,cy=mm(c.x)-OX,mm(c.y)-OY; sd=side(cx,cy)
        for lay in(pcbnew.F_SilkS,pcbnew.B_SilkS):
            for k,t in enumerate(pl):
                q=[p for p in f.Pads() if p.GetNumber()==str(k+1)][0].GetPosition(); x,y=mm(q.x)-OX,mm(q.y)-OY
                a=90 if sd in'TB' else 0
                o=txt(t,x,y,.8,a,lay); g=bx(o.GetBoundingBox()); w=(g[2]-g[0])/2; h=(g[3]-g[1])/2; e=1.0
                o.SetPosition(V(*{'T':(x,y+e+h),'B':(x,y-e-h),'L':(x+e+w,y),'R':(x-e-w,y)}[sd]))
                if lay==pcbnew.F_SilkS: occ.append(bx(o.GetBoundingBox()))
            d=(6.1 if lay==pcbnew.F_SilkS else 7.2) if pl else 7.6
            p={'T':(cx,cy+d),'B':(cx,cy-d),'L':(cx+d,cy),'R':(cx-d,cy)}[sd]; ang=0 if sd in'TB' else 90
            if r in NP and lay==pcbnew.F_SilkS: occ.append(bx(txt(nm,NP[r][0],NP[r][1],1.0,0).GetBoundingBox())); continue
            if lay==pcbnew.B_SilkS: txt(nm,*p,1.3 if pl else 1.2,ang,lay)
            else: names.append((nm,p,ang,sd))
    for r,f in fps.items():
        for p in f.Pads(): occ.append(bx(p.GetBoundingBox()))
        for g in f.GraphicalItems():
            if g.GetLayer() in(pcbnew.F_SilkS,): occ.append(bx(g.GetBoundingBox()))
        c=f.GetCourtyard(pcbnew.F_CrtYd).BBox(); q=bx(c); occ.append((q[0]+.25,q[1]+.25,q[2]-.25,q[3]-.25))
    for nm,(x0,y0),ang,sd in names:
        o=txt(nm,x0,y0,1.0,ang); g=bx(o.GetBoundingBox()); w,h=(g[2]-g[0])/2,(g[3]-g[1])/2; best=None
        for u in np.arange(-6,6.1,.25):
            for v in np.arange(-1.2,3.1,.2):
                x,y={'T':(x0+u,y0+v),'B':(x0+u,y0-v),'L':(x0+v,y0+u),'R':(x0-v,y0+u)}[sd]; q=(x-w,y-h,x+w,y+h)
                if any(q[0]<o_[2]+.05 and o_[0]<q[2]+.05 and q[1]<o_[3]+.05 and o_[1]<q[3]+.05 for o_ in occ): continue
                k=abs(u)*.6+abs(v)
                if best is None or k<best[0]: best=(k,x,y,q)
        if best: o.SetPosition(V(float(best[1]),float(best[2]))); occ.append(best[3]); print('ten cong',nm,'lech',round(best[0],2))
        else: print('KHONG CO CHO CHO TEN',nm)
    hid=[]
    for r in sorted(fps,key=lambda r:(-fps[r].GetCourtyard(pcbnew.F_CrtYd).BBox().GetWidth())):
        f=fps[r]; t=f.Reference(); 
        if r[0]=='H': t.SetVisible(False); continue
        t.SetTextSize(pcbnew.VECTOR2I(FromMM(.8),FromMM(.8))); t.SetTextThickness(FromMM(.12)); t.SetKeepUpright(True)
        c=bx(f.GetCourtyard(pcbnew.F_CrtYd).BBox()); cx,cy=(c[0]+c[2])/2,(c[1]+c[3])/2; best=None
        for a in(0,90):
            t.SetTextAngleDegrees(a); t.SetPosition(V(cx,cy)); q=bx(t.GetBoundingBox()); w,h=q[2]-q[0],q[3]-q[1]
            for e in(0,.2,.45,.8,1.2):
                for sx,sy in((0,-1),(0,1),(1,0),(-1,0)):
                    for sl in(0,-.5,.5,-1,1):
                        x=cx+(sx*((c[2]-c[0])/2+w/2+e-.12) if sx else sl); y=cy+(sy*((c[3]-c[1])/2+h/2+e-.12) if sy else sl)
                        q=(x-w/2,y-h/2,x+w/2,y+h/2)
                        if q[0]<.6 or q[1]<Y0+.6 or q[2]>W-.6 or q[3]>Y0+H-.6: continue
                        if any(q[0]<o[2]+.02 and o[0]<q[2]+.02 and q[1]<o[3]+.02 and o[1]<q[3]+.02 for o in occ): continue
                        k=e+abs(sl)*.3+(.1 if a else 0)
                        if best is None or k<best[0]: best=(k,a,x,y,q)
        if best: t.SetTextAngleDegrees(best[1]); t.SetPosition(V(best[2],best[3])); occ.append(best[4])
        else: t.SetLayer(pcbnew.F_Fab); hid.append(r)
    print('ref chuyen sang F.Fab:',hid)
