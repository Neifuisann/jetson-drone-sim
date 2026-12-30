import pcbnew,numpy as np,math
from matplotlib.path import Path
mm=1e6; b=pcbnew.LoadBoard('/home/neifui/Desktop/jetson/pcb/fc_core_h743/fc_core_h743.kicad_pcb'); xy=lambda p:(p.x/mm-100,p.y/mm-60)
G=.05; X0,Y0=0,-8; NX,NY=int(77/G),int(55/G); occ=np.zeros((NX,NY),np.uint8); pw=np.zeros((NX,NY),np.uint8); lb=np.zeros((NX,NY),np.uint8)
def rect(m,x0,y0,x1,y1,g=0): m[max(0,int((x0-g-X0)/G)):int((x1+g-X0)/G)+1,max(0,int((y0-g-Y0)/G)):int((y1+g-Y0)/G)+1]=1
old={'U%d'%i for i in range(13,25)}
for f in b.GetFootprints():
    if f.GetReference() in old: continue
    q=f.GetCourtyard(pcbnew.F_CrtYd).BBox(); rect(occ,*xy(q.GetPosition()),*xy(q.GetEnd()))
    if q.GetWidth()==0: q=f.GetBoundingBox(False); rect(occ,*xy(q.GetPosition()),*xy(q.GetEnd()))
XX,YY=np.meshgrid(X0+np.arange(NX)*G,Y0+np.arange(NY)*G,indexing='ij')
PW={'VBUS','/VBUS_CONN','/PM_5V','+5V','/SW','/5V_PER','/5V_F','/SNUB_PM','+3.3V','/USB_DP','/USB_DM','/HSE_IN','/HSE_OUT','/FB'}
for t in b.GetTracks():
    v=t.GetClass()=='PCB_VIA'
    if t.GetNetname() in PW and (v or t.GetLayer()==pcbnew.F_Cu):
        a,c=xy(t.GetStart()),xy(t.GetEnd()); r=(t.GetWidth(pcbnew.F_Cu) if v else t.GetWidth())/2/mm+.15; q=[min(a[0],c[0])-r,min(a[1],c[1])-r,max(a[0],c[0])+r,max(a[1],c[1])+r]
        w=(slice(max(0,int((q[0]-X0)/G)),int((q[2]-X0)/G)+1),slice(max(0,int((q[1]-Y0)/G)),int((q[3]-Y0)/G)+1)); dx,dy=c[0]-a[0],c[1]-a[1]; L=dx*dx+dy*dy; X,Y=XX[w],YY[w]; u=np.clip(((X-a[0])*dx+(Y-a[1])*dy)/L,0,1) if L else 0
        pw[w]|=(np.hypot(X-a[0]-u*dx,Y-a[1]-u*dy)<r).astype(np.uint8)
for z in b.Zones():
    if z.GetIsRuleArea() or (z.IsOnLayer(pcbnew.F_Cu) and z.GetAssignedPriority() and z.GetNetname()!='GND'):
        o=z.Outline().Outline(0); p=[xy(o.CPoint(i)) for i in range(o.PointCount())]; pw|=Path(p).contains_points(np.c_[XX.ravel(),YY.ravel()]).reshape(XX.shape).astype(np.uint8)
for d in b.GetDrawings():      # nhãn cổng, tên chân
    if d.GetLayer()==pcbnew.F_SilkS: q=d.GetBoundingBox(); (d.GetArea() if 0 else 0); rect(lb,*xy(q.GetPosition()),*xy(q.GetEnd())) if q.GetWidth()<25*mm else None
I=lambda m:np.pad(m.astype(np.int32).cumsum(0).cumsum(1),((1,0),(1,0)))
Io,Ip,Il=I(occ),I(pw),I(lb)
def cntr(M,x0,y0,x1,y1):
    i0,i1,j0,j1=[int(round(v)) for v in((x0-X0)/G,(x1-X0)/G,(y0-Y0)/G,(y1-Y0)/G)]
    if i0<8 or j0<8 or i1>NX-8 or j1>NY-8: return 10**9
    return M[i1,j1]-M[i0,j1]-M[i1,j0]+M[i0,j0]
# hộp khoảng cách: ESD 2,9 x 1,7 ; dãy trở 2,3 x 1,8 (ngang x sâu)
EW,ED,RW,RD=1.52,.92,1.27,1.02
import json,sys; res={}; ONLY=sys.argv[1].split(',')
CO={'U13':'J4','U14':'J4','U15':'J5','U16':'J5','U17':'J6','U18':'J7','U19':'J8','U20':'J9','U21':'J10','U22':'J11','U23':'J12','U24':'J2'}
for u in ONLY:
    f=b.FindFootprintByReference(u); x0,y0=xy(f.GetPosition()); C=[]
    for ang,(ux,uy) in ((-90,(0,1)),(90,(0,-1)),(0,(1,0)),(180,(-1,0))):    # hướng từ đầu cắm vào MCU
        if (u=='U24' and ang!=0) or (u=='U23' and ang not in(180,-90)): continue
        if u not in('U24','U23') and ang!=f.GetOrientationDegrees(): continue
        for x in np.arange(x0-6,x0+6.01,.1):
            for y in np.arange(y0-4,y0+6.01,.1):
                hv=uy!=0; e=(EW,ED) if hv else (ED,EW); r=(RW,RD) if hv else (RD,RW); B=(x-e[0],y-e[1],x+e[0],y+e[1])
                if cntr(Io,*B) or cntr(Il,*B): continue
                p1=cntr(Ip,*B)
                for g in(1.95,2.1,2.3,2.6,3.0,3.5):
                    for s in(0,-.5,.5,-1,1,-2,2,-3,3):
                        rx,ry=x+ux*g+(s if hv else 0),y+uy*g+(0 if hv else s); R=(rx-r[0],ry-r[1],rx+r[0],ry+r[1])
                        if cntr(Io,*R) or cntr(Il,*R): continue
                        p2=cntr(Ip,*R); C.append((math.hypot(x-x0,y-y0+.8*-uy)+.6*abs(g-1.95)+.5*abs(s)+(p1+p2)*G*G*1.2,round(x,2),round(y,2),ang,round(rx,2),round(ry,2),round((p1+p2)*G*G,2)))
    C=[c for c in C if u!='U24' or c[3]==0]; C.sort(); k=max(1,len(C)//6000); res[u]=C[:300]+C[300:6000:7]; print(u,(round(x0,1),round(y0,1),f.GetOrientationDegrees()),len(C),C[:2])
json.dump(res,open('pl9_%s.json'%ONLY[0],'w'),default=float)
