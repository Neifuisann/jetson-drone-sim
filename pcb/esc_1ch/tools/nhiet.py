"""Sụt áp và nhiệt trong đồng (DC). Lưới 0,1 mm, 4 lớp thật từ bo đã đổ đồng, nối nhau qua via.
python3 nhiet.py <bo.kicad_pcb>. Đồng 1/0,5/0,5/1 oz, tính ở 80 °C. Chỉ là phép tính, không thay cho đo thật."""
import sys,pcbnew as pcb,numpy as np,math
from scipy import sparse; from scipy.sparse.linalg import spsolve; from scipy.sparse.csgraph import connected_components
import cv2
b=pcb.LoadBoard(sys.argv[1]); OX,OY,L,W=100,60,34,35; g=.1; NX,NY=int(L/g),int(W/g); LY=[pcb.F_Cu,pcb.In1_Cu,pcb.In2_Cu,pcb.B_Cu]; RHO=1.72e-8*(1+.0039*60); TH=[35e-6,15.2e-6,15.2e-6,35e-6]; RS=[RHO/t for t in TH]
K=10
def poly(m,ps):
    for i in range(ps.OutlineCount()):
        o=ps.Outline(i); q=np.array([(o.CPoint(k).x/1e6-OX,o.CPoint(k).y/1e6-OY) for k in range(o.PointCount())]); cv2.fillPoly(m,[np.rint(q*K*4-.5).astype(np.int32)],1)
        for h in range(ps.HoleCount(i)): o2=ps.Hole(i,h); q=np.array([(o2.CPoint(k).x/1e6-OX,o2.CPoint(k).y/1e6-OY) for k in range(o2.PointCount())]); cv2.fillPoly(m,[np.rint(q*K*4-.5).astype(np.int32)],0)
def mask(net,tin=False):
    M=np.zeros((4,NY,NX),bool)
    for z,l in enumerate(LY):
        m=np.zeros((NY*4,NX*4),np.uint8)
        for q in b.Zones():
            if q.GetNetname()==net and q.IsOnLayer(l): poly(m,q.GetFilledPolysList(l))
        for f in b.Footprints():
            for p in f.Pads():
                if p.GetNetname()==net and p.IsOnLayer(l): s=pcb.SHAPE_POLY_SET(); p.TransformShapeToPolygon(s,l,0,10000,pcb.ERROR_INSIDE); poly(m,s)
        M[z]=m.reshape(NY,4,NX,4).mean((1,3))>.5
    return M
def box(x,y,u,v): return slice(max(0,int(y*K)),min(NY,int(math.ceil(v*K)))),slice(max(0,int(x*K)),min(NX,int(math.ceil(u*K))))
def pad(r,n):
    f=b.FindFootprintByReference(r); o=[]
    for p in f.Pads():
        if p.GetNumber()==n: q=p.GetBoundingBox(); o.append((0 if p.IsOnLayer(pcb.F_Cu) else 3,box(q.GetLeft()/1e6-OX,q.GetTop()/1e6-OY,q.GetRight()/1e6-OX,q.GetBottom()/1e6-OY)))
    return o
SN=np.stack([np.full((NY,NX),1/r) for r in RS]); TIN=float(sys.argv[4]) if len(sys.argv)>4 else 0.   # mm thiếc trên pad hàn dây và chỗ mở sơn
for f in b.Footprints():
    if 'Pad_' in f.GetFPID().GetUniStringLibItemName():
        for p in f.Pads(): q=p.GetBoundingBox(); SN[0 if p.IsOnLayer(pcb.F_Cu) else 3][box(q.GetLeft()/1e6-OX,q.GetTop()/1e6-OY,q.GetRight()/1e6-OX,q.GetBottom()/1e6-OY)]+=TIN*1e-3/1.5e-7
for d in b.GetDrawings():
    if d.GetLayer()==pcb.B_Mask and d.GetShape()==pcb.SHAPE_T_RECT: q=d.GetBoundingBox(); k=box(q.GetLeft()/1e6-OX,q.GetTop()/1e6-OY,q.GetRight()/1e6-OX,q.GetBottom()/1e6-OY); SN[3][k]=np.maximum(SN[3][k],1/RS[3]+TIN*1e-3/1.5e-7)
def solve(net,src,snk,ten,extra=1.):
    """src/snk: [(danh sách vùng, ampe)]. Trả W tổng, W mỗi lớp, sụt áp mV, mật độ A/mm lớn nhất mỗi lớp, W/cm² nóng nhất"""
    M=mask(net); idx=-np.ones(M.shape,int); idx[M]=np.arange(M.sum()); n=M.sum(); R,C,D=[],[],[]
    def link(a,c,w): R.extend((a,c)); C.extend((c,a)); D.extend((w,w))
    for z in range(4):
        S=SN[z]
        for a,c,u in((idx[z,:,:-1],idx[z,:,1:],2*S[:,:-1]*S[:,1:]/(S[:,:-1]+S[:,1:])),(idx[z,:-1],idx[z,1:],2*S[:-1]*S[1:]/(S[:-1]+S[1:]))): k=(a>=0)&(c>=0); link(a[k],c[k],u[k])
    HV=[.21,1.065,.21]; vi=[]
    for t in b.GetTracks():
        if t.GetClass()!='PCB_VIA' or t.GetNetname()!=net: continue
        x,y=int((t.GetPosition().x/1e6-OX)*K),int((t.GetPosition().y/1e6-OY)*K); zs=[z for z in range(4) if idx[z,y,x]>=0]
        for z,q in zip(zs,zs[1:]): r=RHO*sum(HV[z:q])*1e-3/(math.pi*.3e-3*20e-6); vi.append((idx[z,y,x],idx[q,y,x],1/r,t)); link(np.array([idx[z,y,x]]),np.array([idx[q,y,x]]),np.array([1/r]))
    A=sparse.coo_matrix((np.concatenate(D),(np.concatenate(R),np.concatenate(C))),(n,n)).tocsr(); I=np.zeros(n)
    for S,sg in((src,1),(snk,-1)):
        for reg,amp in S:
            q=np.concatenate([idx[z][s][idx[z][s]>=0] for z,s in reg]); I[q]+=sg*amp/len(q)
            # pad dây hàn đẳng thế: nối các ô trong pad bằng thiếc dày
    _,lab=connected_components(A); main=set(lab[I!=0]); assert len(main)==1,(ten,'đứt',main); keep=lab==main.pop(); Lp=sparse.csgraph.laplacian(A).tocsr(); kk=np.flatnonzero(keep); gnd=np.flatnonzero(I[kk]<0)[0]; fr=np.delete(np.arange(len(kk)),gnd); V=np.zeros(n); LL=Lp[kk][:,kk]; V[kk[fr]]=spsolve(LL[fr][:,fr].tocsc(),I[kk][fr])
    P=np.zeros((4,NY,NX)); J=[]
    for z in range(4):
        v=np.where(idx[z]>=0,V[idx[z]],np.nan); dx=np.nan_to_num(np.diff(v,axis=1)); dy=np.nan_to_num(np.diff(v,axis=0)); P[z,:,:-1]+=dx**2*2*SN[z][:,:-1]*SN[z][:,1:]/(SN[z][:,:-1]+SN[z][:,1:]); P[z,:-1]+=dy**2*2*SN[z][:-1]*SN[z][1:]/(SN[z][:-1]+SN[z][1:]); j=np.zeros((NY,NX)); j[:,:-1]+=(dx*SN[z][:,1:]/.1)**2; j[:-1]+=(dy*SN[z][1:]/.1)**2; J.append(np.sqrt(j))
    IV=[(abs(V[a]-V[c])*w,t) for a,c,w,t in vi]; Pv=sum((V[a]-V[c])**2*w for a,c,w,t in vi); s=P.sum(0); hot=cv2.blur(s,(20,20))*400/.04; vm=max(IV,default=(0,None),key=lambda q:q[0]); src_v=np.mean(V[I>0]); snk_v=np.mean(V[I<0]); hy,hx=np.unravel_index(hot.argmax(),hot.shape)
    print(f'{ten:34s} {P.sum()+Pv:5.2f} W  sụt {1e3*(src_v-snk_v):5.1f} mV  lớp F/In1/In2/B {np.round(P.sum((1,2)),2)} via {Pv:.2f}  via nặng nhất {vm[0]:.1f} A  nóng nhất {hot.max():.1f} W/cm² ở ({hx/K:.0f},{hy/K:.0f})  p99 A/mm {[round(float(np.percentile(j[j>0],99)),1) if (j>0).any() else 0 for j in J]}'); return P.sum()+Pv
if __name__=='__main__':
    I=float(sys.argv[2]) if len(sys.argv)>2 else 70.; q3=I/3; Q=lambda k,n:pad('Q%d'%k,n); ph=[b.FindFootprintByReference('Q%d'%(2*i+1)).FindPadByNumber('1').GetNetname() for i in range(3)]
    if len(sys.argv)>5: # dây tăng cường 1,5 mm² mặt dưới nối pad + tới hai chỗ mở sơn của BUS
        for x,y,u,v in((14.5,8.2,16.2,31.),(14.5,29.,31.,31.)): SN[3][box(x,y,u,v)]+=1.5e-6/1.72e-8/1.23/1.9e-3*(1.9/(u-x) if u-x<3 else .95)
    print(f'== ESC, {I:g} A: pin vào và mỗi pha dẫn 1/3 thời gian (tính theo trung bình; pha đỉnh tính riêng)')
    solve('/BUS',[(pad('J5','1'),I)],[(Q(2*i+1,'5'),q3) for i in range(3)],'BUS vào ba FET trên'); solve('/GND',[(Q(2*i+2,k),q3/3) for i in range(3) for k in '123'],[(pad('J4','1'),I)],'GND từ ba FET dưới về')
    for i in range(3): solve(ph[i],[(Q(2*i+1,'1')+Q(2*i+1,'2')+Q(2*i+1,'3'),I)],[(pad('J%d'%(i+1),'1'),I)],'pha %s, FET trên ra dây'%ph[i][-1]); 
    solve(ph[0],[(pad('J1','1'),I)],[(Q(2,'5'),I)],'pha %s, dây về FET dưới'%ph[0][-1])
    o=[f.GetReference() for f in b.Footprints() if f.GetValue()=='+' and f.GetLayer()==pcb.B_Cu]; m=[f.GetReference() for f in b.Footprints() if f.GetValue()=='-' and f.GetLayer()==pcb.B_Cu]; T=float(sys.argv[3]) if len(sys.argv)>3 else 120.
    print(f'== Bo chia nguồn, tổng {T:g} A chia đều bốn ESC'); sh=[f.GetReference() for f in b.Footprints() if '3920' in f.GetValue()][0]
    solve('/BRAW',[(pad('J11','1'),T)],[(pad(sh,'1'),T)],'pin + tới shunt'); solve('/BUS',[(pad(sh,'2'),T)],[(pad(r,'1'),T/4) for r in o],'shunt tới bốn ngõ +'); solve('/GND',[(pad(r,'1'),T/4) for r in m],[(pad('J10','1'),T)],'bốn ngõ - về pin'); print(f'shunt 0,2 mΩ: {T*T*2e-4:.1f} W')
