# Sụt áp, mật độ dòng trên đồng thật: lưới sai phân, mọi lớp + via. Dùng: ir.py <bo> [bước mm]
import pcbnew,numpy as np,scipy.sparse as sp,scipy.sparse.linalg as sl,sys,pickle
from PIL import Image,ImageDraw
SRC=sys.argv[1]; b=pcbnew.LoadBoard(SRC); H=float(sys.argv[2]) if len(sys.argv)>2 else .1; mm=1e6; OX,OY=100,60; W_,H_,Y0=77,55,-8
LY=[pcbnew.F_Cu,pcbnew.In1_Cu,pcbnew.In2_Cu,pcbnew.B_Cu]; T=[.035,.0152,.0152,.035]; Z=[0,.24,1.32,1.55]; RHO=2.0e-5   # ohm.mm ở khoảng 60 độ C
nx,ny=int(W_/H),int(H_/H); K=8 if H<=.1 else 4
def poly2mask(p):
    im=Image.new('L',(nx*2,ny*2),0); d=ImageDraw.Draw(im); q=pcbnew.SHAPE_POLY_SET(p); q.Fracture()
    for i in range(q.OutlineCount()):
        o=q.Outline(i); d.polygon([((o.CPoint(j).x/mm-OX)/H*2,(o.CPoint(j).y/mm-OY-Y0)/H*2) for j in range(o.PointCount())],fill=255)
    return np.asarray(im.resize((nx,ny),Image.BOX))>127
fp={f.GetReference():f for f in b.GetFootprints()}
def pads(r,ns): return [p for p in fp[r].Pads() if p.GetNumber() in ns.split(',')]
def cell(x,y): return min(ny-1,max(0,int((y/mm-OY-Y0)/H))),min(nx-1,max(0,int((x/mm-OX)/H)))
def solve(net,src,loads):
    """src: [(ref,chân)], loads: [(ref,chân,A)]. Trả về sụt áp mV ở từng tải và trường dòng"""
    M=[]
    for l in LY:
        p=pcbnew.SHAPE_POLY_SET()
        for t in b.GetTracks():
            if t.GetNetname().lstrip('/')==net and t.IsOnLayer(l): t.TransformShapeToPolygon(p,l,0,5000,pcbnew.ERROR_INSIDE)
        for f in fp.values():
            for q in f.Pads():
                if q.GetNetname().lstrip('/')==net and q.IsOnLayer(l): q.TransformShapeToPolygon(p,l,0,5000,pcbnew.ERROR_INSIDE)
        for z in b.Zones():
            if not z.GetIsRuleArea() and z.GetNetname().lstrip('/')==net and z.IsOnLayer(l): p.Append(z.GetFilledPolysList(l))
        p.Simplify(); M.append(poly2mask(p) if p.OutlineCount() else np.zeros((ny,nx),bool))
    M=np.array(M); idx=-np.ones(M.shape,int); idx[M]=np.arange(M.sum()); n=M.sum(); I,J,G=[],[],[]
    for l in range(4):
        g=T[l]/RHO
        for a,c in((idx[l][:,:-1],idx[l][:,1:]),(idx[l][:-1],idx[l][1:])):
            k=(a>=0)&(c>=0); I.append(a[k]); J.append(c[k]); G.append(np.full(k.sum(),g))
    V=[]
    for t in b.GetTracks():
        if t.GetClass()=='PCB_VIA' and t.GetNetname().lstrip('/')==net:
            y,x=cell(t.GetPosition().x,t.GetPosition().y); ls=[l for l in range(4) if idx[l][y,x]>=0]; d=t.GetDrillValue()/mm
            for l0,l1 in zip(ls,ls[1:]): I.append([idx[l0][y,x]]); J.append([idx[l1][y,x]]); G.append([np.pi*d*.02/(RHO*(Z[l1]-Z[l0]))]); V.append((idx[l0][y,x],idx[l1][y,x],G[-1][0],x*H,y*H+Y0,l0))
    I,J,G=map(np.concatenate,(I,J,G)); A=sp.coo_matrix((np.r_[-G,-G,G,G],(np.r_[I,J,I,J],np.r_[J,I,I,J])),shape=(n,n)).tocsc(); B=np.zeros(n); D=np.zeros(n)
    def cells(r,ns):
        o=[]
        for q in pads(r,ns):
            p=pcbnew.SHAPE_POLY_SET(); q.TransformShapeToPolygon(p,pcbnew.F_Cu,0,5000,pcbnew.ERROR_INSIDE); k=idx[0][poly2mask(p)]; o.append(k[k>=0])
        return np.concatenate(o)
    for r,ns in src: D[cells(r,ns)]=1e6
    for r,ns,i in loads: k=cells(r,ns); np.add.at(B,k,-i/len(k))
    nc,lab=sp.csgraph.connected_components(A,directed=False); live=np.isin(lab,np.unique(lab[D>0]))   # chỉ giữ phần đồng nối tới nguồn
    for r,ns,i in loads: assert live[cells(r,ns)].all(),(net,r,'khong noi toi nguon')
    k=np.where(live)[0]; v=np.zeros(n); Q=(A+sp.diags(D))[k][:,k].tocsr()
    if len(k)<3e4: v[k]=sl.spsolve(Q.tocsc(),B[k])
    else:
        dg=Q.diagonal(); v[k],inf=sl.cg(Q,B[k],tol=1e-9,maxiter=20000,M=sp.diags(1/dg)); assert inf==0; r=np.abs(Q@v[k]-B[k]).sum()/np.abs(B).sum(); assert r<1e-3,r
    out={(r,ns):-1e3*v[cells(r,ns)].mean() for r,ns,i in loads}
    F=np.zeros((4,2,ny,nx)); U=np.zeros(M.shape); U[M]=v
    for l in range(4):
        g=T[l]/RHO/H; a=M[l][:,:-1]&M[l][:,1:]; F[l,0][:,:-1]=np.where(a,(U[l][:,:-1]-U[l][:,1:])*g,0); a=M[l][:-1]&M[l][1:]; F[l,1][:-1]=np.where(a,(U[l][:-1]-U[l][1:])*g,0)   # A/mm
    vi=sorted(((abs(v[a]-v[c])*g,round(x,1),round(y,1)) for a,c,g,x,y,l in V),reverse=True)[:3]
    J=[np.hypot(F[l,0],F[l,1])/T[l] for l in range(4)]; pk=[]
    for l in range(4):
        q=np.percentile(J[l][M[l]],99.8) if M[l].any() else 0; y,x=np.unravel_index(J[l].argmax(),J[l].shape); pk.append((round(q),round(x*H,1),round(y*H+Y0,1)))
    return out,F,vi,pk,n
if __name__=='__main__':
    import time; t0=time.time()
    PER=[('J6','1',.2),('J7','1',.15),('J8','1',.15),('J9','1',.15),('J10','1',.1),('J11','1',.1),('J12','1',.05),('U11','3',.05),('U12','3',.05)]   # tổng 1,0 A
    V33=[('U1','11',.1),('U1','27',.1),('U1','50',.1),('U1','75',.1),('U1','100',.1),('J15','4',.2),('J3','1',.05),('FB1','1',.02)]
    i33=sum(x[2] for x in V33); ibuck=i33*3.3/4.8/.9; tot=1.0+ibuck+.03; sys.argv[3]=='+5V' and print('dong: 3.3V %.2f A, vao buck %.2f A, tong 5V %.2f A'%(i33,ibuck,tot))
    C=[('PM_5V',[('J2','1,2')],[('U4','1',tot)]),('+5V',[('U4','6')],[('U5','4',ibuck),('F2','1',1.0),('U7','1',.03)]),('5V_PER',[('FB2','2')],PER),('+3.3V',[('L1','2')],V33),
       ('VBUS_CONN',[('J1','A4,A9,B4,B9')],[('F1','1',1.0)]),('VBUS',[('F1','2')],[('U3','1',1.0)]),('3V3_SENS',[('U7','5')],[('U6','5,8',.005),('U8','3,11',.01),('U9','2,4,13',.01),('U10','1,6,10',.005)]),
       ('GND',[('J2','5,6')],[(r,{'J6':'6','U11':'2','U12':'2'}.get(r,'4'),i) for r,_,i in PER]+[('U5','2',ibuck),('U1','10',.12),('U1','26',.12),('U1','49',.13),('U1','74',.13),('J15','6',.2)])]
    c=[c for c in C if c[0]==sys.argv[3]][0]; o,F,vi,pk,n=solve(*c); w=sorted(o.items(),key=lambda t:-t[1])
    print('%-9s %7d o %3.0f s | sut lon nhat %5.1f mV o %s, nho nhat %.1f | J99.8/lop %s A/mm2 | via nong nhat %s'%(c[0],n,time.time()-t0,w[0][1],w[0][0],w[-1][1],pk,[(round(a,2),x,y) for a,x,y in vi]))
    if c[0] in('5V_PER','+3.3V','GND'): print('          ',{k[0]+'.'+k[1]:round(x,1) for k,x in w})
    np.savez_compressed('ir_%s_%s.npz'%(sys.argv[4] if len(sys.argv)>4 else 'cu',c[0].replace('+','')),F=F.astype('f4'),H=H)
