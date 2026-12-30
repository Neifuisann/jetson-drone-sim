# Giải trường 3D bằng phương pháp mô-men cho dây mảnh dẫn điện lý tưởng (bo = lưới dây, cáp = dây thẳng).
import numpy as np
e0,m0,c0=8.8541878e-12,4e-7*np.pi,299792458.
class Mom:
    def __init__(s,segs,nd=4):          # segs: (điểm đầu, điểm cuối, bán kính) tính bằng m; nút trùng nhau tự nối
        P=[];idx={}
        def node(p):
            k=tuple(np.round(np.array(p)*1e5).astype(int))
            if k not in idx: idx[k]=len(P); P.append(np.array(p,float))
            return idx[k]
        s.S=[(node(a),node(b),r) for a,b,r in segs]; s.P=np.array(P); s.a=np.array([x[2] for x in s.S]); A=s.P[[x[0] for x in s.S]]; B=s.P[[x[1] for x in s.S]]
        s.L=np.linalg.norm(B-A,axis=1); s.u=(B-A)/s.L[:,None]; at=[[] for _ in P]
        for i,(p,q,_) in enumerate(s.S): at[p].append((i,1)); at[q].append((i,-1))   # 1: nút là đầu đoạn
        s.H=[]                           # nửa hàm cơ sở: (đoạn, nút là đầu?, dấu dòng rời nút)
        s.bas=[]
        for n,l in enumerate(at):
            for m in l[1:]: s.bas.append((n,l[0],m))   # dòng vào nút theo l[0], ra theo m
        s.nb=len(s.bas); s.at=at
        # mỗi nửa đoạn: điểm đại diện dòng và vùng điện tích
        N=len(s.S); hc=np.zeros((2*N,3)); hu=np.zeros((2*N,3)); hl=np.zeros(2*N); ha=np.zeros(2*N)
        for i in range(N):
            for e in(0,1): hc[2*i+e]=A[i]+s.u[i]*s.L[i]*(.25+.5*e); hu[2*i+e]=s.u[i]; hl[2*i+e]=s.L[i]/2; ha[2*i+e]=s.a[i]
        s.hc,s.hu,s.hl,s.ha=hc,hu,hl,ha
        # T: dòng trên nửa đoạn do mỗi hàm cơ sở (tam giác: trung bình 0,75 ở nửa gần nút, 0,25 ở nửa xa); Q: điện tích/đoạn
        s.T=np.zeros((2*N,s.nb)); s.D=np.zeros((N,s.nb))
        for k,(n,f,t) in enumerate(s.bas):
            for (i,st),sg in((f,-1),(t,1)):       # sg*st: chiều dòng theo u
                near,far=(0,1) if st==1 else (1,0); d=sg*st
                s.T[2*i+near,k]+=.75*d; s.T[2*i+far,k]+=.25*d; s.D[i,k]+=-sg/s.L[i]*1.0   # div f: dòng ra khỏi nút (sg=1) giảm dần -> -1/L
        s.sc=(A+B)/2; s.x,s.w=np.polynomial.legendre.leggauss(nd)
    def G(s,pc,qc,qu,ql,qa,k):           # tích phân e^-jkR/(4piR) trên đoạn q, nhìn từ điểm p (cách tim dây một bán kính)
        d=pc[:,None]-qc[None]; z=(d*qu[None]).sum(2); r2=np.maximum((d**2).sum(2)-z**2,0)+qa[None]**2; h=ql[None]/2
        st=np.arcsinh((h-z)/np.sqrt(r2))+np.arcsinh((h+z)/np.sqrt(r2)); sm=0
        for x,w in zip(s.x,s.w): R=np.sqrt(r2+(z-x*h)**2); sm=sm+w*h*(np.exp(-1j*k*R)-1)/R
        return (st+sm)/(4*np.pi)
    def solve(s,f,V):                    # V: ma trận nb x số nguồn
        w=2*np.pi*f; k=w/c0; g=s.G(s.hc,s.hc,s.hu,s.hl,s.ha,k); g=(g*s.hl[:,None]); g=(g+g.T)/2*(s.hu@s.hu.T)
        q=s.G(s.sc,s.sc,s.u,s.L,s.a,k)*s.L[:,None]; q=(q+q.T)/2
        Z=1j*w*m0*(s.T.T@g@s.T)+(s.D.T@q@s.D)/(1j*w*e0); return np.linalg.solve(Z,V)
    def src(s,seg,sign=1.):              # nguồn áp 1 V nằm trên một đoạn (chia đều hai nửa), chiều theo u của đoạn
        v=np.zeros(2*len(s.S)); v[2*seg:2*seg+2]=.5*sign; return s.T.T@v
    def far(s,f,I,r=3.,n=(19,36)):       # |E| cực đại ở khoảng cách r trên mặt cầu
        k=2*np.pi*f/c0; th=np.linspace(0,np.pi,n[0]); ph=np.linspace(0,2*np.pi,n[1],endpoint=False); th,ph=[x.ravel() for x in np.meshgrid(th,ph)]
        R=np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]; m=(s.T@I)*s.hl[:,None]; F=np.einsum('rh,hj,hc->rjc',np.exp(1j*k*R@s.hc.T),m,s.hu.astype(complex))
        F=F-(F*R[:,None]).sum(2)[...,None]*R[:,None]; return 2*np.pi*f*m0/(4*np.pi*r)*np.sqrt((abs(F)**2).sum(2)).max(0)
if __name__=='__main__':                 # kiểm bằng lưỡng cực nửa sóng: lý thuyết 73+j42,5 ohm, dòng 1 A cho E = 60/r
    f=300e6; lam=c0/f; n=41; z=np.linspace(-lam/4,lam/4,n+1); M=Mom([((0,0,z[i]),(0,0,z[i+1]),1e-5*lam) for i in range(n)]); v=M.src(n//2)[:,None]; I=M.solve(f,v); i0=(v.T@I)[0,0]
    print('luong cuc nua song: Z = %.1f %+.1fj ohm (ly thuyet 73.1 +42.5j); E*r/I = %.1f (ly thuyet 60.0)'%((1/i0).real,(1/i0).imag,M.far(f,I)[0]*3/abs(i0)))
    # vòng nhỏ: E = 120 pi^2 * A * I * f^2 / c^2 / r ... = eta k^2 A I/(4 pi r)
    a=.05; N=8; pts=[(0,0)]+[(a*i/N,0) for i in range(1,N+1)]+[(a,a*i/N) for i in range(1,N+1)]+[(a-a*i/N,a) for i in range(1,N+1)]+[(0,a-a*i/N) for i in range(1,N)]; seg=[((*pts[i],0),(*pts[(i+1)%len(pts)],0),1e-4) for i in range(len(pts))]
    f=50e6; M=Mom(seg); v=M.src(3)[:,None]; I=M.solve(f,v); i0=abs((v.T@I)[0,0]); k=2*np.pi*f/c0; print('vong nho 5 cm, 50 MHz: E*r/I = %.4f (ly thuyet %.4f)'%(M.far(f,I)[0]*3/i0,376.73*k*k*a*a/(4*np.pi)))
