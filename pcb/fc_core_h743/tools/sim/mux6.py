# TPS2116 trong bốn tình huống: tụt áp khi bay, rút POWER, cắm lại POWER, hai nguồn gần bằng nhau. Mô hình trong mux6.c (bước 2 ns)
import ctypes as C,numpy as np,os
from concurrent.futures import ThreadPoolExecutor
L=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'mux6.so')); D=C.c_double; A=C.POINTER(D); L.sim.argtypes=[C.c_int,A,C.c_int,A,C.c_int]+[D]*14+[A,A,C.c_int]
def sim(mode,P,U,T,I,cut=9.,Vth=4.3,Vh=4.5,hys=0.,Ron=.055,Cb=.75e-6,Co=16e-6,R1=.06,L1=.3e-6,R2=.25,L2=1e-6,Imax=12.,ntr=0):
    p=np.array(P,float).ravel(); u=np.array(U,float).ravel(); o=np.zeros(4); tr=np.zeros((max(ntr,1),4)); g=lambda a:a.ctypes.data_as(A)
    L.sim(mode,g(p),len(p)//2,g(u),len(u)//2,cut,T,I,Vth,Vh,hys,Ron,Cb,Co,R1,L1,R2,L2,Imax,g(o),g(tr),ntr); return (*o,tr)
K=lambda v:[(0,v),(1,v)]
if __name__=='__main__':
    ex=ThreadPoolExecutor(8); dip=[(0,5.2),(2e-4,5.2),(5e-4,4.2),(8e-4,4.2),(1e-3,5.2)]
    print('1) dang bay, khong USB, POWER tut 5,2 -> 4,2 V roi hoi:')
    for n,m,v in(('uu tien, nguong 4,30',0,4.3),('lay nguon cao hon',1,0)): r=sim(m,dip,K(0),1.3e-3,1.6,Vth=v,Vh=v*1.047); print('   %-24s thap nhat %.2f V, chuyen %d'%(n,r[0],r[1]))
    print('2) rut POWER, con USB:')
    for i in(1.,1.6): r=sim(1,K(5.3),K(5.),6e-4,i,cut=2e-4); print('   %.1f A: thap nhat %.2f, cao nhat %.2f V, chuyen %d'%(i,r[0],r[3],r[1]))
    print('3) cap POWER len khi dang chay USB:')
    for i in(1.,1.6): r=sim(1,[(0,0),(2e-4,0),(7e-4,5.3),(1,5.3)],K(5.),2e-3,i); print('   %.1f A: thap nhat %.2f, cao nhat %.2f V, chuyen %d'%(i,r[0],r[3],r[1]))
    for h in(0.,.05):
        print('4) hai nguon cung co, POWER 5,2 V, tre bo so %.0f mV:'%(h*1e3)); us=np.arange(4.9,5.86,.08); 
        for i in(.4,1.,1.6):
            R=list(ex.map(lambda u:sim(1,K(5.2),K(u),1e-3,i,hys=h),us)); print('   %.1f A | USB:'%i,' '.join('%.2f'%u for u in us),'\n     thap nhat: ',' '.join('%.2f'%r[0] for r in R),'\n     chuyen/ms: ',' '.join('%4d'%r[1] for r in R))
