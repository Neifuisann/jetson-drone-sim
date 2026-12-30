# Phát xạ 3 m, 30-1000 MHz: bo + 13 cáp dài 30 cm, nguồn đồng pha theo phương pháp lệch cân bằng (imbalance difference).
import pcbnew,numpy as np,sys,collections
from mom import *
b=pcbnew.LoadBoard(sys.argv[1]); tag=sys.argv[2]; mm=1e6; FL=len(sys.argv)>3 and sys.argv[3]=='loc'; LC=.30; CE=.5e-12; CP=float(__import__('os').environ.get('CP','0'))*1e-12
P=lambda p:(p.x/mm-100,p.y/mm-60); nn=lambda o:o.GetNetname().lstrip('/')
W,H,X0,Y0=77,55,0,-8; nx,ny=7,5; gx=np.linspace(0,W,nx+1); gy=np.linspace(Y0,Y0+H,ny+1)
con={f.GetReference():P(f.GetPosition()) for f in b.GetFootprints() if f.GetReference() in ['J%d'%i for i in range(1,15)]}
seg=[];kind=[]; m=lambda x,y:(x*1e-3,y*1e-3,0.)
def add(a,c,r,k): seg.append((a,c,r)); kind.append(k)
for j in range(ny+1):
    for i in range(nx): add(m(gx[i],gy[j]),m(gx[i+1],gy[j]),1.7e-3,('x',i,j))
for i in range(nx+1):
    for j in range(ny): add(m(gx[i],gy[j]),m(gx[i],gy[j+1]),1.7e-3,('y',i,j))
cab={}
used=set()
for r,(x,y) in con.items():
    if r in('J1','J3'): continue          # USB và DEBUG không cắm khi bay
    if min(x,W-x)<min(y-Y0,Y0+H-y): e=(0 if x<W/2 else W); q=min((g for g in gy if (e,g) not in used),key=lambda g:abs(g-y)); p=(e,q); d=(-1 if e==0 else 1,0)
    else: e=(Y0 if y<Y0+H/2 else Y0+H); q=min((g for g in gx if (g,e) not in used),key=lambda g:abs(g-x)); p=(q,e); d=(0,-1 if e==Y0 else 1)
    used.add(p); n=14; L=LC/n; o=np.array(m(*p)); d=np.array([*d,0.])
    for i in range(n): add(tuple(o+d*L*i),tuple(o+d*L*(i+1)),1.2e-3,(r,i)); 
    cab[r]=len(seg)-n
M=Mom(seg)
# hệ số lệch cân bằng h = phần điện tích nằm trên dây khi mọi dây cùng điện thế (bài toán tĩnh điện 2 chiều)
def split(cond):                          # cond: danh sách vật dẫn, mỗi vật là các sợi (x,z,bán kính)
    q=[(x,z,a,i) for i,c in enumerate(cond) for x,z,a in c]; x,z,a,i=map(np.array,zip(*q)); D=np.hypot(x[:,None]-x,z[:,None]-z); D[np.diag_indices(len(x))]=a; s=np.linalg.solve(-np.log(D/1e3),np.ones(len(x))); return np.array([s[i==k].sum() for k in range(len(cond))])/s.sum()
def hflat(n,sig): return split([[(1.25*k,0,.2)] for k in range(n)])[sig].sum()
def strip(xc,w,z,k=24): 
    e=xc+w/2*np.sin(np.linspace(-np.pi/2,np.pi/2,k+1)); return [((e[i]+e[i+1])/2,z,(e[i+1]-e[i])/4) for i in range(k)]
def htrace(d,w,z,Wd,gap=.2,pour=True):    # dây trên mặt phẳng, có mảng GND đổ hai bên cùng lớp (khe gap)
    x=d-Wd/2; g=strip(0,Wd,0,160)
    if pour: g=g+strip(x-w/2-gap-.25,.5,.21,24)+strip(x+w/2+gap+.25,.5,.21,24)
    return split([strip(x,w,z,8),g])[0]
# phổ
rnd=lambda f0:np.sqrt(min(1,2*120e3/f0))       # dữ liệu ngẫu nhiên: công suất trải đều, máy đo chỉ thấy phần trong 120 kHz
def square(f,f0,A,tr,df=120e3): n=np.maximum(f/f0,1); s=np.pi*f*tr; return 2*A/(np.pi*n)*np.minimum(1,1/s)   # đường bao của xung hình thang
def flt(f,on,Ro=35,Z0=120):
    if not on: return Z0/(Ro+Z0)
    w=2j*np.pi*f; zc=1/(w*(CE+CP))+w*.4e-9; Z2=1/(1/Z0+1/zc); Z1=100+Z2; return abs(Z1/(Ro+Z1)*Z2/(100+Z2))
F=np.unique(np.r_[np.arange(30,300,10),np.arange(300,1001,20)])*1e6
src=collections.OrderedDict()             # tên: (vectơ nguồn đơn vị, phổ điện áp đồng pha)
def cable(r,n,sig,amp): src.setdefault(amp[0],[]).append((M.src(cab[r]),lambda f,h=hflat(n,sig),a=amp[1]:h*a(f)))
OPT=set(sys.argv[4].split(',')) if len(sys.argv)>4 else set()
Zs=lambda f:.125+2j*np.pi*f*4e-9
BEAD=(lambda f:abs(Zs(f)/(Zs(f)+120*np.minimum(1,(f/100e6)**.7)))) if 'bead' in OPT else (lambda f:1.)
U=lambda f0,tr:(lambda f:rnd(f0)*square(f,f0,3.3,tr)*np.array([flt(x,FL) for x in np.atleast_1d(f)]))
for i in(4,5,6,7): cable('J4',8,[i],('DShot M1-M8',U(300e3,3e-9))); cable('J5',8,[i],('DShot M1-M8',U(300e3,3e-9)))
for r in('J7','J8','J9','J10','J11'): cable(r,4,[1],('UART TX',U(460e3,10e-9)))
cable('J6',6,[1],('UART TX',U(115e3,10e-9)))
for r,n,k in(('J6',6,(3,4)),('J12',4,(1,2))): cable(r,n,[k[0]],('I2C',U(400e3,10e-9))); cable(r,n,[k[1]],('I2C',U(200e3,10e-9)))
for r in('J13','J14'): cable(r,4,[1,2],('CAN (lech 2 day 5 %)',lambda f:square(f,500e3,2*.05,25e-9)))
# gợn 5 V do bộ hạ áp: dòng vào hình vuông 0,77 A, 1,5 MHz, qua ESL 0,45 nH của C7+C5
Iin=lambda f:square(f,1.5e6,.77,3e-9); V5=lambda f:Iin(f)*np.hypot(.003,2*np.pi*f*(.45e-9 if 'c100n' not in OPT else .28e-9))
cable('J2',6,[0,1],('Gon 5 V ra cap POWER',lambda f:V5(f)*abs((.005+2j*np.pi*f*1e-9)/(.045+2j*np.pi*f*2.5e-9))))
for r in('J6','J7','J8','J9','J10','J11','J12','J13','J14'): cable(r,4,[0],('Gon 5 V ra cac cong',lambda f:V5(f)*abs((.005+2j*np.pi*f*1e-9)/(.125+2j*np.pi*f*4e-9))*BEAD(f)))
def onboard(name,a,c,w,z,V,over=None):     # dây trên bo: +hV ở đầu, -hV ở cuối, theo chiều dài hơn
    ax=0 if abs(a[0]-c[0])>=abs(a[1]-c[1]) else 1; dw=((a[1]+c[1])/2-Y0,H) if ax==0 else ((a[0]+c[0])/2,W); h=htrace(dw[0],w,z,dw[1]); v=np.zeros(M.nb)
    for q,s in((a[ax],1),(c[ax],-1)):
        g=gx if ax==0 else gy; i=int(np.clip(np.searchsorted(g,q)-1,0,len(g)-2)); 
        fr=(q-g[i])/(g[i+1]-g[i]); 
        for k,kd in enumerate(kind):
            if kd[0]=='xy'[ax]:
                j=kd[1] if ax==0 else kd[2]
                if j==i: v+=s*M.src(k)
    print('   h(%s) = %.5f'%(name,h)) if name not in src else None
    if a[ax]!=c[ax] and not v.any(): v=np.sum([M.src(k) for k,kd in enumerate(kind) if kd[0]=='xy'[ax] and (kd[1] if ax==0 else kd[2])==i],0)*abs(a[ax]-c[ax])/(g[1]-g[0])
    src.setdefault(name,[]).append((v,lambda f:h*V(f)))
def ends(net):
    t=[P(q) for x in b.GetTracks() if nn(x)==net for q in(x.GetStart(),x.GetEnd())]; t=np.array(t); D=((t[:,None]-t)**2).sum(2); i=np.unravel_index(D.argmax(),D.shape); return t[i[0]],t[i[1]]
CK=24e6; TR=10e-9        # PX4 fmu-v6c: 240 MHz/(2x5), chân SDMMC2 để OSPEED = 0
sd=lambda f0,tr:(lambda f:square(f,f0,3.3,tr))
onboard('The nho',*ends('SD_CK'),.15,.21,sd(CK,TR))
for n in('SD_CMD','SD_D0','SD_D1','SD_D2','SD_D3'): onboard('The nho',*ends(n),.15,.21,(lambda f:rnd(CK/2)*square(f,CK/2,3.3,TR)))
for n,f0 in(('SPI1_SCK',10e6),('SPI1_MOSI',5e6),('SPI1_MISO',5e6)): onboard('SPI cam bien',*ends(n),.15,.21,(lambda f,f0=f0,n=n:(1 if 'SCK' in n else rnd(f0))*square(f,f0,3.3,10e-9)))
p=[P(q.GetPosition()) for q in b.GetPads() if nn(q)=='SW']; p=np.array(p); print('   nut SW',p.round(1).tolist()); onboard('Bo ha ap (nut SW)',p.min(0)-[.5,0],p.max(0)+[.5,0],2.2,.21,lambda f:square(f,1.5e6,5,2e-9))
VV=np.array([v for l in src.values() for v,_ in l]).T; own=[k for k,l in src.items() for _ in l]; amp=np.array([a(F)*np.ones(len(F)) for l in src.values() for _,a in l])
E=np.zeros((len(F),VV.shape[1]))
from concurrent.futures import ThreadPoolExecutor
def one(i): 
    f=F[i]; I=M.solve(f,VV); return M.far(f,I)
with ThreadPoolExecutor(4) as ex: E=np.array(list(ex.map(one,range(len(F)))))*10**(5/20)   # +5 dB: mặt đất phản xạ trong phòng đo
db=lambda x:20*np.log10(np.maximum(x,1e-12)/1e-6); lim=np.where(F<230e6,40,47)
out={k:np.sqrt(sum((E[:,i]*amp[i])**2 for i,o in enumerate(own) if o==k)) for k in src}; tot=np.sqrt(sum(v**2 for v in out.values()))
print('[%s] bo loc: %s | an ten: %d doan'%(tag,FL,len(seg)))
for k,v in list(out.items())+[('TONG',tot)]:
    i=(db(v)-lim).argmax(); bd=lambda lo,hi:db(v[(F>=lo*1e6)&(F<hi*1e6)]).max(); print('%-24s cao hon muc B nhieu nhat %+5.1f dB o %3.0f MHz | dinh dBuV/m 30-230: %5.1f, 230-1000: %5.1f'%(k,(db(v)-lim)[i],F[i]/1e6,bd(30,230),bd(230,1001)))
np.savez('emi_%s.npz'%tag,F=F,tot=tot,lim=lim,**{'k_'+k:v for k,v in out.items()})
if FL: print('bo loc giam (dB) o 30/100/300/1000/1575 MHz:',[round(20*np.log10(flt(f*1e6,1)/flt(f*1e6,0)),1) for f in(30,100,300,1000,1575)])
