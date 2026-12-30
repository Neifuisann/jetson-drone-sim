import pcbnew,numpy as np,collections,sys,re
b=pcbnew.LoadBoard(sys.argv[1]); mm=1e6; fp={f.GetReference():f for f in b.GetFootprints()}; nn=lambda o:o.GetNetname().lstrip('/')
P=lambda p:np.array([p.x/mm-100,p.y/mm-60])
# --- trở kháng nguồn 3,3 V nhìn từ MCU
f=np.logspace(4,8.5,400); w=2j*np.pi*f; pos=P(fp['U1'].GetPosition())
def cap(C,esr,L): return esr+w*L+1/(w*C)
Y=1/(.01+w*2.2e-6*0.02+w*60e-9)   # nguồn: điện trở vòng kín nhỏ, mất tác dụng trên ~100 kHz
n=0
for r,g in fp.items():
    if r[0]=='C' and {'+3.3V','GND'}=={nn(p) for p in g.Pads()}:
        v=g.GetValue(); C=float(v[:-2])*(1e-6 if 'u' in v else 1e-9); C*=.6 if C>1e-6 else .9; d=np.hypot(*(P(g.GetPosition())-pos)); L=(1.0 if C>1e-6 else .8)*1e-9+.12e-9*max(0,d-9); Y=Y+1/cap(C,.004 if C>1e-6 else .02,L); n+=1
Z=abs(1/(Y+w*140e-12)); 
print('PDN 3,3 V: %d tu; |Z| lon nhat 10 kHz-1 MHz %.0f mOhm, 1-30 MHz %.0f mOhm, o 100 MHz %.0f mOhm (muc tieu 500 mOhm: 0,2 A x 0,5 = 100 mV)'%(n,1e3*Z[f<1e6].max(),1e3*Z[(f>1e6)&(f<3e7)].max(),1e3*Z[np.argmin(abs(f-1e8))]))
vdd=[(p.GetNumber(),P(p.GetPosition())) for p in fp['U1'].Pads() if nn(p)=='+3.3V']; cs=[(r,P(p.GetPosition())) for r,g in fp.items() if r[0]=='C' for p in g.Pads() if nn(p)=='+3.3V']
print('chan VDD -> tu gan nhat (mm):',{a:(min(cs,key=lambda c:np.hypot(*(c[1]-q)))[0],round(min(np.hypot(*(c[1]-q)) for c in cs),1)) for a,q in vdd})
# --- xuyên âm: đoạn chạy song song cùng lớp, khe < 0,45 mm
S=collections.defaultdict(list)
for t in b.GetTracks():
    if t.GetClass()!='PCB_VIA': S[t.GetLayer()].append((nn(t),P(t.GetStart()),P(t.GetEnd()),t.GetWidth()/mm))
PW={'GND','+3.3V','+5V','5V_PER','3V3_SENS','VBUS','PM_5V','+3.3VA','VBUS_CONN'}
cp=collections.defaultdict(float)
for l,s in S.items():
    s=[x for x in s if x[0] not in PW]
    for i,(n1,a,c,w1) in enumerate(s):
        u=c-a; L=np.hypot(*u)
        if L<.3: continue
        u=u/L
        for n2,d,e,w2 in s[i+1:]:
            if n1==n2: continue
            g=e-d; M=np.hypot(*g)
            if M<.3 or abs(abs(u@g)/M-1)>.005: continue
            D=abs(u[0]*(d-a)[1]-u[1]*(d-a)[0]); gap=D-(w1+w2)/2
            if gap>.45: continue
            t0,t1=sorted(((d-a)@u,(e-a)@u)); ov=min(L,t1)-max(0,t0)
            if ov>0: cp[tuple(sorted((n1,n2)))]+=ov/(1+(D/.2104)**2)*2*6e-3/2.0   # tỉ lệ NEXT chưa bão hoà, sườn 2 ns, 6 ps/mm
AG=re.compile('SPI1_(SCK|MOSI|MISO)|SD_|M[1-8]$|_TX$|SWCLK|SW$'); VI=re.compile('BATT|ESC._|HSE|NRST|^FB$|SENSE|USB|I2C._SCL|DRDY|CURRENT|VOLTAGE|SPI1_SCK|SD_CK|BOOT0')
r=sorted(((v*3300,k) for k,v in cp.items()),reverse=True); print('xuyen am lon nhat (mV, uoc luong tran, suon 2 ns):',[(round(v),*k) for v,k in r[:8]])
print('  vao day nhay:',[(round(v),*k) for v,k in r if (AG.search(k[0]) and VI.search(k[1])) or (AG.search(k[1]) and VI.search(k[0]))][:10])
# --- via đổi lớp của dây nhanh: via GND gần nhất
gv=np.array([P(t.GetPosition()) for t in b.GetTracks() if t.GetClass()=='PCB_VIA' and nn(t)=='GND']); far=[]
for t in b.GetTracks():
    if t.GetClass()=='PCB_VIA' and re.match('SPI1|SD_|IMU._.*CS',nn(t)): d=np.hypot(*(gv-P(t.GetPosition())).T).min(); far.append((round(d,2),nn(t),*P(t.GetPosition()).round(1)))
far.sort(reverse=True); print('via day nhanh cach via GND gan nhat (mm), xa nhat:',far[:4],'| so via',len(far))
# --- chiều dài và thời gian trễ
Ln=collections.Counter()
for t in b.GetTracks():
    if t.GetClass()!='PCB_VIA': Ln[nn(t)]+=t.GetLength()/mm
sd=[Ln['SD_'+x] for x in('CK','CMD','D0','D1','D2','D3')]; print('SD lech dai %.0f mm = %.0f ps (chu ky 20 ns); day dai nhat nhanh %.0f mm: tre %.2f ns, nguong can dien tro noi tiep khi suon < %.1f ns'%(max(sd)-min(sd),(max(sd)-min(sd))*6,max(sd),max(sd)*6e-3,max(sd)*12e-3))
# --- từ trường ở la bàn do dòng trên bo
import glob
tag=sys.argv[2]; c=P(fp['U9'].GetPosition()); Zl=[0,.24,1.32,1.55]; tot=np.zeros(3); out={}
for q in glob.glob('ir_%s_*.npz'%tag):
    z=np.load(q); F=z['F'].astype(float); H=float(z['H']); B=np.zeros(3); ny,nx=F.shape[2:]; X=(np.arange(nx)+.5)*H-c[0]; Y=(np.arange(ny)+.5)*H-8-c[1]; X,Y=np.meshgrid(X,Y)
    for l in range(4):
        rx,ry,rz=-X,-Y,.5+Zl[l]; r3=(rx**2+ry**2+rz**2)**1.5; kx,ky=F[l]; k=1e-7*H*H*1e-6/(1e-9)*1e-3*1e3   # A/mm, mm -> T
        k=1e-7*1e3*(H*1e-3)**2*1e-3/1e-9
        B+=k*np.array([(ky*rz/r3).sum(),(-kx*rz/r3).sum(),(kx*ry/r3-ky*rx/r3).sum()])
    out[q[len('ir_%s_'%tag):-4]]=np.round(B*1e7,1); tot+=B   # mG
print('tu truong o U9 (mG; Trai Dat ~450 mG): tong %.1f mG = %.1f do lech toi da |'%(np.linalg.norm(tot)*1e7,np.degrees(np.arctan(np.linalg.norm(tot[:2])*1e7/390))),{k:list(v) for k,v in out.items()})
