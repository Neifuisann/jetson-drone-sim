# TLV62569 đóng cắt từng chu kỳ. TI ghi kiểu điều khiển COT; phần bù gợn bên trong không công bố nên ở đây là giả định
import numpy as np
def sim(co,cff=0,vin=4.85,l=2.2e-6*.8,i0=.1,i1=.8,esr=.003,ripg=.012,T=500e-6,dt=4e-9):
    R1,R2=162e3,36e3; ton=3.3/vin/1.5e6; n=int(T/dt); v=np.empty(n); vc=3.3; il=i0; on=False; te=-1; off=0; xr=0.; vcf=2.7; integ=0.; rip=0.
    for k in range(n):
        t=k*dt; io=i1 if 150e-6<t<330e-6 else i0; vo=vc+esr*(il-io); v[k]=vo
        if cff: fb=vo-vcf; vcf+=dt/cff*((vo-fb)/R1*-1+fb/R2)
        else: fb=vo*R2/(R1+R2)
        sw=(vin-il*.1) if on else (-il*.06 if il>0 else vo)
        rip+=dt*(((sw-vo)/l*ripg/.3)-rip/3e-6)          # gợn mô phỏng dòng cuộn cảm, lọc thông cao 3 us
        integ+=dt*(.6-fb)/15e-6; integ=min(.03,max(-.03,integ))
        if on:
            if t-te>=ton and (fb+rip>=.6+integ or t-te>3*ton) or il>3: on=False; off=t
        elif t-off>90e-9 and fb+rip<.6+integ: on=True; te=t
        il+=dt*(sw-vo-il*.05)/l; il=max(il,0) if not on else il; vc+=dt*(il-io)/co
    t=np.arange(n)*dt; a=v[(t>300e-6)&(t<329e-6)]; return v[t>140e-6].min(),v[t>140e-6].max(),a.mean(),np.ptp(a)
from concurrent.futures import ProcessPoolExecutor as PP
def job(a): return a,sim(*a)
if __name__=='__main__':
    with PP(5) as ex:
        for a,r in ex.map(job,[(20e-6,),(30e-6,),(40e-6,),(30e-6,22e-12),(30e-6,47e-12),(20e-6,22e-12)]): print('buck: C hieu dung %.0f uF, Cff %2.0f pF: buoc tai 0,1->0,8->0,1 A: min %.3f max %.3f V (%.1f %%/+%.1f %%), tb %.3f, gon %.1f mVpp'%(a[0]*1e6,(a[1] if len(a)>1 else 0)*1e12,r[0],r[1],(r[0]/3.3-1)*100,(r[1]/3.3-1)*100,r[2],r[3]*1e3))
