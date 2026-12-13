#!/usr/bin/env python3
"""Replay PX4 v1.18 Battery::estimateStateOfCharge (src/lib/battery/battery.cpp) on a ULog with candidate
battery params and print when LOW / CRITICAL / EMERGENCY would first latch (PX4 keeps the worst level while armed).

  python3 real/laptop/bat_replay_v118.py data_bench/fclog/log142_20000101_071012.ulg

v1.18: SOC = min(1 - used mAh / BAT1_CAPACITY, a blend pulled toward the voltage estimate), 100 Hz, 1 s filter on
the load-corrected cell voltage; BAT1_R_INTERNAL -1 uses the logged online estimate. Edit `sets` below to try values.
Written 2026-12-12 for real/params/kakuteh7_px4_bat_low_log142.params."""
import sys
import numpy as np
from pyulog import ULog
def load(f):
    u=ULog(f); T0=u.start_timestamp
    b=[d.data for d in u.data_list if d.name=='battery_status' and d.multi_id==0][0]
    ld=[d.data for d in u.data_list if d.name=='vehicle_land_detected'][0]
    t=(b['timestamp']-T0)/1e6; tl=(ld['timestamp']-T0)/1e6; air=tl[~ld['landed'].astype(bool)]
    return t,b['voltage_v'],b['current_a'],b['internal_resistance_estimate'],(air[0],air[-1])
def sim(t,V,I,Rlog,R,ve,vc,cap,thr):
    tt=np.arange(t[0],t[-1],0.01); v=np.interp(tt,t,V); i=np.interp(tt,t,I); rl=np.interp(tt,t,Rlog)
    a=0.01/(1+0.01)  # 1 s first-order
    cf=None; soc=None; used=0; warn=0; first={}
    out=[]
    for k in range(len(tt)):
        r=rl[k] if R<0 else R
        cv=v[k]/4+(r*i[k] if i[k]>0 else 0)
        cf=cv if cf is None else cf+a*(cv-cf)
        sv=np.clip((cf-ve)/(vc-ve),0,1)
        dm=i[k]*1e3*0.01/3600; used+=dm
        if soc is None: soc=sv
        w=3e-2*(1-sv); soc=(1-w)*soc+w*sv; soc-=dm/cap; soc=max(soc,0)
        soc=min(soc,max(1-used/cap,0))
        lvl=3 if soc<thr[2] else 2 if soc<thr[1] else 1 if soc<thr[0] else 0
        for n,L in ((1,'LOW'),(2,'CRIT'),(3,'EMERG')):
            if lvl>=n and L not in first: first[L]=tt[k]
        if k%1000==0: out.append((tt[k],soc,sv,used))
    return first,out
f=sys.argv[1]; t,V,I,Rl,air=load(f)
print(f.split('/')[-1],'airborne %.0f-%.0f s'%air, 'used at land %.0f mAh'%(np.trapz(I[(t>=air[0])&(t<=air[1])],t[(t>=air[0])&(t<=air[1])])/3.6+0))
sets={'flown (3.3/4.2, R est, 4500, .22/.05/.05)':(-1,3.3,4.2,4500,(.22,.05,.05)),
      'A cap only (3.3/4.2, R est, 3300, .15/.07/.03)':(-1,3.3,4.2,3300,(.15,.07,.03)),
      'B (3.5/4.05, R 0.0075, 3300, .15/.07/.03)':(0.0075,3.5,4.05,3300,(.15,.07,.03)),
      'C (3.5/4.05, R est, 3300, .15/.07/.03)':(-1,3.5,4.05,3300,(.15,.07,.03))}
for n,(R,ve,vc,cap,thr) in sets.items():
    first,out=sim(t,V,I,Rl,R,ve,vc,cap,thr)
    print('  %-48s'%n, ' '.join('%s %.0f s (%.1f min air)'%(k,v,(v-air[0])/60) for k,v in first.items()) or 'none')
