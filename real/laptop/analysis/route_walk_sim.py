#!/usr/bin/env python3
"""A made-up walk A -> B -> A through the world indoor_long (110 m each way), to test route_map.py against the truth.

Usage: scripts/ros.sh python3 real/laptop/analysis/route_walk_sim.py [seeds]
Scans like the S2's in the hall (6 a second, about 40 points, few beyond 7 m), the carrier hides 70 deg, two people walk in the corridor.
EKF: heading drifts 1 deg in 80 s (median, like the flights since 2026-12-21), 2 % scale, slow drift of the speed.
"""
import sys,math,numpy as np
import os
R=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..','..'))+'/';sys.path[:0]=[R+'real/laptop',R+'real/jetson',R+'real/loopclose',R+'sim/tools']
import make_long_route as w
def segs():
    S=[tuple(map(float,q)) for q in w.WALLS]
    for b in w.BOXES:
        x,y,a,c=b[:4];x0,x1,y0,y1=x-a/2,x+a/2,y-c/2,y+c/2;S+=[(x0,y0,x1,y0),(x1,y0,x1,y1),(x1,y1,x0,y1),(x0,y1,x0,y0)]
    return np.array(S)
def cast(S,o,ang):
    d=np.stack([np.cos(ang),np.sin(ang)],1);a=S[:,:2];e=S[:,2:]-a;q=a-o
    den=d[:,None,0]*e[None,:,1]-d[:,None,1]*e[None,:,0];den=np.where(abs(den)<1e-9,1e-9,den)
    t=(q[None,:,0]*e[None,:,1]-q[None,:,1]*e[None,:,0])/den;u=(q[None,:,0]*d[:,None,1]-q[None,:,1]*d[:,None,0])/den
    return np.where((t>0)&(u>=0)&(u<=1),t,1e9).min(1)
def make(seed=0,speed=0.8,people=2,yaw_drift=1.0,scale=0.02,rng_scale=1.0,still=8.0,way=((0,0),(56.5,0),(56.5,38),(40,38),(56.5,38),(56.5,0),(0,0))):
    r=np.random.default_rng(seed);S=segs();dt=1/6.06
    way=np.array(way,float)
    pos=[];yaw=[]
    for a,b in zip(way[:-1],way[1:]):
        L=np.hypot(*(b-a));n=int(L/speed/dt);pos+=[a+(b-a)*k/n for k in range(n)];yaw+=[math.atan2(*(b-a)[::-1])]*n
    k=int(still/dt);pos=np.array([pos[0]]*k+pos+[way[-1]]*k);yaw=np.unwrap(np.array([yaw[0]]*k+yaw+[yaw[-1]]*k))
    f=np.ones(9)/9;yaw=np.convolve(np.pad(yaw,4,'edge'),f,'valid')+0.10*np.sin(np.arange(len(yaw))*dt*1.3)
    pos=pos+np.c_[0.15*np.sin(np.arange(len(pos))*dt*.5),0.15*np.sin(np.arange(len(pos))*dt*.37)]
    t=np.arange(len(pos))*dt;LL=[];ph=r.uniform(0,100,people)
    for i in range(len(t)):
        A=S
        for p in range(people):   # people walking up and down the first corridor
            x=20+abs(((t[i]*0.9+ph[p])%60)-30);y=(-1)**p*0.8;A=np.vstack([A,[(x-.2,y,x+.2,y),(x,y-.2,x,y+.2)]])
        ang=r.uniform(-math.pi,math.pi,500);R0=cast(A,pos[i],ang+yaw[i]);R0=R0+r.normal(0,1,500)*np.maximum(.04,.01*R0)
        keep=(R0<12)&(R0>.35)&(r.random(500)<0.17*rng_scale*np.exp(-(R0/7)**2))&(abs(((ang-math.pi)+math.pi)%(2*math.pi)-math.pi)>math.radians(35))  # carrier behind
        LL.append(np.c_[R0[keep]*np.cos(ang[keep]),R0[keep]*np.sin(ang[keep])])
    # heading drift: random walk of the rate, ~yaw_drift deg median change in 80 s; position from drifting speed
    n=len(t);dr=np.cumsum(r.normal(0,1,max(n,1000)));dr=np.radians(dr/np.median(abs(dr[int(80/dt):]-dr[:-int(80/dt)]))*yaw_drift)[:n];ey=yaw+dr
    dp=np.diff(pos,axis=0);c,s=np.cos(dr[:-1]),np.sin(dr[:-1]);v=np.c_[c*dp[:,0]-s*dp[:,1],s*dp[:,0]+c*dp[:,1]]*(1+scale)+np.cumsum(r.normal(0,.0004,(n-1,2)),0)*dt+r.normal(0,.004,(n-1,2))
    ek=np.vstack([[0,0],np.cumsum(v,0)])
    return dict(t=t,L=LL,ekf=np.c_[ek,ey,np.full(n,1.1)]),np.c_[pos,yaw]
def err(P,X,near=6.0,t=None):
    """rigid fit on the first metres (that is what hanging on to the hall does), then error"""
    m=np.hypot(*(X[:,:2]-X[0,:2]).T)<near;a=P[m,:2]-P[m,:2].mean(0);b=X[m,:2]-X[m,:2].mean(0)
    th=math.atan2((a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum(),(a*b).sum());c,s=math.cos(th),math.sin(th);Q=(P[:,:2]-P[m,:2].mean(0))@np.array([[c,s],[-s,c]])+X[m,:2].mean(0)
    return np.hypot(*(Q-X[:,:2]).T)
S=segs()
def dist(Q):
    a=S[:,:2];e=S[:,2:]-a;L2=(e**2).sum(1)
    u=np.clip(((Q[:,None]-a)*e).sum(2)/L2,0,1);return np.sqrt((((a+u[...,None]*e)-Q[:,None])**2).sum(2)).min(1)
W=np.concatenate([np.array(s[:2])+np.linspace(0,1,int(np.hypot(*(s[2:]-s[:2]))/.03)+2)[:,None]*(s[2:]-s[:2]) for s in S])
def hall_map(hb):
  hall=hb.sl.GridMap.build(W[W[:,0]<15.2],res=.05,min_hits=1)
  po=np.array([[k,x,y,0] for k,(x,y) in enumerate([(0,0),(4,0),(8,1),(12,0),(0,4),(8,-4)])],float)
  hall.extra={'poses':po,'rmax':np.array(11.5),'start':np.array([[0.,0.]])}
  return hall
if __name__=='__main__':
    import io,contextlib,route_map as rm,hall_map_build as hb
    hall=hall_map(hb)
    for sd in range(int(sys.argv[1]) if len(sys.argv)>1 else 3):
        run,X=make(sd)
        with contextlib.redirect_stdout(io.StringIO()): z=rm.solve(run)
        y=dict(z,pose=run['ekf'][[int(np.argmin(abs(run['t']-t))) for t in z['t']],:3]);print('EKF alone: both ways %.2f m %.0f%%'%(lambda r:(r[0],100*r[1]))(rm.both_ways(y)))
        print('seed',sd,'both ways %.2f m %.0f%%'%(lambda r:(r[0],100*r[1]))(rm.both_ways(z)),end=' ')
        try: g,poses,st=rm.join(z,run,hall)
        except SystemExit as e: print(e);continue
        Q=hb.sl._grid_occ_pts(g,dtype=float);far=Q[(Q[:,0]>35)&(Q[:,1]>30)];mid=Q[(Q[:,0]>15.5)&(Q[:,1]<5)]
        b=z['pose'][np.argmin(np.hypot(*(z['ekf'][:,:2]-run['ekf'][len(X)//2,:2]).T))]
        print('start err %.2f | wall error corridor %.2f, B room %.2f (median) | B by map %.2f %.2f true %.2f %.2f'%(np.hypot(*(st[:2]-X[0,:2])),np.median(dist(mid)),np.median(dist(far)),b[0],b[1],X[len(X)//2,0],X[len(X)//2,1]),flush=True)
