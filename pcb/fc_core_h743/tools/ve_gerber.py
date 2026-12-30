# vẽ lại Gerber độc lập với KiCad
import re,sys,math,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.patches import Polygon,Circle
f,o=sys.argv[1:3]; t=open(f).read(); fig,ax=plt.subplots(figsize=(15.4,11)); ap={}; cur=None; x=y=0; dark=True; reg=False; pts=[]; z=0; un=set(); C={True:'#b5651d',False:'white'}
for m in re.finditer(r'%([^%]*)%|([^*%]+)\*',t):
    e,c=m[1],m[2]
    if e:
        for q in e.split('*'):
            a=re.match(r'\s*ADD(\d+)([^,]+),?(.*)',q)
            if a: ap[a[1]]=(a[2],[float(v) for v in a[3].split('X') if v])
            if 'LPD' in q: dark=True
            if 'LPC' in q: dark=False
        continue
    c=c.strip()
    if c=='G36': reg=True; pts=[]; continue
    if c=='G37':
        if len(pts)>2: z+=1; ax.add_patch(Polygon(pts,color=C[dark],lw=0,zorder=z))
        reg=False; pts=[]; continue
    a=re.fullmatch(r'D(\d\d+)',c)
    if a: cur=ap[a[1]]; continue
    a=re.search(r'(?:X(-?\d+))?(?:Y(-?\d+))?(?:I-?\d+)?(?:J-?\d+)?D0([123])$',c)
    if not a: continue
    nx=int(a[1])/1e6 if a[1] else x; ny=int(a[2])/1e6 if a[2] else y
    if reg:
        if a[3]=='2' and len(pts)>2: z+=1; ax.add_patch(Polygon(pts,color=C[dark],lw=0,zorder=z)); pts=[]
        if a[3]=='2': pts=[]
        pts.append((nx,ny))
    elif a[3]=='1': z+=1; ax.plot([x,nx],[y,ny],color=C[dark],lw=max(cur[1][0],.02)*72*15.4/80,solid_capstyle='round',zorder=z)
    elif a[3]=='3':
        z+=1; n,v=cur
        if n=='C': ax.add_patch(Circle((nx,ny),v[0]/2,color=C[dark],lw=0,zorder=z))
        elif n in 'RO': ax.add_patch(plt.Rectangle((nx-v[0]/2,ny-v[1]/2),v[0],v[1],color=C[dark],lw=0,zorder=z))
        elif n=='RoundRect': ax.add_patch(Polygon([(nx+v[i],ny+v[i+1]) for i in(1,3,5,7)],color=C[dark],lw=v[0]*2*72*15.4/80*0,zorder=z))
        else: un.add(n)
    x,y=nx,ny
ax.set_xlim(98.5,178.5); ax.set_ylim(-108.6,-50.4); ax.set_aspect('equal'); ax.axis('off'); fig.subplots_adjust(0,0,1,1); fig.savefig(o,dpi=60); print(f[-22:],'hinh',z,'khong ve duoc',un)
