import numpy as np, cv2, pickle, sys
PX=10.0; R=120
def run(name):
    s=np.load(name+'_gsym.npy')
    carbon_lvl=np.median(s[(s>10)&(s<90)]); paper=np.percentile(s[s>150],50)
    thr=(carbon_lvl+paper)/2
    plate=(cv2.GaussianBlur(s,(0,0),2)<thr).astype(np.uint8)
    n,lab,st,_=cv2.connectedComponentsWithStats(plate); big=1+np.argmax(st[1:,4]); plate=(lab==big).astype(np.uint8)
    cnts,hier=cv2.findContours(plate,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); hier=hier[0]
    oi=int(np.argmax([cv2.contourArea(c) if hier[i][3]<0 else 0 for i,c in enumerate(cnts)]))
    outline=cnts[oi][:,0,:]
    feats=[]
    for i,c in enumerate(cnts):
        if hier[i][3]!=oi: continue
        a=cv2.contourArea(c)/PX**2
        (x,y),r=cv2.minEnclosingCircle(c)
        circ=a/(np.pi*(r/PX)**2)
        feats.append(dict(kind='cut',x=(x+0.5)/PX-R,y=R-(y+0.5)/PX,area=a,d_eq=2*np.sqrt(a/np.pi),circ=circ,pts=c[:,0,:]))
    # small holes: local contrast blobs inside the plate
    inside=cv2.erode(plate,np.ones((5,5),np.uint8))
    bg=cv2.medianBlur(np.clip(s,0,255).astype(np.uint8),31).astype(np.float32)
    resp=cv2.GaussianBlur(s,(0,0),1)-bg
    blob=((resp>18)&(inside>0)).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(blob)
    for i in range(1,n):
        a=st[i,4]/PX**2
        if a<1.5 or a>40: continue
        w,h=st[i,2]/PX,st[i,3]/PX
        if max(w,h)>8 or max(w,h)/max(min(w,h),0.1)>1.6: continue
        m=(lab==i)
        # weighted centroid on response
        ys,xs=np.nonzero(m); wts=resp[m]
        cx=(xs*wts).sum()/wts.sum(); cy=(ys*wts).sum()/wts.sum()
        peak=s[m].max()
        feats.append(dict(kind='small',x=(cx+0.5)/PX-R,y=R-(cy+0.5)/PX,area=a,d_eq=2*np.sqrt(a/np.pi),peak=peak))
    # outline in mm
    out_mm=np.c_[(outline[:,0]+0.5)/PX-R, R-(outline[:,1]+0.5)/PX]
    pickle.dump(dict(outline=out_mm,feats=feats,thr=thr),open(name+'_vec.pkl','wb'))
    print(name,'carbon %.0f paper %.0f thr %.0f'%(carbon_lvl,paper,thr),' outline bbox',np.round(out_mm.min(0),2),np.round(out_mm.max(0),2))
    q=[f for f in feats if f['x']>=-0.6 and f['y']>=-0.6]
    for f in sorted(q,key=lambda f:(f['kind'],-f['y'],f['x'])):
        print('  %-5s x %7.2f y %7.2f d_eq %5.2f area %7.1f %s'%(f['kind'],f['x'],f['y'],f['d_eq'],f['area'], ('circ %.2f'%f['circ']) if 'circ' in f else ('peak %.0f'%f['peak'])))
    vis=cv2.cvtColor(np.clip(s,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    for f in feats:
        p=(int((f['x']+R)*PX),int((R-f['y'])*PX))
        if f['kind']=='small': cv2.circle(vis,p,int(f['d_eq']/2*PX),(0,0,255),2)
        else: cv2.drawContours(vis,[f['pts'].reshape(-1,1,2)],-1,(0,255,0),2)
    cv2.drawContours(vis,[outline.reshape(-1,1,2)],-1,(255,0,0),2)
    cv2.imwrite(name+'_vec.jpg',cv2.resize(vis,None,fx=0.4,fy=0.4))
for n in sys.argv[1:]: run(n)
