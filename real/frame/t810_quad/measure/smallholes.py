import cv2, numpy as np, pickle, sys
PX=10.0; X0,Y1=-40,310
def run(prefix):
    im=cv2.imread(prefix+'_rect.png'); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); v=hsv[...,2]
    vb=cv2.GaussianBlur(v,(0,0),3)
    dark=(vb<110).astype(np.uint8); dark[im.sum(2)==0]=0
    dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    n,lab,st,_=cv2.connectedComponentsWithStats(dark); big=1+np.argmax(st[1:,4])
    plate=(lab==big).astype(np.uint8)
    filled=plate.copy(); cnts,_=cv2.findContours(plate,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled,cnts,-1,1,-1)
    inner=cv2.erode(plate,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))  # >0.7mm inside carbon
    # candidate: bright-ish small blobs within filled plate, not in big holes
    g=cv2.GaussianBlur(v,(0,0),1.5).astype(np.float32)
    loc=cv2.GaussianBlur(g,(0,0),25)
    resp=g-loc
    cand=((resp>35)&(filled>0)).astype(np.uint8)
    cand=cv2.morphologyEx(cand,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    n,lab,st,cen=cv2.connectedComponentsWithStats(cand)
    found=[]
    for i in range(1,n):
        a=st[i,4]
        if not (60<a<2000): continue
        x,y,w,h=st[i,:4]
        if max(w,h)>60: continue
        # refine with Hough in a patch
        cx,cy=cen[i]; R=40
        x0,y0=int(cx-R),int(cy-R)
        patch=cv2.GaussianBlur(v[y0:y0+2*R,x0:x0+2*R],(0,0),1.2)
        c=cv2.HoughCircles(patch,cv2.HOUGH_GRADIENT,1,20,param1=60,param2=12,minRadius=12,maxRadius=24)
        if c is None: continue
        c=c[0]; d=np.hypot(c[:,0]-R,c[:,1]-R); k=np.argmin(d)
        if d[k]>18: continue
        px,py,r=c[k,0]+x0,c[k,1]+y0,c[k,2]
        found.append((X0+(px+0.5)/PX, Y1-(py+0.5)/PX, 2*r/PX, hsv[int(py),int(px)].tolist()))
    vis=im.copy()
    for (x,y,d,_) in found:
        cv2.circle(vis,(int((x-X0)*PX),int((Y1-y)*PX)),int(d/2*PX),(0,0,255),2)
    cv2.imwrite(prefix+'_small.jpg',cv2.resize(vis,None,fx=0.4,fy=0.4))
    pickle.dump(found,open(prefix+'_small.pkl','wb'))
    print(prefix,len(found),'small holes; diam mm',np.round(sorted(f[2] for f in found),1))
for p in sys.argv[1:]: run(p)
