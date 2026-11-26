import sys, numpy as np, cv2
import plate_frame as P
def run(out, *specs):
    acc=0; n=0
    for spec in specs:
        prefix,nx,ny=spec.split(':'); nadir=np.array([float(nx),float(ny)])
        mask,im=P.carbon_mask(prefix); poly=P.outline_poly(mask,nadir)
        (cx,cy,th),_=P.align(poly)
        v=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,2].astype(np.float32)
        # sample at the mid-thickness (half the parallax) for holes
        P.g=(P.H_CAM-P.T/2)/P.H_CAM
        acc=acc+P.resample(v,nadir,cx,cy,th); n+=1
        P.g=(P.H_CAM-P.T)/P.H_CAM
        np.save(prefix+'_align.npy',[cx,cy,th])
    a=acc/n
    s=(a+a[:,::-1]+a[::-1,:]+a[::-1,::-1])/4
    np.save(out+'_gsym.npy',s)
    cv2.imwrite(out+'_gsym.png',np.clip(s,0,255).astype(np.uint8))
run(*sys.argv[1:])
