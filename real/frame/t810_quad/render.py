import trimesh, numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
def show(ax, m, col, el, az, lim=None, alpha=1.0):
    n=m.face_normals; light=np.array([0.3,-0.5,0.8]); light/=np.linalg.norm(light)
    sh=0.35+0.65*np.clip(n@light,0,1)
    c=np.array(matplotlib.colors.to_rgb(col))[None]*sh[:,None]
    pc=Poly3DCollection(m.triangles,facecolors=np.c_[c,np.full(len(c),alpha)],edgecolors='none')
    ax.add_collection3d(pc)
    b=m.bounds if lim is None else lim
    c0=(b[0]+b[1])/2; r=(b[1]-b[0]).max()/2
    ax.set_xlim(c0[0]-r,c0[0]+r); ax.set_ylim(c0[1]-r,c0[1]+r); ax.set_zlim(c0[2]-r,c0[2]+r)
    ax.view_init(el,az); ax.set_box_aspect((1,1,1)); ax.set_axis_off()
