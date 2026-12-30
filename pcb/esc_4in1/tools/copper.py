#!/usr/bin/python3
"""Approximate the DC spreading resistance of In2 phase strips between via fields.
Reads filled KiCad geometry. No tracks, outer layers, via resistance or pad losses.
Run from pcb/esc_4in1 after DRC refill. Requires pcbnew, cv2, scipy, numpy.
"""
import sys
import pcbnew as pcb
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


def solve(zone, vias, step, reverse=False, layer=pcb.In2_Cu, contact=None):
    # Rasterize with oversampling so a raster boundary does not add a full grid cell.
    polygons=zone.GetFilledPolysList(layer)
    box=zone.GetBoundingBox()
    origin=np.array([box.GetLeft(),box.GetTop()])/1e6 - .5
    wh=np.ceil(np.array([box.GetWidth(),box.GetHeight()])/1e6+1).astype(int)
    scale=round(1/step)
    oversample=5
    raster=np.zeros(tuple(wh[::-1]*scale*oversample),dtype=np.uint8)
    for j in range(polygons.OutlineCount()):
        outline=polygons.Outline(j)
        assert polygons.HoleCount(j)==0
        pts=np.array([(outline.CPoint(k).x,outline.CPoint(k).y) for k in range(outline.PointCount())])/1e6
        cv2.fillPoly(raster,[np.rint((pts-origin)*scale*oversample).astype('int32')],1)
    mask=raster[2::oversample,2::oversample].astype(bool)
    src=np.zeros(mask.shape,dtype=np.uint8)
    dst=src.copy()
    for v in vias:
        if not v.IsOnLayer(layer) or v.GetNetname()!=zone.GetNetname():continue
        pos=np.array([v.GetPosition().x,v.GetPosition().y])/1e6
        x=pos[0]-100
        if reverse:x=77-x
        if contact:
            group=contact(round(x,3),round(pos[1]-52,3))
            if group is None or v.GetDrillValue()!=300000:continue
        else:
            group=x>12
        center=tuple(np.rint((pos-origin)*scale-.5).astype(int))
        cv2.circle(src if group else dst,center,round(.15*scale),1,-1)
    mask |= (src|dst).astype(bool)
    src=src[mask].astype(bool)
    dst=dst[mask].astype(bool)
    idx=np.full(mask.shape,-1)
    idx[mask]=np.arange(mask.sum())
    a=np.r_[idx[1:,:].ravel(),idx[:,1:].ravel()]
    b=np.r_[idx[:-1,:].ravel(),idx[:,:-1].ravel()]
    ok=(a>=0)&(b>=0)
    a,b=a[ok],b[ok]
    L=sparse.coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(mask.sum(),)*2).tocsr()
    _,groups=connected_components(L)
    links=np.intersect1d(groups[src],groups[dst])
    if not len(links):raise RuntimeError('no link at this mesh resolution')
    free=np.isin(groups,links)&~(src|dst)
    L=sparse.csgraph.laplacian(L,dtype=float).tocsr()
    volts=src.astype(float)
    volts[free]=spsolve(L[free][:,free],-(L@volts)[free])
    squares=1/(L@volts)[src].sum()
    return squares


if __name__=='__main__':
    board=pcb.LoadBoard('esc/esc.kicad_pcb')
    vias=[v for v in board.GetTracks() if isinstance(v,pcb.PCB_VIA)]
    print('Net,rectangles_100um,rectangles_50um,R_35um_mOhm_20C,R_70um_mOhm_20C,W_70um_20C_at_70A')
    for zone in sorted(board.Zones(),key=lambda z:z.GetNetname()):
        if zone.GetLayer()!=pcb.In2_Cu:continue
        key=zone.GetNetname()[1:]
        squares=[solve(zone,vias,s,key[1] in '34') for s in (.1,.05)]
        r=squares[-1]*1.724e-8/70e-6
        print(key,*(round(x,4) for x in (*squares,2*r*1000,r*1000,r*70**2)),sep=',',flush=True)
