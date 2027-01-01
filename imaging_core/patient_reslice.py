"""Bounded RAS anatomical reslicing for research volumes in ZYX order."""
import numpy as np
from scipy.ndimage import map_coordinates

# Horizontal, vertical, normal axes in RAS. Display superior at top when applicable.
PLANES={'axial':(0,1,2),'coronal':(0,2,1),'sagittal':(1,2,0)}

def reslice(volume, affine, plane, position_mm=None, pixel_mm=1., mask=None):
    a=np.asarray(volume); g=np.asarray(affine,float)
    if a.ndim!=3 or not a.size or not np.isfinite(a).all() or g.shape!=(4,4) or not np.isfinite(g).all() or not np.allclose(g[3],[0,0,0,1]) or abs(np.linalg.det(g[:3,:3]))<1e-10: raise ValueError('Invalid geometry')
    if plane not in PLANES or not np.isfinite(pixel_mm) or pixel_mm<=0: raise ValueError('Invalid plane or resolution')
    h,v,n=PLANES[plane]
    corners=np.array(np.meshgrid(*[(0,k-1) for k in a.shape],indexing='ij')).reshape(3,-1).T
    world=corners@g[:3,:3].T+g[:3,3]; lo=world.min(0); hi=world.max(0)
    pos=float((lo[n]+hi[n])/2 if position_mm is None else position_mm)
    if not np.isfinite(pos) or not lo[n]-1e-6<=pos<=hi[n]+1e-6: raise ValueError('Position outside study')
    counts=np.ceil((hi-lo)/pixel_mm)+1
    if not np.isfinite(counts).all() or max(counts[h],counts[v])>2048: raise ValueError('Requested plane too large')
    nx,ny=int(counts[h]),int(counts[v]); xx,yy=np.meshgrid(lo[h]+np.arange(nx)*pixel_mm,hi[v]-np.arange(ny)*pixel_mm)
    p=np.empty((3,ny,nx)); p[h]=xx;p[v]=yy;p[n]=pos
    q=np.linalg.solve(g[:3,:3],p.reshape(3,-1)-g[:3,3,None]).reshape(p.shape)
    valid=np.all((q>=-1e-6)&(q<=np.asarray(a.shape)[:,None,None]-1+1e-6),axis=0)
    q=np.clip(q,0,np.asarray(a.shape)[:,None,None]-1)
    out=map_coordinates(a.astype(np.float32),q,order=1,mode='nearest',prefilter=False); out[~valid]=0
    overlay=None
    if mask is not None:
        m=np.asarray(mask)
        if m.shape!=a.shape or not np.isin(m,[0,1]).all(): raise ValueError('Invalid mask')
        overlay=map_coordinates(m.astype(np.uint8),q,order=0,mode='nearest',prefilter=False); overlay[~valid]=0
    origin=np.zeros(3);origin[h]=lo[h];origin[v]=hi[v];origin[n]=pos
    return out,overlay,valid,{'plane':plane,'position_mm':pos,'pixel_mm':float(pixel_mm),'origin_ras_mm':origin.tolist(),'horizontal_ras_axis':h,'vertical_ras_axis':v,'normal_range_mm':[float(lo[n]),float(hi[n])],'review_required':True}
