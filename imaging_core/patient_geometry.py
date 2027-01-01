"""Voxel-center measurements in RAS millimeters, or explicitly local coordinates."""
import numpy as np

def measure_points(a,b,shape,spacing,affine=None):
    p=np.asarray([a,b],float)
    if p.shape!=(2,3) or not np.isfinite(p).all() or (p<0).any() or (p>np.asarray(shape)-1).any(): raise ValueError('Points outside volume')
    if affine is None:
        q=p*np.asarray(spacing); frame='local_zyx_mm'
    else:
        g=np.asarray(affine,float)
        if g.shape!=(4,4) or not np.isfinite(g).all(): raise ValueError('Invalid affine')
        q=p@g[:3,:3].T+g[:3,3]; frame='patient_ras_mm'
    return {'points_mm':q.tolist(),'distance_mm':float(np.linalg.norm(q[1]-q[0])),'frame':frame,'review_required':True}
