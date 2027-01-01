"""Explicit physical-space affine resampling; not automatic registration."""
import numpy as np
from scipy.ndimage import affine_transform

def resample(moving, output_shape, moving_affine, fixed_affine, fixed_to_moving=None, *, mask=False):
    a=np.asarray(moving); matrices=[np.asarray(m,float) for m in (moving_affine,fixed_affine,np.eye(4) if fixed_to_moving is None else fixed_to_moving)]
    if a.ndim!=3 or not a.size or not np.isfinite(a).all() or len(output_shape)!=3 or any(not isinstance(n,(int,np.integer)) or n<1 for n in output_shape) or np.prod(output_shape,dtype=float)>16000000: raise ValueError('Invalid grid')
    for m in matrices:
        if m.shape!=(4,4) or not np.isfinite(m).all() or not np.allclose(m[3],[0,0,0,1]) or abs(np.linalg.det(m[:3,:3]))<1e-10: raise ValueError('Invalid affine')
    if mask and not np.isin(a,[0,1]).all(): raise ValueError('Invalid mask')
    m,f,t=matrices; transform=np.linalg.solve(m,t@f)
    return affine_transform(a.astype(np.uint8 if mask else np.float32),transform[:3,:3],transform[:3,3],output_shape=tuple(output_shape),order=0 if mask else 1,prefilter=False,mode='constant',cval=0)
