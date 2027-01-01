"""Research workstation primitives; arrays use ZYX order."""
import numpy as np

def render_slice(volume, axis, index, center, width, mask=None):
    x=np.asarray(volume,dtype=float)
    if x.ndim!=3 or not np.isfinite(x).all() or axis not in (0,1,2) or not 0<=index<x.shape[axis] or not np.isfinite([center,width]).all() or width<=0:
        raise ValueError('Invalid volume or view')
    plane=np.take(x,index,axis=axis)
    gray=np.rint(np.clip((plane-center)/width+.5,0,1)*255).astype(np.uint8)
    rgb=np.repeat(gray[...,None],3,axis=-1)
    if mask is not None:
        m=np.asarray(mask)
        if m.shape!=x.shape: raise ValueError('Mask geometry mismatch')
        selected=np.take(m,index,axis=axis)>0
        rgb[selected]=np.rint(rgb[selected]*.5+np.array([255,70,30])*.5).astype(np.uint8)
    return rgb

def distance_mm(a,b,spacing):
    a,b,s=map(lambda v:np.asarray(v,dtype=float),(a,b,spacing))
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (a,b,s)) or np.any(s<=0): raise ValueError('Invalid geometry')
    return float(np.linalg.norm((a-b)*s))
