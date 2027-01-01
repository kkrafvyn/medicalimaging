"""Orthogonal research volume geometry; no automatic registration."""
import numpy as np
from .workstation import distance_mm

def mask_metrics(mask, spacing):
    a=np.asarray(mask); s=np.asarray(spacing,float)
    if a.ndim!=3 or not np.isin(a,[0,1]).all() or s.shape!=(3,) or not np.isfinite(s).all() or (s<=0).any(): raise ValueError('Invalid mask geometry')
    points=np.argwhere(a)
    return {'volume_mm3':float(len(points)*np.prod(s)), 'extent_mm':((points.max(0)-points.min(0)+1)*s).tolist() if len(points) else [0.,0.,0.]}

def surface(mask,spacing):
    from skimage.measure import marching_cubes
    mask_metrics(mask,spacing)
    if not np.any(mask): return {'vertices':[], 'faces':[]}
    if np.size(mask)>2000000: raise ValueError('Surface input too large')
    v,f,_,_=marching_cubes(np.pad(np.asarray(mask,dtype=np.float32),1),.5,spacing=spacing)
    return {'vertices':(v-np.asarray(spacing)).tolist(),'faces':f.tolist()}

def compare_masks(a,sa,b,sb):
    x=mask_metrics(a,sa); y=mask_metrics(b,sb); old=x['volume_mm3']; new=y['volume_mm3']
    return {'baseline':x,'followup':y,'change_mm3':new-old,'change_percent':100*(new-old)/old if old else None,'registered':False}

def nifti_volume(path,with_geometry=False):
    import nibabel as nib
    img=nib.as_closest_canonical(nib.load(path)); affine=img.affine[:3,:3]; spacing=np.linalg.norm(affine,axis=0)
    if len(img.shape)!=3 or np.prod(img.shape)>16000000 or not np.isfinite(img.affine).all() or (spacing<=0).any() or not np.allclose((affine/spacing).T@(affine/spacing),np.eye(3),atol=1e-5): raise ValueError('Only orthogonal 3D NIfTI supported')
    unit=img.header.get_xyzt_units()[0]
    if unit not in ('mm','meter','micron'): raise ValueError('Unknown NIfTI spatial units')
    scale={'mm':1,'meter':1000,'micron':.001}[unit]
    g=img.affine[:,[2,1,0,3]].copy(); g[:3]*=scale
    result=(img.get_fdata(dtype=np.float32).transpose(2,1,0),(spacing[::-1]*scale).tolist())
    if not np.isfinite(result[0]).all(): raise ValueError('Invalid volume')
    if with_geometry: return (*result,g)
    return result
