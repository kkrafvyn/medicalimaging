"""Restricted orthogonal research imaging adapters and translation registration."""
import numpy as np

def dicom_series(slices,with_geometry=False):
    slices=list(slices)
    if len(slices)<2: raise ValueError('At least two slices required')
    first=slices[0]; uid=first.SeriesInstanceUID; frame=first.FrameOfReferenceUID
    orientation=np.asarray(first.ImageOrientationPatient,float)
    if orientation.shape!=(6,) or not np.isfinite(orientation).all(): raise ValueError('Invalid orientation')
    u,v=orientation[:3],orientation[3:]
    if not np.allclose([np.linalg.norm(u),np.linalg.norm(v),u@v],[1,1,0],atol=1e-5): raise ValueError('Nonorthogonal orientation')
    normal=np.cross(u,v)
    spacing=np.asarray(first.PixelSpacing,float); origin=np.asarray(first.ImagePositionPatient,float)
    if spacing.shape!=(2,) or not np.isfinite(spacing).all() or (spacing<=0).any(): raise ValueError('Invalid spacing')
    if origin.shape!=(3,) or not np.isfinite(origin).all(): raise ValueError('Invalid origin')
    rows=[]
    for d in slices:
        pos=np.asarray(d.ImagePositionPatient,float)
        if d.SeriesInstanceUID!=uid or d.FrameOfReferenceUID!=frame or not np.allclose(d.ImageOrientationPatient,orientation) or not np.allclose(d.PixelSpacing,spacing) or pos.shape!=(3,) or not np.allclose((pos-origin)-normal*((pos-origin)@normal),0,atol=1e-3) or not np.isfinite(pos).all(): raise ValueError('Inconsistent series geometry')
        if int(getattr(d,'NumberOfFrames',1))!=1 or getattr(d,'SamplesPerPixel',1)!=1: raise ValueError('Unsupported pixel format')
        a=np.asarray(d.pixel_array,dtype=np.float32)
        if a.ndim!=2 or a.shape!=(int(first.Rows),int(first.Columns)): raise ValueError('Inconsistent dimensions')
        rows.append((float(pos@normal),a*float(getattr(d,'RescaleSlope',1))+float(getattr(d,'RescaleIntercept',0))))
    rows.sort(key=lambda r:r[0]); dz=np.diff([r[0] for r in rows])
    if dz[0]<=0 or not np.allclose(dz,dz[0],rtol=1e-3,atol=1e-4): raise ValueError('Irregular slice spacing')
    a=np.stack([r[1] for r in rows]);
    if not np.isfinite(a).all() or a.size>16000000: raise ValueError('Invalid volume')
    result=(a,[float(dz[0]),*spacing.tolist()])
    if with_geometry:
        g=np.eye(4); lps_to_ras=np.diag([-1,-1,1])
        g[:3,:3]=lps_to_ras@np.column_stack((normal*dz[0],v*spacing[0],u*spacing[1]))
        g[:3,3]=lps_to_ras@(origin+normal*(rows[0][0]-origin@normal))
        return (*result,g)
    return result

def register_translation(fixed,moving,spacing):
    from skimage.registration import phase_cross_correlation
    from scipy.ndimage import shift
    a,b=np.asarray(fixed,float),np.asarray(moving,float); s=np.asarray(spacing,float)
    if a.ndim!=3 or a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all() or a.std()==0 or b.std()==0 or s.shape!=(3,) or not np.isfinite(s).all() or (s<=0).any(): raise ValueError('Invalid registration inputs')
    delta,error,_=phase_cross_correlation(a,b,upsample_factor=1,normalization=None)
    aligned=shift(b,delta,order=1,mode='constant',cval=0,prefilter=False)
    return aligned,{'shift_voxels':delta.tolist(),'shift_mm':(delta*s).tolist(),'error':float(error),'review_required':True}

def refine_mask(probability,threshold=.5,min_voxels=8):
    from scipy.ndimage import label
    p=np.asarray(probability,float)
    if p.ndim!=3 or not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not 0<threshold<=1 or min_voxels<1: raise ValueError('Invalid refinement input')
    labels,n=label(p>=threshold); counts=np.bincount(labels.ravel()); keep=counts>=min_voxels; keep[0]=False
    return keep[labels]
