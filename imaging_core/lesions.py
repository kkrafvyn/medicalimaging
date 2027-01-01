"""Research-only connected lesion extraction in Z,Y,X coordinates."""
import numpy as np
from scipy import ndimage


def extract_lesions(mask, spacing_mm, *, min_volume_ml=0):
    m=np.asarray(mask); s=np.asarray(spacing_mm,dtype=float)
    if m.ndim!=3 or not m.size or not np.isin(m,[0,1]).all():
        raise ValueError('Expected nonempty binary Z,Y,X mask')
    if s.shape!=(3,) or not np.isfinite(s).all() or (s<=0).any():
        raise ValueError('Invalid spacing')
    if not np.isfinite(min_volume_ml) or min_volume_ml<0:
        raise ValueError('Invalid minimum volume')
    labels,n=ndimage.label(m,structure=ndimage.generate_binary_structure(3,1))
    result=[]; cleaned=np.zeros(m.shape,dtype=np.int32)
    for old,sl in enumerate(ndimage.find_objects(labels),1):
        local=labels[sl]==old; coords=np.argwhere(local); count=len(coords)
        volume=float(count*np.prod(s)/1000)
        if volume<min_volume_ml: continue
        start=np.array([a.start for a in sl]); stop=np.array([a.stop for a in sl]); ident=len(result)+1
        cleaned[sl][local]=ident
        result.append(dict(id=ident,voxels=count,volume_ml=volume,
            bbox_start_zyx=start.tolist(),bbox_stop_zyx=stop.tolist(),
            centroid_zyx=(coords.mean(0)+start).tolist(),extent_mm=((stop-start)*s).tolist()))
    return cleaned,result
