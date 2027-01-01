"""Research-only volume segmentation utilities. Arrays use Z,Y,X order."""
import numpy as np

def segment_volume(volume, predictor, *, window=None, threshold=.5, batch_size=8):
    x=np.asarray(volume,dtype=np.float32)
    if x.ndim!=3 or not x.size or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty Z,Y,X volume')
    if not 0<threshold<1 or batch_size<1: raise ValueError('Invalid settings')
    if window is not None:
        lo,hi=window
        if not np.isfinite([lo,hi]).all() or hi<=lo: raise ValueError('Invalid window')
        x=np.clip((x-lo)/(hi-lo),0,1)
    out=[]
    for i in range(0,len(x),batch_size):
        batch=x[i:i+batch_size]
        p=np.asarray(predictor(batch))
        if p.shape!=batch.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
            raise ValueError('Predictor must return aligned probabilities')
        out.append(p>=threshold)
    return np.concatenate(out)

def measure_mask(mask, spacing_mm):
    m=np.asarray(mask,dtype=bool); s=np.asarray(spacing_mm,dtype=float)
    if m.ndim!=3 or s.shape!=(3,) or not np.isfinite(s).all() or np.any(s<=0): raise ValueError('Invalid geometry')
    coords=np.argwhere(m); n=len(coords)
    return {'voxels':n,'volume_ml':float(n*np.prod(s)/1000),'extent_mm':((coords.max(0)-coords.min(0)+1)*s).tolist() if n else [0.,0.,0.]}
