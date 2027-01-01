"""Research-only adapters for externally configured volumetric segmentation backends."""
from dataclasses import dataclass
import numpy as np
from .adaptive import Expert

@dataclass(frozen=True)
class VolumeGeometry:
    spacing_zyx: tuple
    def __post_init__(self):
        s=np.asarray(self.spacing_zyx,dtype=float)
        if s.shape!=(3,) or not np.isfinite(s).all() or np.any(s<=0):
            raise ValueError('Invalid spacing')

class NNUNetAdapter:
    """nnU-Net v2 predictor protocol, single channel, already correctly oriented ZYX.
    Output is a hard label mask, not a calibrated probability map.
    """
    def __init__(self,predictor,geometry,label):
        if not isinstance(label,int) or label<=0: raise ValueError('Invalid label')
        self.predictor,self.geometry,self.label=predictor,geometry,label
    def __call__(self,volume):
        x=np.asarray(volume,dtype=np.float32)
        if x.ndim!=3 or not x.size or not np.isfinite(x).all(): raise ValueError('Invalid volume')
        y=self.predictor.predict_single_npy_array(x[None],{'spacing':list(self.geometry.spacing_zyx)},None,None,False)
        y=np.asarray(y)
        if y.shape!=x.shape or not np.isfinite(y).all() or np.any(y<0) or np.any(y!=np.floor(y)): raise ValueError('Invalid label map')
        return (y==self.label).astype(np.float32)

class OrganMaskAdapter:
    """TotalSegmentator-compatible label-map backend; caller handles NIfTI affine and resampling.
    Backend must return an aligned integer ZYX label map, never an unverified external grid.
    """
    def __init__(self,backend,labels):
        if not labels or any(not isinstance(k,str) or not k or not isinstance(v,int) or v<=0 for k,v in labels.items()) or len(set(labels.values()))!=len(labels): raise ValueError('Invalid organ labels')
        self.backend,self.labels=backend,dict(labels)
    def __call__(self,volume):
        x=np.asarray(volume)
        if x.ndim!=3 or not x.size or not np.isfinite(x).all(): raise ValueError('Invalid volume')
        y=np.asarray(self.backend(x))
        if y.shape!=x.shape or not np.isfinite(y).all() or np.any(y<0) or np.any(y!=np.floor(y)): raise ValueError('Invalid organ map')
        return {k:y==v for k,v in self.labels.items()}

def register_nnunet(registry,adapter,*,name,region,organ,finding,modality,preparation,validation_score,cost=1.,evaluated=False):
    if not isinstance(adapter,NNUNetAdapter): raise TypeError('Expected nnU-Net adapter')
    expert=Expert(name,'nnU-Net',region,organ,finding,modality,preparation,adapter,validation_score,cost,.5,evaluated)
    registry.register(expert)
    return expert
