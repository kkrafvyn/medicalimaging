"""Research-only 3D detection from organ-specific probability maps."""
from dataclasses import dataclass
import numpy as np
from .lesions import extract_lesions

@dataclass(frozen=True)
class Detector:
    organ: str
    finding: str
    modality: str
    preparation: str
    predictor: object
    threshold: float = .5
    min_volume_ml: float = 0.


def detect(volume, spacing_mm, detectors, *, modality, preparation, organ_masks=None):
    x=np.asarray(volume,dtype=np.float32)
    s=np.asarray(spacing_mm,dtype=float)
    if x.ndim!=3 or not x.size or not np.isfinite(x).all(): raise ValueError('Invalid volume')
    if s.shape!=(3,) or not np.isfinite(s).all() or (s<=0).any(): raise ValueError('Invalid spacing')
    findings=[]; maps={}; executed=[]; skipped=[]; seen=set()
    for d in detectors:
        key=(d.organ,d.finding)
        if key in seen: raise ValueError('Duplicate detector')
        seen.add(key)
        if (d.modality,d.preparation)!=(modality,preparation):
            skipped.append(key); continue
        if not 0<d.threshold<1: raise ValueError('Invalid threshold')
        p=np.asarray(d.predictor(x),dtype=float)
        if p.shape!=x.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid probability map')
        mask=p>=d.threshold
        if organ_masks is not None and d.organ in organ_masks:
            roi=np.asarray(organ_masks[d.organ])
            if roi.shape!=x.shape or not np.isin(roi,[0,1]).all(): raise ValueError('Invalid organ mask')
            mask &= roi.astype(bool)
        labels, lesions=extract_lesions(mask,s,min_volume_ml=d.min_volume_ml)
        maps[key]=labels; executed.append(key)
        for lesion in lesions:
            scores=p[labels==lesion['id']]
            findings.append(dict(lesion,organ=d.organ,finding=d.finding,mean_model_score=float(scores.mean()),peak_model_score=float(scores.max())))
    return maps,dict(findings=findings,executed=executed,skipped=skipped,clinical_enabled=False,review_required=True,coordinate_order='ZYX',bbox_stop_exclusive=True)


def box_iou(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if any(v.shape!=(2,3) or not np.isfinite(v).all() or (v[1]<=v[0]).any() for v in (a,b)): raise ValueError('Invalid box')
    overlap=np.prod(np.maximum(0,np.minimum(a[1],b[1])-np.maximum(a[0],b[0])))
    return float(overlap/(np.prod(a[1]-a[0])+np.prod(b[1]-b[0])-overlap))


def evaluate_boxes(predicted, reference, *, threshold=.5):
    """One-to-one maximum-cardinality matching within organ/finding labels."""
    from scipy.optimize import linear_sum_assignment
    if not 0<threshold<=1: raise ValueError('Invalid IoU threshold')
    def box(r): return [r['bbox_start_zyx'],r['bbox_stop_zyx']]
    weights=np.zeros((len(predicted),len(reference)))
    for i,p in enumerate(predicted):
        for j,r in enumerate(reference):
            if (p['organ'],p['finding'])==(r['organ'],r['finding']):
                score=box_iou(box(p),box(r))
                if score>=threshold: weights[i,j]=1+score/(1+min(weights.shape))
    rows,cols=linear_sum_assignment(-weights)
    tp=int(sum(weights[i,j]>0 for i,j in zip(rows,cols)))
    return dict(tp=tp,fp=len(predicted)-tp,fn=len(reference)-tp,precision=tp/len(predicted) if predicted else None,recall=tp/len(reference) if reference else None)
