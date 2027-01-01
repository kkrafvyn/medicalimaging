"""Compare research lesion measurements in an explicitly shared registered frame."""
from dataclasses import dataclass
from math import dist, isfinite
from scipy.optimize import linear_sum_assignment
import numpy as np

@dataclass(frozen=True)
class LesionObservation:
    id: str
    label: str
    center_mm: tuple
    volume_mm3: float

@dataclass(frozen=True)
class Study:
    patient_id: str
    study_id: str
    frame_id: str
    acquired_at: str
    lesions: tuple

def compare_studies(prior, current, max_distance_mm=15.):
    from datetime import datetime
    def time(s):
        t=datetime.fromisoformat(s.replace('Z','+00:00'))
        if t.tzinfo is None: raise ValueError('timezone required')
        return t
    if not prior.patient_id or prior.patient_id != current.patient_id: raise ValueError('patient mismatch')
    if not prior.frame_id or prior.frame_id != current.frame_id: raise ValueError('registration required')
    if prior.study_id == current.study_id or time(prior.acquired_at)>=time(current.acquired_at): raise ValueError('study chronology')
    if not isfinite(max_distance_mm) or max_distance_mm<=0: raise ValueError('distance')
    a,b=prior.lesions,current.lesions
    for group in (a,b):
        if len({x.id for x in group})!=len(group): raise ValueError('duplicate lesion ID')
        for x in group:
            if len(x.center_mm)!=3 or not all(isfinite(v) for v in x.center_mm) or not isfinite(x.volume_mm3) or x.volume_mm3<=0: raise ValueError('invalid lesion geometry')
    n,m=len(a),len(b); matches=[]; used_a=set(); used_b=set()
    if n and m:
        cost=np.full((n,m+n),max_distance_mm+1.)
        cost[:,:m]=1e12
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                d=dist(x.center_mm,y.center_mm)
                if x.label==y.label and d<=max_distance_mm: cost[i,j]=d
        for i,j in zip(*linear_sum_assignment(cost)):
            if j>=m or cost[i,j]>max_distance_mm: continue
            x,y=a[i],b[j]; used_a.add(i); used_b.add(j)
            matches.append({'prior_id':x.id,'current_id':y.id,'distance_mm':float(cost[i,j]),'volume_change_mm3':y.volume_mm3-x.volume_mm3,'volume_change_percent':100*(y.volume_mm3/x.volume_mm3-1)})
    return {'matches':matches,'unmatched_prior':[x.id for i,x in enumerate(a) if i not in used_a],'unmatched_current':[x.id for j,x in enumerate(b) if j not in used_b],'clinical_enabled':False,'interpretation':'Unmatched findings do not establish new or resolved disease.'}
