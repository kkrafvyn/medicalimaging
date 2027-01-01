"""Research inference with explicit label compatibility and validation support."""
import numpy as np
from .disease import CATALOG

class DiseasePredictor:
    def __init__(self, predictor, thresholds, catalog=CATALOG):
        self.predictor=predictor; self.catalog=tuple(catalog)
        ids={d.id for d in self.catalog}
        if len(ids)!=len(self.catalog) or not set(thresholds)<=ids: raise ValueError('Invalid label mapping')
        self.thresholds=dict(thresholds)
        if any(not np.isfinite(t) or not 0<=t<=1 for t in self.thresholds.values()): raise ValueError('Invalid threshold')
    def predict(self, image, anatomy):
        scores=np.asarray(self.predictor(image),dtype=float)
        if scores.shape!=(len(self.catalog),) or not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any(): raise ValueError('Invalid scores')
        findings=[]
        for d,s in zip(self.catalog,scores):
            if anatomy not in d.inputs: continue
            t=self.thresholds.get(d.id)
            findings.append({'id':d.id,'score':float(s),'threshold':t,'status':'not_evaluated' if t is None else ('above_threshold' if s>=t else 'below_threshold')})
        return {'findings':findings,'clinical_enabled':False,'research_only':True}

def select_thresholds(scores, labels, known, catalog=CATALOG):
    scores=np.asarray(scores); labels=np.asarray(labels); known=np.asarray(known,dtype=bool)
    if scores.ndim!=2 or scores.shape!=labels.shape or scores.shape!=known.shape or scores.shape[1]!=len(catalog) or not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any() or not np.isin(labels[known],[0,1]).all(): raise ValueError('Invalid validation arrays')
    result={}
    for i,d in enumerate(catalog):
        s=scores[known[:,i],i]; y=labels[known[:,i],i].astype(bool)
        if not y.any() or y.all(): continue
        grid=np.linspace(.05,.95,19)
        def quality(t):
            p=s>=t; return ((p[y]).mean()+(~p[~y]).mean())/2
        result[d.id]=float(max(grid,key=lambda t:(quality(t),-abs(t-.5))))
    return result
