"""Research-only slice box ensemble; explicit common finding labels required."""
from dataclasses import dataclass
import numpy as np
from .box_adapters import detect_slices

@dataclass(frozen=True)
class BoxExpert:
    name: str
    region: str
    modality: str
    preparation: str
    adapter: object
    labels: dict
    validation_score: float
    cost: float = 1.
    evaluated: bool = False
    def __post_init__(self):
        if not self.name or not callable(self.adapter) or not self.labels or not np.isfinite([self.cost,self.validation_score]).all() or self.cost<=0 or not 0<=self.validation_score<=1: raise ValueError('Invalid expert')

def iou(a,b):
    a,b=np.asarray(a),np.asarray(b)
    inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return float(inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))

def fuse(rows, threshold=.5):
    if not 0<threshold<=1: raise ValueError('Invalid IoU threshold')
    groups=[]
    for r in sorted(rows,key=lambda r:(-r['score'],r['model'])):
        b=np.asarray(r['box_xyxy'],float)
        if b.shape!=(4,) or not np.isfinite(b).all() or np.any(b[2:]<=b[:2]) or not 0<=r['score']<=1: raise ValueError('Invalid box')
        matches=[g for g in groups if g['slice_index']==r['slice_index'] and g['finding']==r['finding'] and iou(g['anchor'],b)>=threshold]
        if matches:
            g=max(matches,key=lambda g:iou(g['anchor'],b))
            if r['model'] not in g['members']: g['members'][r['model']]=b
        else: groups.append(dict(slice_index=r['slice_index'],finding=r['finding'],anchor=b,members={r['model']:b}))
    return [dict(slice_index=g['slice_index'],finding=g['finding'],box_xyxy=np.mean(list(g['members'].values()),axis=0).tolist(),models=sorted(g['members']),support_count=len(g['members']),geometry='2d_box',clinical_enabled=False) for g in groups]

def analyze_boxes(volume,experts,*,region,modality,preparation,budget=10.,mode='rapid',iou_threshold=.5):
    if mode not in ('rapid','comprehensive','advanced') or not np.isfinite(budget) or budget<=0: raise ValueError('Invalid policy')
    x=np.asarray(volume)
    if x.ndim!=3 or not x.size or not np.isfinite(x).all() or np.any((x<0)|(x>1)): raise ValueError('Expected normalized ZYX volume')
    experts=list(experts)
    if len({e.name for e in experts})!=len(experts): raise ValueError('Duplicate expert')
    candidates=sorted((e for e in experts if e.evaluated and (e.region,e.modality,e.preparation)==(region,modality,preparation)),key=lambda e:(-e.validation_score,e.cost,e.name))
    rows=[]; receipts=[]; spent=0.; covered=set()
    for e in candidates:
        targets=set(e.labels.values())
        if mode=='rapid' and targets<=covered and not any(r['finding'] in targets for r in rows): continue
        if spent+e.cost>budget: continue
        spent+=e.cost
        try:
            local=[dict(r,model=e.name,finding=e.labels[r['label']]) for r in detect_slices(x,e.adapter)]
            fuse(local,iou_threshold)
            rows.extend(local); covered.update(targets); receipts.append(dict(model=e.name,status='completed',targets=sorted(targets)))
        except Exception as exc: receipts.append(dict(model=e.name,status='failed',error=type(exc).__name__))
    findings=fuse(rows,iou_threshold)
    for f in findings:
        eligible=[r['model'] for r in receipts if r['status']=='completed' and f['finding'] in r['targets']]
        f['evaluated_models']=eligible; f['support_fraction']=f['support_count']/len(eligible); f['agreement']='single_model' if len(eligible)==1 else ('unanimous' if f['support_count']==len(eligible) else 'disagreement')
    return dict(findings=findings,experts=receipts,estimated_cost=spent,clinical_enabled=False,negative_conclusion_supported=False)
