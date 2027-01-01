"""Research-only adaptive ensemble for aligned voxel probability maps."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .detection import Detector, detect

ARCHITECTURES = ('YOLO','Faster R-CNN','RetinaNet','RT-DETR','Mask R-CNN','EfficientDet','U-Net','U-Net++','nnU-Net','MedSAM','SAM 2','Swin UNETR','Retina U-Net','ViT','DINOv2','BiomedCLIP','TotalSegmentator','3D U-Net')
@dataclass(frozen=True)
class Expert:
    name: str
    architecture: str
    region: str
    organ: str
    finding: str
    modality: str
    preparation: str
    predictor: object
    validation_score: float
    cost: float = 1.
    threshold: float = .5
    evaluated: bool = False
    def __post_init__(self):
        if not self.name or not callable(self.predictor) or not np.isfinite([self.validation_score,self.cost,self.threshold]).all() or not 0<=self.validation_score<=1 or self.cost<=0 or not 0<self.threshold<1:
            raise ValueError('Invalid expert configuration')

class Registry:
    def __init__(self, experts=()):
        self.experts={}
        for e in experts: self.register(e)
    def register(self,e):
        if e.name in self.experts: raise ValueError('Duplicate expert')
        self.experts[e.name]=e
    def candidates(self,region,modality,preparation):
        groups={}
        for e in self.experts.values():
            if e.evaluated and (e.region,e.modality,e.preparation)==(region,modality,preparation):
                groups.setdefault((e.organ,e.finding),[]).append(e)
        return {k:sorted(v,key=lambda e:(-e.validation_score,e.cost,e.name)) for k,v in groups.items()}

def _predict(e,x):
    p=np.asarray(e.predictor(x),dtype=np.float32)
    if p.shape!=x.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('Invalid aligned probability map')
    return p>=e.threshold

def analyze(volume,spacing_mm,registry,*,region,modality,preparation,mode='rapid',budget=10.,workers=2,organ_masks=None):
    """Budget is an estimated cost allowance, not a measured GPU limit.
    Fuse thresholded votes, not incomparable raw model confidences.
    """
    if mode not in ('rapid','comprehensive','advanced') or not np.isfinite(budget) or budget<=0 or workers<1: raise ValueError('Invalid execution policy')
    x=np.asarray(volume,dtype=np.float32)
    if x.ndim!=3 or not x.size or not np.isfinite(x).all(): raise ValueError('Invalid volume')
    groups=registry.candidates(region,modality,preparation)
    remaining=budget; receipts=[]; detectors=[]; votes={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (organ,finding),experts in sorted(groups.items()):
            successes=[]; failures=[]; used=[]; pending=list(experts)
            target={'rapid':1,'comprehensive':2,'advanced':len(experts)}[mode]
            while pending:
                batch=[]
                for e in list(pending):
                    if len(batch)>=max(1,target-len(successes)): break
                    pending.remove(e)
                    if e.cost<=remaining:
                        remaining-=e.cost; batch.append(e)
                if not batch: break
                futures=[pool.submit(_predict,e,x) for e in batch]
                for e,f in zip(batch,futures):
                    try: successes.append(f.result()); used.append(e.name)
                    except Exception as exc: failures.append({'model':e.name,'error':type(exc).__name__})
                if len(successes)>=target:
                    disagreement= len(successes)>1 and np.any(np.any(successes,axis=0)!=np.all(successes,axis=0))
                    # A positive rapid result or disagreement requests another expert when affordable.
                    if pending and (disagreement or (mode=='rapid' and len(successes)==1 and successes[0].any())):
                        target=len(successes)+1
                    else: break
            receipt={'organ':organ,'finding':finding,'models':used,'failures':failures,'status':'unavailable'}
            if successes:
                vote=np.mean(successes,axis=0,dtype=np.float32)
                votes[(organ,finding)]=vote
                receipt.update(status='single_model' if len(successes)==1 else 'ensemble', disagreement_voxels=int(np.count_nonzero((vote>0)&(vote<1))), model_count=len(successes))
                # Strict majority; ties are unresolved, not negative evidence.
                detectors.append(Detector(organ,finding,modality,preparation,lambda _,v=vote:v,threshold=float(np.nextafter(np.float32(.5),np.float32(1)))))
            receipts.append(receipt)
    maps,result=detect(x,spacing_mm,detectors,modality=modality,preparation=preparation,organ_masks=organ_masks)
    result.update(experts=receipts,estimated_cost=budget-remaining,mode=mode,coverage='partial' if not receipts or any(r['status']=='unavailable' for r in receipts) else 'registered_targets_only',negative_conclusion_supported=False)
    for finding in result['findings']:
        finding['mean_vote_fraction']=finding.pop('mean_model_score'); finding['peak_vote_fraction']=finding.pop('peak_model_score')
    return maps,votes,result
