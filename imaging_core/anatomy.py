"""Extensible research-only anatomy classifier adapter and routing taxonomy."""
from dataclasses import dataclass
import numpy as np

REGIONS = ('brain','head_neck','chest','cardiovascular','abdomen','pelvis','spine','upper_limb','lower_limb','whole_body','breast','skin','colorectal')
MODALITIES = ('CT','MRI','XR','US','PET','NM','MG','ENDOSCOPY','PHOTO')
# Existing model labels, not claims of new trained coverage.
LEGACY = {'AbdomenCT':('abdomen','CT'), 'BreastMRI':('breast','MRI'), 'CXR':('chest','XR'), 'ChestCT':('chest','CT'), 'Hand X-ray':('upper_limb','XR'), 'HeadCT':('head_neck','CT'), 'ColorectalEndoscopy':('colorectal','ENDOSCOPY')}
@dataclass(frozen=True)
class AnatomyLabel:
    region: str
    modality: str
    sequence: str = ''
    def __post_init__(self):
        if self.region not in REGIONS or self.modality not in MODALITIES:
            raise ValueError('Unsupported taxonomy label')

class AnatomyRouter:
    def __init__(self, labels, predictor, threshold=.8, margin=.15):
        self.labels=tuple(labels); self.predictor=predictor
        if len(self.labels)<2 or len(set(self.labels))!=len(self.labels): raise ValueError('Need distinct labels')
        if not 0<=threshold<=1 or not 0<=margin<=1: raise ValueError('Invalid thresholds')
        self.threshold=threshold; self.margin=margin
    def recognize(self, image, *, modality=None):
        scores=np.asarray(self.predictor(image),dtype=float)
        if scores.shape!=(len(self.labels),) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any() or not np.isclose(scores.sum(),1):
            raise ValueError('Expected normalized class probabilities')
        order=np.argsort(scores); i,j=order[-1],order[-2]; label=self.labels[i]
        reason=None
        if scores[i]<self.threshold or scores[i]-scores[j]<self.margin: reason='uncertain'
        elif modality is not None and modality!=label.modality: reason='metadata_conflict'
        return {'accepted':reason is None,'reason':reason,'region':label.region if reason is None else None,'modality':label.modality if reason is None else None,'sequence':label.sequence if reason is None else None,'score':float(scores[i]),'clinical_enabled':False}
