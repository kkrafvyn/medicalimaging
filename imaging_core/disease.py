"""Research label catalog and partially annotated multi-label targets."""
from dataclasses import dataclass
import numpy as np
from .anatomy import AnatomyLabel

@dataclass(frozen=True)
class Disease:
    id: str
    name: str
    inputs: tuple

CATALOG = (
    Disease('brain_tumor','Brain tumor',(AnatomyLabel('brain','MRI','FLAIR'),)),
    Disease('intracranial_hemorrhage','Intracranial hemorrhage',(AnatomyLabel('brain','CT'),)),
    Disease('lung_tumor','Lung tumor',(AnatomyLabel('chest','CT'),)),
    Disease('pneumonia','Pneumonia',(AnatomyLabel('chest','XR'),)),
    Disease('pneumothorax','Pneumothorax',(AnatomyLabel('chest','XR'),)),
    Disease('hepatic_tumor','Hepatic tumor',(AnatomyLabel('abdomen','CT'),)),
    Disease('colorectal_polyp','Colorectal polyp',(AnatomyLabel('colorectal','ENDOSCOPY'),)),
    Disease('upper_limb_fracture','Upper limb fracture',(AnatomyLabel('upper_limb','XR'),)),
    Disease('lower_limb_fracture','Lower limb fracture',(AnatomyLabel('lower_limb','XR'),)),
    Disease('breast_mass','Breast mass',(AnatomyLabel('breast','MG'),)),
)

def targets(anatomy, annotations, catalog=CATALOG):
    ids=[d.id for d in catalog]
    if len(set(ids))!=len(ids) or set(annotations)-set(ids): raise ValueError('Invalid disease IDs')
    y=np.zeros(len(ids),dtype=np.float32); known=np.zeros(len(ids),dtype=bool)
    for i,d in enumerate(catalog):
        if d.id not in annotations: continue
        if anatomy not in d.inputs: raise ValueError('Incompatible anatomy or modality')
        v=annotations[d.id]
        if v is None: continue
        if type(v) is not bool: raise ValueError('Expected boolean or null')
        y[i]=v; known[i]=True
    return y,known
