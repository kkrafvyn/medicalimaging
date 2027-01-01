"""JSONL manifest for research-only partially annotated image classification."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .anatomy import AnatomyLabel
from .disease import CATALOG, targets

class DiseaseDataset(Dataset):
    def __init__(self, manifest, split, catalog=CATALOG, size=224):
        manifest=Path(manifest); self.rows=[]; self.size=size; self.catalog=tuple(catalog)
        if split not in ('train','val','test') or size<16: raise ValueError('Invalid configuration')
        patients={}; paths=set()
        for line in manifest.read_text(encoding='utf-8').splitlines():
            if not line.strip(): continue
            row=json.loads(line); patient=row['patient_id']; part=row['split']; path=(manifest.parent/row['path']).resolve()
            if not isinstance(patient,str) or not patient.strip() or part not in ('train','val','test'): raise ValueError('Invalid patient or split')
            if patient in patients and patients[patient]!=part: raise ValueError('Patient leakage')
            patients[patient]=part
            if path in paths: raise ValueError('Duplicate image')
            paths.add(path)
            y,known=targets(AnatomyLabel(**row['anatomy']),row['annotations'],self.catalog)
            if not known.any(): raise ValueError('No known labels')
            if part==split: self.rows.append((path,y,known))
        if not self.rows: raise ValueError('Empty split')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        path,y,known=self.rows[i]
        with Image.open(path) as im:
            x=np.asarray(im.convert('RGB').resize((self.size,self.size)),dtype=np.float32)/255
        return torch.from_numpy(x.transpose(2,0,1).copy()),torch.from_numpy(y.copy()),torch.from_numpy(known.copy())
