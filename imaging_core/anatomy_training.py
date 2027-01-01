"""Research anatomy training primitives; patient-grouped manifest and CNN."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset
from .anatomy import AnatomyLabel

class AnatomyDataset(Dataset):
    def __init__(self, manifest, split, labels, size=224):
        manifest=Path(manifest); self.size=size; self.labels=tuple(labels)
        if size<16 or split not in ('train','val','test') or len(set(labels))!=len(labels): raise ValueError('Invalid configuration')
        self.rows=[]; patients={}; paths=set()
        with manifest.open(newline='',encoding='utf-8') as f:
            for row in csv.DictReader(f):
                patient=row['patient_id'].strip(); partition=row['split']; path=(manifest.parent/row['path']).resolve()
                if not patient or partition not in ('train','val','test'): raise ValueError('Invalid patient or split')
                if patient in patients and patients[patient]!=partition: raise ValueError('Patient leakage')
                patients[patient]=partition
                if path in paths: raise ValueError('Duplicate image path')
                paths.add(path)
                label=AnatomyLabel(row['region'],row['modality'],row.get('sequence',''))
                if label not in self.labels: raise ValueError('Unknown label')
                if partition==split: self.rows.append((path,self.labels.index(label)))
        if not self.rows: raise ValueError('Empty split')
    def __len__(self): return len(self.rows)
    def __getitem__(self,index):
        path,label=self.rows[index]
        with Image.open(path) as im:
            pixels=np.asarray(im.convert('RGB').resize((self.size,self.size)),dtype=np.float32)/255
        return torch.from_numpy(pixels.transpose(2,0,1).copy()),label

class AnatomyCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        if classes<2: raise ValueError('Need at least two classes')
        layers=[]; incoming=3
        for outgoing in (32,64,128):
            layers.extend([nn.Conv2d(incoming,outgoing,3,padding=1),nn.GroupNorm(8,outgoing),nn.ReLU(),nn.MaxPool2d(2)])
            incoming=outgoing
        self.network=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(128,classes))
    def forward(self,x): return self.network(x)

def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None); total=correct=0; loss_sum=0.
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            logits=model(x); loss=nn.functional.cross_entropy(logits,y)
            if optimizer is not None:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total+=len(y); correct+=int((logits.argmax(1)==y).sum()); loss_sum+=float(loss.detach())*len(y)
    if not total: raise ValueError('Empty loader')
    return {'loss':loss_sum/total,'accuracy':correct/total,'samples':total}
