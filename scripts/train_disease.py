"""Run from repository root: python -m scripts.train_disease ..."""
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from imaging_core.disease import CATALOG
from imaging_core.catalog_expanded import EXPANDED_CATALOG
from imaging_core.disease_dataset import DiseaseDataset
from imaging_core.disease_training import DiseaseCNN,run_disease_epoch
from imaging_core.disease_inference import select_thresholds

def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--output',required=True); p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--size',type=int,default=224); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--expanded',action='store_true'); a=p.parse_args(); catalog=EXPANDED_CATALOG if a.expanded else CATALOG
    if min(a.epochs,a.batch_size)<1: p.error('Positive epochs and batch size required')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); torch.manual_seed(42)
    loaders={s:DataLoader(DiseaseDataset(a.manifest,s,catalog=catalog,size=a.size),batch_size=a.batch_size,shuffle=s=='train') for s in ('train','val','test')}
    model=DiseaseCNN(len(catalog)).to(a.device); opt=torch.optim.AdamW(model.parameters(),lr=.001); best=float('inf'); history=[]
    for epoch in range(a.epochs):
        train=run_disease_epoch(model,loaders['train'],a.device,opt); val=run_disease_epoch(model,loaders['val'],a.device); history.append({'epoch':epoch+1,'train':train,'val':val})
        if val['loss']<best:
            best=val['loss']; torch.save(model.state_dict(),out/'best.pt')
    model.load_state_dict(torch.load(out/'best.pt',map_location=a.device,weights_only=True)); model.eval(); scores=[]; labels=[]; known=[]
    with torch.no_grad():
        for x,y,k in loaders['val']:
            scores.append(model(x.to(a.device)).sigmoid().cpu()); labels.append(y); known.append(k)
    thresholds=select_thresholds(torch.cat(scores).numpy(),torch.cat(labels).numpy(),torch.cat(known).numpy())
    report={'labels':[d.id for d in catalog],'size':a.size,'thresholds':thresholds,'history':history,'test_at_default_threshold':run_disease_epoch(model,loaders['test'],a.device),'clinical_enabled':False}
    (out/'evaluation.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main()
