"""Train small U-Nets locally, selecting checkpoint and mask threshold on validation.

Frozen held-out tests report positive-slice Dice, case-aggregated sampled-slice
Dice, and negative-slice false-positive rate separately. No clinical claims.
"""
import argparse
import copy
import hashlib
import json
import time
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training.lesion_data import load_data,SIZE
from api.research_vision import clean_mask


class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.ReLU())


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1=Block(3,8);self.enc2=Block(8,16);self.enc3=Block(16,32)
        self.middle=Block(32,64);self.dec3=Block(96,32);self.dec2=Block(48,16);self.dec1=Block(24,8)
        self.output=nn.Conv2d(8,1,1)

    def forward(self,x):
        a=self.enc1(x);b=self.enc2(F.max_pool2d(a,2));c=self.enc3(F.max_pool2d(b,2))
        x=self.middle(F.max_pool2d(c,2))
        x=self.dec3(torch.cat([F.interpolate(x,scale_factor=2,mode='nearest'),c],dim=1))
        x=self.dec2(torch.cat([F.interpolate(x,scale_factor=2,mode='nearest'),b],dim=1))
        return self.output(self.dec1(torch.cat([F.interpolate(x,scale_factor=2,mode='nearest'),a],dim=1)))


def tensor_images(images):
    return torch.from_numpy(images.transpose(0,3,1,2).copy()).float()/255


def predict(model,images,batch=24):
    model.eval();outputs=[]
    with torch.inference_mode():
        for start in range(0,len(images),batch):
            outputs.append(torch.sigmoid(model(tensor_images(images[start:start+batch])))[:,0].numpy())
    return np.concatenate(outputs)


def metrics(masks,predictions,cases):
    intersection=(masks&predictions).sum(axis=(1,2))
    actual=masks.sum(axis=(1,2)); predicted=predictions.sum(axis=(1,2))
    dice=(2*intersection+1e-6)/(actual+predicted+1e-6)
    positive=actual>0;negative=~positive
    grouped=[]
    for case in np.unique(cases):
        at=cases==case
        if actual[at].sum()>0:
            grouped.append(float((2*intersection[at].sum()+1e-6)/(actual[at].sum()+predicted[at].sum()+1e-6)))
    return {'positive_mean_dice':float(dice[positive].mean()) if positive.any() else None,
            'case_sampled_mean_dice':float(np.mean(grouped)) if grouped else None,
            'negative_slice_false_positive_rate':float((predicted[negative]>=12).mean()) if negative.any() else None,
            'negative_mean_predicted_area':float(predicted[negative].mean()/SIZE**2) if negative.any() else None,
            'slices':len(masks),'positive_slices':int(positive.sum()),'negative_slices':int(negative.sum()),'cases':len(np.unique(cases))}


def selection_score(m):
    # Negative-slice specificity matters: prevent a high-overlap model painting every slice.
    return (m['positive_mean_dice'] or 0)-.25*(m['negative_slice_false_positive_rate'] or 0)


def serving_masks(maps,threshold):
    result=[]
    for values in maps:
        mask,_=clean_mask(values>=threshold)
        if mask.mean()>.65:mask[:]=False
        result.append(mask)
    return np.asarray(result)


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def train(task,root,out,epochs,warm_start=None,learning_rate=.001):
    torch.set_num_threads(4);torch.manual_seed(2026);rng=np.random.default_rng(2026)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'evaluation.json').exists():
        raise FileExistsError('Completed run exists; choose another output path')
    source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    data=load_data(task,root);images,masks,cases=data['images'],data['masks'],data['cases']
    train_idx,val_idx,test_idx=[np.flatnonzero(data['splits']==s) for s in ('train','val','test')]
    print('SPLITS',task,{s:len(v) for s,v in zip(('train','val','test'),(train_idx,val_idx,test_idx))},flush=True)
    model=TinyUNet()
    if warm_start:
        initial=torch.load(warm_start,weights_only=True,map_location='cpu')
        if initial['task']!=task:raise ValueError('Warm-start task mismatch')
        model.load_state_dict(initial['state_dict'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=.00005)
    best_score=-1;best=None;stale=0;history=[]
    resume=out/'resume-checkpoint.pt';first_epoch=1
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if resume.exists():
        saved=torch.load(resume,weights_only=True,map_location='cpu')
        if saved['task']!=task or saved['code_hash']!=code_hash or saved['epochs_target']!=epochs:
            raise ValueError('Resume checkpoint does not match this training configuration')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        best,best_score,stale,history=saved['best'],saved['best_score'],saved['stale'],saved['history']
        rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng']);first_epoch=saved['epoch']+1
    positive_fraction=float(masks[train_idx].mean())
    weight=torch.tensor(min(15,max(1,(1-positive_fraction)/max(positive_fraction,1e-6)))*.5)
    for epoch in range(first_epoch,epochs+1):
        started=time.monotonic();model.train();losses=[]
        order=rng.permutation(train_idx)
        for start in range(0,len(order),8):
            at=order[start:start+8];x=tensor_images(images[at]);y=torch.from_numpy(masks[at,None].copy()).float()
            if rng.random()<.5:x=x.flip(3);y=y.flip(3)
            if rng.random()<.25:x=x.flip(2);y=y.flip(2)
            # Small intensity shifts mimic display changes without altering anatomy.
            x=(x*float(rng.uniform(.85,1.15))+float(rng.uniform(-.04,.04))).clamp(0,1)
            logits=model(x);prob=logits.sigmoid()
            dice=(2*(prob*y).sum((1,2,3))+1)/(prob.sum((1,2,3))+y.sum((1,2,3))+1)
            loss=.5*F.binary_cross_entropy_with_logits(logits,y,pos_weight=weight)+.5*(1-dice).mean()
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
        scheduler.step()
        maps=predict(model,images[val_idx]);options=[]
        for threshold in (.3,.4,.5,.6,.7,.8,.9):
            m=metrics(masks[val_idx],maps>=threshold,cases[val_idx]);options.append((selection_score(m),threshold,m))
        score,threshold,m=max(options,key=lambda v:v[0]);seconds=time.monotonic()-started
        row={'epoch':epoch,'loss':float(np.mean(losses)),'validation_score':score,'threshold':threshold,'validation':m,'seconds':seconds};history.append(row)
        print(task,json.dumps(row),flush=True);save_json(out/'history.json',history)
        if score>best_score+1e-4:
            best_score=score;best=copy.deepcopy(model.state_dict());stale=0
            torch.save({'state_dict':best,'epoch':epoch,'task':task},out/'training-checkpoint.pt')
        else:stale+=1
        checkpoint={'task':task,'code_hash':code_hash,'epochs_target':epochs,'epoch':epoch,'model':model.state_dict(),
                    'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'best':best,'best_score':best_score,
                    'stale':stale,'history':history,'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state()}
        temporary=resume.with_suffix('.partial');torch.save(checkpoint,temporary);temporary.replace(resume)
        if epoch>=12 and stale>=8:break
    model.load_state_dict(best);model.eval()
    maps=predict(model,images[val_idx]);options=[]
    for threshold in np.linspace(.2,.95,16):
        m=metrics(masks[val_idx],serving_masks(maps,threshold),cases[val_idx]);options.append((selection_score(m),float(threshold),m))
    _,threshold,validation=max(options,key=lambda v:v[0])
    # Test data is first evaluated after checkpoint and threshold selection are frozen.
    test_maps=predict(model,images[test_idx]);test=metrics(masks[test_idx],serving_masks(test_maps,threshold),cases[test_idx])
    prior=masks[train_idx].mean(axis=0)
    prior_t=max(np.linspace(.05,.8,16),key=lambda t:selection_score(metrics(masks[val_idx],np.broadcast_to(prior>=t,masks[val_idx].shape),cases[val_idx])))
    baseline=metrics(masks[test_idx],serving_masks(np.broadcast_to(prior,masks[test_idx].shape),prior_t),cases[test_idx])
    # Conservative research serving gate; a failed task remains published but disabled.
    enabled=(validation['positive_mean_dice'] or 0)>=.45 and (test['positive_mean_dice'] or 0)>=.45 and (test['positive_mean_dice'] or 0)>(baseline['positive_mean_dice'] or 0)+.05
    if task!='polyp': enabled=enabled and (test['negative_slice_false_positive_rate'] or 0)<=.35 and (validation['negative_slice_false_positive_rate'] or 0)<=.35
    export=out/f'{task}-unet.onnx'
    torch.onnx.export(model,torch.zeros(1,3,SIZE,SIZE),str(export),opset_version=17,input_names=['image'],output_names=['logits'],dynamo=False)
    import onnxruntime as ort
    session=ort.InferenceSession(str(export),providers=['CPUExecutionProvider'])
    sample=tensor_images(images[val_idx[:1]])
    with torch.inference_mode(): expected=model(sample).numpy()
    actual=session.run(None,{'image':sample.numpy()})[0]
    error=float(np.max(np.abs(expected-actual)))
    if error>1e-3:raise ValueError('ONNX export did not reproduce the trained model')
    result={'task':task,'architecture':'TinyUNet base8 GroupNorm 128x128','input_size':SIZE,'threshold':threshold,
            'validation':validation,'test':test,'spatial_prior_baseline':baseline,'experimental_enabled':bool(enabled),
            'clinical_enabled':False,'evaluation_reviewed':False,'device':'CPU','epochs_completed':len(history),'source_revision':source_revision,
            'warm_start_sha256':hashlib.sha256(warm_start.read_bytes()).hexdigest() if warm_start else None,'learning_rate':learning_rate,
            'onnx_max_absolute_error':error,'file':export.name,'sha256':hashlib.sha256(export.read_bytes()).hexdigest(),
            'split_cases':{s:sorted(set(cases[data['splits']==s])) for s in ('train','val','test')},
            'limitations':['No independent clinical validation.','128x128 coarse candidate masks; not a diagnosis.',
                           'MSD samples are selected axial slices, not complete 3-D volume evaluation.' if task!='polyp' else 'Kvasir contains polyp-positive images; normal-image specificity is unmeasured.']}
    save_json(out/'evaluation.json',result)
    np.savez_compressed(out/'heldout-predictions.npz',probabilities=test_maps,masks=masks[test_idx],cases=cases[test_idx],validation_probabilities=maps)
    print('COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',choices=('polyp','brain','chest','abdomen'),required=True)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--warm-start',type=Path);p.add_argument('--learning-rate',type=float,default=.001)
    args=p.parse_args();train(args.task,args.data_root,args.output,args.epochs,args.warm_start,args.learning_rate)
