"""Calibrate an input-distribution guard on training features, then report held-out coverage.

This does not tune disease thresholds or use held-out labels to fit the guard.
"""
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from api.research_vision import probability,anatomy_distance


def calibrate(run,data_root,data_filename='vision-prepared-v1.npz'):
    with np.load(run/'anatomy.npz',allow_pickle=False) as source:model={k:source[k] for k in source.files}
    with np.load(data_root/data_filename,allow_pickle=False) as data:
        train=data['splits']=='train';test=data['splits']=='test'
        x,y=data['x'][train],data['y'][train]
        hidden=np.maximum(((x-model['mean'])/model['scale'])@model['w1']+model['b1'],0)
        centers=[];inverses=[];radii=[]
        for index in range(len(model['class_ids'])):
            values=hidden[y==index];center=values.mean(axis=0)
            covariance=np.cov(values,rowvar=False)
            regularization=max(.001,.01*np.trace(covariance)/covariance.shape[0])
            inverse=np.linalg.inv(covariance+np.eye(covariance.shape[0])*regularization)
            delta=values-center
            distances=np.einsum('bi,ij,bj->b',delta,inverse,delta)/hidden.shape[1]
            centers.append(center);inverses.append(inverse);radii.append(float(np.quantile(distances,.995))*1.15)
        model['hidden_centroids']=np.asarray(centers,dtype=np.float32)
        model['inverse_covariances']=np.asarray(inverses,dtype=np.float32)
        model['radii']=np.asarray(radii)
        scores=probability(data['x'][test],model);predicted=scores.argmax(axis=1)
        distances=anatomy_distance(data['x'][test],model,predicted)
        accepted=(scores.max(axis=1)>=model['thresholds'][predicted])&(distances<=model['radii'][predicted])
        evaluation=json.loads((run/'anatomy-evaluation.json').read_text())
        evaluation['metrics'].update({'accepted_coverage':float(accepted.mean()),'accepted_samples':int(accepted.sum()),
            'accepted_accuracy':float((predicted[accepted]==data['y'][test][accepted]).mean()) if accepted.any() else None})
    np.savez_compressed(run/'anatomy.npz',**model)
    evaluation['rejection_protocol']='Regularized per-class Mahalanobis distance in learned hidden features; 99.5th training percentile plus 15% margin'
    (run/'anatomy-evaluation.json').write_text(json.dumps(evaluation,indent=2),encoding='utf-8')
    manifest=json.loads((run/'vision-manifest.json').read_text())
    manifest['version']=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    manifest['anatomy'].update(evaluation)
    manifest['anatomy']['sha256']=hashlib.sha256((run/'anatomy.npz').read_bytes()).hexdigest()
    (run/'vision-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(evaluation,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('data_root',type=Path)
    a=p.parse_args();calibrate(a.run,a.data_root)
