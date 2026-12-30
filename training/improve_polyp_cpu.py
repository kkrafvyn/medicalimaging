"""Train a higher-resolution texture MLP while larger CNN datasets are acquired."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from api.research_vision import pixel_features_v2,pixel_features,probability,clean_mask
from training.lesion_data import load_data
from training.train_local_vision import fit,segmentation_metrics


def predictions(images,model,threshold=None):
    outputs=[]
    for image in images:
        features=pixel_features_v2(Image.fromarray(image))
        values=probability(features,model)[:,1].reshape(128,128)
        if threshold is not None:
            mask=clean_mask(values>=threshold)[0]
            if mask.mean()>.65:mask[:]=False
            outputs.append(mask)
        else:outputs.append(values)
    return np.asarray(outputs)


def threshold_maps(maps,threshold):
    results=[]
    for m in maps:
        mask=clean_mask(m>=threshold)[0]
        if mask.mean()>.65:mask[:]=False
        results.append(mask)
    return np.asarray(results)


def train(root,out):
    out.mkdir(parents=True,exist_ok=True)
    data=load_data('polyp',root);images,masks=data['images'],data['masks']
    train,val,test=[data['splits']==s for s in ('train','val','test')]
    rng=np.random.default_rng(2027);xs=[];ys=[]
    for image,mask in zip(images[train],masks[train]):
        features=pixel_features_v2(Image.fromarray(image));flat=mask.ravel()
        for label in (0,1):
            available=np.flatnonzero(flat==label)
            if len(available):
                at=rng.choice(available,min(384,len(available)),replace=False)
                xs.append(features[at]);ys.append(np.full(len(at),label,dtype=np.int64))
    validation_images=images[val][:40];validation_masks=masks[val][:40]
    val_features=np.array([pixel_features_v2(Image.fromarray(im)) for im in validation_images])
    def evaluate(model):
        flat=val_features.reshape(-1,val_features.shape[-1])
        maps=np.concatenate([probability(flat[i:i+32768],model)[:,1] for i in range(0,len(flat),32768)]).reshape(-1,128,128)
        options=[(segmentation_metrics(validation_masks,maps>=t)['mean_dice'],t) for t in (.4,.55,.7,.85)]
        score,threshold=max(options);return score,{'validation_threshold':threshold}
    model,history=fit(np.concatenate(xs),np.concatenate(ys),evaluate,out/'localization.npz',epochs=48,hidden=192,batch=2048,patience=10)
    maps=predictions(images[val],model)
    options=[(segmentation_metrics(masks[val],threshold_maps(maps,float(t))),float(t)) for t in np.linspace(.3,.9,13)]
    validation,threshold=max(options,key=lambda pair:pair[0]['mean_dice'])
    model.update(threshold=np.array(threshold),input_size=np.array(128),feature_version=np.array(2))
    np.savez_compressed(out/'localization.npz',**model)
    result=segmentation_metrics(masks[test],predictions(images[test],model,threshold))
    # Direct comparison uses the same 128px held-out annotations and serving cleanup.
    with np.load(Path(__file__).resolve().parents[1]/'api/artifacts/localization.npz',allow_pickle=False) as source:old={k:source[k] for k in source.files}
    baseline=[]
    for im in images[test]:
        raw=probability(pixel_features(Image.fromarray(im)),old)[:,1].reshape(64,64)
        mask=clean_mask(raw>=float(old['threshold']))[0]
        if mask.mean()>.65:mask[:]=False
        baseline.append(np.asarray(Image.fromarray(mask).resize((128,128),Image.Resampling.NEAREST)))
    previous=segmentation_metrics(masks[test],np.asarray(baseline))
    evaluation={'metrics':result,'validation':validation,'previous_deployed_same_grid':previous,'threshold':threshold,'epochs':len(history),
                'input_size':128,'feature_version':2,'architecture':'NumPy texture MLP 46-192-2','clinical_enabled':False,'evaluation_reviewed':False,
                'experimental_enabled':result['mean_dice']>=previous['mean_dice']+.02 and validation['mean_dice']>=.5,
                'sha256':hashlib.sha256((out/'localization.npz').read_bytes()).hexdigest(),
                'limitations':['Polyp-positive Kvasir-SEG only; no normal-image specificity evaluation.','Perceptual-group split, patient independence unverified.','Not clinically validated.']}
    (out/'evaluation.json').write_text(json.dumps(evaluation,indent=2),encoding='utf-8')
    print('COMPLETED',json.dumps(evaluation),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();train(a.data_root,a.output)
