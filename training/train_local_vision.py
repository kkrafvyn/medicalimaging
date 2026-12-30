"""Train and evaluate CPU image-type recognition and supervised candidate-mask models.

All splits are deterministic hash-grouped image splits. Patient identifiers are
unavailable; receipts explicitly do not claim patient-independent validation.
"""
import argparse
import copy
import hashlib
import io
import json
import tarfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from api.research_vision import IMAGE_TYPES, anatomy_features, pixel_features, probability, clean_mask
from datasets.research_sources import SOURCES, acquire
from training.train_benchmark import forward, loss_and_gradients


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def group_key(image):
    small = np.asarray(image.convert('L').resize((9, 8), Image.Resampling.BILINEAR))
    return np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()


def split_for(group):
    value = int(hashlib.sha256(('vision-42:' + group).encode()).hexdigest()[:8], 16) % 1000
    return 'train' if value < 700 else 'val' if value < 850 else 'test'


def prepare(root):
    cached = root / 'vision-prepared-v1.npz'
    if cached.exists():
        with np.load(cached, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    mednist, kvasir = acquire('mednist', root), acquire('kvasir_seg', root)
    x, labels, splits, groups = [], [], [], []
    print('Reading labeled MedNIST images', flush=True)
    with tarfile.open(mednist, 'r:gz') as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 2 or parts[-2] not in IMAGE_TYPES[:6]:
                continue
            if member.size > 2_000_000:
                raise ValueError('Unexpected MedNIST member size')
            with Image.open(archive.extractfile(member)) as image:
                key = group_key(image)
                x.append(anatomy_features(image)); labels.append(IMAGE_TYPES.index(parts[-2]))
                groups.append(key); splits.append(split_for(key))
    seg_images, seg_masks, seg_splits, seg_ids = [], [], [], []
    print('Reading paired Kvasir-SEG images and masks', flush=True)
    with zipfile.ZipFile(kvasir) as archive:
        entries = {n.filename: n for n in archive.infolist() if not n.is_dir()}
        image_paths = sorted(n for n in entries if '/images/' in n and n.lower().endswith(('.jpg', '.png', '.jpeg')))
        if len(image_paths) != 1000:
            raise ValueError(f'Expected 1000 annotated Kvasir images, got {len(image_paths)}')
        for name in image_paths:
            mask_name = name.replace('/images/', '/masks/')
            if mask_name not in entries or max(entries[name].file_size, entries[mask_name].file_size) > 20_000_000:
                raise ValueError('Invalid image/mask pairing')
            with Image.open(io.BytesIO(archive.read(name))) as image, Image.open(io.BytesIO(archive.read(mask_name))) as mask:
                if image.size != mask.size:
                    raise ValueError('Image/mask dimensions differ')
                image = image.convert('RGB')
                key = group_key(image); split = split_for(key)
                x.append(anatomy_features(image)); labels.append(6); splits.append(split); groups.append(key)
                seg_images.append(np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR)))
                seg_masks.append(np.asarray(mask.convert('L').resize((64, 64), Image.Resampling.NEAREST)) >= 128)
                seg_splits.append(split); seg_ids.append(PurePosixPath(name).stem)
    # Conflicting labels in identical perceptual groups are excluded, not assigned invented labels.
    group_labels = {}
    for group, label in zip(groups, labels):
        group_labels.setdefault(group, set()).add(label)
    keep = np.array([len(group_labels[g]) == 1 for g in groups])
    result = {'x': np.asarray(x, dtype=np.float32)[keep], 'y': np.asarray(labels, dtype=np.int64)[keep],
              'splits': np.asarray(splits)[keep], 'groups': np.asarray(groups)[keep],
              'seg_images': np.asarray(seg_images, dtype=np.uint8), 'seg_masks': np.asarray(seg_masks, dtype=bool),
              'seg_splits': np.asarray(seg_splits), 'seg_ids': np.asarray(seg_ids)}
    np.savez_compressed(cached, **result)
    print('Prepared anatomy images:', len(result['y']), 'mask pairs:', len(seg_images), flush=True)
    return result


def initialize(nfeatures, hidden, nclasses, rng):
    return {'w1': (rng.normal(size=(nfeatures, hidden))*np.sqrt(2/nfeatures)).astype(np.float32),
            'b1': np.zeros(hidden, np.float32),
            'w2': (rng.normal(size=(hidden, nclasses))*np.sqrt(2/hidden)).astype(np.float32),
            'b2': np.zeros(nclasses, np.float32)}


def fit(x, y, evaluate, out, *, epochs, hidden, batch=512, patience=5):
    rng = np.random.default_rng(42)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .1)
    normalized = (x-mean)/scale
    weights = initialize(x.shape[1], hidden, int(y.max()+1), rng)
    moment = {k: np.zeros_like(v) for k, v in weights.items()}
    velocity = copy.deepcopy(moment)
    counts = np.bincount(y, minlength=weights['b2'].size)
    if (counts == 0).any():
        raise ValueError('A training class has no samples')
    class_weights = (len(y)/(len(counts)*counts)).astype(np.float32)
    best, stale, step, history, selected = -1., 0, 0, [], None
    for epoch in range(1, epochs+1):
        started=time.monotonic(); losses=[]
        order=rng.permutation(len(y))
        for start in range(0, len(y), batch):
            ix=order[start:start+batch]
            loss, gradients=loss_and_gradients(normalized[ix], y[ix], weights, class_weights)
            losses.append(loss); step+=1
            for key, gradient in gradients.items():
                moment[key]=.9*moment[key]+.1*gradient
                velocity[key]=.999*velocity[key]+.001*gradient**2
                weights[key]-=.001*(moment[key]/(1-.9**step))/(np.sqrt(velocity[key]/(1-.999**step))+1e-8)
        bundle={**weights, 'mean':mean, 'scale':scale}
        score, detail=evaluate(bundle)
        row={'epoch':epoch, 'training_loss':float(np.mean(losses)), 'validation_score':score,
             'seconds':round(time.monotonic()-started,2), **detail}
        history.append(row); print(json.dumps(row), flush=True)
        write_json(out.with_suffix('.history.json'), history)
        if score > best:
            best, stale, selected=score, 0, copy.deepcopy(bundle)
            np.savez_compressed(out, **selected)
        else:
            stale+=1
            if stale>=patience: break
    return selected, history


def classification_metrics(y, predicted, nclasses):
    matrix=np.zeros((nclasses,nclasses),dtype=int)
    np.add.at(matrix,(y,predicted),1)
    recall=np.diag(matrix)/np.maximum(matrix.sum(axis=1),1)
    return {'accuracy':float(np.mean(y==predicted)), 'balanced_accuracy':float(recall.mean()),
            'per_class_recall':recall.tolist(), 'confusion_matrix':matrix.tolist(), 'samples':len(y)}


def train_anatomy(data, out):
    x,y,splits=data['x'],data['y'],data['splits']
    nclasses=int(y.max())+1
    class_ids=data.get('class_ids',np.asarray(IMAGE_TYPES[:nclasses]))
    if len(class_ids)!=nclasses or not np.array_equal(np.unique(y),np.arange(nclasses)):
        raise ValueError('Image-type coverage does not match the labelled training classes')
    train,val,test=(splits==s for s in ('train','val','test'))
    if any(np.bincount(y[partition],minlength=nclasses).min()<10 for partition in (train,val,test)):
        raise ValueError('Each image type needs at least ten labelled examples in every split')
    def evaluate(model):
        scores=probability(x[val],model)
        m=classification_metrics(y[val], scores.argmax(axis=1), nclasses)
        return m['balanced_accuracy'], {'validation_accuracy':m['accuracy']}
    model,history=fit(x[train], y[train], evaluate, out/'anatomy.npz', epochs=22,hidden=96,batch=512)
    scores=probability(x[val],model); prediction=scores.argmax(axis=1)
    thresholds=[]
    for label in range(nclasses):
        eligible=[]
        for threshold in np.linspace(.6,.995,80):
            accepted=(prediction==label)&(scores[:,label]>=threshold)
            if accepted.sum()>=10 and (y[val][accepted]==label).mean()>=.98:
                eligible.append(float(threshold))
        thresholds.append(min(eligible) if eligible else 1.01)
    z=(x[train]-model['mean'])/model['scale']
    centroids=np.array([z[y[train]==i].mean(axis=0) for i in range(nclasses)])
    radii=np.array([float(np.quantile(np.mean((z[y[train]==i]-centroids[i])**2,axis=1),.99))*1.2 for i in range(nclasses)])
    model.update({'centroids':centroids,'radii':radii,'thresholds':np.array(thresholds), 'class_ids':np.array(class_ids)})
    np.savez_compressed(out/'anatomy.npz',**model)
    test_scores=probability(x[test],model); predicted=test_scores.argmax(axis=1)
    m=classification_metrics(y[test],predicted,nclasses)
    test_z=(x[test]-model['mean'])/model['scale']
    distance=np.mean((test_z-centroids[predicted])**2,axis=1)
    accepted=(test_scores.max(axis=1)>=np.array(thresholds)[predicted])&(distance<=radii[predicted])
    m.update({'accepted_coverage':float(accepted.mean()),
              'accepted_accuracy':float((predicted[accepted]==y[test][accepted]).mean()) if accepted.any() else None,
              'accepted_samples':int(accepted.sum())})
    return {'metrics':m,'thresholds':thresholds,'epochs':len(history),
            'experimental_enabled':m['balanced_accuracy']>=.85 and m['accepted_samples']>=100}, model


def segmentation_metrics(masks, predictions):
    intersection=(masks&predictions).sum(axis=(1,2))
    union=(masks|predictions).sum(axis=(1,2))
    dice=(2*intersection+1e-6)/(masks.sum(axis=(1,2))+predictions.sum(axis=(1,2))+1e-6)
    return {'mean_dice':float(dice.mean()),'median_dice':float(np.median(dice)),
            'mean_iou':float(((intersection+1e-6)/(union+1e-6)).mean()),'samples':len(masks)}


def maps_for(features, model):
    flat=features.reshape(-1,features.shape[-1])
    values=np.concatenate([probability(flat[i:i+32768],model)[:,1] for i in range(0,len(flat),32768)])
    return values.reshape(len(features),64,64)


def thresholded(maps, threshold):
    return np.array([clean_mask(m>=threshold)[0] for m in maps])


def train_localization(data,out):
    images,masks,splits=data['seg_images'],data['seg_masks'],data['seg_splits']
    features=np.array([pixel_features(Image.fromarray(image)) for image in images])
    train,val,test=(splits==s for s in ('train','val','test'))
    rng=np.random.default_rng(72); sampled_x=[];sampled_y=[]
    for feature,mask in zip(features[train],masks[train]):
        flat=mask.ravel()
        for label in (0,1):
            available=np.flatnonzero(flat==label)
            if len(available):
                chosen=rng.choice(available,size=min(256,len(available)),replace=False)
                sampled_x.append(feature[chosen]);sampled_y.append(np.full(len(chosen),label,dtype=np.int64))
    # A fixed validation subset selects the checkpoint; the full validation split selects threshold.
    val_features=features[val][:50];val_masks=masks[val][:50]
    def evaluate(model):
        maps=maps_for(val_features,model)
        candidates=[(float(t),segmentation_metrics(val_masks,maps>=t)['mean_dice']) for t in (.35,.5,.65,.8)]
        threshold,score=max(candidates,key=lambda pair:pair[1])
        return score,{'validation_threshold':threshold}
    model,history=fit(np.concatenate(sampled_x),np.concatenate(sampled_y),evaluate,out/'localization.npz',
                      epochs=28,hidden=64,batch=1024,patience=6)
    validation=maps_for(features[val],model)
    candidates=[(float(t),segmentation_metrics(masks[val],thresholded(validation,t))) for t in np.linspace(.2,.9,15)]
    threshold,validation_metrics=max(candidates,key=lambda pair:pair[1]['mean_dice'])
    model['threshold']=np.array(threshold)
    np.savez_compressed(out/'localization.npz',**model)
    spatial_prior=masks[train].mean(axis=0)
    prior_threshold=max(np.linspace(.1,.8,15),key=lambda t:segmentation_metrics(masks[val],np.broadcast_to(spatial_prior>=t,masks[val].shape))['mean_dice'])
    # The test split is evaluated after all model and threshold choices are frozen.
    test_maps=maps_for(features[test],model)
    m=segmentation_metrics(masks[test],thresholded(test_maps,threshold))
    baseline=segmentation_metrics(masks[test],np.broadcast_to(spatial_prior>=prior_threshold,masks[test].shape))
    return {'metrics':m,'validation':validation_metrics,'spatial_prior_baseline':baseline,
            'threshold':threshold,'epochs':len(history),
            'experimental_enabled':m['mean_dice']>=.4 and m['mean_dice']>=baseline['mean_dice']+.02},model


def train(root,out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'vision-manifest.json').exists():
        raise FileExistsError('This run is complete; use a new output directory')
    data=prepare(root)
    for split in ('train','val','test'):
        print(split,'anatomy',int((data['splits']==split).sum()),'masks',int((data['seg_splits']==split).sum()),flush=True)
    if (out/'anatomy-evaluation.json').exists():
        anatomy=json.loads((out/'anatomy-evaluation.json').read_text())
    else:
        anatomy,_=train_anatomy(data,out);write_json(out/'anatomy-evaluation.json',anatomy)
    print('ANATOMY COMPLETE',json.dumps(anatomy),flush=True)
    localization,_=train_localization(data,out);write_json(out/'localization-evaluation.json',localization)
    print('LOCALIZATION COMPLETE',json.dumps(localization),flush=True)
    manifest={'version':datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'), 'clinical_enabled':False,
              'evaluation_reviewed':False,'patient_split_verified':False,'image_types':IMAGE_TYPES[:int(data['y'].max())+1],
              'split_protocol':'Deterministic perceptual-hash-grouped image split; patient independence unverified',
              'source_archives':{name:{**source,'observed_sha256':hashlib.sha256((root/source['filename']).read_bytes()).hexdigest()} for name,source in SOURCES.items()}}
    for task,evaluation,filename in [('anatomy',anatomy,'anatomy.npz'),('localization',localization,'localization.npz')]:
        manifest[task]={'file':filename,'sha256':hashlib.sha256((out/filename).read_bytes()).hexdigest(),**evaluation}
    write_json(out/'vision-manifest.json',manifest)
    from training.calibrate_vision_rejection import calibrate
    calibrate(out,root)
    print('VISION TRAINING COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();train(args.data_root,args.output)
