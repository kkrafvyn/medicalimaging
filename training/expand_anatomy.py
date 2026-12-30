"""Extend the image-type router with case-disjoint lesion-source slices."""
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
from PIL import Image

from api.research_vision import IMAGE_TYPES,anatomy_features
from datasets.msd_lesions import TASKS
from training.lesion_data import load_data
from training.train_local_vision import train_anatomy,group_key
from training.calibrate_vision_rejection import calibrate


def train(root,out):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(root/'vision-prepared-v1.npz',allow_pickle=False) as source:
        x=list(source['x']);y=list(source['y']);splits=list(source['splits']);groups=list(source['groups'])
    for task in ('brain','chest','abdomen'):
        data=load_data(task,root)
        label=IMAGE_TYPES.index(TASKS[task]['image_type'])
        for image,split,present in zip(data['images'],data['splits'],data['region_present']):
            if not present:continue
            pil=Image.fromarray(image)
            x.append(anatomy_features(pil));y.append(label);splits.append(split);groups.append(group_key(pil))
    assignments={}
    for g,s,label in zip(groups,splits,y):assignments.setdefault(g,set()).add((s,int(label)))
    keep=np.array([len(assignments[g])==1 for g in groups])
    data={'x':np.asarray(x)[keep],'y':np.asarray(y)[keep],'splits':np.asarray(splits)[keep],
          'groups':np.asarray(groups)[keep],'class_ids':np.asarray(IMAGE_TYPES)}
    np.savez_compressed(root/'vision-prepared-v2.npz',**data)
    evaluation,_=train_anatomy(data,out)
    (out/'anatomy-evaluation.json').write_text(json.dumps(evaluation,indent=2))
    manifest={'version':datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),'clinical_enabled':False,
              'evaluation_reviewed':False,'patient_split_verified':False,'image_types':IMAGE_TYPES,
              'split_protocol':'MSD cases disjoint; CT routing labels require organ annotations on that slice (tumour or hepatic vessel); skull-stripped FLAIR brain foreground establishes brain presence. MedNIST/Kvasir perceptual groups disjoint; patient identities unavailable. Conflicting groups excluded.',
              'anatomy':{'file':'anatomy.npz',**evaluation},'cross_split_groups_excluded':int((~keep).sum())}
    (out/'vision-manifest.json').write_text(json.dumps(manifest,indent=2))
    calibrate(out,root,'vision-prepared-v2.npz')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();train(a.data_root,a.output)
