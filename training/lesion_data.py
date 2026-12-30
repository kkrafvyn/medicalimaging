"""CPU-friendly 2-D lesion datasets with case-disjoint splits and provenance."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from datasets.msd_lesions import TASKS
from training.train_local_vision import group_key, split_for

SIZE = 128


def resize_image(array):
    return np.asarray(Image.fromarray(array).resize((SIZE,SIZE),Image.Resampling.BILINEAR))


def resize_mask(array):
    return np.asarray(Image.fromarray(array.astype(np.uint8)).resize((SIZE,SIZE),Image.Resampling.NEAREST)) > 0


def spread(indices, limit):
    if len(indices) <= limit:
        return indices
    return indices[np.linspace(0,len(indices)-1,limit).round().astype(int)]


def prepare_polyp(root):
    path = root/'polyp-128-v2.npz'
    if path.exists():
        return path
    images,masks,splits,cases=[],[],[],[]
    with zipfile.ZipFile(root/'kvasir-seg.zip') as archive:
        names=sorted(n for n in archive.namelist() if '/images/' in n and n.lower().endswith(('.jpg','.png')))
        for name in names:
            with Image.open(io.BytesIO(archive.read(name))) as image, Image.open(io.BytesIO(archive.read(name.replace('/images/','/masks/')))) as mask:
                image=image.convert('RGB')
                images.append(resize_image(np.asarray(image)))
                masks.append(resize_mask(np.asarray(mask.convert('L'))>=128))
                key=group_key(image);splits.append(split_for(key));cases.append(key)
    np.savez_compressed(path,images=np.asarray(images),masks=np.asarray(masks),splits=np.asarray(splits),cases=np.asarray(cases))
    return path


def prepare_msd(task,root):
    import nibabel as nib
    path=root/f'{task}-128-v3.npz'
    if path.exists():
        return path
    cohort=json.loads((root/'msd'/TASKS[task]['archive']/'cohort.json').read_text())
    images,masks,splits,cases,slices,region_present=[],[],[],[],[],[]
    for index,record in enumerate(cohort['records']):
        image=nib.as_closest_canonical(nib.load(record['image']))
        mask=nib.as_closest_canonical(nib.load(record['mask']))
        if image.shape[:3]!=mask.shape or not np.allclose(image.affine,mask.affine,atol=1e-3):
            raise ValueError('Image/mask physical geometry mismatch')
        # MSD Task01 channel order is declared in dataset.json: 0=FLAIR.
        if task=='brain' and 'flair' not in cohort['source_metadata']['modality'].get('0','').lower():
            raise ValueError('FLAIR channel provenance mismatch')
        volume=np.asarray(image.dataobj,dtype=np.float32)
        if volume.ndim==4:
            volume=volume[:,:,:,0]
        labels=np.asarray(mask.dataobj)
        target=np.isin(labels,TASKS[task]['mask_labels'])
        positives=np.flatnonzero(target.sum(axis=(0,1))>0)
        # Include real non-lesion slices from the same scans; these are not healthy patients.
        body=(volume!=0).mean(axis=(0,1)) if task=='brain' else (volume>-700).mean(axis=(0,1))
        negatives=np.flatnonzero((target.sum(axis=(0,1))==0)&(body>.1))
        selected=np.unique(np.r_[spread(positives,16),spread(negatives,12)])
        if task=='brain':
            nonzero=volume[volume>0]
            low,high=np.percentile(nonzero,[1,99]) if len(nonzero) else (0,1)
        else:
            # Fixed CT windows preserve a reproducible PNG upload representation.
            low,high=(-1000,400) if task=='chest' else (-150,250)
        for z in selected:
            gray=np.uint8(np.clip((volume[:,:,z]-low)/max(high-low,1e-6),0,1)*255)
            # RAS canonical axial plane: anterior up, patient right at viewer left.
            gray=np.rot90(gray); lesion=np.rot90(target[:,:,z])
            images.append(np.repeat(resize_image(gray)[:,:,None],3,axis=2))
            masks.append(resize_mask(lesion));splits.append(record['split'])
            cases.append(record['case_id']);slices.append(int(z))
            # An annotation in the named organ establishes its presence. Healthy
            # vessels identify abdominal anatomy but are never lesion targets.
            region_present.append(bool((labels[:,:,z]>0).any()) if task!='brain' else bool(body[z]>.1))
        print('Prepared',task,index+1,'/',len(cohort['records']),record['case_id'],len(selected),flush=True)
    np.savez_compressed(path,images=np.asarray(images),masks=np.asarray(masks),splits=np.asarray(splits),cases=np.asarray(cases),slices=np.asarray(slices),region_present=np.asarray(region_present))
    return path


def load_data(task,root):
    path=prepare_polyp(root) if task=='polyp' else prepare_msd(task,root)
    with np.load(path,allow_pickle=False) as data:
        result={k:data[k] for k in data.files}
    partitions=[set(result['cases'][result['splits']==s]) for s in ('train','val','test')]
    if any(partitions[i]&partitions[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('Case leakage between partitions')
    return result
