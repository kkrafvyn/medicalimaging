"""Checksum-verified, bounded CPU inference for independently evaluated lesion tasks."""
import base64
import hashlib
import importlib.util
import io
import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).parent/'artifacts'
INFERENCE_SLOT=threading.BoundedSemaphore(1)


@lru_cache(maxsize=1)
def manifest():
    path=ROOT/'lesion-manifest.json'
    if not path.exists():return None
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('clinical_enabled') is not False:
        raise ValueError('Clinical use must remain explicitly disabled')
    for entry in data.get('models',[]):
        if entry.get('experimental_enabled') is not True:continue
        name=entry['file'];path=ROOT/name
        if Path(name).name!=name or path.suffix!='.onnx' or path.stat().st_size>2_000_000:
            raise ValueError('Invalid lesion artifact')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError('Lesion artifact checksum mismatch')
        if entry.get('input_size')!=128 or not .05<=entry['threshold']<=.99:
            raise ValueError('Invalid lesion model settings')
    return data


def enabled_models():
    try:
        data=manifest()
        if not data or importlib.util.find_spec('onnxruntime') is None:return []
        return [m for m in data.get('models',[]) if m.get('experimental_enabled') is True]
    except (ValueError,OSError,KeyError,TypeError):return []


@lru_cache(maxsize=2)
def session(filename):
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    options.enable_cpu_mem_arena=False
    return ort.InferenceSession(str(ROOT/filename),sess_options=options,providers=['CPUExecutionProvider'])


def localize(image,image_type):
    from api.research_vision import clean_mask
    entry=next((m for m in enabled_models() if m['image_type']==image_type),None)
    if entry is None:return None
    image=image.convert('RGB').resize((128,128),Image.Resampling.BILINEAR)
    tensor=np.asarray(image,dtype=np.float32).transpose(2,0,1)[None]/255
    with INFERENCE_SLOT:
        logits=session(entry['file']).run(None,{'image':tensor})[0][0,0]
    scores=1/(1+np.exp(-np.clip(logits,-40,40)))
    mask,boxes=clean_mask(scores>=entry['threshold'])
    result={'status':'abstained','model_id':entry['model_id'],'model_version':manifest()['version'],
            'reason':'No stable candidate mask; this does not rule out an abnormality.',
            'limitations':entry['limitations']}
    if mask.mean()<12/(128*128) or mask.mean()>.65:return result
    rgba=np.zeros((128,128,4),dtype=np.uint8);rgba[mask]=[246,171,63,110]
    buffer=io.BytesIO();Image.fromarray(rgba).save(buffer,format='PNG')
    result.update(status='candidate',label=entry['target']+' candidate',mask_width=128,mask_height=128,
                  mask_png_base64=base64.b64encode(buffer.getvalue()).decode('ascii'),boxes=boxes,
                  area_fraction=float(mask.mean()),threshold=entry['threshold'],reason=None)
    return result
