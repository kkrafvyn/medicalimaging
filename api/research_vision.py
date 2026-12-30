"""Lightweight experimental image-type and mask models, with explicit abstention.

These models are separate from the reviewed clinical/research inference router.
They never claim clinical validation, calibrated probabilities, or universal coverage.
"""
import base64
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

IMAGE_TYPES = ['AbdomenCT', 'BreastMRI', 'CXR', 'ChestCT', 'Hand', 'HeadCT', 'ColorectalEndoscopy', 'BrainFLAIR']
TYPE_INFO = {
    'AbdomenCT': ('abdomen', 'Abdominal CT'), 'BreastMRI': ('breast', 'Breast MRI'),
    'CXR': ('chest', 'Chest X-ray'), 'ChestCT': ('chest', 'Chest CT'),
    'Hand': ('upper_limb', 'Hand X-ray'), 'HeadCT': ('head', 'Head CT'),
    'ColorectalEndoscopy': ('colorectal', 'Colorectal endoscopy'),
    'BrainFLAIR': ('brain', 'Brain FLAIR MRI'),
}


def oriented_rgb(image):
    return ImageOps.exif_transpose(image).convert('RGB')


def anatomy_features(image):
    image = oriented_rgb(image)
    gray = np.asarray(image.convert('L').resize((28, 28), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    rgb = np.asarray(image.resize((28, 28), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    return np.concatenate([gray.ravel(), rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1))]).astype(np.float32)


def pixel_features(image, size=64):
    image = oriented_rgb(image).resize((size, size), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255
    low, high, gray = rgb.min(axis=2), rgb.max(axis=2), rgb.mean(axis=2)
    saturation = (high - low) / np.maximum(high, .01)
    fields = [rgb, np.stack([low, high, gray, saturation], axis=-1)]
    local = []
    for radius in (2, 6, 12):
        mean = np.asarray(image.filter(ImageFilter.BoxBlur(radius)), dtype=np.float32) / 255
        fields.append(mean)
        local.append(mean)
    fields.append(rgb - local[1])
    gy, gx = np.gradient(gray)
    yy, xx = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    fields += [np.stack([gx, gy], axis=-1), np.stack([xx, yy, xx**2, yy**2], axis=-1),
               np.stack([rgb[:, :, 0]-rgb[:, :, 1], rgb[:, :, 1]-rgb[:, :, 2], rgb[:, :, 0]-rgb[:, :, 2]], axis=-1)]
    return np.concatenate(fields, axis=-1).reshape(size*size, -1).astype(np.float32)


def probability(x, weights):
    x = (x - weights['mean']) / weights['scale']
    hidden = np.maximum(x @ weights['w1'] + weights['b1'], 0)
    logits = hidden @ weights['w2'] + weights['b2']
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def pixel_features_v2(image,size=128):
    """Higher-resolution colour, texture and image-relative context for CPU baselines."""
    image=oriented_rgb(image).resize((size,size),Image.Resampling.BILINEAR)
    rgb=np.asarray(image,dtype=np.float32)/255
    mean=rgb.mean(axis=(0,1));std=np.maximum(rgb.std(axis=(0,1)),.08)
    fields=[pixel_features(image,size).reshape(size,size,-1),
            np.broadcast_to(mean,rgb.shape),np.broadcast_to(std,rgb.shape),(rgb-mean)/std]
    squared=Image.fromarray(np.uint8(rgb**2*255))
    for radius in (2,8,16):
        local=np.asarray(image.filter(ImageFilter.BoxBlur(radius)),dtype=np.float32)/255
        second=np.asarray(squared.filter(ImageFilter.BoxBlur(radius)),dtype=np.float32)/255
        fields.append(np.sqrt(np.maximum(second-local**2,0)))
    return np.concatenate(fields,axis=2).reshape(size*size,-1).astype(np.float32)


def anatomy_distance(x, model, indices):
    """Distance in learned feature space, accounting for within-class correlations."""
    normalized=(x-model['mean'])/model['scale']
    if 'inverse_covariances' not in model:
        return np.mean((normalized-model['centroids'][indices])**2,axis=1)
    hidden=np.maximum(normalized@model['w1']+model['b1'],0)
    distances=np.zeros(len(hidden),dtype=np.float64)
    for index in np.unique(indices):
        selected=indices==index
        delta=hidden[selected]-model['hidden_centroids'][index]
        distances[selected]=np.einsum('bi,ij,bj->b',delta,model['inverse_covariances'][index],delta)/hidden.shape[1]
    return distances


def clean_mask(mask, min_pixels=12):
    """Remove tiny islands. Return connected-component boxes in normalized coordinates."""
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    visited = np.zeros_like(mask)
    result = np.zeros_like(mask)
    boxes = []
    for sy, sx in zip(*np.nonzero(mask)):
        if visited[sy, sx]:
            continue
        stack, points = [(int(sy), int(sx))], []
        visited[sy, sx] = True
        while stack:
            y, x = stack.pop()
            points.append((y, x))
            for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(points) >= min_pixels:
            ys, xs = np.array(points).T
            result[ys, xs] = True
            boxes.append({'x': float(xs.min()/width), 'y': float(ys.min()/height),
                          'width': float((xs.max()+1-xs.min())/width), 'height': float((ys.max()+1-ys.min())/height),
                          'area_fraction': len(points)/(height*width)})
    return result, sorted(boxes, key=lambda b: b['area_fraction'], reverse=True)[:8]


@lru_cache(maxsize=1)
def load_models():
    root = Path(__file__).parent / 'artifacts'
    manifest_path = root / 'vision-manifest.json'
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('clinical_enabled') is not False:
        raise ValueError('Experimental model must explicitly disable clinical use')
    loaded = {}
    for task in ('anatomy', 'localization'):
        entry = manifest.get(task)
        if not entry or entry.get('experimental_enabled') is not True:
            continue
        if Path(entry['file']).name != entry['file']:
            raise ValueError('Invalid model filename')
        path = root / entry['file']
        if path.stat().st_size > 2_000_000 or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Model artifact integrity check failed')
        with np.load(path, allow_pickle=False) as archive:
            loaded[task] = {k: archive[k] for k in archive.files}
    return manifest, loaded


def availability():
    try:
        bundle = load_models()
        from api.research_lesions import enabled_models
        lesions=enabled_models()
        scopes=[{'image_type':m['image_type'],'target':m['target']} for m in lesions]
        if not any(s['image_type']=='ColorectalEndoscopy' for s in scopes) and bundle and 'localization' in bundle[1]:
            scopes.append({'image_type':'ColorectalEndoscopy','target':'Polyp'})
        return {'experimental_anatomy': bool(bundle and 'anatomy' in bundle[1]),
                'experimental_localization': bool(scopes),
                'supported_image_types': bundle[0].get('image_types', []) if bundle else [],
                'experimental_localization_scopes':scopes,
                'localization_scope': '; '.join(s['image_type']+': '+s['target'] for s in scopes)}
    except (ValueError, OSError, KeyError):
        return {'experimental_anatomy': False, 'experimental_localization': False, 'supported_image_types': []}


def noise_like(image):
    """Reject unstructured high-frequency inputs before feature downsampling."""
    gray = image.convert('L')
    gray.thumbnail((256, 256))
    pixels = np.asarray(gray, dtype=np.float32) / 255
    variance = float(pixels.var())
    if min(pixels.shape) < 28 or variance < .0025:
        return False
    horizontal = float(np.square(np.diff(pixels, axis=1)).mean()) / variance
    vertical = float(np.square(np.diff(pixels, axis=0)).mean()) / variance
    return min(horizontal, vertical) > 1.75


def analyze(image):
    bundle = load_models()
    if not bundle or 'anatomy' not in bundle[1]:
        raise ValueError('Experimental anatomy model is not available')
    manifest, models = bundle
    image = oriented_rgb(image)
    raw = anatomy_features(image)
    result = {'research_only': True, 'clinical_use': False, 'experimental': True,
              'model_version': manifest['version'], 'anatomy': {'status': 'abstained'},
              'localization': {'status': 'not_supported'},
              'limitations': ['Experimental, limited image-type coverage; not a diagnosis.',
                              'Model scores are not calibrated clinical probabilities.',
                              'Unsupported images can still be misclassified; confirm the image type.']}
    if float(raw[:784].std()) < .025 or min(image.size) < 28:
        result['anatomy']['reason'] = 'Insufficient image detail for this model'
        return result
    if noise_like(image):
        result['anatomy']['reason'] = 'Unstructured image texture outside the supported input quality range'
        return result
    model = models['anatomy']
    scores = probability(raw[None], model)[0]
    index = int(scores.argmax())
    distance = float(anatomy_distance(raw[None],model,np.array([index]))[0])
    label = str(model['class_ids'][index])
    score = float(scores[index])
    accepted = score >= float(model['thresholds'][index]) and distance <= float(model['radii'][index])
    result['anatomy'].update({'status': 'predicted' if accepted else 'abstained',
                              'model_score': score, 'image_type': label if accepted else None,
                              'reason': None if accepted else 'Input is outside the model acceptance range'})
    if not accepted:
        return result
    region, display = TYPE_INFO[label]
    result['anatomy'].update({'region': region, 'label': display})
    from api.research_lesions import localize
    candidate=localize(image,label)
    if candidate is not None:
        result['localization']=candidate
        result['limitations']+=candidate.pop('limitations',[])
        return result
    if label != 'ColorectalEndoscopy' or 'localization' not in models:
        result['localization']['reason'] = 'No localization model is available for this image type'
        return result
    segmenter = models['localization']
    size=int(segmenter.get('input_size',64))
    if size not in (64,128):raise ValueError('Unsupported model mask size')
    features=pixel_features_v2(image,size) if int(segmenter.get('feature_version',1))==2 else pixel_features(image,size)
    score_map = probability(features, segmenter)[:, 1].reshape(size, size)
    mask, boxes = clean_mask(score_map >= float(segmenter['threshold']))
    # A grossly large mask is not a trustworthy localization for this small model.
    minimum_area=.003 if size==64 else 12/(size*size)
    if mask.mean() < minimum_area or mask.mean() > .65:
        result['localization'] = {'status': 'abstained', 'reason': 'No stable candidate mask at the validation-selected threshold'}
        return result
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[mask] = [246, 171, 63, 110]
    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format='PNG')
    result['localization'] = {'status': 'candidate', 'label': 'Experimental polyp candidate',
                              'mask_png_base64': base64.b64encode(buffer.getvalue()).decode('ascii'),
                              'mask_width': size, 'mask_height': size, 'boxes': boxes,
                              'area_fraction': float(mask.mean()),
                              'threshold': float(segmenter['threshold'])}
    result['limitations'] += ['Localization was trained on polyp-positive colonoscopy images only; normal-image specificity is unmeasured.',
                                f'The {size}x{size} mask is a coarse research candidate, not a verified lesion boundary.']
    return result
