"""Research-only joint box and mask inference on a shared ZYX voxel grid."""
import numpy as np
from .adaptive import analyze
from .tracking import analyze_volume_boxes
from .detection import box_iou


def analyze_joint(volume, spacing, registry, box_experts, *, region, modality,
                  preparation, budget=10., box_fraction=.5, mode='comprehensive',
                  match_iou=.1):
    x=np.asarray(volume,dtype=np.float32)
    if not np.isfinite(budget) or budget<=0 or not 0<box_fraction<1 or not 0<match_iou<=1:
        raise ValueError('Invalid joint policy')
    if x.ndim!=3 or not x.size or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
        raise ValueError('Expected shared normalized ZYX volume')
    policy=dict(region=region,modality=modality,preparation=preparation,mode=mode)
    boxes=analyze_volume_boxes(x,box_experts,spacing_zyx=spacing,budget=budget*box_fraction,**policy)
    maps,votes,masks=analyze(x,spacing,registry,budget=budget-boxes['estimated_cost'],**policy)
    # Preserve all candidates; a box can overlap several mask components.
    findings=[]; linked=set()
    for lesion in masks['findings']:
        bounds=[lesion['bbox_start_zyx'],lesion['bbox_stop_zyx']]
        matches=[]
        for track in boxes['tracks']:
            if track['finding']!=lesion['finding']: continue
            b=track['box_zyx']; overlap=box_iou(bounds,[b[:3],b[3:]])
            if overlap>=match_iou:
                matches.append(dict(track_id=track['track_id'],box_iou=overlap)); linked.add(track['track_id'])
        findings.append(dict(lesion,source='mask_and_box' if matches else 'mask_only',box_matches=matches))
    for track in boxes['tracks']:
        if track['track_id'] not in linked:
            findings.append(dict(track,source='box_only',volume_ml=None))
    return maps,votes,dict(findings=findings,box_receipt=boxes,mask_receipt=masks,
        estimated_cost=boxes['estimated_cost']+masks['estimated_cost'],clinical_enabled=False,
        review_required=True,negative_conclusion_supported=False)
