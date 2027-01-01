"""Research-only association of fused slice boxes into volumetric candidates."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .box_fusion import iou


def track_slices(findings, *, spacing_zyx, min_iou=.3, max_missing=0):
    spacing=np.asarray(spacing_zyx,float)
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):
        raise ValueError('Invalid voxel spacing')
    if not 0<min_iou<=1 or type(max_missing) is not int or max_missing<0:
        raise ValueError('Invalid association policy')
    slices={}
    for row in findings:
        z=row['slice_index']; b=np.asarray(row['box_xyxy'],float)
        if type(z) is not int or z<0 or b.shape!=(4,) or not np.isfinite(b).all() or np.any(b[:2]<0) or np.any(b[2:]<=b[:2]) or not row['finding']:
            raise ValueError('Invalid slice finding')
        slices.setdefault(z,[]).append(row)
    tracks=[]
    for z, rows in sorted(slices.items()):
        rows=sorted(rows,key=lambda r:(r['finding'],tuple(r['box_xyxy'])))
        active=[t for t in tracks if z-t[-1]['slice_index']<=max_missing+1]
        weights=np.zeros((len(active),len(rows)))
        for i,t in enumerate(active):
            for j,r in enumerate(rows):
                if t[-1]['finding']==r['finding']:
                    overlap=iou(t[-1]['box_xyxy'],r['box_xyxy'])
                    if overlap>=min_iou: weights[i,j]=1+overlap
        matched=set()
        if weights.size:
            for i,j in zip(*linear_sum_assignment(-weights)):
                if weights[i,j]>0:
                    active[i].append(rows[j]); matched.add(j)
        tracks.extend([r] for j,r in enumerate(rows) if j not in matched)
    result=[]
    for i,t in enumerate(tracks):
        boxes=np.asarray([r['box_xyxy'] for r in t]); z0=t[0]['slice_index']; z1=t[-1]['slice_index']+1
        lo=np.array([z0,boxes[:,1].min(),boxes[:,0].min()]); hi=np.array([z1,boxes[:,3].max(),boxes[:,2].max()])
        result.append(dict(track_id=i+1,finding=t[0]['finding'],box_zyx=[*lo.tolist(),*hi.tolist()],extent_mm=((hi-lo)*spacing).tolist(),observed_slices=[r['slice_index'] for r in t],missing_slices=z1-z0-len(t),models=sorted({m for r in t for m in r.get('models',[])}),geometry='box_envelope',clinical_enabled=False))
    return result


def analyze_volume_boxes(volume, experts, *, spacing_zyx, min_iou=.3,max_missing=0, **policy):
    from .box_fusion import analyze_boxes
    result=analyze_boxes(volume,experts,**policy)
    result['tracks']=track_slices(result['findings'],spacing_zyx=spacing_zyx,min_iou=min_iou,max_missing=max_missing)
    return result
