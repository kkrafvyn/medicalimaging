"""Slice detector adapters. Boxes are not segmentation masks."""
import numpy as np

def normalize_boxes(boxes, scores, labels, shape, threshold=.5):
    b=np.asarray(boxes,dtype=float).reshape(-1,4); s=np.asarray(scores,dtype=float); l=np.asarray(labels)
    if s.shape!=(len(b),) or l.shape!=s.shape or not np.isfinite(b).all() or not np.isfinite(s).all() or np.any((s<0)|(s>1)) or not 0<=threshold<=1: raise ValueError('Invalid detections')
    h,w=shape
    b=np.clip(b,0,[w,h,w,h]); out=[]
    for box,score,label in zip(b,s,l):
        if score>=threshold and box[2]>box[0] and box[3]>box[1]: out.append(dict(box_xyxy=box.tolist(),score=float(score),label=int(label)))
    return out

class TorchvisionAdapter:
    """Faster R-CNN, RetinaNet or compatible torchvision detector."""
    def __init__(self,model,device='cpu',threshold=.5):
        self.model=model.to(device).eval(); self.device=device; self.threshold=threshold
    def __call__(self,image):
        import torch
        x=np.asarray(image,dtype=np.float32)
        if x.ndim!=2 or not np.isfinite(x).all() or np.any((x<0)|(x>1)): raise ValueError('Expected normalized grayscale slice')
        with torch.inference_mode(): r=self.model([torch.from_numpy(x).repeat(3,1,1).to(self.device)])[0]
        return normalize_boxes(*(r[k].detach().cpu().numpy() for k in ('boxes','scores','labels')),x.shape,self.threshold)

class UltralyticsAdapter:
    """YOLO or RT-DETR with explicitly supplied compatible weights."""
    def __init__(self,model,threshold=.5,device='cpu'):
        self.model=model; self.threshold=threshold; self.device=device
    def __call__(self,image):
        x=np.asarray(image,dtype=np.float32)
        if x.ndim!=2 or not np.isfinite(x).all() or np.any((x<0)|(x>1)): raise ValueError('Expected normalized grayscale slice')
        rgb=np.repeat(np.rint(x*255).astype(np.uint8)[...,None],3,axis=-1)
        b=self.model.predict(rgb,conf=self.threshold,device=self.device,verbose=False)[0].boxes
        return normalize_boxes(*(v.detach().cpu().numpy() for v in (b.xyxy,b.conf,b.cls)),x.shape,self.threshold)

def detect_slices(volume,adapter):
    x=np.asarray(volume)
    if x.ndim!=3 or not x.size: raise ValueError('Expected ZYX volume')
    return [dict(r,slice_index=z,geometry='2d_box',clinical_enabled=False) for z,img in enumerate(x) for r in adapter(img)]
