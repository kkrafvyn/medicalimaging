"""Research-only native volumetric inference; input axes Z,Y,X."""
import itertools
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv3d(a,b,3,padding=1),nn.GroupNorm(1,b),nn.ReLU(),nn.Conv3d(b,b,3,padding=1),nn.GroupNorm(1,b),nn.ReLU())

class UNet3D(nn.Module):
    def __init__(self,in_channels=1,classes=1,width=16):
        super().__init__()
        self.a=Block(in_channels,width); self.b=Block(width,width*2); self.c=Block(width*2,width*4)
        self.d=Block(width*6,width*2); self.e=Block(width*3,width); self.out=nn.Conv3d(width,classes,1)
    def forward(self,x):
        a=self.a(x); b=self.b(F.max_pool3d(a,2)); c=self.c(F.max_pool3d(b,2))
        d=self.d(torch.cat([F.interpolate(c,size=b.shape[2:],mode='trilinear',align_corners=False),b],1))
        return self.out(self.e(torch.cat([F.interpolate(d,size=a.shape[2:],mode='trilinear',align_corners=False),a],1)))

def sliding_window(volume,predictor,patch=(32,64,64),overlap=.5):
    x=np.asarray(volume,dtype=np.float32)
    if x.ndim!=3 or not x.size or not np.isfinite(x).all() or len(patch)!=3 or any(not isinstance(p,int) or p<4 for p in patch) or not 0<=overlap<1: raise ValueError('Invalid volume or patch settings')
    shape=x.shape; x=np.pad(x,[(0,max(0,p-n)) for p,n in zip(patch,shape)],mode='edge')
    def starts(n,p):
        s=list(range(0,n-p+1,max(1,int(p*(1-overlap)))))
        if s[-1]!=n-p:s.append(n-p)
        return s
    w=np.ones(patch,np.float32)
    for axis,p in enumerate(patch):
        v=np.maximum(np.hanning(p),.05); dims=[1]*3; dims[axis]=p; w*=v.reshape(dims)
    total=np.zeros(x.shape,np.float32); weights=np.zeros_like(total)
    for start in itertools.product(*(starts(n,p) for n,p in zip(x.shape,patch))):
        sl=tuple(slice(a,a+p) for a,p in zip(start,patch)); y=np.asarray(predictor(x[sl]),dtype=np.float32)
        if y.shape!=patch or not np.isfinite(y).all() or np.any((y<0)|(y>1)): raise ValueError('Invalid patch probability map')
        total[sl]+=y*w; weights[sl]+=w
    return (total/weights)[tuple(slice(0,n) for n in shape)]

class VolumePredictor:
    def __init__(self,model,patch=(32,64,64),overlap=.5,device='cpu'):
        self.model=model.to(device).eval(); self.device=device; self.patch=patch; self.overlap=overlap
    def __call__(self,volume):
        def predict(p):
            with torch.inference_mode():
                y=self.model(torch.from_numpy(np.ascontiguousarray(p))[None,None].to(self.device))
                if y.shape!=(1,1,*p.shape): raise ValueError('Expected single-channel aligned logits')
                return y.sigmoid()[0,0].cpu().numpy()
        return sliding_window(volume,predict,self.patch,self.overlap)
