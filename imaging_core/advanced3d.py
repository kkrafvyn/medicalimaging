"""Research architectures and training utilities; arrays use Z,Y,X axes."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Residual(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.body=nn.Sequential(nn.Conv3d(a,b,3,padding=1),nn.GroupNorm(1,b),nn.PReLU(b),nn.Conv3d(b,b,3,padding=1),nn.GroupNorm(1,b)); self.skip=nn.Conv3d(a,b,1) if a!=b else nn.Identity(); self.act=nn.PReLU(b)
    def forward(self,x): return self.act(self.body(x)+self.skip(x))

class VNetStyle(nn.Module):
    """Compact residual V-Net-inspired baseline with learned downsampling."""
    def __init__(self,in_channels=1,classes=1,width=16):
        super().__init__(); self.a=Residual(in_channels,width); self.down=nn.Conv3d(width,2*width,2,stride=2); self.b=Residual(2*width,2*width); self.down2=nn.Conv3d(2*width,4*width,2,stride=2); self.c=Residual(4*width,4*width); self.d=Residual(6*width,2*width); self.e=Residual(3*width,width); self.out=nn.Conv3d(width,classes,1)
    def forward(self,x):
        a=self.a(x); b=self.b(self.down(a)); c=self.c(self.down2(b)); d=self.d(torch.cat((F.interpolate(c,size=b.shape[2:],mode='trilinear',align_corners=False),b),1)); return self.out(self.e(torch.cat((F.interpolate(d,size=a.shape[2:],mode='trilinear',align_corners=False),a),1)))

def swin_unetr(in_channels=1,classes=1,feature_size=24):
    from monai.networks.nets import SwinUNETR
    return SwinUNETR(in_channels=in_channels,out_channels=classes,feature_size=feature_size,spatial_dims=3,use_checkpoint=True)

def lesion_loss(logits,target,alpha=.7,gamma=2.):
    """Binary focal BCE plus soft Tversky; alpha weights false negatives."""
    if logits.shape!=target.shape or not torch.isfinite(target).all() or ((target<0)|(target>1)).any(): raise ValueError('Invalid target')
    p=logits.sigmoid(); bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none'); pt=p*target+(1-p)*(1-target); axes=tuple(range(2,p.ndim)); tp=(p*target).sum(axes); fn=((1-p)*target).sum(axes); fp=(p*(1-target)).sum(axes)
    return ((1-pt).pow(gamma)*bce).mean()+1-((tp+1)/(tp+alpha*fn+(1-alpha)*fp+1)).mean()

def train_step(model,optimizer,x,y):
    model.train(); optimizer.zero_grad(set_to_none=True); loss=lesion_loss(model(x),y)
    if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); optimizer.step(); return float(loss.detach())

def surface(mask,spacing):
    from skimage.measure import marching_cubes
    x=np.asarray(mask,dtype=bool); s=np.asarray(spacing,dtype=float)
    if x.ndim!=3 or s.shape!=(3,) or not np.isfinite(s).all() or (s<=0).any(): raise ValueError('Invalid geometry')
    if not x.any(): return np.empty((0,3)),np.empty((0,3),dtype=int)
    v,f,_,_=marching_cubes(np.pad(x,1).astype(np.float32),.5,spacing=tuple(s)); return v-s,f

def choose_dimension(shape,spacing,available):
    """Heuristic preference only; caller must filter by evaluated compatibility."""
    if len(shape)!=3 or len(spacing)!=3 or min(shape)<1 or not np.isfinite(spacing).all() or min(spacing)<=0: raise ValueError('Invalid geometry')
    ratio=spacing[0]/min(spacing[1:]); order=('3d','2.5d','2d') if shape[0]>=16 and ratio<=3 else ('2.5d','2d','3d') if shape[0]>=3 else ('2d',)
    return next((m for m in order if m in available),None)

def memory_aware_predict(volume,model,patch=(32,64,64),device='cpu',minimum=8):
    from .native3d import VolumePredictor
    patch=tuple(patch)
    while True:
        try: return VolumePredictor(model,patch=patch,device=device)(volume)
        except torch.cuda.OutOfMemoryError:
            if not str(device).startswith('cuda') or max(patch)<=minimum: raise
        torch.cuda.empty_cache(); i=int(np.argmax(patch)); patch=tuple(max(minimum,p//2) if j==i else p for j,p in enumerate(patch))
