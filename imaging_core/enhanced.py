"""Optional research backbones; existing checkpoints remain compatible with old models."""
import torch
from torch import nn
import torch.nn.functional as F

class Residual2D(nn.Module):
    def __init__(self,a,b,stride=1):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(1,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(1,b))
        self.skip=nn.Conv2d(a,b,1,stride) if a!=b or stride!=1 else nn.Identity()
        self.gate=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(b,max(1,b//4),1),nn.SiLU(),nn.Conv2d(max(1,b//4),b,1),nn.Sigmoid())
    def forward(self,x):
        y=self.body(x); return F.silu(self.skip(x)+y*self.gate(y))

class EnhancedClassifier(nn.Module):
    """Residual multiscale classifier; returns logits for CE or masked BCE."""
    def __init__(self,classes,in_channels=3,width=32):
        super().__init__()
        if min(classes,in_channels,width)<1: raise ValueError('Invalid dimensions')
        self.a=Residual2D(in_channels,width); self.b=Residual2D(width,2*width,2); self.c=Residual2D(2*width,4*width,2)
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(14*width,classes))
    def forward(self,x):
        a=self.a(x); b=self.b(a); c=self.c(b)
        return self.head(torch.cat([p(t,1).flatten(1) for t in (a,b,c) for p in (F.adaptive_avg_pool2d,F.adaptive_max_pool2d)],1))

class AttentionUNet2D(nn.Module):
    def __init__(self,in_channels=1,classes=1,width=16):
        super().__init__(); self.a=Residual2D(in_channels,width); self.b=Residual2D(width,2*width,2); self.c=Residual2D(2*width,4*width,2)
        self.gb=nn.Conv2d(4*width,2*width,1); self.ga=nn.Conv2d(2*width,width,1); self.d=Residual2D(6*width,2*width); self.e=Residual2D(3*width,width); self.out=nn.Conv2d(width,classes,1)
    def forward(self,x):
        a=self.a(x); b=self.b(a); c=self.c(b)
        c=F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False); d=self.d(torch.cat((c,b*self.gb(c).sigmoid()),1))
        d=F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False); return self.out(self.e(torch.cat((d,a*self.ga(d).sigmoid()),1)))

def masked_focal_loss(logits,targets,known,gamma=2.):
    if logits.shape!=targets.shape or logits.shape!=known.shape or gamma<0: raise ValueError('Invalid inputs')
    k=known.bool(); x=logits[k]; y=targets[k].to(x.dtype)
    if not x.numel() or not torch.isfinite(y).all() or ((y<0)|(y>1)).any(): raise ValueError('Invalid annotations')
    bce=F.binary_cross_entropy_with_logits(x,y,reduction='none'); return ((1-torch.exp(-bce)).pow(gamma)*bce).mean()
