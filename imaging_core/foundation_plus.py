"""Research adapters. Supply locally obtained, compatible pretrained models."""
import torch
from torch import nn
from torch.nn import functional as F

class TokenEncoder(nn.Module):
    """DINOv2/ViT token pooling; explicitly exclude checkpoint-specific prefix tokens."""
    def __init__(self, model, prefix_tokens=1, pooling='mean'):
        super().__init__(); self.model=model; self.prefix_tokens=prefix_tokens; self.pooling=pooling
        if prefix_tokens<1 or pooling not in ('mean','cls','combined'): raise ValueError('Invalid pooling')
    def forward(self,x):
        t=self.model(pixel_values=x).last_hidden_state
        if t.ndim!=3 or t.shape[1]<=self.prefix_tokens: raise ValueError('Missing patch tokens')
        p=t[:,self.prefix_tokens:].mean(1)
        return t[:,0] if self.pooling=='cls' else p if self.pooling=='mean' else torch.cat((t[:,0],p),1)
    @classmethod
    def from_local(cls,path,**kwargs):
        from transformers import AutoModel
        return cls(AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False),**kwargs)

class ProjectionHead(nn.Module):
    def __init__(self,features,classes,hidden=256):
        super().__init__(); self.net=nn.Sequential(nn.LayerNorm(features),nn.Linear(features,hidden),nn.GELU(),nn.Dropout(.1),nn.Linear(hidden,classes))
    def forward(self,x): return self.net(x)

class ImageTextEncoder(nn.Module):
    """OpenCLIP-compatible BiomedCLIP adapter; similarities are not disease probabilities."""
    def __init__(self,model): super().__init__(); self.model=model
    def forward(self,images,tokens):
        a=self.model.encode_image(images).float(); b=self.model.encode_text(tokens).float()
        if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not torch.isfinite(a).all() or not torch.isfinite(b).all(): raise ValueError('Invalid embeddings')
        return F.normalize(a,dim=-1) @ F.normalize(b,dim=-1).T

class PromptSegmenter:
    """SAM/SAM2 predictor protocol. Requires RGB uint8 and original pixel box coordinates."""
    def __init__(self,predictor): self.predictor=predictor
    def __call__(self,image,box):
        import numpy as np
        x=np.asarray(image); b=np.asarray(box,dtype=np.float32)
        if x.ndim!=3 or x.shape[-1]!=3 or x.dtype!=np.uint8 or b.shape!=(4,) or not np.isfinite(b).all(): raise ValueError('Invalid image or box')
        h,w=x.shape[:2]
        if not (0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h): raise ValueError('Box outside image')
        self.predictor.set_image(x)
        masks,scores,_=self.predictor.predict(box=b,multimask_output=True)
        masks=np.asarray(masks); scores=np.asarray(scores)
        if masks.ndim!=3 or masks.shape[1:]!=(h,w) or scores.shape!=(len(masks),) or not len(masks) or not np.isfinite(scores).all(): raise ValueError('Invalid masks')
        return masks[int(scores.argmax())].astype(bool),float(scores.max())

def distillation_loss(student,teacher,temperature=2.):
    """Multi-label Bernoulli distillation; teacher targets detached."""
    if student.shape!=teacher.shape or temperature<=0: raise ValueError('Invalid distillation inputs')
    return F.binary_cross_entropy_with_logits(student/temperature,(teacher.detach()/temperature).sigmoid())*temperature**2
