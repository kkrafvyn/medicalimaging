"""Transfer learning adapters for externally supplied vision encoders."""
import torch
from torch import nn

class FoundationClassifier(nn.Module):
    def __init__(self, encoder, feature_dim, classes, frozen=True):
        super().__init__()
        if feature_dim < 1 or classes < 1: raise ValueError('Invalid dimensions')
        self.encoder=encoder
        self.head=nn.Linear(feature_dim, classes)
        self.set_frozen(frozen)
    def set_frozen(self, frozen):
        self.frozen=bool(frozen)
        self.encoder.requires_grad_(not self.frozen)
        self.encoder.train(self.training and not self.frozen)
    def train(self, mode=True):
        super().train(mode)
        if self.frozen: self.encoder.eval()
        return self
    def forward(self, x):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            features=self.encoder(x)
        if features.ndim != 2 or features.shape[1] != self.head.in_features:
            raise ValueError('Encoder must return B,D pooled features')
        return self.head(features)

class HFVisionEncoder(nn.Module):
    """Adapter for ViT-like local Transformers checkpoints with CLS tokens."""
    def __init__(self, model):
        super().__init__(); self.model=model
    def forward(self, x):
        tokens=self.model(pixel_values=x).last_hidden_state
        if tokens.ndim != 3 or tokens.shape[1] == 0: raise ValueError('Expected B,T,D tokens')
        return tokens[:,0,:]
    @classmethod
    def from_local(cls, path):
        from transformers import AutoModel
        return cls(AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False))

def preprocess_rgb(x, size, mean, std):
    """Convert normalized B,C,H,W inputs to checkpoint-specific RGB geometry."""
    if x.ndim!=4 or x.shape[1] not in (1,3) or not x.is_floating_point(): raise ValueError('Expected floating B,C,H,W')
    if not torch.isfinite(x).all() or (x<0).any() or (x>1).any(): raise ValueError('Expected finite [0,1] pixels')
    if len(mean)!=3 or len(std)!=3 or min(std)<=0: raise ValueError('Invalid normalization')
    if x.shape[1]==1: x=x.repeat(1,3,1,1)
    x=nn.functional.interpolate(x,size=size,mode='bilinear',align_corners=False)
    return (x-x.new_tensor(mean)[None,:,None,None])/x.new_tensor(std)[None,:,None,None]
