"""Research-only local checkpoint adapters and multimodal feature bridge."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from .multimodal import ClinicalFusion

@dataclass(frozen=True)
class Specialist:
    name: str
    modality: str
    family: str

# Candidate architectures, not installed or validated models.
CANDIDATES = tuple(Specialist(*x) for x in [
    ('Rad-DINO','xray','tokens'), ('CXR Foundation','xray','external'),
    ('CT-FM','ct','external'), ('MedImageInsight','multi','external'),
    ('RETFound','fundus','external'), ('UNI','pathology','external'),
    ('CONCH','pathology','external'), ('Virchow2','pathology','external'),
    ('MedCLIP','xray','external'), ('MedSAM2','multi','segmentation')])

def verify_checkpoint(path, expected_sha256):
    p = Path(path)
    with p.open('rb') as f:
        actual = hashlib.file_digest(f,'sha256').hexdigest()
    if actual != expected_sha256.lower():
        raise ValueError('checkpoint digest mismatch')
    return p

class SpecialistEmbedding(nn.Module):
    """Backend must return [batch, features]; preprocessing belongs to checkpoint."""
    def __init__(self, backend, features, output_dim, freeze=True):
        super().__init__()
        self.backend = backend
        self.features = features
        self.freeze = freeze
        if freeze:
            backend.requires_grad_(False)
            backend.eval()
        self.project = nn.Sequential(nn.LayerNorm(features), nn.Linear(features,output_dim))
    def train(self, mode=True):
        super().train(mode)
        if self.freeze: self.backend.eval()
        return self
    def forward(self, x):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            z = self.backend(x)
        if z.ndim != 2 or z.shape != (x.shape[0],self.features) or not torch.isfinite(z).all():
            raise ValueError('invalid specialist embedding')
        return self.project(z)

class SpecialistClinicalFusion(nn.Module):
    """Fuse available specialist embeddings; absent models are masked, not zero evidence."""
    def __init__(self, dimensions, clinical_dim, classes, width=128):
        super().__init__()
        self.projections = nn.ModuleDict({k:nn.Linear(v,width) for k,v in dimensions.items()})
        self.gate = nn.Linear(width,1)
        self.fusion = ClinicalFusion(width,clinical_dim,classes,width)
    def forward(self, embeddings, clinical, observed):
        if not embeddings or set(embeddings)-set(self.projections): raise ValueError('unknown or absent image embeddings')
        tokens=[]
        for name,z in embeddings.items():
            if z.ndim!=2 or z.shape[0]!=clinical.shape[0] or not torch.isfinite(z).all(): raise ValueError('invalid embedding')
            tokens.append(self.projections[name](z))
        t=torch.stack(tokens,1)
        weights=self.gate(t).softmax(1)
        return self.fusion((t*weights).sum(1),clinical,observed)
