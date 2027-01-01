"""Research-only embedding routing and image/text/clinical fusion."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from .multimodal import ClinicalFusion

@dataclass(frozen=True)
class EmbeddingExpert:
    name: str
    modalities: tuple[str, ...]
    validation_score: float
    cost: float
    predict: object
    evaluated: bool = False

def route_embeddings(experts, modality, image, budget, max_models=3):
    if not math.isfinite(budget) or budget < 0 or max_models < 1:
        raise ValueError('invalid budget or model limit')
    names = [e.name for e in experts]
    if len(set(names)) != len(names): raise ValueError('duplicate experts')
    eligible = [e for e in experts if e.evaluated and modality in e.modalities
                and math.isfinite(e.cost) and e.cost > 0
                and math.isfinite(e.validation_score) and 0 <= e.validation_score <= 1]
    results, failures, spent = {}, [], 0.
    for e in sorted(eligible, key=lambda e: (-e.validation_score,e.cost,e.name)):
        if len(results) >= max_models: break
        if spent + e.cost > budget: continue
        spent += e.cost
        try:
            with torch.inference_mode(): z = e.predict(image)
            if not isinstance(z,torch.Tensor) or z.ndim != 2 or z.shape[0] != image.shape[0] or not torch.isfinite(z).all():
                raise ValueError('invalid embedding')
            results[e.name] = z.clone()
        except Exception as exc:
            failures.append((e.name,type(exc).__name__))
    return results, failures, spent

class ImageTextClinicalFusion(nn.Module):
    def __init__(self, image_dim, text_dim, clinical_dim, classes, width=128):
        super().__init__()
        self.image = nn.Linear(image_dim,width)
        self.text = nn.Linear(text_dim,width)
        self.attention = nn.MultiheadAttention(width,4,batch_first=True)
        self.fusion = ClinicalFusion(width,clinical_dim,classes,width)
    def forward(self,image,text,text_present,clinical,observed):
        if image.ndim != 2 or text.ndim != 2 or text_present.shape != (image.shape[0],) or text.shape[0] != image.shape[0]:
            raise ValueError('invalid image/text batch')
        if not torch.isfinite(image).all(): raise ValueError('invalid image embedding')
        present = text_present.bool() & torch.isfinite(text).all(-1)
        safe = torch.where(present[:,None],text,0.)
        tokens = torch.stack((self.image(image),self.text(safe)),1)
        mask = torch.stack((torch.zeros_like(present),~present),1)
        out,_ = self.attention(tokens[:,:1],tokens,tokens,key_padding_mask=mask)
        return self.fusion(out[:,0]+tokens[:,0],clinical,observed)

class MaskedTextEncoder(nn.Module):
    """Adapter for local transformer backends returning last_hidden_state."""
    def __init__(self, backend):
        super().__init__(); self.backend=backend
    def forward(self,input_ids,attention_mask):
        if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape: raise ValueError('invalid token batch')
        mask=attention_mask.bool()
        if not mask.any(1).all(): raise ValueError('empty text; use missing-text flag instead')
        z=self.backend(input_ids=input_ids,attention_mask=mask.long()).last_hidden_state
        if z.ndim != 3 or z.shape[:2] != mask.shape: raise ValueError('invalid token embeddings')
        z=torch.where(mask[:,:,None],z,0.)
        if not torch.isfinite(z).all(): raise ValueError('invalid text features')
        return z.sum(1)/mask.sum(1,keepdim=True)
