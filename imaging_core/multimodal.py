"""Research-only fusion of image features and structured clinical observations."""
import torch
from torch import nn

class ClinicalFusion(nn.Module):
    def __init__(self, image_dim, clinical_dim, classes, width=128):
        super().__init__()
        self.image = nn.Linear(image_dim, width)
        self.clinical = nn.Linear(clinical_dim * 2, width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, classes))
    def forward(self, image, clinical, observed):
        if clinical.shape != observed.shape or image.shape[0] != clinical.shape[0]:
            raise ValueError('incompatible batch or observation mask')
        observed = observed.bool() & torch.isfinite(clinical)
        values = torch.where(observed, clinical, 0.)
        tokens = torch.stack((self.image(image), self.clinical(torch.cat((values, observed.to(values.dtype)), -1))), 1)
        mask = torch.stack((torch.zeros_like(observed[:,0]), ~observed.any(-1)), 1)
        fused, _ = self.attention(tokens[:, :1], tokens, tokens, key_padding_mask=mask)
        return self.head(fused[:,0] + tokens[:,0])

def encode_observations(records, schema, cutoff):
    """Schema maps feature to (unit, training mean, training std). Numeric features only."""
    import math
    from datetime import datetime
    def stamp(value):
        d = datetime.fromisoformat(value.replace('Z','+00:00'))
        if d.tzinfo is None: raise ValueError('timezone required')
        return d
    cutoff = stamp(cutoff)
    latest = {}
    for r in records:
        key = r['feature']; t = stamp(r['time'])
        if key not in schema or t > cutoff: continue
        if r['unit'] != schema[key][0]: continue
        v = float(r['value'])
        if math.isfinite(v) and (key not in latest or t > latest[key][0]): latest[key] = (t,v)
    values, mask = [], []
    for key, (_, mean, std) in schema.items():
        if not math.isfinite(std) or std <= 0 or not math.isfinite(mean): raise ValueError('invalid normalization')
        values.append((latest[key][1]-mean)/std if key in latest else 0.)
        mask.append(key in latest)
    return values, mask
