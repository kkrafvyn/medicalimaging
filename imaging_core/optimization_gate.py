"""Numerical and mask agreement gate, not a clinical qualification."""
import math
import torch

def qualify(reference, candidate, samples, *, atol=0.01, rtol=0.01, min_dice=0.99, threshold=0.5):
    if not all(math.isfinite(v) for v in (atol,rtol,min_dice,threshold)) or min(atol,rtol)<0 or not 0<=min_dice<=1: raise ValueError('Invalid policy')
    count=0; worst=1.; error=0.; passed=True
    with torch.inference_mode():
        for sample in samples:
            a=reference(sample).detach().cpu().float(); b=candidate(sample).detach().cpu().float()
            if a.shape!=b.shape or not a.numel() or not torch.isfinite(a).all() or not torch.isfinite(b).all(): raise ValueError('Invalid outputs')
            x,y=a>=threshold,b>=threshold
            total=int(x.sum()+y.sum()); dice=2*int((x&y).sum())/total if total else 1.
            worst=min(worst,dice); error=max(error,float((a-b).abs().max())); passed=passed and torch.allclose(a,b,atol=atol,rtol=rtol) and dice>=min_dice; count+=1
    if not count: raise ValueError('No evaluation samples')
    return dict(passed=bool(passed),samples=count,worst_dice=worst,max_absolute_error=error)
