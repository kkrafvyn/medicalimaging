"""Research ensemble uncertainty; disagreement is not calibrated clinical risk."""
import torch

def ensemble_prediction(logits, threshold=.5, max_disagreement=.15):
    if not 0<threshold<1 or not 0<=max_disagreement<=.5 or len(logits)<2:
        raise ValueError('Invalid ensemble settings')
    if any(x.shape!=logits[0].shape or not torch.isfinite(x).all() for x in logits):
        raise ValueError('Invalid ensemble logits')
    p=torch.stack([x.float().sigmoid() for x in logits]); mean=p.mean(0); sd=p.std(0,unbiased=False)
    return {'probability':mean,'disagreement':sd,'positive':mean>=threshold,'review_required':sd>max_disagreement}
