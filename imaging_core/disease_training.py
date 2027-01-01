"""Multi-label learning with unknown annotations excluded from loss."""
import torch
from torch import nn
from .anatomy_training import AnatomyCNN

class DiseaseCNN(AnatomyCNN):
    pass

def masked_loss(logits, targets, known):
    if logits.shape != targets.shape or logits.shape != known.shape: raise ValueError('Shape mismatch')
    known=known.bool()
    if not known.any(): raise ValueError('No annotated targets')
    return nn.functional.binary_cross_entropy_with_logits(logits[known],targets[known].float())

def run_disease_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None); count=0; total=0.; tp=fp=fn=tn=None
    with torch.set_grad_enabled(optimizer is not None):
        for x,y,k in loader:
            x,y,k=x.to(device),y.to(device),k.to(device).bool()
            logits=model(x); loss=masked_loss(logits,y,k)
            if optimizer is not None:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            n=int(k.sum()); count+=n; total+=float(loss.detach())*n
            p=logits.detach()>=0; t=y.bool()
            vals=[(p&t&k).sum(0).cpu(),(p&~t&k).sum(0).cpu(),(~p&t&k).sum(0).cpu(),(~p&~t&k).sum(0).cpu()]
            if tp is None: tp,fp,fn,tn=vals
            else: tp+=vals[0]; fp+=vals[1]; fn+=vals[2]; tn+=vals[3]
    if not count: raise ValueError('Empty loader')
    return {'loss':total/count,'known_labels':count,'tp':tp.tolist(),'fp':fp.tolist(),'fn':fn.tolist(),'tn':tn.tolist()}
