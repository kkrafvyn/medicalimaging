"""Research compression candidates; qualification is separate from training."""
import copy
import math
import torch
from torch import nn
from torch.nn.utils import prune


def structured_candidate(model, fraction=0.2):
    if not 0 <= fraction < 1:
        raise ValueError('Invalid pruning fraction')
    candidate = copy.deepcopy(model)
    for layer in candidate.modules():
        if isinstance(layer, (nn.Conv2d, nn.Conv3d, nn.Linear)) and layer.weight.shape[0] > 1:
            prune.ln_structured(layer, 'weight', amount=fraction, n=2, dim=0)
            prune.remove(layer, 'weight')
    return candidate


def distillation_loss(student, teacher, labels, known, temperature=2., alpha=.5):
    if not math.isfinite(temperature) or temperature <= 0 or not 0 <= alpha <= 1:
        raise ValueError('Invalid distillation settings')
    if not (student.shape == teacher.shape == labels.shape == known.shape):
        raise ValueError('Shape mismatch')
    if not known.any():
        raise ValueError('No known labels')
    hard = nn.functional.binary_cross_entropy_with_logits(student[known.bool()], labels[known.bool()].float())
    soft = nn.functional.binary_cross_entropy_with_logits(student/temperature, (teacher.detach()/temperature).sigmoid()) * temperature**2
    return (1-alpha)*hard + alpha*soft


def distillation_step(student, teacher, optimizer, inputs, labels, known, *,
                      temperature=2., alpha=.5, max_grad_norm=1.):
    """One real multilabel training step; teacher weights receive no gradients."""
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError('Invalid gradient limit')
    student.train()
    was_training = teacher.training
    teacher.eval()
    try:
        with torch.no_grad(): target = teacher(inputs)
    finally:
        teacher.train(was_training)
    optimizer.zero_grad(set_to_none=True)
    loss = distillation_loss(student(inputs),target,labels,known,temperature,alpha)
    if not torch.isfinite(loss): raise ValueError('Nonfinite distillation loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(),max_grad_norm,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def compact_linear_pair(first, second, keep):
    """Physically shrink adjacent Linear layers across a channelwise activation.
    Caller must ensure no residual, normalization or other consumers intervene.
    """
    if not isinstance(first, nn.Linear) or not isinstance(second, nn.Linear) or first.out_features != second.in_features:
        raise ValueError('Incompatible linear pair')
    keep=list(keep)
    if not keep or len(set(keep))!=len(keep) or any(not isinstance(i,int) or i<0 or i>=first.out_features for i in keep):
        raise ValueError('Invalid retained channels')
    a=nn.Linear(first.in_features,len(keep),bias=first.bias is not None,device=first.weight.device,dtype=first.weight.dtype)
    b=nn.Linear(len(keep),second.out_features,bias=second.bias is not None,device=second.weight.device,dtype=second.weight.dtype)
    with torch.no_grad():
        a.weight.copy_(first.weight[keep]); b.weight.copy_(second.weight[:,keep])
        if a.bias is not None: a.bias.copy_(first.bias[keep])
        if b.bias is not None: b.bias.copy_(second.bias)
    return a,b
