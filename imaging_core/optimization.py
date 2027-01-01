"""Research inference optimization; numerical parity is not clinical validation."""
import copy
import time
import torch
from torch import nn


def quantize_linear_cpu(model):
    """Dynamic int8 Linear layers only; convolutional layers remain floating point."""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)


def benchmark(model, sample, warmup=2, repeats=10):
    if warmup < 0 or repeats < 1: raise ValueError('Invalid repeat count')
    if hasattr(model,'eval'): model.eval()
    def sync():
        if sample.is_cuda: torch.cuda.synchronize(sample.device)
    times=[]
    with torch.inference_mode():
        for i in range(warmup+repeats):
            sync(); start=time.perf_counter(); model(sample); sync()
            if i>=warmup: times.append((time.perf_counter()-start)*1000)
    times.sort()
    return {'median_ms':times[len(times)//2], 'p95_ms':times[max(0,__import__('math').ceil(.95*len(times))-1)], 'samples':repeats,
            'device':str(sample.device),'torch_version':torch.__version__,
            'cuda_version':torch.version.cuda,'input_kind':'caller_supplied'}


def parity(reference, candidate, samples, atol=0.01, rtol=0.01):
    if atol<0 or rtol<0: raise ValueError('Invalid tolerance')
    reference.eval(); candidate.eval(); errors=[]; passed=True
    with torch.inference_mode():
        for x in samples:
            a=reference(x).detach().cpu().float(); b=candidate(x).detach().cpu().float()
            if a.shape!=b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all(): raise ValueError('Invalid output')
            errors.append((a-b).abs().max().item()); passed &= torch.allclose(a,b,atol=atol,rtol=rtol)
    if not errors: raise ValueError('No parity samples')
    return {'passed':bool(passed),'max_absolute_error':max(errors),'samples':len(errors)}


def batched_inference(model, inputs, batch_size=8):
    if batch_size<1 or inputs.ndim<1 or len(inputs)==0: raise ValueError('Invalid batch')
    model.eval(); outputs=[]
    with torch.inference_mode():
        for batch in inputs.split(batch_size):
            outputs.append(model(batch).detach().cpu())
    return torch.cat(outputs)


def export_onnx(model, sample, path):
    """Export fixed input shape; requires optional onnx dependency."""
    torch.onnx.export(copy.deepcopy(model).eval(), sample, str(path), input_names=['image'], output_names=['logits'], opset_version=17, dynamo=False)
