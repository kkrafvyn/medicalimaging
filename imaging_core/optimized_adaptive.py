"""Research runtime bridge; only qualified backends may be registered."""
from dataclasses import replace
import numpy as np
import torch
from .adaptive import Registry, analyze
from .runtime import select_backend
from .backend_adapters import ByteCache, OnnxPredictor

class OptimizedRuntime:
    def __init__(self, capacity_bytes):
        self.cache = ByteCache(capacity_bytes)
    def bind(self, expert, candidates, loaders, estimated_bytes, prepare, decode):
        backend = select_backend(candidates)
        if backend.name not in loaders: raise ValueError('Missing backend loader')
        def load():
            model=loaders[backend.name]()
            if isinstance(model,torch.nn.Module): return model.to(backend.device).eval()
            if not callable(model): raise ValueError('Backend loader must return a predictor')
            return model
        def predict(volume):
            def run(model):
                x = prepare(volume)
                if isinstance(model,torch.nn.Module): x=x.to(backend.device)
                dtype = torch.bfloat16 if backend.precision == 'bf16' else torch.float16
                with torch.inference_mode(), torch.autocast(backend.device, dtype=dtype, enabled=backend.precision!='fp32'):
                    y = model(x)
                return np.asarray(decode(y.detach().cpu().float()), dtype=np.float32)
            return self.cache.run((expert.name,backend), load, run, estimated_bytes)
        return replace(expert,predictor=predict)
    def analyze(self, volume, spacing_mm, experts, **kwargs):
        return analyze(volume, spacing_mm, Registry(experts), **kwargs)

def tensorrt_predictor(path, *, allow_cuda_fallback=False):
    """Use ONNX Runtime TensorRT EP; requires compatible CUDA/TensorRT installation."""
    providers=['TensorrtExecutionProvider']
    if allow_cuda_fallback: providers.append('CUDAExecutionProvider')
    return OnnxPredictor(path, providers=providers)
