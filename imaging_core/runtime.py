"""Bounded, serial research inference runtime with explicit backend qualification."""
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
import torch

@dataclass(frozen=True)
class Backend:
    name: str
    device: str
    precision: str = 'fp32'
    parity_passed: bool = False
    latency_ms: float = float('inf')


def select_backend(candidates):
    import math
    eligible = [b for b in candidates if b.parity_passed and math.isfinite(b.latency_ms) and b.latency_ms >= 0 and (b.device == 'cpu' and b.precision in ('fp32','bf16') or b.device == 'cuda' and torch.cuda.is_available() and b.precision in ('fp32','fp16'))]
    if not eligible: raise RuntimeError('No qualified backend')
    return min(eligible, key=lambda b: (b.latency_ms,b.name))


class ModelRuntime:
    def __init__(self, capacity=2):
        if capacity < 1: raise ValueError('Invalid capacity')
        self.capacity = capacity
        self._cache = OrderedDict()
        self._lock = RLock()

    def infer(self, key, loader, inputs, backend):
        if not backend.parity_passed: raise ValueError('Backend not qualified')
        if backend.device not in ('cpu','cuda'): raise ValueError('Unsupported device')
        allowed = ('fp32','bf16') if backend.device == 'cpu' else ('fp32','fp16')
        if backend.precision not in allowed: raise ValueError('Unsupported precision')
        if backend.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        cache_key = (key, backend.name, backend.device, backend.precision)
        with self._lock:
            if cache_key not in self._cache:
                while len(self._cache) >= self.capacity:
                    self._cache.popitem(last=False)
                self._cache[cache_key] = loader().to(backend.device).eval()
            model = self._cache[cache_key]
            self._cache.move_to_end(cache_key)
            dtype = torch.bfloat16 if backend.precision == 'bf16' else torch.float16
            with torch.inference_mode(), torch.autocast(device_type=backend.device, dtype=dtype, enabled=backend.precision != 'fp32'):
                result = model(inputs.to(backend.device)).detach().cpu().float()
            if not torch.isfinite(result).all(): raise RuntimeError('Nonfinite inference output')
            return result

    def clear(self):
        with self._lock: self._cache.clear()

    def cached_keys(self):
        with self._lock: return tuple(k[0] for k in self._cache)
