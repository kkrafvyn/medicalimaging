"""Research-only cloud execution primitives; no clinical data or arbitrary model code."""
import hashlib, os, tempfile, math
from pathlib import Path
from dataclasses import dataclass
import torch
from .runtime import Backend, ModelRuntime

@dataclass(frozen=True)
class Profile:
    backend: Backend
    peak_bytes: int
    hourly_cost: float


def choose_profile(profiles, *, gpu_free, cpu_budget, max_cost):
    if min(gpu_free,cpu_budget,max_cost)<0 or not math.isfinite(max_cost):
        raise ValueError('Invalid budget')
    valid=[]
    for p in profiles:
        b=p.backend
        if not b.parity_passed or not math.isfinite(b.latency_ms) or b.latency_ms<0: continue
        if not math.isfinite(p.hourly_cost) or p.hourly_cost<0 or p.peak_bytes<=0: continue
        if b.device=='cuda' and b.precision in ('fp32','fp16') and torch.cuda.is_available(): budget=gpu_free
        elif b.device=='cpu' and b.precision in ('fp32','bf16'): budget=cpu_budget
        else: continue
        cost=p.hourly_cost*b.latency_ms/3600000
        if p.peak_bytes<=budget and cost<=max_cost: valid.append((cost,b.latency_ms,b.name,p))
    if not valid: raise RuntimeError('No qualified backend within budget')
    return min(valid,key=lambda x:x[:3])[3]


def checkpoint(cache, digest, fetch, *, max_bytes):
    """fetch returns an iterable of bytes from a trusted configured object."""
    if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest) or max_bytes<=0: raise ValueError('Invalid checkpoint policy')
    root=Path(cache); root.mkdir(parents=True,exist_ok=True); dest=root/digest
    def verify(path):
        h=hashlib.sha256(); n=0
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):
                n+=len(chunk)
                if n>max_bytes: raise ValueError('Checkpoint too large')
                h.update(chunk)
        if h.hexdigest()!=digest: raise ValueError('Checkpoint digest mismatch')
    if dest.exists(): verify(dest); return dest
    fd,tmp=tempfile.mkstemp(dir=root); tmp=Path(tmp)
    try:
        with os.fdopen(fd,'wb') as f:
            n=0
            for chunk in fetch():
                n+=len(chunk)
                if n>max_bytes: raise ValueError('Checkpoint too large')
                f.write(chunk)
        verify(tmp); os.replace(tmp,dest); return dest
    finally: tmp.unlink(missing_ok=True)


def gcs_chunks(bucket, name, generation):
    from google.cloud import storage
    blob=storage.Client().bucket(bucket).blob(name,generation=int(generation))
    with blob.open('rb',chunk_size=1024*1024) as f:
        yield from iter(lambda:f.read(1024*1024),b'')

class CloudRuntime:
    def __init__(self): self.runtime=ModelRuntime(capacity=1)
    def infer(self,key,loader,inputs,profiles,*,cpu_budget,max_cost):
        free=torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        p=choose_profile(profiles,gpu_free=free,cpu_budget=cpu_budget,max_cost=max_cost)
        try: return self.runtime.infer(key,loader,inputs,p.backend),p.backend
        except torch.cuda.OutOfMemoryError:
            self.runtime.clear()
            if p.backend.device!='cuda': raise
        torch.cuda.empty_cache()
        p=choose_profile(profiles,gpu_free=0,cpu_budget=cpu_budget,max_cost=max_cost)
        return self.runtime.infer(key,loader,inputs,p.backend),p.backend
