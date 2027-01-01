"""Optional ONNX runtime and byte-bounded model residency for research inference."""
from collections import OrderedDict
from threading import RLock
import numpy as np
import torch

class OnnxPredictor:
    def __init__(self, path=None, providers=('CPUExecutionProvider',), session=None):
        if session is None:
            import onnxruntime as ort
            if not set(providers).issubset(ort.get_available_providers()):
                raise RuntimeError('Requested execution provider unavailable')
            options = ort.SessionOptions()
            if 'CPUExecutionProvider' not in providers:
                options.add_session_config_entry('session.disable_cpu_ep_fallback','1')
            session = ort.InferenceSession(str(path), providers=list(providers), sess_options=options)
            session.disable_fallback()
            if not set(providers).issubset(session.get_providers()):
                raise RuntimeError('Requested execution provider failed to initialize')
        self.session = session
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs)!=1 or len(outputs)!=1: raise ValueError('Expected single input and output')
        self.input, self.output = inputs[0], outputs[0]
    def __call__(self, x):
        a = np.asarray(x.detach().cpu() if isinstance(x,torch.Tensor) else x)
        dtype = {'tensor(float)':np.float32,'tensor(float16)':np.float16}.get(self.input.type)
        if dtype is None: raise ValueError('Unsupported input dtype')
        a = np.ascontiguousarray(a,dtype=dtype)
        if not np.isfinite(a).all(): raise ValueError('Nonfinite input')
        shape=self.input.shape
        if len(shape)!=a.ndim or any(isinstance(s,int) and s!=n for s,n in zip(shape,a.shape)): raise ValueError('Input shape mismatch')
        y=np.asarray(self.session.run([self.output.name],{self.input.name:a})[0])
        if not np.isfinite(y).all(): raise RuntimeError('Nonfinite output')
        return torch.from_numpy(y.copy())

def model_bytes(model):
    # Conservative count of parameter and buffer storage; excludes activations and allocator overhead.
    # Non-PyTorch sessions use the operator's declared resident-memory estimate.
    if not isinstance(model,torch.nn.Module): return 0
    return sum(t.numel()*t.element_size() for t in list(model.parameters())+list(model.buffers()))

class ByteCache:
    def __init__(self, capacity_bytes):
        if capacity_bytes<=0: raise ValueError('Invalid capacity')
        self.capacity=capacity_bytes; self.entries=OrderedDict(); self.lock=RLock(); self.used=0
    def run(self,key,loader,operation,estimated_bytes):
        if not isinstance(estimated_bytes,int) or estimated_bytes<=0 or estimated_bytes>self.capacity: raise ValueError('Invalid model estimate')
        with self.lock:
            if key not in self.entries:
                while self.entries and self.used+estimated_bytes>self.capacity:
                    _,(_,size)=self.entries.popitem(last=False); self.used-=size
                model=loader(); size=max(estimated_bytes,model_bytes(model))
                if size>self.capacity: raise MemoryError('Model exceeds cache budget')
                while self.entries and self.used+size>self.capacity:
                    _,(_,old)=self.entries.popitem(last=False); self.used-=old
                self.entries[key]=(model,size); self.used+=size
            self.entries.move_to_end(key)
            return operation(self.entries[key][0])
