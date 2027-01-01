"""Independent inference replicas with per-device OOM batch reduction.

Data parallel inference only: each model must fit on one GPU. CPU devices are
accepted explicitly for regression tests, never as evidence of GPU validation.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import torch


class MultiDeviceInference:
    def __init__(self, loader, devices, *, batch_size=8, reserve_bytes=256*1024*1024,
                 bytes_per_sample=None):
        self.devices = tuple(torch.device(d) for d in devices)
        if not self.devices or batch_size < 1 or reserve_bytes < 0:
            raise ValueError('Invalid execution policy')
        if len(set(self.devices)) != len(self.devices): raise ValueError('Duplicate devices')
        if bytes_per_sample is not None and bytes_per_sample <= 0:
            raise ValueError('Invalid memory estimate')
        for d in self.devices:
            if d.type not in ('cpu', 'cuda'): raise ValueError('Unsupported device')
            if d.type == 'cuda' and (d.index is None or d.index >= torch.cuda.device_count()):
                raise RuntimeError('Explicit CUDA device unavailable')
        self.models = [loader().to(d).eval() for d in self.devices]
        self.batch_size, self.reserve = batch_size, reserve_bytes
        self.bytes_per_sample = bytes_per_sample
        self.lock = Lock()

    def __call__(self, inputs):
        if inputs.ndim < 1 or len(inputs) == 0 or not torch.isfinite(inputs).all():
            raise ValueError('Invalid input batch')
        # Prevent concurrent callers from overcommitting the same replicas.
        with self.lock:
            chunks = list(torch.tensor_split(inputs, min(len(inputs), len(self.devices))))

            def run(index):
                device, model, chunk = self.devices[index], self.models[index], chunks[index]
                size, offset, outputs = self.batch_size, 0, []
                while offset < len(chunk):
                    count = min(size, len(chunk)-offset)
                    if device.type == 'cuda' and self.bytes_per_sample is not None:
                        free, _ = torch.cuda.mem_get_info(device)
                        count = min(count, max(0, (free-self.reserve)//self.bytes_per_sample))
                        if count < 1: raise MemoryError('GPU admission budget exhausted')
                    try:
                        with torch.inference_mode():
                            y = model(chunk[offset:offset+count].to(device)).detach().cpu()
                        if y.ndim < 1 or len(y) != count or not torch.isfinite(y).all():
                            raise RuntimeError('Invalid batched model output')
                        outputs.append(y)
                        offset += count
                    except torch.cuda.OutOfMemoryError:
                        if device.type != 'cuda' or count <= 1: raise
                        with torch.cuda.device(device): torch.cuda.empty_cache()
                        size = max(1, count//2)
                return torch.cat(outputs)

            with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                result = list(pool.map(run, range(len(chunks))))
            return torch.cat(result)
