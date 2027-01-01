"""Runnable private research API and ONNX worker. Configuration is operator-owned."""
import io
import json
import os
import signal
from pathlib import Path
from threading import Event
import numpy as np
from .cloud_jobs import CloudJobs


def queue_from_env():
    import psycopg
    dsn = os.environ['DATABASE_URL']
    def connect():
        connection = psycopg.connect(dsn, connect_timeout=10)
        try:
            # Transaction-local settings also work with Neon's pooled endpoint.
            connection.execute("SET LOCAL statement_timeout='15s'")
        except Exception:
            connection.close()
            raise
        return connection
    return CloudJobs(connect)


def manifest():
    models = json.loads(Path(os.environ['MODEL_MANIFEST']).read_text(encoding='utf-8'))
    if not isinstance(models, dict) or not models: raise ValueError('Empty model manifest')
    for name, spec in models.items():
        digest = spec['sha256']
        import re
        if not re.fullmatch('[a-f0-9]{64}',digest) or not name.endswith('@'+digest):
            raise ValueError('Model identity must end with @sha256')
        if not spec['devices'] or not set(spec['devices']) <= {'cpu','cuda'}:
            raise ValueError('Invalid model devices')
        if spec.get('parity_passed') is not True or not spec.get('evaluation_reference'):
            raise ValueError('Explicit numerical qualification receipt required')
        if spec.get('engine','onnx') not in ('onnx','tensorrt'):
            raise ValueError('Unsupported execution engine')
    return models


def create_app():
    from .cloud_api import create_app as factory
    token = os.environ['CLOUD_API_TOKEN']
    return factory(queue_from_env(), {k:v['devices'] for k,v in manifest().items()}, token=token)


def onnx_handler(spec, device):
    from .backend_adapters import OnnxPredictor
    from .cloud_runtime import checkpoint, gcs_chunks
    from .cloud_adaptive import load_npy
    if device not in spec['devices'] or spec.get('parity_passed') is not True:
        raise ValueError('Model device not qualified')
    if 'gcs' in spec:
        obj = spec['gcs']
        fetch = lambda: gcs_chunks(obj['bucket'],obj['name'],obj['generation'])
    else:
        def fetch():
            with Path(spec['path']).open('rb') as stream:
                yield from iter(lambda:stream.read(1024*1024), b'')
    path = checkpoint(os.environ.get('MODEL_CACHE','/tmp/imaging-models'),
                      spec['sha256'], fetch, max_bytes=spec.get('max_model_bytes',1024**3))
    providers = ['CPUExecutionProvider'] if device=='cpu' else ['CUDAExecutionProvider']
    if spec.get('engine') == 'tensorrt':
        if device!='cuda': raise ValueError('TensorRT requires CUDA')
        providers = ['TensorrtExecutionProvider','CUDAExecutionProvider']
    predictor = OnnxPredictor(path, providers=providers)

    def infer(data):
        x = load_npy(data, spec.get('max_elements',16*1024*1024))
        y = predictor(x).numpy()
        out = io.BytesIO()
        np.save(out, y, allow_pickle=False)
        return out.getvalue()
    return infer


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['initialize','worker'])
    args = parser.parse_args()
    queue = queue_from_env()
    if args.command=='initialize':
        queue.initialize()
        return
    from google.cloud import storage
    from .cloud_storage import GCSObjects, ObjectExecutor
    from .cloud_worker import CloudWorker
    device = os.environ.get('WORKER_DEVICE','cpu')
    # Load on demand; a serialized worker owns each inference session.
    handlers = {}
    sessions = {}
    for name, spec in manifest().items():
        if device not in spec['devices']: continue
        def lazy(data, spec=spec):
            key = json.dumps(spec,sort_keys=True)
            if key not in sessions:
                sessions.clear()  # One resident session per serialized worker.
                sessions[key] = onnx_handler(spec,device)
            return sessions[key](data)
        handlers[name] = lazy
    if not handlers: raise ValueError('No models configured for worker device')
    objects = GCSObjects(storage.Client().bucket(os.environ['RESEARCH_BUCKET']))
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    CloudWorker(queue,device,ObjectExecutor(objects,handlers)).serve(stop)


if __name__=='__main__': main()
