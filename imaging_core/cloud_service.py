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
    from psycopg import sql
    import re
    dsn = os.environ['DATABASE_URL']
    schema = os.environ.get('DATABASE_SCHEMA','public')
    if not re.fullmatch('[a-z_][a-z0-9_]{0,62}',schema):
        raise ValueError('Invalid database schema')
    def connect():
        connection = psycopg.connect(dsn, connect_timeout=10)
        try:
            # Transaction-local settings also work with Neon's pooled endpoint.
            connection.execute("SET LOCAL statement_timeout='15s'")
            connection.execute(sql.SQL('SET LOCAL search_path TO {}').format(sql.Identifier(schema)))
        except Exception:
            connection.close()
            raise
        return connection
    return CloudJobs(connect)


def manifest():
    if os.environ.get('MODEL_MANIFEST'):
        path=Path(os.environ['MODEL_MANIFEST'])
        if path.stat().st_size>1024*1024: raise ValueError('Model manifest too large')
    else:
        from .cloud_runtime import checkpoint,gcs_chunks
        source=json.loads(os.environ['MODEL_MANIFEST_GCS'])
        path=checkpoint(os.environ.get('MODEL_CACHE','/tmp/imaging-models'),source['sha256'],
                        lambda:gcs_chunks(source['bucket'],source['name'],source['generation']),
                        max_bytes=1024*1024)
    models = json.loads(path.read_text(encoding='utf-8'))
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
    if device=='cuda':
        from .gpu_qualification import validate_gpu_receipt
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('Real CUDA hardware is required')
        if spec.get('engine','onnx')!='onnx':
            raise ValueError('CUDA qualification does not qualify a TensorRT execution path')
        validate_gpu_receipt(spec.get('gpu_qualification'),spec['sha256'],torch.cuda.get_device_name(0))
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
        import hashlib,time
        from datetime import datetime,timezone
        x = load_npy(data, spec.get('max_elements',16*1024*1024))
        started=time.perf_counter()
        y = predictor(x).numpy()
        out = io.BytesIO()
        if spec.get('output_format')=='receipt_npz':
            receipt=dict(model_sha256=spec['sha256'],input_sha256=hashlib.sha256(data).hexdigest(),
                         device=device,provider=providers[0],latency_ms=(time.perf_counter()-started)*1000,
                         completed_at=datetime.now(timezone.utc).isoformat(),
                         research_only=True,clinical_use=False)
            if device=='cuda': receipt['gpu_name']=torch.cuda.get_device_name(0)
            np.savez_compressed(out,logits=y,execution=np.array(json.dumps(receipt)))
        else:
            np.save(out, y, allow_pickle=False)
        return out.getvalue()
    return infer


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['initialize','worker','run-once'])
    args = parser.parse_args()
    queue = queue_from_env()
    if args.command=='initialize':
        schema=os.environ.get('DATABASE_SCHEMA','public')
        if schema!='public':
            import psycopg
            from psycopg import sql
            # Validation occurs in queue_from_env before any SQL operation.
            with psycopg.connect(os.environ['DATABASE_URL'],connect_timeout=15) as connection:
                connection.execute(sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(sql.Identifier(schema)))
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
    worker=CloudWorker(queue,device,ObjectExecutor(objects,handlers))
    if args.command=='run-once':
        # Cloud Run Jobs terminate after one claim. No idle GPU polling loop.
        claimed=worker.run_once()
        print(json.dumps(dict(claimed=claimed,research_only=True,clinical_use=False)))
        return
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    worker.serve(stop)


if __name__=='__main__': main()
