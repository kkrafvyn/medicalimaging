import io
import json
import hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import torch
from imaging_core.gpu_qualification import compare_outputs,validate_gpu_receipt,qualify
from scripts.render_gpu_job import render


def test_numerical_and_mask_agreement():
    x=np.array([-1.,0.,1.],np.float32)
    assert compare_outputs(x,x)['passed']
    assert not compare_outputs(x,x+1.)['passed']
    # Close logits on opposite sides of the probability threshold still fail.
    cutoff=np.log(.65/.35)
    assert not compare_outputs([cutoff-.00001],[cutoff+.00001])['passed']
    with pytest.raises(ValueError):compare_outputs([np.nan],[0.])
    with pytest.raises(ValueError):compare_outputs([0.],[0.],threshold=0.)


def test_cuda_receipt_rejects_cpu_and_wrong_model():
    receipt=dict(model_sha256='a'*64,passed=True,cuda_nodes_executed=3,cpu_nodes_executed=0,
                 samples=1,gpu_name='Synthetic GPU fixture',clinical_use=False,engine='onnx',provider='CUDAExecutionProvider')
    assert validate_gpu_receipt(receipt,'a'*64,'Synthetic GPU fixture') is receipt
    for change in [dict(cuda_nodes_executed=0),dict(cpu_nodes_executed=1),dict(passed=False),dict(samples=0),dict(clinical_use=True),dict(provider='CPUExecutionProvider'),dict(engine='tensorrt')]:
        with pytest.raises(ValueError):validate_gpu_receipt({**receipt,**change},'a'*64,'Synthetic GPU fixture')
    with pytest.raises(ValueError):validate_gpu_receipt(receipt,'b'*64,'Synthetic GPU fixture')


def test_cpu_cannot_produce_real_gpu_receipt(tmp_path):
    file=tmp_path/'not-executed.onnx';file.write_bytes(b'synthetic test fixture only')
    with patch('torch.cuda.is_available',return_value=False):
        with pytest.raises(RuntimeError,match='Real CUDA hardware'):
            qualify(file,[],hashlib.sha256(file.read_bytes()).hexdigest())


def test_rendered_job_is_finite_pinned_and_has_no_inline_credentials():
    config=render(project='medical-518811',region='us-central1',
                  image='us-central1-docker.pkg.dev/medical-518811/research/gpu@sha256:'+'a'*64,
                  service_account='imaging-worker@medical-518811.iam.gserviceaccount.com',
                  database_secret='imaging-neon-url',manifest_source=dict(bucket='research-fixture',
                  name='models/fixture.json',generation=1,sha256='b'*64))
    task=config['spec']['template']['spec']
    assert task['taskCount']==task['parallelism']==1
    spec=task['template']['spec'];assert spec['maxRetries']==0 and spec['timeoutSeconds']=='300'
    container=spec['containers'][0];assert container['args']==['run-once']
    assert container['resources']['limits']['nvidia.com/gpu']=='1'
    db=next(e for e in container['env'] if e['name']=='DATABASE_URL')
    assert 'value' not in db and db['valueFrom']['secretKeyRef']['name']=='imaging-neon-url'


def test_cpu_real_model_receipt_has_correct_device_and_digest(tmp_path,monkeypatch):
    from imaging_core.cloud_service import onnx_handler
    source=Path(__file__).resolve().parents[1]/'api/artifacts/polyp-unet.onnx'
    spec=dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),path=str(source),
              devices=['cpu'],parity_passed=True,output_format='receipt_npz')
    monkeypatch.setenv('MODEL_CACHE',str(tmp_path/'cache'))
    x=np.zeros((1,3,128,128),np.float32);raw=io.BytesIO();np.save(raw,x,allow_pickle=False);data=raw.getvalue()
    result=onnx_handler(spec,'cpu')(data)
    with np.load(io.BytesIO(result),allow_pickle=False) as bundle:
        assert bundle['logits'].shape==(1,1,128,128)
        receipt=json.loads(str(bundle['execution']))
        assert receipt['device']=='cpu' and receipt['provider']=='CPUExecutionProvider'
        assert receipt['input_sha256']==hashlib.sha256(data).hexdigest()
        assert receipt['clinical_use'] is False and 'gpu_name' not in receipt


def test_schema_configuration_is_validated_before_connect(monkeypatch):
    from imaging_core.cloud_service import queue_from_env
    monkeypatch.setenv('DATABASE_URL','postgresql://not-used')
    monkeypatch.setenv('DATABASE_SCHEMA','public; drop schema public')
    with patch('psycopg.connect') as connect:
        with pytest.raises(ValueError,match='Invalid database schema'):queue_from_env()
        connect.assert_not_called()
