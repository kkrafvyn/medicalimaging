import copy
import hashlib
import io
import time
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import Mock
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from imaging_core.cloud_api import create_app
from imaging_core.cloud_storage import GCSObjects, ObjectExecutor
from imaging_core.cloud_worker import CloudWorker
from imaging_core.cloud_adaptive import AdaptiveVolumeHandler, load_npy
from imaging_core.adaptive import Expert, Registry
from imaging_core.multi_gpu import MultiDeviceInference
from imaging_core.optimization import export_onnx
from imaging_core.backend_adapters import OnnxPredictor
from imaging_core.optimization_gate import qualify


def npy(x):
    out=io.BytesIO(); np.save(out,x,allow_pickle=False); return out.getvalue()


def test_authenticated_remote_api():
    q=Mock(); q.submit.return_value=uuid4(); q.status.return_value=('queued',0,None)
    c=TestClient(create_app(q,{'model':['cpu']},token='s'*32))
    payload=dict(model='model',input_key='a'*64)
    assert c.post('/v1/jobs',json=payload).status_code==401
    assert c.get('/v1/jobs/'+str(uuid4())).status_code==401
    auth={'Authorization':'Bearer '+'s'*32}
    assert c.post('/v1/jobs',json=payload,headers=auth).status_code==400
    auth['X-Research-Mode']='experimental'
    assert c.post('/v1/jobs',json=payload,headers=auth).status_code==202
    assert c.post('/v1/jobs',json={**payload,'device':'cuda'},headers=auth).status_code==422
    assert not c.get('/health').json()['clinical_use']


def test_authenticated_dashboard_list_and_allowlist():
    from datetime import datetime,timezone
    q=Mock()
    ids=[str(uuid4()) for _ in range(3)]
    rows=[dict(id=i,model='m@v1',device='cpu',input_key='a'*64,state='queued',
               attempts=0,max_attempts=3,result_key=None,created_at=datetime.now(timezone.utc).isoformat()) for i in ids]
    q.list_jobs.return_value=rows
    client=TestClient(create_app(q,{'m@v1':['cpu']},token='s'*32))
    assert client.get('/v1/jobs').status_code==401
    assert client.get('/v1/job-models').status_code==401
    auth={'Authorization':'Bearer '+'s'*32,'X-Research-Mode':'experimental'}
    response=client.get('/v1/jobs?limit=2',headers=auth)
    assert response.status_code==200
    assert [r['id'] for r in response.json()['jobs']]==ids[:2]
    assert response.json()['next_cursor']==ids[1]
    q.list_jobs.assert_called_once_with(3,None)
    assert client.get('/v1/job-models',headers=auth).json()['models']==[{'id':'m@v1','devices':['cpu']}]
    assert client.get('/v1/jobs?limit=101',headers=auth).status_code==422
    assert client.get('/v1/jobs?before=invalid',headers=auth).status_code==422


def test_worker_heartbeat_and_lost_lease():
    q=Mock(); q.claim.return_value=(uuid4(),'m','a'*64,uuid4())
    q.renew.return_value=False
    def execute(*args): time.sleep(1.1); return 'result'
    with pytest.raises(RuntimeError,match='Lease lost'):
        CloudWorker(q,'cpu',execute,lease_seconds=3).run_once()
    q.renew.assert_called_once()
    q.finish.assert_not_called()


def test_gcs_transport_is_bounded_pinned_and_create_only():
    data=b'input'; digest=hashlib.sha256(data).hexdigest()
    blob=Mock(size=len(data),generation='7'); blob.download_as_bytes.return_value=data
    bucket=Mock(); bucket.blob.return_value=blob
    store=GCSObjects(bucket,max_bytes=20)
    assert store.read_input(digest)==data
    blob.download_as_bytes.assert_called_once_with(if_generation_match=7,start=0,end=20)
    executor=ObjectExecutor(store,{'m':lambda b:b+b})
    key=executor('m',digest,str(uuid4()))
    assert key.startswith('results/')
    assert blob.upload_from_string.call_args.kwargs['if_generation_match']==0
    blob.download_as_bytes.return_value=b'wrong'
    with pytest.raises(ValueError): store.read_input(digest)
    blob.size=21
    with pytest.raises(ValueError): store.read_input(digest)


def test_adaptive_worker_volume_roundtrip_and_input_limits():
    expert=Expert('fixture','3D U-Net','brain','brain','tumor','MRI','raw',
                  lambda x:x,.9,evaluated=True)
    handler=AdaptiveVolumeHandler(Registry([expert]),spacing_mm=[1,1,1],
                                 region='brain',modality='MRI',preparation='raw')
    result=handler(npy(np.ones((2,2,2),dtype=np.float32)))
    with np.load(io.BytesIO(result),allow_pickle=False) as z:
        assert z['masks'].shape==(1,2,2,2)
        import json
        assert json.loads(str(z['receipt']))['clinical_use'] is False
    with pytest.raises(ValueError): load_npy(npy(np.ones(10)),3)
    with pytest.raises(ValueError): load_npy(npy(np.ones(2))+b'trailing',10)


def test_real_onnx_cpu_execution_and_parity(tmp_path):
    torch.manual_seed(123)
    model=torch.nn.Sequential(torch.nn.Linear(4,3),torch.nn.Sigmoid()).eval()
    x=torch.randn(5,4); path=tmp_path/'fixture.onnx'
    export_onnx(model,x,path)
    predictor=OnnxPredictor(path)
    assert qualify(model,predictor,[x],atol=1e-5,rtol=1e-5)['passed']


def test_real_onnx_adaptive_bridge(tmp_path):
    from imaging_core.optimized_adaptive import OptimizedRuntime
    from imaging_core.runtime import Backend
    x=torch.ones(2,2,2); path=tmp_path/'volume.onnx'
    export_onnx(torch.nn.Sigmoid(),x,path)
    expert=Expert('fixture','3D U-Net','brain','brain','tumor','MRI','raw',
                  lambda a:a,.9,evaluated=True)
    backend=Backend('onnx','cpu',parity_passed=True,latency_ms=1)
    runtime=OptimizedRuntime(1024)
    bound=runtime.bind(expert,[backend],{'onnx':lambda:OnnxPredictor(path)},1024,
                       torch.from_numpy,lambda a:a.numpy())
    np.testing.assert_allclose(bound.predictor(x.numpy()),x.sigmoid().numpy(),atol=1e-6)


def test_verified_onnx_object_handler(tmp_path,monkeypatch):
    from imaging_core.cloud_service import onnx_handler,manifest
    import json
    x=torch.ones(2,3); path=tmp_path/'model.onnx'
    export_onnx(torch.nn.Sigmoid(),x,path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    spec=dict(sha256=digest,path=str(path),devices=['cpu'],parity_passed=True,
              evaluation_reference='synthetic fixture parity only')
    config=tmp_path/'models.json'; config.write_text(json.dumps({'fixture@'+digest:spec}))
    monkeypatch.setenv('MODEL_MANIFEST',str(config))
    monkeypatch.setenv('MODEL_CACHE',str(tmp_path/'cache'))
    assert manifest()['fixture@'+digest]['parity_passed']
    handler=onnx_handler(spec,'cpu')
    actual=np.load(io.BytesIO(handler(npy(x.numpy()))),allow_pickle=False)
    np.testing.assert_allclose(actual,x.sigmoid().numpy(),atol=1e-6)
    path.write_bytes(b'corrupt')
    monkeypatch.setenv('MODEL_CACHE',str(tmp_path/'fresh-cache'))
    with pytest.raises(ValueError,match='digest mismatch'): onnx_handler(spec,'cpu')


def test_multi_replica_cpu_ordering_simulation():
    model=torch.nn.Linear(3,2).eval(); x=torch.randn(11,3)
    runtime=MultiDeviceInference(lambda:copy.deepcopy(model),['cpu:0','cpu:1'],batch_size=2)
    torch.testing.assert_close(runtime(x),model(x))
    with pytest.raises(ValueError): MultiDeviceInference(lambda:model,['cpu','cpu'])


def test_distillation_updates_student_only():
    from imaging_core.compression import distillation_step
    student,teacher=torch.nn.Linear(4,2),torch.nn.Linear(4,2)
    old=student.weight.detach().clone(); teacher_old=teacher.weight.detach().clone()
    optimizer=torch.optim.SGD(student.parameters(),lr=.1)
    loss=distillation_step(student,teacher,optimizer,torch.ones(3,4),
                           torch.zeros(3,2),torch.ones(3,2,dtype=torch.bool))
    assert np.isfinite(loss) and not torch.equal(old,student.weight)
    assert torch.equal(teacher_old,teacher.weight) and teacher.weight.grad is None


@pytest.mark.skipif(torch.cuda.device_count()<2,reason='Two real CUDA GPUs required')
def test_real_multi_gpu_parity():
    model=torch.nn.Linear(3,2).eval(); x=torch.randn(11,3)
    runtime=MultiDeviceInference(lambda:copy.deepcopy(model),['cuda:0','cuda:1'],batch_size=2)
    torch.testing.assert_close(runtime(x),model(x),atol=1e-5,rtol=1e-5)
