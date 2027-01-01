import pytest, torch
from imaging_core.cloud_jobs import run_one
from imaging_core.optimization_gate import qualify
from imaging_core.cloud_api import create_app
from fastapi.testclient import TestClient
from uuid import uuid4

class Queue:
    def __init__(self): self.id=uuid4(); self.failed=False
    def claim(self,d): return self.id,'m','a'*64,'token'
    def finish(self,j,t,r): return r=='result'
    def fail(self,j,t): self.failed=True
    def submit(self,*args): return self.id
    def status(self,j): return ('queued',0,None) if j==self.id else None

def test_worker():
    q=Queue(); assert run_one(q,'cpu',lambda *a:'result')
    with pytest.raises(RuntimeError): run_one(q,'cpu',lambda *a:'wrong')
    with pytest.raises(ZeroDivisionError): run_one(q,'cpu',lambda *a:1/0)
    assert q.failed

def test_api():
    q=Queue(); c=TestClient(create_app(q,{'m':['cpu']}))
    assert c.post('/v1/jobs',json=dict(model='m',input_key='a'*64)).status_code==202
    assert c.post('/v1/jobs',json=dict(model='m',input_key='../../x')).status_code==422
    assert c.get('/v1/jobs/'+str(q.id)).json()['research_only']

def test_gate():
    x=torch.tensor([.499,.9]); assert qualify(lambda x:x,lambda x:x,[x])['passed']
    assert not qualify(lambda x:x,lambda x:x+.002,[x])['passed']
    with pytest.raises(ValueError): qualify(lambda x:x,lambda x:x,[])
