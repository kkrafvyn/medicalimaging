import hashlib, pytest, torch
from imaging_core.cloud_runtime import checkpoint, choose_profile, Profile, CloudRuntime
from imaging_core.runtime import Backend

def test_checkpoint(tmp_path):
    data=b'weights'; digest=hashlib.sha256(data).hexdigest()
    p=checkpoint(tmp_path,digest,lambda:[data],max_bytes=20)
    assert p.read_bytes()==data
    p.write_bytes(b'bad')
    with pytest.raises(ValueError): checkpoint(tmp_path,digest,lambda:[data],max_bytes=20)
    with pytest.raises(ValueError): checkpoint(tmp_path,'0'*64,lambda:[data],max_bytes=2)

def test_policy_and_inference():
    cpu=Profile(Backend('cpu','cpu','fp32',True,10),100,1)
    bad=Profile(Backend('bad','cpu','fp32',False,1),1,0)
    assert choose_profile([bad,cpu],gpu_free=0,cpu_budget=100,max_cost=1)==cpu
    with pytest.raises(RuntimeError): choose_profile([cpu],gpu_free=0,cpu_budget=99,max_cost=1)
    out,b=CloudRuntime().infer('test',torch.nn.Identity,torch.ones(2),[cpu],cpu_budget=100,max_cost=1)
    assert torch.equal(out,torch.ones(2)) and b==cpu.backend
