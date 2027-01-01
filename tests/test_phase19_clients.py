import httpx, pytest
from imaging_core.integration_clients import Dicomweb, HealthGrid, hl7_referral
from imaging_core.integration_worker import Worker
from imaging_core.referrals import Referrals
from imaging_core.study_store import StudyStore

def test_clients():
    seen=[]
    def handler(req):
        seen.append(req); return httpx.Response(200,json=[])
    transport=httpx.MockTransport(handler)
    c=Dicomweb('https://pacs.example/dicomweb',transport=transport)
    c.search(Modality='CT'); c.retrieve('1.2','1.3','1.4'); c.store([b'example']); c.close()
    assert [r.method for r in seen]==['GET','GET','POST']
    assert 'multipart/related' in seen[-1].headers['content-type']
    h=HealthGrid('https://health.example/fhir',transport=transport)
    h.publish({'report':{'id':'abc','status':'preliminary'},'referral':{'clinical_enabled':False}})
    assert seen[-1].url.path=='/fhir/DiagnosticReport/abc'
    with pytest.raises(ValueError): h.publish({'report':{'status':'final'},'referral':{}})
    h.close()

def test_hl7():
    assert hl7_referral('MSH|^~\\&|A|B|C|D|20270101||ORM^O01|msg|P|2.5\rORC|NW|order\rOBR|1|||CT')['external_id']=='order'
    with pytest.raises(ValueError): hl7_referral('invalid')

def test_worker_failure(tmp_path):
    s=StudyStore(tmp_path/'db'); k=s.add([[[1]]],[1,1,1]); r=Referrals(s,None); j=r.submit('x',k)
    def fail(job): raise RuntimeError('failure')
    w=Worker(r,fail,attempts=1); assert w.run_once()['state']=='failed'; assert w.run_once() is None
    assert r.get(j['id'])['state']=='failed'
