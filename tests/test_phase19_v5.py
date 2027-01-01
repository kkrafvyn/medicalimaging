import hashlib,hmac
import httpx,numpy as np
from imaging_core.webhook import SignedWebhook
from imaging_core.referral_processor import AdaptiveProcessor
from imaging_core.adaptive import Registry,Expert
from imaging_core.study_store import StudyStore
from imaging_core.report_versions import ReportVersions
from imaging_core.referrals import Referrals
from imaging_core.integration_worker import Worker

def test_worker_adaptive(tmp_path):
    s=StudyStore(tmp_path/'db'); key=s.add(np.ones((3,3,3)),[1,1,1]); r=Referrals(s,ReportVersions(s))
    e=Expert('synthetic','U-Net','brain','brain','candidate','MRI','raw',lambda x:np.ones_like(x),.9,evaluated=True)
    job=r.submit('order',key)
    p=AdaptiveProcessor(r,Registry([e]),lambda j:dict(region='brain',modality='MRI',preparation='raw'))
    assert Worker(r,p).run_once()['state']=='completed'
    assert r.result(job['id'])['report']['status']=='preliminary'

def test_signed_webhook():
    secret=b'x'*32
    def handler(req):
        expected=hmac.new(secret,req.headers['X-Imaging-Timestamp'].encode()+b'.abc.'+req.content,hashlib.sha256).hexdigest()
        assert req.headers['X-Imaging-Signature']==expected
        return httpx.Response(204)
    w=SignedWebhook('https://example.test/results',secret,transport=httpx.MockTransport(handler))
    try: w('abc',{'referral':{'id':'abc','clinical_enabled':False},'report':{'status':'preliminary'}})
    finally: w.close()
