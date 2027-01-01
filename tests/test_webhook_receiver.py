import hashlib,hmac,json
import pytest
from imaging_core.webhook_receiver import WebhookInbox

def test_inbox(tmp_path):
    secret=b'x'*32; path=tmp_path/'inbox.db'; inbox=WebhookInbox(path,secret,clock=lambda:1000)
    def send(body,stamp='1000',sig=None):
        signature=hmac.new(secret,stamp.encode()+b'.job1.'+body,hashlib.sha256).hexdigest()
        return inbox.receive('job1',stamp,sig or signature,body)
    body=json.dumps({'referral':{'id':'job1','clinical_enabled':False},'report':{'status':'preliminary'}}).encode()
    assert send(body)
    inbox=WebhookInbox(path,secret,clock=lambda:1000)
    assert not send(body)
    with pytest.raises(ValueError): send(body+b' ')
    with pytest.raises(ValueError): send(body,'1')
    with pytest.raises(ValueError): send(body,sig='bad')
