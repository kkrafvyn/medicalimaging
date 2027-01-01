import json,time,hmac,hashlib
from fastapi.testclient import TestClient
from imaging_core.persistent_api import create_app

def test_webhook_http(tmp_path):
    secret=b'x'*32
    client=TestClient(create_app(tmp_path/'db.sqlite',webhook_secret=secret))
    body=json.dumps({'referral':{'id':'job1','clinical_enabled':False},'report':{'status':'preliminary'}}).encode()
    stamp=str(int(time.time()))
    headers={'Idempotency-Key':'job1','X-Imaging-Timestamp':stamp,'X-Imaging-Signature':hmac.new(secret,stamp.encode()+b'.job1.'+body,hashlib.sha256).hexdigest()}
    assert client.post('/v1/integration/webhook',content=body,headers=headers).json()['accepted']
    assert client.post('/v1/integration/webhook',content=body,headers=headers).json()['duplicate']
    assert client.post('/v1/integration/webhook',content=body).status_code==400
