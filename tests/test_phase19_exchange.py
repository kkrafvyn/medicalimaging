import json, socket, pytest, httpx
from imaging_core.fhir_exchange import FhirExchange
from imaging_core.hl7_transport import frame,receive,verify_ack

def test_fhir_exchange():
    seen=[]
    def handler(req):
        seen.append(req)
        return httpx.Response(200,json={'resourceType':'Task','id':'t'})
    c=FhirExchange('https://example.test/fhir',transport=httpx.MockTransport(handler))
    assert c.read('Task','t')['id']=='t'
    result={'referral':{'clinical_enabled':False,'state':'completed'},'report':{'resourceType':'DiagnosticReport','id':'r','status':'preliminary'}}
    c.publish_result(result,subject='Patient/p',order='ServiceRequest/o',study='ImagingStudy/s')
    assert json.loads(seen[-1].content)['subject']=={'reference':'Patient/p'}
    with pytest.raises(ValueError): c.publish_result(result,subject='unknown',order='ServiceRequest/o',study='ImagingStudy/s')
    c.close()

def test_mllp():
    ack='MSH|^~\\&|A|B|C|D\rMSA|AA|msg\r'
    a,b=socket.socketpair()
    with a,b:
        a.sendall(frame(ack)); assert verify_ack(receive(b),'msg')
    with pytest.raises(ValueError): verify_ack(ack,'other')
    with pytest.raises(ValueError): frame('bad\x1c')
