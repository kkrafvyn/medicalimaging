from fastapi.testclient import TestClient
from imaging_core.persistent_api import create_app

def test_dashboard_endpoints(tmp_path):
    c=TestClient(create_app(str(tmp_path/'db')))
    def study(): return c.post('/v1/studies',json={'volume':[[[0,0],[0,0]],[[0,0],[0,0]]],'spacing':[1,1,1]}).json()['study_id']
    k=study(); url=f'/v1/studies/{k}/report-versions'
    a=c.post(url,json={'region':'brain'}).json()['version_id']; b=c.post(url,json={'parent':a}).json()['version_id']
    assert [v['id'] for v in c.get(url).json()]==[b,a]
    other=study(); assert c.get(f'/v1/studies/{other}/report-versions').json()==[]
    p=f'/v1/report-versions/{b}'
    assert c.get(p+'/preview').content.startswith(b'\x89PNG')
    assert c.get(p+'/preview?index=99').status_code==422
    assert c.get(p+'/preview?evidence_id=missing').status_code==404
    assert c.post(p+'/review',json={'reviewer':'test','decision':'research_accepted','notes':'synthetic'}).status_code==200
    assert c.get(p+'/review').json()['identity_verified'] is False
    assert c.get(p+'/priority').json()['clinical_enabled'] is False
    prior=c.post(f'/v1/studies/{other}/report-versions',json={'region':'brain'}).json()['version_id']
    assert c.post('/v1/report-comparisons',json={'current_version':b,'prior_version':prior}).status_code==200
    assert c.get(p+'/export/unknown').status_code==404
