from imaging_core.report_templates import structured_report, REVIEW_FOCUS
from imaging_core.catalog_expanded import EXPANDED_CATALOG
from imaging_core.anatomy import REGIONS
from imaging_core.persistent_api import create_app
from fastapi.testclient import TestClient

def test_catalog_review():
    assert set(REVIEW_FOCUS)==set(REGIONS)
    for d in EXPANDED_CATALOG:
        r=structured_report('s',d.inputs[0].region,{'findings':[{'finding':d.id}]})
        assert r['findings'][0]['catalog_compatible'] is True
        assert r['clinical_enabled'] is False

def test_report_api(tmp_path):
    c=TestClient(create_app(str(tmp_path/'db')))
    k=c.post('/v1/studies',json={'volume':[[[0,0],[0,0]],[[0,0],[0,0]]],'spacing':[1,1,1]}).json()['study_id']
    url=f'/v1/studies/{k}/report-versions'
    a=c.post(url,json={'region':'brain','text':'first'}).json()['version_id']
    b=c.post(url,json={'parent':a,'text':'second'}).json()['version_id']
    path=f'/v1/report-versions/{b}'
    assert c.get(path).json()['text']=='second'
    assert c.get(path+'/export/fhir').json()['status']=='preliminary'
    assert c.post(url,json={'parent':a}).status_code==422
    assert 'reviseVersion' in c.get('/').text
