import unittest,tempfile
from unittest.mock import patch
from fastapi.testclient import TestClient
from imaging_core.persistent_api import create_app
import numpy as np
class ImportTests(unittest.TestCase):
    def test_import_and_list(self):
        with tempfile.TemporaryDirectory() as d:
            c=TestClient(create_app(d+'/db'))
            with patch('imaging_core.ingestion.nifti_volume',return_value=(np.ones((2,3,4)),[1,2,3],np.diag([1,2,3,1]))):
                r=c.post('/v1/import/nifti',files={'files':('test.nii',b'fake')}); self.assertEqual(r.status_code,200,r.text)
            k=r.json()['study_id']; self.assertIn(k,c.get('/v1/studies').json()['studies']); self.assertEqual(c.get('/v1/studies/'+k+'/slice').status_code,200)
    def test_invalid_import(self):
        with tempfile.TemporaryDirectory() as d:
            c=TestClient(create_app(d+'/db')); self.assertEqual(c.post('/v1/import/nifti',files={'files':('bad.txt',b'bad')}).status_code,422)
    def test_register(self):
        with tempfile.TemporaryDirectory() as d:
            c=TestClient(create_app(d+'/db')); a=np.zeros((5,5,5)); a[2,2,2]=1
            keys=[c.post('/v1/studies',json={'volume':v.tolist(),'spacing':[1,1,1]}).json()['study_id'] for v in (a,np.roll(a,1,axis=0))]; r=c.post('/v1/studies/'+keys[0]+'/register/'+keys[1]); self.assertEqual(r.status_code,200,r.text); self.assertTrue(r.json()['registration']['review_required'])
