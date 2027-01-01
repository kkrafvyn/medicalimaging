import unittest,tempfile
import numpy as np
from imaging_core.affine_tools import resample
from imaging_core.persistent_api import create_app,Analysis
from imaging_core.adaptive import Expert,Registry
from fastapi import HTTPException
class Upgrade(unittest.TestCase):
 def test_affine(self):
  a=np.zeros((4,4,4));a[2,1,1]=1;t=np.eye(4);t[0,3]=1
  b=resample(a,a.shape,np.eye(4),np.eye(4),t,mask=True);self.assertEqual(b[1,1,1],1);self.assertEqual(b.sum(),1)
 def test_invalid(self):
  with self.assertRaises(ValueError):resample(np.ones((2,2,2)),(2,2,2),np.zeros((4,4)),np.eye(4))
 def test_analysis(self):
  from imaging_core.study_store import StudyStore
  with tempfile.TemporaryDirectory() as d:
   p=d+'/db';s=StudyStore(p);key=s.add(np.ones((3,3,3)),[1,1,1]);req=Analysis(region='brain',modality='MR',preparation='raw')
   def endpoint(app):return next(r.endpoint for r in app.routes if r.path.endswith('/analyze'))
   with self.assertRaises(HTTPException) as e:endpoint(create_app(p))(key,req)
   self.assertEqual(e.exception.status_code,503)
   expert=Expert('test','U-Net','brain','brain','synthetic','MR','raw',lambda a:np.ones_like(a),.8,evaluated=True)
   result=endpoint(create_app(p,Registry([expert])))(key,req);self.assertFalse(result['clinical_enabled']);self.assertEqual(s.mask(key).sum(),27)
