import unittest,tempfile
import numpy as np
from imaging_core.study_store import StudyStore
from imaging_core.registration import automatic_affine
class V9(unittest.TestCase):
 def test_targets_geometry(self):
  with tempfile.TemporaryDirectory() as d:
   s=StudyStore(d+'/db'); k=s.add(np.ones((3,3,3)),[1,1,1]); self.assertIsNone(s.geometry(k));s.save_geometry(k,np.eye(4));np.testing.assert_equal(s.geometry(k),np.eye(4));s.save_targets(k,{'a':np.ones((3,3,3)),'b':np.zeros((3,3,3))});self.assertEqual(s.targets(k),['a','b']);self.assertEqual(s.target(k,'b').sum(),0)
 def test_registration(self):
  a=np.zeros((8,8,8));a[2:5,2:5,2:5]=1;b=np.roll(a,1,axis=0);c,info=automatic_affine(a,b);self.assertLess(np.mean((a-c)**2),np.mean((a-b)**2));self.assertTrue(info['review_required'])
