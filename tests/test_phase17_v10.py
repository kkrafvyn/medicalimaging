import unittest,tempfile
import numpy as np
from imaging_core.registration import deformable
from imaging_core.study_store import StudyStore
class V10(unittest.TestCase):
 def test_atomic_union(self):
  with tempfile.TemporaryDirectory() as d:
   s=StudyStore(d+'/db'); a=np.ones((3,3,3)); k=s.add(a,[1,1,1]);s.save_targets(k,{'a':a},save_union=True);self.assertEqual(s.mask(k).sum(),27)
   with self.assertRaises(ValueError):s.save_targets(k,{'b':a*2},save_union=True)
   self.assertEqual(s.targets(k),['a']);self.assertEqual(s.mask(k).sum(),27)
 def test_deformable_identity(self):
  a=np.zeros((8,8,8));a[2:5,2:5,2:5]=1;c,info=deformable(a,a);np.testing.assert_allclose(c,a);self.assertGreater(info['minimum_jacobian'],0)
