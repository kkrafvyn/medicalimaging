import unittest, numpy as np, tempfile
from imaging_core.geometry_tools import mask_metrics,surface,compare_masks
from imaging_core.core_refinement import hierarchical_probabilities,consensus_masks
from imaging_core.study_store import StudyStore
class GeometryTests(unittest.TestCase):
 def test_metrics(self):
  a=np.ones((2,3,4)); self.assertEqual(mask_metrics(a,[2,1,1])['volume_mm3'],48); self.assertEqual(compare_masks(a,[2,1,1],a,[1,1,1])['change_percent'],-50)
 def test_surface(self):
  self.assertTrue(surface(np.ones((2,2,2)),[1,1,1])['faces'])
 def test_core(self):
  np.testing.assert_allclose(hierarchical_probabilities([.2,.9],[None,0]),[.2,.2]); m,u=consensus_masks([[[0]],[[1]]]); self.assertEqual(u.item(),1)
 def test_store(self):
  with tempfile.TemporaryDirectory() as d:
   s=StudyStore(d+'/db'); k=s.add(np.zeros((2,2,2)),[1,1,1]); s.save_mask(k,np.ones((2,2,2))); self.assertEqual(s.mask(k).sum(),8)
