import unittest
import torch
from imaging_core.multimodal import ClinicalFusion, encode_observations
from imaging_core.longitudinal import Study, LesionObservation, compare_studies
class Tests(unittest.TestCase):
    def test_fusion(self):
        m=ClinicalFusion(8,3,2); x=m(torch.randn(2,8),torch.full((2,3),float('nan')),torch.zeros(2,3)); self.assertTrue(torch.isfinite(x).all()); x.sum().backward()
    def test_cutoff(self):
        r=[dict(feature='x',unit='mg',value=5,time='2026-01-02T00:00:00Z')]; self.assertEqual(encode_observations(r,{'x':('mg',0,1)},'2026-01-01T00:00:00Z'),([0.],[False]))
    def test_match(self):
        a=Study('p','a','f','2026-01-01T00:00:00Z',(LesionObservation('1','x',(0,0,0),10),)); b=Study('p','b','f','2026-02-01T00:00:00Z',(LesionObservation('2','x',(1,0,0),15),)); self.assertAlmostEqual(compare_studies(a,b)['matches'][0]['volume_change_percent'],50)
        with self.assertRaises(ValueError): compare_studies(a,Study('q','b','f',b.acquired_at,b.lesions))
    def test_unmatched(self):
        a=Study('p','a','f','2026-01-01T00:00:00Z',()); b=Study('p','b','f','2026-02-01T00:00:00Z',(LesionObservation('2','x',(1,0,0),15),)); self.assertEqual(compare_studies(a,b)['unmatched_current'],['2'])
