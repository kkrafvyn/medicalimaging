import unittest
import numpy as np
from imaging_core.lesions import extract_lesions
from imaging_core.pipeline import analyze_volume

class LesionTests(unittest.TestCase):
    def test_components(self):
        m=np.zeros((5,5,5));m[:2,:2,:2]=1;m[4,4,4]=1
        labels,r=extract_lesions(m,[2,1,1]);self.assertEqual(len(r),2);self.assertAlmostEqual(r[0]['volume_ml'],.016);self.assertEqual(r[0]['extent_mm'],[4,2,2])
    def test_filter(self):
        m=np.zeros((5,5,5));m[:2,:2,:2]=1;m[4,4,4]=1
        labels,r=extract_lesions(m,[1,1,1],min_volume_ml=.005);self.assertEqual(len(r),1);self.assertEqual(labels[4,4,4],0)
    def test_empty(self):
        _,r=extract_lesions(np.zeros((2,2,2)),[1,1,1]);self.assertEqual(r,[])
    def test_dispatch(self):
        labels,r=analyze_volume(np.full((2,2,2),400),[1,1,1],task='chest',modality='CT',preparation='axial lung-window HU',predictor=lambda x:x,threshold=.5);self.assertEqual(r['lesions'][0]['voxels'],8);self.assertFalse(r['clinical_enabled'])
    def test_reject(self):
        with self.assertRaises(ValueError):analyze_volume(np.zeros((2,2,2)),[1,1,1],task='brain',modality='CT',preparation='axial',predictor=lambda x:x,threshold=.5)
