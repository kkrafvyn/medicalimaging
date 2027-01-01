import unittest
import numpy as np
from imaging_core.disease import CATALOG
from imaging_core.anatomy import AnatomyLabel
from imaging_core.disease_inference import DiseasePredictor,select_thresholds
class InferenceTests(unittest.TestCase):
    def test_routing(self):
        r=DiseasePredictor(lambda x:np.full(len(CATALOG),.8),{'pneumonia':.7}).predict(None,AnatomyLabel('chest','XR'))
        self.assertEqual([f['status'] for f in r['findings']],['above_threshold','not_evaluated']); self.assertFalse(r['clinical_enabled'])
    def test_thresholds(self):
        s=np.zeros((2,len(CATALOG))); s[1,0]=.9; y=s>.5; k=np.ones_like(y); self.assertEqual(set(select_thresholds(s,y,k)),{'brain_tumor'})
    def test_invalid(self):
        with self.assertRaises(ValueError): DiseasePredictor(lambda x:[],{'pneumonia':2})
