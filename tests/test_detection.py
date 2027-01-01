import unittest
import numpy as np
from imaging_core.detection import Detector,detect,box_iou,evaluate_boxes
class DetectionTests(unittest.TestCase):
    def test_multi(self):
        x=np.zeros((4,4,4)); x[0,0,0]=1;x[3,3,3]=1
        ds=[Detector('lung','nodule','CT','axial',lambda x:x),Detector('brain','mass','MRI','axial',lambda x:x)]
        maps,r=detect(x,[2,1,1],ds,modality='CT',preparation='axial');self.assertEqual(len(r['findings']),2);self.assertEqual(len(r['skipped']),1);self.assertFalse(r['clinical_enabled'])
    def test_roi(self):
        x=np.ones((2,2,2)); roi=np.zeros_like(x);roi[0]=1
        _,r=detect(x,[1,1,1],[Detector('lung','mass','CT','axial',lambda x:x)],modality='CT',preparation='axial',organ_masks={'lung':roi});self.assertEqual(r['findings'][0]['voxels'],4)
    def test_invalid(self):
        with self.assertRaises(ValueError):detect(np.ones((2,2,2)),[1,1,1],[Detector('lung','mass','CT','axial',lambda x:x*2)],modality='CT',preparation='axial')
    def test_iou(self):
        self.assertAlmostEqual(box_iou([[0,0,0],[2,2,2]],[[1,0,0],[3,2,2]]),1/3)
    def test_matching(self):
        r=dict(organ='lung',finding='mass',bbox_start_zyx=[0,0,0],bbox_stop_zyx=[2,2,2]);self.assertEqual(evaluate_boxes([r,r],[r])['fp'],1);self.assertEqual(evaluate_boxes([], [r])['fn'],1)
