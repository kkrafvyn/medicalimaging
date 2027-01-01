import unittest
import numpy as np
from imaging_core.box_adapters import normalize_boxes,detect_slices,UltralyticsAdapter
class BoxTests(unittest.TestCase):
    def test_clip(self):
        r=normalize_boxes([[-1,0,9,8],[0,0,1,1]],[.9,.1],[1,2],(4,5)); self.assertEqual(r[0]['box_xyxy'],[0,0,5,4]); self.assertEqual(len(r),1)
    def test_invalid(self):
        with self.assertRaises(ValueError): normalize_boxes([[0,0,1,1]],[float('nan')],[1],(4,5))
    def test_slices(self):
        r=detect_slices(np.zeros((2,4,5)),lambda x:normalize_boxes([[0,0,1,1]],[.9],[1],x.shape)); self.assertEqual([v['slice_index'] for v in r],[0,1]); self.assertFalse(r[0]['clinical_enabled'])
    def test_input(self):
        with self.assertRaises(ValueError): UltralyticsAdapter(None)(np.ones((2,2))*2)
