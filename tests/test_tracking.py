import unittest
from imaging_core.tracking import track_slices, analyze_volume_boxes
from imaging_core.box_fusion import BoxExpert
import numpy as np

def row(z,box=(0,0,4,4),finding='mass'):
    return dict(slice_index=z,box_xyxy=box,finding=finding,models=['a'])

class TrackingTests(unittest.TestCase):
    def test_extent(self):
        t=track_slices([row(1),row(0)],spacing_zyx=(2,1,.5))[0]
        self.assertEqual(t['extent_mm'],[4,4,2]); self.assertEqual(t['observed_slices'],[0,1])
    def test_gap(self):
        rows=[row(0),row(2)]
        self.assertEqual(len(track_slices(rows,spacing_zyx=(1,1,1))),2)
        self.assertEqual(track_slices(rows,spacing_zyx=(1,1,1),max_missing=1)[0]['missing_slices'],1)
    def test_distinct(self):
        rows=[row(0),row(1),row(1,(10,10,14,14)),row(1,finding='other')]
        self.assertEqual(len(track_slices(rows,spacing_zyx=(1,1,1))),3)
    def test_invalid(self):
        with self.assertRaises(ValueError): track_slices([row(-1)],spacing_zyx=(1,1,1))
    def test_pipeline(self):
        expert=BoxExpert('a','brain','MRI','norm',lambda x:[dict(box_xyxy=[0,0,2,2],score=.9,label=1)],{1:'mass'},.8,evaluated=True)
        r=analyze_volume_boxes(np.zeros((2,4,4)),[expert],spacing_zyx=(2,1,1),region='brain',modality='MRI',preparation='norm')
        self.assertEqual(len(r['tracks']),1); self.assertFalse(r['clinical_enabled'])
