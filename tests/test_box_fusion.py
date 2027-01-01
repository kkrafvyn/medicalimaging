import unittest
import numpy as np
from imaging_core.box_fusion import BoxExpert, fuse, analyze_boxes

def row(model,box=(0,0,4,4),finding='mass',z=0): return dict(model=model,box_xyxy=box,finding=finding,slice_index=z,score=.8)
class FusionTests(unittest.TestCase):
    def test_duplicates(self):
        r=fuse([row('a'),row('a'),row('b',(1,0,5,4))]); self.assertEqual(len(r),1); self.assertEqual(r[0]['support_count'],2)
    def test_separate(self):
        self.assertEqual(len(fuse([row('a'),row('b',z=1),row('b',finding='other')])),3)
    def test_routing(self):
        def pred(x): return [dict(box_xyxy=[0,0,2,2],score=.8,label=1)]
        def empty(x): return []
        es=[BoxExpert('a','brain','MRI','norm',pred,{1:'mass'},.9,evaluated=True),BoxExpert('b','brain','MRI','norm',empty,{1:'mass'},.8,evaluated=True)]
        r=analyze_boxes(np.zeros((1,4,4)),es,region='brain',modality='MRI',preparation='norm'); self.assertEqual(r['findings'][0]['agreement'],'disagreement'); self.assertEqual(r['findings'][0]['support_fraction'],.5)
    def test_budget(self):
        e=BoxExpert('a','brain','MRI','norm',lambda x:[],{1:'mass'},.9,cost=2,evaluated=True)
        r=analyze_boxes(np.zeros((1,4,4)),[e],region='brain',modality='MRI',preparation='norm',budget=1); self.assertEqual(r['experts'],[]); self.assertFalse(r['negative_conclusion_supported'])
