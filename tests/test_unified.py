import unittest
import numpy as np
from imaging_core.adaptive import Expert,Registry
from imaging_core.box_fusion import BoxExpert
from imaging_core.unified import analyze_joint

class JointTests(unittest.TestCase):
    def run_joint(self,mask=True,box=True,**kw):
        def predict(x):
            p=np.zeros_like(x); p[:,:2,:2]=1; return p
        reg=Registry([Expert('mask','U-Net','brain','brain','mass','MRI','norm',predict,.8,evaluated=True)] if mask else [])
        boxes=[BoxExpert('box','brain','MRI','norm',lambda x:[dict(box_xyxy=[0,0,2,2],score=.9,label=1)],{1:'mass'},.8,evaluated=True)] if box else []
        return analyze_joint(np.zeros((2,4,4)),(1,1,1),reg,boxes,region='brain',modality='MRI',preparation='norm',**kw)[2]
    def test_joint(self):
        r=self.run_joint(); self.assertEqual(len(r['findings']),1); self.assertEqual(r['findings'][0]['source'],'mask_and_box'); self.assertFalse(r['clinical_enabled'])
    def test_box_only(self):
        r=self.run_joint(mask=False); self.assertIsNone(r['findings'][0]['volume_ml'])
    def test_mask_only(self):
        self.assertEqual(self.run_joint(box=False)['findings'][0]['source'],'mask_only')
    def test_budget(self):
        r=self.run_joint(budget=1); self.assertLessEqual(r['estimated_cost'],1); self.assertFalse(r['negative_conclusion_supported'])
