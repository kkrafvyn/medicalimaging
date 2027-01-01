import unittest
import numpy as np
from imaging_core.adaptive import Expert,Registry,analyze
class AdaptiveTests(unittest.TestCase):
    def expert(self,name,p,score=.8,**kw):
        return Expert(name,'U-Net','brain','brain','tumor','MRI','FLAIR',p,score,**kw)
    def run_engine(self,experts,**kw):
        return analyze(np.zeros((2,2,2)),[1,1,1],Registry(experts),region='brain',modality='MRI',preparation='FLAIR',**kw)
    def test_select_and_escalate(self):
        a=self.expert('a',lambda x:np.ones_like(x),.9,evaluated=True)
        b=self.expert('b',lambda x:np.ones_like(x),.8,evaluated=True)
        _,_,r=self.run_engine([b,a]); self.assertEqual(r['experts'][0]['models'],['a','b']); self.assertEqual(len(r['findings']),1)
    def test_failure_fallback(self):
        def bad(x): raise RuntimeError()
        a=self.expert('a',bad,.9,evaluated=True); b=self.expert('b',lambda x:x,evaluated=True)
        _,_,r=self.run_engine([a,b]); self.assertEqual(r['experts'][0]['models'],['b']); self.assertEqual(len(r['experts'][0]['failures']),1)
    def test_tie(self):
        a=self.expert('a',lambda x:x,evaluated=True); b=self.expert('b',lambda x:np.ones_like(x),evaluated=True)
        _,_,r=self.run_engine([a,b],mode='comprehensive'); self.assertEqual(r['findings'],[]); self.assertEqual(r['experts'][0]['disagreement_voxels'],8); self.assertFalse(r['negative_conclusion_supported'])
    def test_unavailable(self):
        _,_,r=self.run_engine([self.expert('a',lambda x:x)]); self.assertEqual(r['coverage'],'partial')
    def test_budget(self):
        _,_,r=self.run_engine([self.expert('a',lambda x:x,evaluated=True,cost=2)],budget=1); self.assertEqual(r['experts'][0]['status'],'unavailable')
