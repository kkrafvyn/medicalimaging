import unittest
import numpy as np
from imaging_core.workstation import render_slice,distance_mm
from imaging_core.reporting import draft_report
class TestWorkstation(unittest.TestCase):
    def test_views(self):
        x=np.zeros((2,3,4)); m=np.ones_like(x)
        for axis,shape in enumerate([(3,4,3),(2,4,3),(2,3,3)]):
            self.assertEqual(render_slice(x,axis,0,0,1,m).shape,shape)
        self.assertGreater(render_slice(x,0,0,0,1,m)[0,0,0],128)
    def test_geometry(self):
        self.assertEqual(distance_mm([0,0,0],[1,0,0],[3,1,1]),3)
        with self.assertRaises(ValueError): render_slice(np.zeros((2,2,2)),0,0,0,0)
    def test_draft(self):
        r=draft_report('s',{'findings':[{'finding':'candidate','volume_ml':2}]})
        self.assertTrue(r['review_required']); self.assertFalse(r['clinical_enabled'])
        self.assertIn('does not establish',draft_report('s',{'findings':[]})['impression'])
        with self.assertRaises(ValueError): draft_report('s',{'findings':[{'finding':'x','volume_ml':-1}]})
