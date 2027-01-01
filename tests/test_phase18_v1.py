import unittest,tempfile
import numpy as np
from imaging_core.study_store import StudyStore
from imaging_core.report_templates import structured_report
class TestUpgrade(unittest.TestCase):
    def test_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            s=StudyStore(d+'/db'); g=np.diag([2,3,4,1]); k=s.add(np.ones((2,2,2)),[2,3,4],g)
            np.testing.assert_equal(s.geometry(k),g)
            with self.assertRaises(ValueError): s.add(np.ones((2,2,2)),[1,1,1],g)
    def test_report(self):
        r=structured_report('abc','brain',{'findings':[{'finding':'candidate','volume_ml':1}]})
        self.assertFalse(r['clinical_enabled']); self.assertEqual(r['findings'][0]['evidence_id'],'abc:candidate:1')
