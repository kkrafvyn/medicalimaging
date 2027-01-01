import unittest,tempfile
import numpy as np
from imaging_core.study_store import StudyStore
from imaging_core.report_versions import ReportVersions
from imaging_core.report_templates import structured_report
from imaging_core.anatomy import REGIONS
class TestVersions(unittest.TestCase):
    def test_regions(self):
        for region in REGIONS:
            self.assertTrue(structured_report('a',region,{'findings':[]})['catalog_targets'])
    def test_history(self):
        with tempfile.TemporaryDirectory() as d:
            s=StudyStore(d+'/db'); k=s.add(np.zeros((2,2,2)),[1,1,1]); v=ReportVersions(s)
            r=structured_report(k,'brain',{'findings':[]}); a=v.save(k,r,'first'); b=v.save(k,r,'second',a)
            self.assertEqual(v.get(a)['text'],'first'); self.assertEqual(v.get(b)['parent_hash'],v.get(a)['sha256'])
            with self.assertRaises(ValueError): v.save(k,r,'third',a)
            with s.connection() as db: db.execute("UPDATE report_versions SET body='{}' WHERE id=?",(a,))
            with self.assertRaises(ValueError): v.get(a)
