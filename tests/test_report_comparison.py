import unittest
from imaging_core.report_comparison import compare_reports
class ComparisonTests(unittest.TestCase):
    def report(self,key,values):
        return {'study_id':key,'region':'brain','findings':[{'label':k,'volume_ml':v} for k,v in values]}
    def test_missing_and_zero(self):
        r=compare_reports(self.report('a',[('x',4),('y',2),('z',1)]),self.report('b',[('x',2),('z',0)]))
        self.assertEqual(r['findings'][0]['percent_change'],100)
        self.assertIsNone(r['findings'][1]['delta_ml'])
        self.assertIsNone(r['findings'][2]['percent_change'])
        self.assertFalse(r['clinical_enabled'])
    def test_duplicate(self):
        with self.assertRaises(ValueError): compare_reports(self.report('a',[('x',1),('x',2)]),self.report('b',[]))
