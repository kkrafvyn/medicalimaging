import tempfile, unittest, json, io
import numpy as np
from imaging_core.study_store import StudyStore
from imaging_core.report_versions import ReportVersions
from imaging_core.report_templates import structured_report
from imaging_core.report_review import Reviews
from imaging_core.report_priority import prioritize

class ReviewTests(unittest.TestCase):
    def test_review_and_archive(self):
        with tempfile.TemporaryDirectory() as d:
            s=StudyStore(d+'/db'); a=np.ones((2,2,2)); k=s.add(a,[1,1,1],np.eye(4)); v=ReportVersions(s); q=Reviews(v)
            r=structured_report(k,'brain',{'findings':[]}); x=v.save(k,r)
            self.assertTrue(np.array_equal(np.load(io.BytesIO(v.evidence(x,'source-volume'))),a))
            self.assertEqual(json.loads(v.evidence(x,'source-geometry'))['voxel_to_ras_mm'],np.eye(4).tolist())
            self.assertFalse(q.submit(x,'reviewer','research_accepted','checked')['clinical_enabled'])
            with self.assertRaises(ValueError): q.submit(x,'reviewer','research_accepted','again')
            y=v.save(k,r,parent=x); self.assertTrue(q.get(x)['superseded'])
            with self.assertRaises(KeyError): q.get(y)
            with s.connection() as db: db.execute('UPDATE report_evidence SET payload=? WHERE version_id=?',(b'bad',y))
            with self.assertRaises(ValueError): q.submit(y,'reviewer','research_accepted','checked')
    def test_priority(self):
        f=[{'volume_ml':2,'mask_sha256':'x'},{'volume_ml':8,'mask_sha256':'y'},{'volume_ml':None}]
        self.assertEqual(prioritize({'findings':f})['findings'],[f[2],f[1],f[0]])
