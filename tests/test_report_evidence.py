import tempfile, unittest, hashlib, io
import numpy as np
from imaging_core.study_store import StudyStore
from imaging_core.report_versions import ReportVersions
from imaging_core.report_templates import structured_report

class EvidenceTests(unittest.TestCase):
    def test_snapshot_and_revision(self):
        with tempfile.TemporaryDirectory() as d:
            s=StudyStore(d+'/db'); k=s.add(np.zeros((2,2,2)),[1,1,1]); v=ReportVersions(s)
            m=np.ones((2,2,2),dtype=np.uint8); s.save_targets(k,{'x':m})
            r=structured_report(k,'brain',{'findings':[{'finding':'x'}]}); f=r['findings'][0]; f['mask_sha256']=hashlib.sha256(m.tobytes()).hexdigest()
            a=v.save(k,r); s.save_targets(k,{'x':np.zeros_like(m)}); b=v.save(k,r,parent=a)
            self.assertTrue(np.array_equal(np.load(io.BytesIO(v.evidence(b,f['evidence_id']))),m))
            with self.assertRaises(ValueError): v.save(k,r)
            with s.connection() as db: db.execute('UPDATE report_evidence SET payload=? WHERE version_id=?',(b'bad',a))
            with self.assertRaises(ValueError): v.evidence(a,f['evidence_id'])
