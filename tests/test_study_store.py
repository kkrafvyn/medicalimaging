import tempfile, unittest
from pathlib import Path
from imaging_core.study_store import StudyStore
from imaging_core.persistent_api import create_app
class StoreTests(unittest.TestCase):
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'research.db'; s=StudyStore(p); k=s.add([[[1,2]]],[1,2,3]); r=s.save_draft(k,'example'); t=StudyStore(p); self.assertEqual(t.get(k)[0].tolist(),[[[1,2]]]); self.assertFalse(t.draft(r)['clinical_enabled'])
    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            s=StudyStore(Path(d)/'db'); self.assertRaises(ValueError,s.add,[[[1]]],[0,1,1]); self.assertRaises(KeyError,s.get,'missing')
    def test_routes(self):
        with tempfile.TemporaryDirectory() as d:
            app=create_app(Path(d)/'db'); self.assertIn('/v1/studies/{key}/slice',app.openapi()['paths'])
