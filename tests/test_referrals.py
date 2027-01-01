import tempfile, unittest
from pathlib import Path
from imaging_core.study_store import StudyStore
from imaging_core.referrals import Referrals
class ReferralTests(unittest.TestCase):
    def test_persistence_and_conflicts(self):
        with tempfile.TemporaryDirectory() as d:
            store=StudyStore(Path(d)/'db'); a=store.add([[[1]]],[1,1,1]); b=store.add([[[2]]],[1,1,1]); r=Referrals(store,None)
            j=r.submit('external-1',a); k=j['id']; self.assertEqual(r.submit('external-1',a)['id'],k)
            with self.assertRaises(ValueError): r.submit('external-1',b)
            with self.assertRaises(ValueError): r.result(k)
            r.transition(k,'queued','running')
            with self.assertRaises(ValueError): r.transition(k,'queued','cancelled')
            r.transition(k,'running','failed'); self.assertEqual(Referrals(store,None).get(k)['state'],'failed')
    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            r=Referrals(StudyStore(Path(d)/'db'),None)
            with self.assertRaises(KeyError): r.submit('external','missing')
            with self.assertRaises(ValueError): r.submit('bad identifier','missing')
