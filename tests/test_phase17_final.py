import unittest,tempfile,io
import numpy as np
from imaging_core.study_store import StudyStore
from imaging_core.patient_geometry import measure_points
class FinalWorkstation(unittest.TestCase):
    def test_history(self):
        with tempfile.TemporaryDirectory() as d:
            s=StudyStore(d+'/db'); a=np.ones((3,3,3)); k=s.add(a,[1]*3); m=s.add(a,[1]*3); f=np.zeros((3,*a.shape)); r={'fixed_id':k,'moving_id':m,'method':'deformable'}
            out=s.add(a,[1]*3,registration=r,field=f)
            self.assertTrue(s.registration(out)['has_displacement']); np.testing.assert_equal(np.load(io.BytesIO(s.displacement(out))),f)
            with self.assertRaises(ValueError): s.add(a,[1]*3,registration=r,field=np.zeros(2))
            with s.connection() as db: self.assertEqual(db.execute('SELECT count(*) FROM studies').fetchone()[0],3)
    def test_measure(self):
        g=np.array([[0,0,-2,10],[0,3,0,20],[4,0,0,30],[0,0,0,1]])
        r=measure_points([0,0,0],[1,1,1],[2]*3,[4,3,2],g)
        self.assertEqual(r['points_mm'][1],[8,23,34]); self.assertAlmostEqual(r['distance_mm'],29**.5)
        with self.assertRaises(ValueError): measure_points([0,0,0],[2,0,0],[2]*3,[1]*3)
