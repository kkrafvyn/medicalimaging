import unittest
import numpy as np
from imaging_core.patient_reslice import reslice
class PatientResliceTests(unittest.TestCase):
    def test_identity_and_mask(self):
        a=np.arange(27).reshape(3,3,3); m=a==13
        x,y,valid,meta=reslice(a,np.eye(4),'axial',1,mask=m)
        np.testing.assert_array_equal(x,a[:,:,1].T[::-1]); self.assertEqual(y.sum(),1); self.assertTrue(valid.all()); self.assertEqual(meta['position_mm'],1)
    def test_oblique(self):
        g=np.eye(4); t=np.pi/4;g[:2,:2]=[[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]
        x,_,valid,_=reslice(np.ones((5,5,5)),g,'axial',2)
        self.assertTrue(valid.any()); self.assertTrue((~valid).any()); np.testing.assert_allclose(x[valid],1)
    def test_bounds(self):
        with self.assertRaises(ValueError): reslice(np.ones((3,3,3)),np.eye(4),'axial',10)
        with self.assertRaises(ValueError): reslice(np.ones((3,3,3)),np.eye(4),'axial',pixel_mm=.00001)
