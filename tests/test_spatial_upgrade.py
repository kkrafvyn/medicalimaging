import unittest
from types import SimpleNamespace
import numpy as np
from imaging_core.spatial_upgrade import dicom_series,register_translation,refine_mask
class SpatialTests(unittest.TestCase):
    def test_dicom(self):
        def d(z): return SimpleNamespace(SeriesInstanceUID='a',FrameOfReferenceUID='b',ImageOrientationPatient=[1,0,0,0,1,0],PixelSpacing=[1,2],ImagePositionPatient=[0,0,z],Rows=2,Columns=2,pixel_array=np.ones((2,2))*z,RescaleIntercept=-10)
        a,s=dicom_series([d(4),d(2)]); self.assertEqual(s,[2,1,2]); self.assertEqual(a[0,0,0],-8)
        with self.assertRaises(ValueError): dicom_series([d(2),d(2)])
    def test_registration(self):
        a=np.zeros((16,16,16)); a[4:7,5:9,6:8]=1; b=np.roll(a,2,axis=0); c,m=register_translation(a,b,[2,1,1]); np.testing.assert_allclose(a,c); self.assertEqual(m['shift_mm'],[-4,0,0])
    def test_refine(self):
        a=np.zeros((8,8,8)); a[1:3,1:3,1:3]=.9; a[6,6,6]=.9; self.assertEqual(refine_mask(a).sum(),8)
