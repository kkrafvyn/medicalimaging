import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from imaging_core.spatial_upgrade import dicom_series
from imaging_core.geometry_tools import nifti_volume
class ObliqueImport(unittest.TestCase):
 def test_dicom(self):
  u=np.array([1,0,0]); v=np.array([0,1,1])/np.sqrt(2); n=np.cross(u,v); origin=np.array([10,20,30]); flip=np.diag([-1,-1,1])
  def d(i): return SimpleNamespace(SeriesInstanceUID='s',FrameOfReferenceUID='f',ImageOrientationPatient=np.r_[u,v],PixelSpacing=[2,3],ImagePositionPatient=origin+i*n*4,Rows=2,Columns=2,pixel_array=np.full((2,2),i))
  a,s,g=dicom_series([d(2),d(0),d(1)],True); np.testing.assert_allclose(a[:,0,0],[0,1,2]); np.testing.assert_allclose(s,[4,2,3]); np.testing.assert_allclose(g[:3,3],flip@origin); np.testing.assert_allclose(g[:3,0],flip@n*4)
  bad=d(1); bad.ImagePositionPatient+=u
  with self.assertRaises(ValueError): dicom_series([d(0),bad])
 def test_nifti(self):
  t=.4; g=np.eye(4); g[:3,:3]=[[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,2]]; a=np.arange(24).reshape(2,3,4)
  img=SimpleNamespace(affine=g,shape=a.shape,header=SimpleNamespace(get_xyzt_units=lambda:('mm','sec')),get_fdata=lambda dtype:a.astype(dtype))
  with patch.dict('sys.modules',{'nibabel':SimpleNamespace(load=lambda p:img,as_closest_canonical=lambda i:i)}):
   b,s,h=nifti_volume('mock',True); np.testing.assert_equal(b,a.transpose(2,1,0)); np.testing.assert_allclose(h,g[:,[2,1,0,3]]); np.testing.assert_allclose(s,[2,1,1])
