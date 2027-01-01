import unittest
import numpy as np
from imaging_core.volumetric_adapters import VolumeGeometry,NNUNetAdapter,OrganMaskAdapter,register_nnunet
from imaging_core.adaptive import Registry
class Backend:
    def predict_single_npy_array(self,x,props,*args):
        assert x.shape==(1,2,3,4) and props['spacing']==[2,1,1]
        return (x[0]>0).astype(int)*2
class TestAdapters(unittest.TestCase):
    def test_nnunet(self):
        x=np.ones((2,3,4)); a=NNUNetAdapter(Backend(),VolumeGeometry((2,1,1)),2)
        self.assertTrue(a(x).all())
    def test_organ(self):
        a=OrganMaskAdapter(lambda x:x.astype(int),{'liver':1,'kidney':2})
        r=a(np.array([[[1,2,0]]]))
        self.assertEqual(r['liver'].sum(),1); self.assertEqual(r['kidney'].sum(),1)
    def test_invalid(self):
        with self.assertRaises(ValueError): VolumeGeometry((0,1,1))
        with self.assertRaises(ValueError): OrganMaskAdapter(lambda x:np.zeros((1,1,1)),{'liver':1})(np.zeros((2,2,2)))
    def test_registration(self):
        r=Registry(); a=NNUNetAdapter(Backend(),VolumeGeometry((2,1,1)),2)
        register_nnunet(r,a,name='test',region='brain',organ='brain',finding='tumor',modality='MRI',preparation='flair',validation_score=.8)
        self.assertFalse(r.candidates('brain','MRI','flair'))
