import unittest
import numpy as np
import torch
from imaging_core.native3d import UNet3D, sliding_window, VolumePredictor
class NativeTests(unittest.TestCase):
    def test_overlap(self):
        x=np.random.default_rng(2).random((7,9,11)).astype('float32'); np.testing.assert_allclose(sliding_window(x,lambda p:p,(4,6,8)),x,atol=1e-6)
    def test_padding(self):
        x=np.ones((2,3,4)); np.testing.assert_allclose(sliding_window(x,lambda p:p,(4,4,4)),x)
    def test_invalid(self):
        with self.assertRaises(ValueError): sliding_window(np.ones((4,4,4)),lambda p:p*2,(4,4,4))
    def test_network(self):
        m=UNet3D(width=2); x=torch.randn(1,1,5,7,9); y=m(x); self.assertEqual(y.shape,x.shape); y.mean().backward()
    def test_adapter(self):
        m=torch.nn.Conv3d(1,1,1); torch.nn.init.zeros_(m.weight); torch.nn.init.zeros_(m.bias); np.testing.assert_allclose(VolumePredictor(m,(4,4,4))(np.ones((5,5,5))),.5)
