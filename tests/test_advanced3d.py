import unittest
import numpy as np
import torch
from imaging_core.advanced3d import VNetStyle,lesion_loss,train_step,surface,choose_dimension,memory_aware_predict
class Advanced(unittest.TestCase):
    def test_training(self):
        m=VNetStyle(width=2); x=torch.randn(1,1,8,8,8); y=torch.zeros_like(x); y[:,:,3:5,3:5,3:5]=1; opt=torch.optim.Adam(m.parameters()); self.assertTrue(np.isfinite(train_step(m,opt,x,y))); self.assertEqual(m(x).shape,y.shape)
    def test_loss(self):
        y=torch.ones(1,1,4,4,4); self.assertLess(lesion_loss(y*5,y),lesion_loss(y*-5,y))
    def test_surface(self):
        v,f=surface(np.ones((2,2,2)),(2,1,1)); self.assertGreater(len(f),0); self.assertAlmostEqual(np.ptp(v[:,0]),4)
    def test_route(self):
        self.assertEqual(choose_dimension((32,64,64),(1,1,1),['3d','2d']),'3d'); self.assertEqual(choose_dimension((32,64,64),(5,1,1),['3d','2d']),'2d')
    def test_inference(self):
        p=memory_aware_predict(np.zeros((8,8,8)),VNetStyle(width=2),patch=(8,8,8)); self.assertEqual(p.shape,(8,8,8))
