import unittest
import torch
from imaging_core.enhanced import EnhancedClassifier, AttentionUNet2D, masked_focal_loss
class EnhancedTests(unittest.TestCase):
    def test_classifier(self):
        m=EnhancedClassifier(5,width=4); y=m(torch.randn(2,3,17,19)); self.assertEqual(tuple(y.shape),(2,5)); y.sum().backward(); self.assertTrue(all(p.grad is not None for p in m.parameters()))
    def test_segmenter(self):
        m=AttentionUNet2D(width=4); y=m(torch.randn(2,1,17,19)); self.assertEqual(tuple(y.shape),(2,1,17,19)); y.mean().backward(); self.assertTrue(all(p.grad is not None for p in m.parameters()))
    def test_unknown(self):
        x=torch.tensor([[0.,100.]],requires_grad=True); loss=masked_focal_loss(x,torch.tensor([[1.,float('nan')]]),torch.tensor([[True,False]])); loss.backward(); self.assertEqual(x.grad[0,1].item(),0); self.assertTrue(torch.isfinite(loss))
