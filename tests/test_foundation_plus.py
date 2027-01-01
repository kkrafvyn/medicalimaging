import unittest
from types import SimpleNamespace
import torch
import numpy as np
from imaging_core.foundation_plus import TokenEncoder, ProjectionHead, ImageTextEncoder, PromptSegmenter, distillation_loss
class Encoder(torch.nn.Module):
    def forward(self,pixel_values): return SimpleNamespace(last_hidden_state=pixel_values)
    def encode_image(self,x): return x
    def encode_text(self,x): return x
class Predictor:
    def set_image(self,x): self.shape=x.shape[:2]
    def predict(self,**kw): return np.stack([np.zeros(self.shape),np.ones(self.shape)]),np.array([.2,.8]),None
class Tests(unittest.TestCase):
    def test_tokens(self):
        x=torch.arange(12.).reshape(1,3,4); y=TokenEncoder(Encoder(),pooling='combined')(x); self.assertEqual(y.shape,(1,8)); self.assertTrue(torch.equal(y[:,4:],x[:,1:].mean(1)))
    def test_head(self):
        h=ProjectionHead(8,3); h(torch.randn(2,8)).sum().backward(); self.assertIsNotNone(h.net[1].weight.grad)
    def test_text(self): self.assertTrue(torch.allclose(ImageTextEncoder(Encoder())(torch.eye(2),torch.eye(2)),torch.eye(2)))
    def test_prompt(self):
        p=PromptSegmenter(Predictor()); x=np.zeros((8,8,3),np.uint8); m,s=p(x,[1,1,5,5]); self.assertTrue(m.all()); self.assertAlmostEqual(s,.8)
        with self.assertRaises(ValueError): p(x,[1,1,9,5])
    def test_distill(self):
        s=torch.randn(2,3,requires_grad=True); t=torch.randn(2,3,requires_grad=True); distillation_loss(s,t).backward(); self.assertIsNotNone(s.grad); self.assertIsNone(t.grad)
