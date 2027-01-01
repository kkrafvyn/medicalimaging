import unittest
import torch
from torch import nn
from imaging_core.foundation import FoundationClassifier, preprocess_rgb, HFVisionEncoder
from types import SimpleNamespace
class TestFoundation(unittest.TestCase):
    def test_freeze(self):
        encoder=nn.Sequential(nn.Linear(4,8),nn.Dropout())
        m=FoundationClassifier(encoder,8,3); m.train()
        m(torch.ones(2,4)).sum().backward()
        self.assertFalse(encoder.training); self.assertIsNone(encoder[0].weight.grad)
        self.assertIsNotNone(m.head.weight.grad)
        m.set_frozen(False); m(torch.ones(2,4)).sum().backward()
        self.assertIsNotNone(encoder[0].weight.grad)
    def test_preprocess(self):
        x=preprocess_rgb(torch.ones(2,1,8,8),(16,16),[.5]*3,[.5]*3)
        self.assertEqual(tuple(x.shape),(2,3,16,16)); self.assertTrue((x==1).all())
        with self.assertRaises(ValueError): preprocess_rgb(torch.ones(1,1,2,2)*2,(2,2),[0]*3,[1]*3)
    def test_tokens(self):
        class Mock(nn.Module):
            def forward(self,pixel_values): return SimpleNamespace(last_hidden_state=torch.ones(2,5,8))
        self.assertEqual(tuple(HFVisionEncoder(Mock())(torch.zeros(2,3,8,8)).shape),(2,8))
