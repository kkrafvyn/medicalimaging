import unittest
import torch
from imaging_core.compression import structured_candidate, distillation_loss
from imaging_core.scheduling import Job, execute

class TestCompression(unittest.TestCase):
    def test_prune(self):
        m=torch.nn.Linear(4,4,bias=False); m.weight.data.fill_(1)
        c=structured_candidate(m,.5)
        self.assertEqual(int((c.weight==0).sum()),8)
        self.assertEqual(int((m.weight==0).sum()),0)
    def test_distill(self):
        s=torch.randn(2,3,requires_grad=True); t=torch.randn(2,3,requires_grad=True)
        loss=distillation_loss(s,t,torch.zeros_like(s),torch.ones_like(s,dtype=torch.bool)); loss.backward()
        self.assertTrue(torch.isfinite(s.grad).all()); self.assertIsNone(t.grad)
    def test_schedule(self):
        def fail(): raise RuntimeError()
        r,f=execute([Job('a',4,lambda:1),Job('b',4,fail),Job('c',8,lambda:3)],8)
        self.assertEqual(r,{'a':1,'c':3}); self.assertEqual(f,{'b':'RuntimeError'})
        with self.assertRaises(ValueError): execute([Job('x',9,lambda:0)],8)
