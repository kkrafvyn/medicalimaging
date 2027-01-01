import unittest
import torch
from torch import nn
from imaging_core.optimization import quantize_linear_cpu, benchmark, parity, batched_inference

class OptimizationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1); self.model=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,3)).eval(); self.x=torch.randn(11,8)
    def test_batch(self):
        self.assertTrue(torch.allclose(batched_inference(self.model,self.x,3),self.model(self.x),atol=1e-6))
    def test_quantization(self):
        q=quantize_linear_cpu(self.model); self.assertTrue(parity(self.model,q,[self.x],atol=.05,rtol=.05)['passed']); self.assertIsInstance(self.model[0],nn.Linear)
    def test_benchmark(self):
        self.assertEqual(benchmark(self.model,self.x,0,3)['samples'],3)
    def test_parity_failure(self):
        self.assertFalse(parity(nn.Identity(),nn.ReLU(),[-torch.ones(2)])['passed'])
        with self.assertRaises(ValueError): parity(self.model,self.model,[])
