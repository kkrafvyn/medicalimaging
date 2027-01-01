import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from imaging_core.compression import compact_linear_pair
from imaging_core.optimized_adaptive import OptimizedRuntime, tensorrt_predictor
from imaging_core.adaptive import Expert
from imaging_core.runtime import Backend

class TestOptimizedAdaptive(unittest.TestCase):
    def test_compact(self):
        a,b=nn.Linear(3,4),nn.Linear(4,2)
        x=torch.randn(5,3)
        c,d=compact_linear_pair(a,b,[0,2])
        z=a(x).relu(); z[:,[1,3]]=0
        self.assertTrue(torch.allclose(b(z),d(c(x).relu()),atol=1e-6))
        self.assertLess(sum(p.numel() for m in (c,d) for p in m.parameters()),sum(p.numel() for m in (a,b) for p in m.parameters()))
    def test_bridge(self):
        e=Expert('a','3D U-Net','brain','brain','tumor','MRI','raw',lambda x:x,.9,evaluated=True)
        r=OptimizedRuntime(1024)
        e=r.bind(e,[Backend('cpu','cpu',parity_passed=True,latency_ms=1)],{'cpu':nn.Identity},1,torch.from_numpy,lambda x:x.numpy())
        x=np.ones((2,2,2),np.float32)
        self.assertTrue(np.array_equal(e.predictor(x),x))
    @patch('imaging_core.optimized_adaptive.OnnxPredictor')
    def test_trt(self,p):
        tensorrt_predictor('model.onnx')
        p.assert_called_once_with('model.onnx',providers=['TensorrtExecutionProvider'])
