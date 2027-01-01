import unittest
from types import SimpleNamespace
import numpy as np
import torch
from imaging_core.backend_adapters import OnnxPredictor, ByteCache, model_bytes
class Session:
    def get_inputs(self): return [SimpleNamespace(name='x',type='tensor(float)',shape=[1,2])]
    def get_outputs(self): return [SimpleNamespace(name='y')]
    def run(self,names,feed): return [feed['x']*2]
class Tests(unittest.TestCase):
    def test_onnx_protocol(self):
        p=OnnxPredictor(session=Session()); torch.testing.assert_close(p(torch.ones(1,2)),torch.full((1,2),2.))
        with self.assertRaises(ValueError): p(torch.ones(2,2))
    def test_cache(self):
        load=lambda:torch.nn.Linear(2,2)
        size=model_bytes(load()); c=ByteCache(size)
        c.run('a',load,lambda m:m(torch.ones(1,2)),size)
        c.run('b',load,lambda m:m(torch.ones(1,2)),size)
        self.assertEqual(list(c.entries),['b']); self.assertEqual(c.used,size)
    def test_oversize(self):
        c=ByteCache(4)
        with self.assertRaises(MemoryError): c.run('a',lambda:torch.nn.Linear(2,2),lambda m:m,4)
        self.assertEqual(c.used,0)
