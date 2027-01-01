import unittest
import torch
from imaging_core.runtime import Backend, ModelRuntime, select_backend

class RuntimeTests(unittest.TestCase):
    def test_selection(self):
        a=Backend('a','cpu','fp32',True,5)
        b=Backend('b','cpu','fp32',False,1)
        self.assertEqual(select_backend([a,b]),a)
        with self.assertRaises(RuntimeError): select_backend([b])
    def test_cache(self):
        r=ModelRuntime(1); calls=[]
        def load():
            calls.append(1); return torch.nn.Identity()
        b=Backend('cpu','cpu','fp32',True,1)
        x=torch.ones(2,3)
        self.assertTrue(torch.equal(r.infer('a',load,x,b),x))
        r.infer('a',load,x,b); self.assertEqual(len(calls),1)
        r.infer('b',load,x,b); self.assertEqual(r.cached_keys(),('b',))
        r.clear(); self.assertEqual(r.cached_keys(),())
    def test_bf16(self):
        r=ModelRuntime(); b=Backend('mixed','cpu','bf16',True,1)
        y=r.infer('linear',lambda:torch.nn.Linear(3,2),torch.ones(1,3),b)
        self.assertEqual(y.shape,(1,2)); self.assertTrue(torch.isfinite(y).all())
    def test_reject(self):
        r=ModelRuntime()
        with self.assertRaises(ValueError): r.infer('a',torch.nn.Identity,torch.ones(1),Backend('a','cpu'))
