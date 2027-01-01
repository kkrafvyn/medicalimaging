import unittest,tempfile,hashlib
from pathlib import Path
import torch
from torch import nn
from imaging_core.specialist_embeddings import *
class TestSpecialists(unittest.TestCase):
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'weights'; p.write_bytes(b'test')
            self.assertEqual(verify_checkpoint(p,hashlib.sha256(b'test').hexdigest()),p)
            with self.assertRaises(ValueError): verify_checkpoint(p,'0'*64)
    def test_frozen(self):
        b=nn.Linear(4,8); m=SpecialistEmbedding(b,8,6); m.train(); m(torch.randn(2,4)).sum().backward()
        self.assertFalse(b.training); self.assertIsNone(b.weight.grad); self.assertIsNotNone(m.project[1].weight.grad)
    def test_fusion(self):
        m=SpecialistClinicalFusion({'a':6,'b':4},3,2,width=16)
        c=torch.randn(2,3); o=torch.ones_like(c,dtype=torch.bool)
        y=m({'a':torch.randn(2,6),'b':torch.randn(2,4)},c,o); self.assertEqual(y.shape,(2,2)); y.sum().backward()
        self.assertEqual(m({'b':torch.randn(2,4)},c,o).shape,(2,2))
        with self.assertRaises(ValueError): m({},c,o)
