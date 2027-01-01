import unittest
from types import SimpleNamespace
import torch
from imaging_core.specialist_router import *
class TestRouter(unittest.TestCase):
    def test_fallback_budget(self):
        def fail(x): raise RuntimeError()
        x=torch.ones(2,3)
        e=[EmbeddingExpert('bad',('ct',),.9,1,fail,True),EmbeddingExpert('good',('ct',),.8,1,lambda x:x,True),EmbeddingExpert('unreviewed',('ct',),1,1,lambda x:x),EmbeddingExpert('wrong',('mri',),1,1,lambda x:x,True)]
        r,f,c=route_embeddings(e,'ct',x,2)
        self.assertEqual(list(r),['good']); self.assertEqual(f,[('bad','RuntimeError')]); self.assertEqual(c,2)
    def test_fusion(self):
        m=ImageTextClinicalFusion(4,5,2,3,8)
        x=torch.randn(2,4); t=torch.randn(2,5); p=torch.tensor([True,False]); c=torch.ones(2,2); o=c.bool()
        a=m(x,t,p,c,o); t[1]=float('nan'); b=m(x,t,p,c,o)
        self.assertTrue(torch.allclose(a,b)); b.sum().backward(); self.assertIsNotNone(m.image.weight.grad)
    def test_text_pool(self):
        class Backend(nn.Module):
            def forward(self,input_ids,attention_mask): return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))
        m=MaskedTextEncoder(Backend()); z=m(torch.tensor([[2,4,99]]),torch.tensor([[1,1,0]])); self.assertEqual(z.item(),3)
        with self.assertRaises(ValueError): m(torch.ones(1,2),torch.zeros(1,2))
