import unittest
import torch
from imaging_core.anatomy import AnatomyLabel
from imaging_core.disease import targets,CATALOG
from imaging_core.disease_training import masked_loss,DiseaseCNN
class DiseaseTests(unittest.TestCase):
    def test_partial(self):
        y,k=targets(AnatomyLabel('chest','XR'),{'pneumonia':True,'pneumothorax':False})
        self.assertEqual(k.sum(),2); self.assertEqual(y.sum(),1)
    def test_conflict(self):
        with self.assertRaises(ValueError): targets(AnatomyLabel('brain','CT'),{'pneumonia':True})
    def test_loss(self):
        x=torch.tensor([[0.,100.]],requires_grad=True)
        loss=masked_loss(x,torch.zeros_like(x),torch.tensor([[True,False]])); loss.backward()
        self.assertEqual(x.grad[0,1].item(),0)
    def test_model(self):
        torch.set_num_threads(1)
        self.assertEqual(DiseaseCNN(len(CATALOG))(torch.zeros(1,3,32,32)).shape,(1,len(CATALOG)))
