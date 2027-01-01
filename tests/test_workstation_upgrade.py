import unittest,tempfile
from pathlib import Path
import torch
from imaging_core.uncertainty import ensemble_prediction
from imaging_core.persistent_api import create_app
class UpgradeTests(unittest.TestCase):
    def test_disagreement(self):
        r=ensemble_prediction([torch.tensor([-10.,5.]),torch.tensor([10.,5.])]); self.assertEqual(r['review_required'].tolist(),[True,False])
    def test_invalid(self):
        with self.assertRaises(ValueError): ensemble_prediction([torch.zeros(1),torch.zeros(2)])
    def test_ui(self):
        with tempfile.TemporaryDirectory() as d:
            app=create_app(Path(d)/'db'); route=next(r for r in app.routes if r.path=='/'); html=route.endpoint(); self.assertIn('Sagittal',html); self.assertIn('/drafts',html)
