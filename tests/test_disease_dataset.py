import unittest,tempfile,json
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader
from imaging_core.disease_dataset import DiseaseDataset
from imaging_core.disease_training import DiseaseCNN,run_disease_epoch
from imaging_core.disease import CATALOG
class TestDiseaseDataset(unittest.TestCase):
    def test_epoch_and_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); Image.new('RGB',(16,16)).save(p/'a.png')
            row=dict(patient_id='p1',split='train',path='a.png',anatomy=dict(region='chest',modality='XR'),annotations=dict(pneumonia=True,pneumothorax=False))
            m=p/'data.jsonl'; m.write_text(json.dumps(row))
            ds=DiseaseDataset(m,'train',size=16)
            result=run_disease_epoch(DiseaseCNN(len(CATALOG)),DataLoader(ds),'cpu')
            self.assertEqual(result['known_labels'],2)
            self.assertEqual(sum(result['tp'])+sum(result['fp'])+sum(result['fn'])+sum(result['tn']),2)
            m.write_text(json.dumps(row)+'\n'+json.dumps(dict(row,split='test',path='b.png')))
            with self.assertRaisesRegex(ValueError,'leakage'): DiseaseDataset(m,'train')
