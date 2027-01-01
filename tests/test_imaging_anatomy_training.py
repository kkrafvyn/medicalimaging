import unittest,tempfile
from pathlib import Path
import torch
from PIL import Image
from imaging_core.anatomy import AnatomyLabel
from imaging_core.anatomy_training import AnatomyDataset,AnatomyCNN,run_epoch
class TrainingTests(unittest.TestCase):
    def test_train(self):
        torch.set_num_threads(1)
        model=AnatomyCNN(2); opt=torch.optim.Adam(model.parameters())
        result=run_epoch(model,[(torch.rand(2,3,32,32),torch.tensor([0,1]))],'cpu',opt)
        self.assertEqual(result['samples'],2)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); Image.new('RGB',(20,20)).save(p/'a.png'); m=p/'m.csv'
            header='path,patient_id,split,region,modality,sequence\n'
            m.write_text(header+'a.png,p1,train,brain,MRI,FLAIR\n')
            labels=[AnatomyLabel('brain','MRI','FLAIR')]
            self.assertEqual(AnatomyDataset(m,'train',labels)[0][0].shape,(3,224,224))
            m.write_text(header+'a.png,p1,train,brain,MRI,FLAIR\nb.png,p1,test,brain,MRI,FLAIR\n')
            with self.assertRaisesRegex(ValueError,'Patient leakage'): AnatomyDataset(m,'train',labels)
