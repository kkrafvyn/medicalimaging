import base64
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from api import research_lesions as lesions


class LesionInferenceTests(unittest.TestCase):
    def tearDown(self):
        lesions.manifest.cache_clear();lesions.session.cache_clear()

    def test_corrupt_artifact_disables_new_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'bad.onnx').write_bytes(b'bad')
            (root/'lesion-manifest.json').write_text(json.dumps({'clinical_enabled':False,'models':[{
                'experimental_enabled':True,'file':'bad.onnx','sha256':'0'*64,'input_size':128,'threshold':.5}]}))
            with patch.object(lesions,'ROOT',root):self.assertEqual(lesions.enabled_models(),[])

    def test_no_model_can_implicitly_enable_clinical_use(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'lesion-manifest.json').write_text('{"clinical_enabled":true,"models":[]}')
            with patch.object(lesions,'ROOT',root):self.assertEqual(lesions.enabled_models(),[])

    def test_brain_model_does_not_run_for_head_ct(self):
        with patch.object(lesions,'enabled_models',return_value=[{'image_type':'BrainFLAIR'}]),patch.object(lesions,'session') as runner:
            self.assertIsNone(lesions.localize(Image.new('RGB',(128,128)),'HeadCT'))
            runner.assert_not_called()

    def test_mask_coordinates_and_png_match_the_serving_grid(self):
        entry={'image_type':'BrainFLAIR','file':'brain.onnx','threshold':.5,'model_id':'brain-v2','target':'FLAIR abnormality','limitations':['Research only']}
        logits=np.full((1,1,128,128),-10,dtype=np.float32);logits[0,0,32:64,64:96]=10
        class Session:
            def run(self,_,feed):
                self.last_input=feed['image'];return [logits]
        runner=Session()
        with patch.object(lesions,'enabled_models',return_value=[entry]),patch.object(lesions,'session',return_value=runner),patch.object(lesions,'manifest',return_value={'version':'test'}):
            result=lesions.localize(Image.new('RGB',(400,200)),'BrainFLAIR')
        self.assertEqual(runner.last_input.shape,(1,3,128,128))
        self.assertEqual(result['status'],'candidate');self.assertEqual(result['boxes'][0]['x'],.5)
        self.assertEqual(result['boxes'][0]['y'],.25)
        with Image.open(io.BytesIO(base64.b64decode(result['mask_png_base64']))) as image:self.assertEqual(image.size,(128,128))

    def test_empty_mask_does_not_claim_absence_of_disease(self):
        entry={'image_type':'ChestCT','file':'chest.onnx','threshold':.5,'model_id':'chest-v2','target':'Lung tumour','limitations':[]}
        class Session:
            def run(self,*args):return [np.full((1,1,128,128),-10,dtype=np.float32)]
        with patch.object(lesions,'enabled_models',return_value=[entry]),patch.object(lesions,'session',return_value=Session()),patch.object(lesions,'manifest',return_value={'version':'test'}):
            result=lesions.localize(Image.new('RGB',(128,128)),'ChestCT')
        self.assertEqual(result['status'],'abstained');self.assertIn('does not rule out',result['reason'])
        self.assertNotIn('mask_png_base64',result)


if __name__=='__main__':unittest.main()
