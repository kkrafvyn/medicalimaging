import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from api.app import app
from api import research_vision as vision
from training.train_local_vision import split_for, segmentation_metrics


class ResearchVisionTests(unittest.TestCase):
    def tearDown(self):
        vision.load_models.cache_clear()

    def test_features_are_finite_and_deterministic(self):
        image=Image.new('RGB',(80,50),(140,80,50))
        a=vision.anatomy_features(image)
        self.assertEqual(a.shape,(790,))
        np.testing.assert_array_equal(a,vision.anatomy_features(image))
        p=vision.pixel_features(image)
        self.assertEqual(p.shape,(4096,28))
        self.assertTrue(np.isfinite(p).all())

    def test_mask_components_align_with_normalized_image_coordinates(self):
        mask=np.zeros((64,64),bool);mask[16:32,32:48]=True;mask[1,1]=True
        cleaned,boxes=vision.clean_mask(mask)
        self.assertEqual(int(cleaned.sum()),256)
        self.assertEqual(len(boxes),1)
        self.assertEqual(boxes[0]['x'],.5)
        self.assertEqual(boxes[0]['y'],.25)
        self.assertEqual(boxes[0]['width'],.25)
        self.assertEqual(boxes[0]['height'],.25)

    def test_split_assignments_do_not_depend_on_image_order(self):
        groups=['a','b','c','a','d']
        assignments=[split_for(g) for g in groups]
        self.assertEqual(assignments[0],assignments[3])
        self.assertEqual(assignments,list(reversed([split_for(g) for g in reversed(groups)])))

    def test_localization_metric_compares_to_annotation(self):
        mask=np.zeros((1,4,4),bool);mask[0,1:3,1:3]=True
        self.assertAlmostEqual(segmentation_metrics(mask,mask)['mean_dice'],1)
        self.assertLess(segmentation_metrics(mask,np.zeros_like(mask))['mean_dice'],1e-5)

    def test_corrupt_checkpoint_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'artifacts').mkdir()
            (root/'artifacts/bad.npz').write_bytes(b'not a model')
            (root/'artifacts/vision-manifest.json').write_text(json.dumps({
                'clinical_enabled':False,'anatomy':{'file':'bad.npz','sha256':'0'*64,'experimental_enabled':True}}))
            with patch.object(vision,'__file__',str(root/'research_vision.py')):
                vision.load_models.cache_clear()
                self.assertFalse(vision.availability()['experimental_anatomy'])

    def test_blank_image_abstains_before_prediction(self):
        with patch.object(vision,'load_models',return_value=({'version':'test'},{'anatomy':{}})):
            result=vision.analyze(Image.new('RGB',(64,64)))
            self.assertEqual(result['anatomy']['status'],'abstained')
            self.assertFalse(result['clinical_use'])
            self.assertEqual(result['localization']['status'],'not_supported')

    def test_endpoint_requires_authentication_and_explicit_opt_in(self):
        import os
        client=TestClient(app);b=io.BytesIO();Image.new('RGB',(32,32)).save(b,'PNG')
        with patch.dict(os.environ,{'MEDICAL_API_TOKEN':'x'*40}):
            self.assertEqual(client.post('/v1/images/analyze',content=b.getvalue()).status_code,401)
            self.assertEqual(client.post('/v1/images/analyze',content=b.getvalue(),headers={
                'Authorization':'Bearer '+'x'*40,'Content-Type':'image/png'}).status_code,400)

    def test_unsupported_region_never_gets_a_polyp_mask(self):
        pixels=np.tile(np.linspace(0,255,64,dtype=np.uint8),(64,1))
        image=Image.fromarray(pixels).convert('RGB')
        model={'mean':np.zeros(790),'scale':np.ones(790),'w1':np.zeros((790,1)),
               'b1':np.zeros(1),'w2':np.zeros((1,7)),'b2':np.array([0,0,20,0,0,0,0]),
               'centroids':np.zeros((7,790)),'radii':np.full(7,1e6),'thresholds':np.full(7,.8),
               'class_ids':np.array(vision.IMAGE_TYPES)}
        with patch.object(vision,'load_models',return_value=({'version':'test'},{'anatomy':model,'localization':{}})):
            result=vision.analyze(image)
            self.assertEqual(result['anatomy']['image_type'],'CXR')
            self.assertEqual(result['localization']['status'],'not_supported')
            self.assertNotIn('mask_png_base64',result['localization'])

    def test_published_models_reject_noise_when_installed(self):
        bundle=vision.load_models()
        if not bundle or 'anatomy' not in bundle[1]:
            self.skipTest('No published experimental artifact in this checkout yet')
        for size in (32,64,96,192,256):
            for seed in (3,21,42):
                rng=np.random.default_rng(seed)
                with self.subTest(size=size,seed=seed):
                    result=vision.analyze(Image.fromarray(rng.integers(0,256,(size,size,3),dtype=np.uint8)))
                    self.assertEqual(result['anatomy']['status'],'abstained')
                    self.assertNotIn('mask_png_base64',result['localization'])
