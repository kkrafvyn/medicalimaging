import unittest
from scripts.publish_lesions import candidate_settings


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.current={'model_id':'polyp-live','file':'polyp-live.onnx','sha256':'a'*64,
            'image_type':'ColorectalEndoscopy','experimental_enabled':True,
            'evaluation':{'metrics':{'positive_mean_dice':.623}}}

    def test_weaker_refinement_keeps_live_weights_and_identity_separate(self):
        candidate={'experimental_enabled':True,'sha256':'b'*64,'test':{'positive_mean_dice':.60}}
        enabled,identity,filename=candidate_settings('polyp',candidate,[self.current],.548)
        self.assertFalse(enabled);self.assertNotEqual(identity,self.current['model_id'])
        self.assertNotEqual(filename,self.current['file']);self.assertTrue(self.current['experimental_enabled'])

    def test_identical_weights_can_be_republished_without_disabling_the_model(self):
        candidate={'experimental_enabled':True,'sha256':'a'*64,'test':{'positive_mean_dice':.623}}
        self.assertEqual(candidate_settings('polyp',candidate,[self.current],.548),(True,'polyp-live','polyp-live.onnx'))

    def test_better_candidate_is_eligible_but_has_a_distinct_artifact(self):
        candidate={'experimental_enabled':True,'sha256':'c'*64,'test':{'positive_mean_dice':.67}}
        enabled,identity,filename=candidate_settings('polyp',candidate,[self.current],.548)
        self.assertTrue(enabled);self.assertNotEqual(filename,self.current['file'])

    def test_regional_masks_need_automatic_router_evaluation(self):
        candidate={'experimental_enabled':True,'sha256':'d'*64,'test':{'positive_mean_dice':.7}}
        self.assertFalse(candidate_settings('brain',candidate,[])[0])


if __name__=='__main__':unittest.main()
