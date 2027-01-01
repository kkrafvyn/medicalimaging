import unittest
from imaging_core.anatomy import AnatomyLabel, AnatomyRouter
class TestAnatomy(unittest.TestCase):
    def router(self,s): return AnatomyRouter([AnatomyLabel('brain','MRI'),AnatomyLabel('lower_limb','XR')],lambda _:s)
    def test_accept(self): self.assertEqual(self.router([.95,.05]).recognize(None)['region'],'brain')
    def test_uncertain(self): self.assertFalse(self.router([.55,.45]).recognize(None)['accepted'])
    def test_conflict(self): self.assertEqual(self.router([.95,.05]).recognize(None,modality='CT')['reason'],'metadata_conflict')
    def test_invalid(self):
        with self.assertRaises(ValueError): self.router([2,-1]).recognize(None)
    def test_taxonomy(self):
        with self.assertRaises(ValueError): AnatomyLabel('unknown','MRI')
