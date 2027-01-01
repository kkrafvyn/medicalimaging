import unittest
import numpy as np
from imaging_core.volume import segment_volume,measure_mask
class VolumeTests(unittest.TestCase):
    def test_batches(self):
        x=np.arange(24).reshape(3,2,4)
        m=segment_volume(x,lambda a:a,window=(0,23),batch_size=2)
        self.assertEqual(m.sum(),12)
    def test_measure(self):
        self.assertAlmostEqual(measure_mask(np.ones((2,3,4)),(2,1,1))['volume_ml'],.048)
    def test_invalid(self):
        with self.assertRaises(ValueError): segment_volume(np.zeros((2,2,2)),lambda a:a+2)
    def test_empty(self):
        self.assertEqual(measure_mask(np.zeros((2,2,2)),(1,1,1))['extent_mm'],[0.,0.,0.])
