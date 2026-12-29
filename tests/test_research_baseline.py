import unittest
import numpy as np
from training.train_benchmark import loss_and_gradients, softmax, metrics


class BaselineTests(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        rng=np.random.default_rng(3)
        weights={'w1':rng.normal(size=(3,4)), 'b1':np.ones(4)*2,
                 'w2':rng.normal(size=(4,2)), 'b2':np.zeros(2)}
        x=rng.normal(size=(5,3));y=np.array([0,1,0,1,1]);cw=np.array([1.,1.])
        _,gradient=loss_and_gradients(x,y,weights,cw)
        epsilon=1e-6
        for key,index in [('w1',(1,2)),('w2',(0,1)),('b1',(0,)),('b2',(1,))]:
            original=weights[key][index]
            weights[key][index]=original+epsilon;plus=loss_and_gradients(x,y,weights,cw)[0]
            weights[key][index]=original-epsilon;minus=loss_and_gradients(x,y,weights,cw)[0]
            weights[key][index]=original
            self.assertAlmostEqual((plus-minus)/(2*epsilon),gradient[key][index],places=5)

    def test_extreme_logits_remain_finite(self):
        values=softmax(np.array([[10000.,9999.],[-10000.,-9999.]]))
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(values.sum(axis=1),1)

    def test_metrics_preserve_class_direction(self):
        result=metrics(np.array([0,0,1,1]),np.array([.1,.8,.9,.3]),.5)
        self.assertEqual(result['confusion_matrix'],[[1,1],[1,1]])
        self.assertEqual(result['balanced_accuracy'],.5)
