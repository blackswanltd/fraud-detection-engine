import unittest
import numpy as np
from model import generate,train,evaluate,FEATURES

class FraudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=generate(); cls.model,cls.y,cls.scores=train(cls.data)
    def test_reproducibility(self): self.assertTrue(self.data.equals(generate()))
    def test_schema(self): self.assertEqual(list(self.data.columns),FEATURES+['fraud']); self.assertFalse(self.data.isna().any().any())
    def test_holdout(self): self.assertEqual(len(self.y),1500); self.assertTrue(set(self.y)=={0,1})
    def test_probability_bounds(self): self.assertTrue(np.all((self.scores>=0)&(self.scores<=1)))
    def test_confusion_counts(self):
        r=evaluate(self.y,self.scores); self.assertEqual(sum(r[k] for k in ['tn','fp','fn','tp']),len(self.y)); self.assertEqual(r['tp']+r['fn'],sum(self.y))
    def test_threshold_behavior(self): self.assertGreaterEqual(evaluate(self.y,self.scores,.1)['recall'],evaluate(self.y,self.scores,.5)['recall'])
if __name__=='__main__': unittest.main()
