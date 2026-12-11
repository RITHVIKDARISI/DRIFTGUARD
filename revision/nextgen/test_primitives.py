import unittest
import numpy as np
from budget import WorkBudget
from clock import ObservationClock

class BudgetTests(unittest.TestCase):
    def test_reserved_serving(self):
        b=WorkBudget(10);self.assertTrue(b.reserve('serve',4));self.assertFalse(b.reserve('fit',7));self.assertTrue(b.reserve('fit',6));b.settle('fit',5);b.settle('serve',4);self.assertEqual(b.audit(),9)
    def test_failed_charge(self):
        b=WorkBudget(8);b.reserve('fit',8);b.charge_failed_bound('fit');self.assertEqual(b.audit(),8);self.assertFalse(b.reserve('retry',1))
    def test_overrun_fails_closed(self):
        b=WorkBudget(8);b.reserve('fit',4)
        with self.assertRaises(ValueError): b.settle('fit',5)
        self.assertEqual(b.remaining,4);b.charge_failed_bound('fit');self.assertEqual(b.audit(),4)
    def test_zero_and_bad(self):
        b=WorkBudget(0);self.assertTrue(b.reserve('keep',0));b.settle('keep',0);self.assertEqual(b.audit(),0)
        with self.assertRaises(ValueError): b.reserve('negative',-1)
        with self.assertRaises(ValueError): WorkBudget(-1)
    def test_randomized_ledger(self):
        rng=np.random.default_rng(22)
        for _ in range(100):
            b=WorkBudget(50)
            for i in range(50):
                cost=int(rng.integers(0,20))
                if b.reserve(i,cost): b.settle(i,int(rng.integers(0,cost+1)),failed=bool(i%2))
                self.assertGreaterEqual(b.remaining,0)
            self.assertLessEqual(b.audit(),50)

class ClockTests(unittest.TestCase):
    def setUp(self): self.c=ObservationClock(np.arange(5),np.array([1,4,2,np.inf,7]))
    def test_variable_release(self):
        np.testing.assert_array_equal(self.c.arrived(2),[0,2]);np.testing.assert_array_equal(self.c.arrived(4),[0,1,2]);np.testing.assert_array_equal(self.c.arrived(10),[0,1,2,4])
    def test_observation(self): np.testing.assert_array_equal(self.c.observed(2),[0,1,2])
    def test_reward_release(self):
        self.assertEqual(self.c.reward_release([0,1,2]),4);self.assertEqual(self.c.reward_release([0,3]),np.inf)
        with self.assertRaises(ValueError): self.c.reward_release([-1])
    def test_future_label_and_feature_perturbation(self):
        x=np.arange(5).reshape(5,1);y=np.arange(5);old=self.c.training_view(x,y,2);x[[1,3,4]]=999;y[[1,3,4]]=999
        for a,b in zip(old,self.c.training_view(x,y,2)): np.testing.assert_array_equal(a,b)
    def test_invalid_clock(self):
        with self.assertRaises(ValueError): ObservationClock([1],[0])
        with self.assertRaises(ValueError): ObservationClock([1],[np.nan])
        with self.assertRaises(ValueError): ObservationClock([1,2],[3])

if __name__=='__main__': unittest.main(verbosity=2)
