import unittest
from measured_transaction import MeasuredBudget
class Clock:
    def __init__(self):self.c=0;self.w=0
    def cpu(self):return self.c
    def wall(self):return self.w
    def tick(self,c,w=None):self.c+=c;self.w+=c if w is None else w
class Tests(unittest.TestCase):
    def setup(self,capacity=100):
        q=Clock();return q,MeasuredBudget(capacity,q.cpu,q.wall)
    def test_committed_clone(self):
        q,b=self.setup();m=[0]
        def fit(z):q.tick(12);z[0]=1
        n,e=b.transact('a',m,20,fit);self.assertEqual(n,[1]);self.assertEqual(m,[0]);self.assertEqual(e.actual_cpu_ns,12);self.assertEqual(e.outcome,'committed')
    def test_rejected_does_not_run(self):
        q,b=self.setup();called=[];n,e=b.perform('a','adapt',101,lambda:called.append(1));self.assertFalse(called);self.assertEqual(e.outcome,'denied_budget')
    def test_failed_mutation_preserves_incumbent(self):
        q,b=self.setup();m=[0]
        def fit(z):q.tick(7);z[0]=9;raise RuntimeError('failure')
        n,e=b.transact('a',m,10,fit);self.assertIs(n,m);self.assertEqual(m,[0]);self.assertEqual(e.actual_cpu_ns,7);self.assertEqual(e.outcome,'failed')
    def test_late_charged(self):
        q,b=self.setup();m=[0]
        def fit(z):q.tick(8,25);z[0]=9
        n,e=b.transact('a',m,10,fit,deadline_ns=20);self.assertIs(n,m);self.assertEqual(e.actual_cpu_ns,8);self.assertEqual(e.outcome,'late')
    def test_estimate_overrun_not_clipped(self):
        q,b=self.setup();m=[0]
        def fit(z):q.tick(25);z[0]=9
        n,e=b.transact('a',m,10,fit);self.assertIs(n,m);self.assertEqual(e.actual_cpu_ns,25);self.assertEqual(e.estimate_overrun_ns,15);self.assertEqual(e.outcome,'overrun')
    def test_mandatory_overrun_preserved(self):
        q,b=self.setup(10)
        def work():q.tick(14);return 1
        v,e=b.perform('serve','inference',7,work,mandatory=True);self.assertEqual(v,1);self.assertEqual(e.overshoot_ns,4);self.assertEqual(b.close()['observed_overrun_ns'],4)
    def test_deadline_denial(self):
        q,b=self.setup();q.tick(5);r,e=b.perform('a','fit',20,lambda:1,deadline_ns=4);self.assertEqual(e.outcome,'denied_deadline')
    def test_residual_reconciled(self):
        q,b=self.setup(100);q.tick(3);b.perform('x','setup',20,lambda:q.tick(10));q.tick(4);r=b.close();self.assertEqual(r['unattributed_cpu_ns'],7);self.assertEqual(r['measured_total_cpu_ns'],17);self.assertEqual(r['remaining_ns'],83)
    def test_invalid_reuse(self):
        q,b=self.setup();b.perform('x','setup',0,lambda:None)
        with self.assertRaises(ValueError):b.perform('x','setup',0,lambda:None)
        b.close()
        with self.assertRaises(ValueError):b.perform('y','setup',0,lambda:None)
if __name__=='__main__':unittest.main()
