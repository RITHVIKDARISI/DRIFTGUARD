"""Causal logic tests under deterministic artificial CPU and wall clocks.
Timing-sensitive production admissions need separate measured tests.
"""
import unittest
import numpy as np
from transactional_replay import replay,W
from replay_v2 import Config,feedback
class Ticks:
    def __init__(self):self.c=0;self.w=0
    def cpu(self):self.c+=100;return self.c
    def wall(self):self.w+=100;return self.w
class TransactionalTests(unittest.TestCase):
    def test_raw_future_perturbation(self):
        rng=np.random.default_rng(123);x=rng.normal(size=(32*W,4));y=(x[:,0]+x[:,1]>.2).astype(int)
        for method in ('sgd','arf'):
            for mode in ('direct','transaction'):
                for config in (Config(warmup=12),Config(warmup=12,delay=2,variable=True,missing=.3)):
                    with self.subTest(method=method,mode=mode,config=config):
                        cl=feedback(len(y),config,45);cut=19;xx=x.copy();yy=y.copy();xx[cl.feature_time>cut]+=2000;yy[cl.label_time>cut]=1-yy[cl.label_time>cut];a=Ticks();b=Ticks()
                        _,ra,_=replay(x,y,method,mode,500000,clock=cl,cpu=a.cpu,wall=a.wall,profile={'mandatory_per_block_ns':10000,'closing_ns':10000,'update_ns':10000});_,rb,_=replay(xx,yy,method,mode,500000,clock=cl,cpu=b.cpu,wall=b.wall,profile={'mandatory_per_block_ns':10000,'closing_ns':10000,'update_ns':10000});self.assertEqual([r for r in ra if r['t']<cut],[r for r in rb if r['t']<cut]);self.assertTrue(all(j//W<=r['t'] and cl.label_time[j]<=r['t'] for r in ra for j in r['committed']))
    def test_all_missing(self):
        rng=np.random.default_rng(222);x=rng.normal(size=(20*W,3));y=rng.integers(0,2,len(x));cl=feedback(len(y),Config(warmup=12,missing=1),11)
        for method in ('sgd','arf'):
            q=Ticks();r,steps,events=replay(x,y,method,'transaction',500000,clock=cl,cpu=q.cpu,wall=q.wall);self.assertEqual(r['committed_updates'],0);self.assertTrue(all(s['outcome']=='no_labels' for s in steps));self.assertEqual(r['records'],7*W)
    def test_reserve_denial(self):
        rng=np.random.default_rng(33);x=rng.normal(size=(20*W,3));y=rng.integers(0,2,len(x));q=Ticks();r,steps,events=replay(x,y,'sgd','transaction',100000, cpu=q.cpu,wall=q.wall,profile={'mandatory_per_block_ns':10000000,'closing_ns':30000000,'update_ns':100000});self.assertEqual(r['committed_updates'],0);self.assertEqual(r['denied_updates'],7);self.assertTrue(all(s['model_version']==0 for s in steps))
if __name__=='__main__':unittest.main()
