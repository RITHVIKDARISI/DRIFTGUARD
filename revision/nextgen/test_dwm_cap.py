import unittest
import numpy as np
from dataclasses import replace
from dwm_cap import replay,Policy
from replay_v2 import Config,feedback
from clock import ObservationClock
class Tests(unittest.TestCase):
    def test_variable_missing(self):
        rng=np.random.default_rng(45);x=rng.normal(size=(96*32,5));y=(x[:,0]+rng.normal(size=len(x))>0).astype(int);c=Config(warmup=12,anytime=True,variable=True,missing=.3,delay=4);cl=feedback(len(y),c,30);p=Policy(period=4);r,a=replay(x,y,c,p,clock=cl,trace=True);t=30;xx=x.copy();yy=y.copy();xx[cl.feature_time>t]+=10;yy[cl.label_time>t]=1-yy[cl.label_time>t];lt=cl.label_time.copy();lt[lt>t]=np.inf;cl2=ObservationClock(cl.feature_time,lt);s,b=replay(xx,yy,c,p,clock=cl2,trace=True)
        for u,v in zip(a,b):
            if u[0]>=t:break
            self.assertEqual(u,v);self.assertTrue(np.all(cl.label_time[list(u[1])]<=u[0]))
        self.assertLessEqual(r['charged'],r['capacity']);self.assertLessEqual(s['charged'],s['capacity'])
    def test_pool_bound(self):
        rng=np.random.default_rng(45);x=rng.normal(size=(96*32,5));y=(x[:,0]+rng.normal(size=len(x))>0).astype(int);c=Config(warmup=12,anytime=True);r,a=replay(x,y,c,Policy(period=1,max_experts=2),trace=True);self.assertTrue(all(len(z[2])<=2 for z in a));self.assertEqual(sum(z[4] for z in a),r['adapt_charge']);self.assertEqual(r['charged'],r['adapt_charge']+r['conservative_serving_charge'])
if __name__=='__main__':unittest.main(verbosity=2)
