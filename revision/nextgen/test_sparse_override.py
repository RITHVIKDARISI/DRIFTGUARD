import unittest
from dataclasses import replace
import numpy as np
from sparse_override import replay,Spec,Head
from replay_v2 import Config,feedback
class Always:
    q=0.
    def predict(self,f):return 1.
class Never:
    q=0.
    def predict(self,f):return -1.
class SparseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g=np.random.default_rng(177);cls.x=g.normal(size=(96*32,5));cls.y=(cls.x[:,0]+g.normal(size=len(cls.x))>0).astype(int);cls.c=Config(warmup=12,anytime=True)
    def test_exact_bypass(self):
        a,l,_=replay(self.x,self.y,self.c,Spec(interval=1),'sgd',trace=True);b,m,_=replay(self.x,self.y,self.c,Spec(interval=1),'sparse',Never(),trace=True)
        self.assertEqual(a['errors'],b['errors']);self.assertEqual(a['sgds'],b['sgds']);self.assertEqual(b['fulls'],0);self.assertGreater(b['monitor_charge'],0)
        for u,v in zip(l,m):self.assertEqual(u[0:3],v[0:3]);np.testing.assert_array_equal(u[-1],v[-1])
    def test_causal(self):
        for cfg in [self.c,replace(self.c,delay=4,variable=True,missing=.3)]:
            clock=feedback(len(self.y),cfg,123);t=48;xx=self.x.copy();yy=self.y.copy();xx[clock.feature_time>t]+=10;yy[clock.label_time>t]=1-yy[clock.label_time>t]
            for mode,h in [('sgd',None),('sparse',Always()),('sparse',Never())]:
                _,a,_=replay(self.x,self.y,cfg,Spec(interval=2),mode,h,clock=clock,trace=True);_,b,_=replay(xx,yy,cfg,Spec(interval=2),mode,h,clock=clock,trace=True)
                for u,v in zip(a,b):
                    if u[0]>t:break
                    self.assertEqual(u[:-1],v[:-1]);self.assertTrue(np.all(clock.label_time[list(u[2])]<=u[0]))
                    if u[0]<t:np.testing.assert_array_equal(u[-1],v[-1])
    def test_prefix(self):
        for mode,h in [('sgd',None),('sparse',Always())]:
            _,a,_=replay(self.x[:64*32],self.y[:64*32],self.c,Spec(interval=1),mode,h,trace=True);_,b,_=replay(self.x,self.y,self.c,Spec(interval=1),mode,h,trace=True);self.assertEqual(a,b[:len(a)])
    def test_accounting(self):
        for f in (0.,.001,.025,.125,1.):
            c=replace(self.c,fraction=f);r,l,_=replay(self.x,self.y,c,Spec(interval=1),'sparse',Always(),trace=True);self.assertLessEqual(r['charged'],r['capacity']);self.assertEqual(r['monitor_charge'],sum(z[3] for z in l));self.assertEqual(r['adapt_charge'],sum(z[4] for z in l));self.assertEqual(r['charged'],r['monitor_charge']+r['adapt_charge']+4*c.block*(self.x.shape[1]+1)*len(l));self.assertEqual(r['fulls']+r['sgds'],sum(z[1]!='retain' for z in l))
    def test_missing(self):
        c=replace(self.c,missing=1.);r,_,t=replay(self.x,self.y,c,Spec(interval=1),'sparse',Always(),collect=True);self.assertEqual(r['fulls']+r['sgds'],0);self.assertEqual(len(t),0)
    def test_rewards(self):
        c=replace(self.c,variable=True,delay=4);clock=feedback(len(self.y),c,44);_,_,rows=replay(self.x,self.y,c,Spec(interval=1),'sgd',clock=clock,collect=True);self.assertGreater(len(rows),0)
        for t,f,g,release in rows:self.assertEqual(release,clock.reward_release(np.arange((t+1)*c.block,(t+c.horizon+1)*c.block)));self.assertTrue(-1<=g<=1)
if __name__=='__main__':unittest.main(verbosity=2)
