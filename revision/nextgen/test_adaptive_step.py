import unittest
from dataclasses import replace
import numpy as np
from adaptive_step import replay,Spec
from replay_v2 import Config,feedback
from clock import ObservationClock

class FakeHead:
    q=[0.,0.]
    def predict(self,f):return np.array([0.,.1])

class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(521);cls.x=rng.normal(size=(64*32,5));cls.y=(cls.x[:,0]+rng.normal(size=len(cls.x))>0).astype(int);cls.c=Config(warmup=12,anytime=True);cls.modes=('sgd','adagrad','rms','momentum','gate')
    def test_causal_raw_and_release(self):
        for config in (self.c,replace(self.c,delay=4,variable=True,missing=.3)):
            clock=feedback(len(self.y),config,71);t=30;xx=self.x.copy();yy=self.y.copy();xx[clock.feature_time>t]+=10000;yy[clock.label_time>t]=1-yy[clock.label_time>t];lt=clock.label_time.copy();lt[lt>t]=np.inf;other=ObservationClock(clock.feature_time,lt)
            for mode in self.modes:
                _,a,_=replay(self.x,self.y,config,Spec(mode),FakeHead(),clock=clock,trace=True);_,b,_=replay(xx,yy,config,Spec(mode),FakeHead(),clock=other,trace=True)
                for u,v in zip(a,b):
                    if u[0]>t:break
                    self.assertEqual(u[:-1],v[:-1]);self.assertTrue(np.all(clock.label_time[list(u[2])]<=u[0]))
                    if u[0]<t:np.testing.assert_array_equal(u[-1],v[-1])
    def test_accounting(self):
        for f in (0.,.001,.025,.125):
            for mode in self.modes:
                c=replace(self.c,fraction=f);r,l,_=replay(self.x,self.y,c,Spec(mode),FakeHead(),trace=True);self.assertEqual(r['charged'],sum(z[3]+z[4] for z in l)+4*c.block*(self.x.shape[1]+1)*len(l));self.assertLessEqual(r['charged'],r['capacity']);self.assertGreaterEqual(min(z[5] for z in l),0)
    def test_missing_all(self):
        for mode in self.modes:
            r,l,rows=replay(self.x,self.y,replace(self.c,missing=1.),Spec(mode),FakeHead(),collect=True,trace=True);self.assertEqual(r['updates'],0);self.assertEqual(rows,[]);self.assertTrue(all(z[1]=='retain' for z in l))
    def test_prefix_fixed_clock(self):
        clock=feedback(len(self.y),replace(self.c,delay=4,variable=True,missing=.3),19);cfg=replace(self.c,delay=4,variable=True,missing=.3);k=48*32;short=ObservationClock(clock.feature_time[:k],clock.label_time[:k])
        for mode in self.modes:
            _,a,_=replay(self.x[:k],self.y[:k],cfg,Spec(mode),FakeHead(),clock=short,trace=True);_,b,_=replay(self.x,self.y,cfg,Spec(mode),FakeHead(),clock=clock,trace=True);self.assertEqual(a,b[:len(a)])
    def test_metrics_recompute(self):
        for mode in self.modes:
            r,l,_=replay(self.x,self.y,self.c,Spec(mode),FakeHead(),trace=True);p=np.concatenate([np.asarray(z[-1])>=0 for z in l]);truth=self.y[(self.c.warmup+1)*32:];self.assertEqual(r['errors'],int(np.sum(p!=truth)));tp=int(np.sum(p&(truth==1)));fp=int(np.sum(p&(truth==0)));fn=int(np.sum(~p&(truth==1)));self.assertEqual(r['f1'],2*tp/max(1,2*tp+fp+fn))
    def test_reward_release(self):
        clock=feedback(len(self.y),self.c,39);_,_,r=replay(self.x,self.y,self.c,Spec(),clock=clock,collect=True)
        self.assertTrue(r)
        for t,release,f,g in r:
            self.assertEqual(release,clock.reward_release(np.arange((t+1)*32,(t+self.c.horizon+1)*32)));self.assertTrue(np.isfinite(f).all());self.assertTrue(np.all(np.abs(g)<=1))
if __name__=='__main__':unittest.main(verbosity=2)
