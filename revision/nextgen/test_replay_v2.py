import unittest
from dataclasses import replace
import numpy as np
from replay_v2 import Config,feedback,replay,fit_heads,MASKS,FEATURES,Bucket
from clock import ObservationClock
class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(91);cls.x=rng.normal(size=(64*32,4));cls.y=(cls.x[:,0]+rng.normal(size=len(cls.x))>0).astype(int);cls.c=Config(warmup=12)
        tr=replay(cls.x,cls.y,cls.c,'frozen',11,collect=True,base='periodic')[2];ca=replay(cls.x,cls.y,cls.c,'frozen',12,collect=True,base='sgd')[2]
        cls.head=fit_heads(tr,ca)
    def test_causal_all_modes(self):
        c=replace(self.c,variable=True,delay=4,missing=.2,anytime=True);clock=feedback(len(self.y),c,111);t=25
        xx=self.x.copy();yy=self.y.copy();xx[clock.feature_time>t]+=10;yy[clock.label_time>t]=1-yy[clock.label_time>t]
        for mode in ('frozen','periodic','sgd','random','loss','ddm','cusum','point','lcb','fallback','no_cost','no_fallback','fixed_margin','live','frozen_state','no_explanation','no_history'):
            _,a,_=replay(self.x,self.y,c,mode,11,self.head,clock=clock,trace=True);_,b,_=replay(xx,yy,c,mode,11,self.head,clock=clock,trace=True)
            for u,v in zip(a,b):
                if u[0]>t:break
                self.assertEqual(u[:-1],v[:-1],mode)
                if u[0]<t:np.testing.assert_allclose(u[-1],v[-1],rtol=0,atol=1e-12,err_msg=mode)
    def test_clock_and_versions(self):
        c=replace(self.c,delay=4,variable=True,missing=.5);clock=feedback(len(self.y),c,54);r,a,_=replay(self.x,self.y,c,'sgd',4,clock=clock,trace=True)
        self.assertLessEqual(r['charged'],r['capacity']);self.assertEqual(r['errors'],r['fp']+r['fn']);self.assertEqual(r['records'],sum(r[k] for k in ('tp','fp','fn','tn')))
        for t,attempt,action,ver,ids,*_ in a:self.assertTrue(np.all(clock.label_time[list(ids)]<=t))
        for u,v in zip(a,a[1:]):self.assertEqual(v[3],u[3]+int(v[2]!='retain'))
    def test_zero_budget_and_missing(self):
        c=replace(self.c,missing=1.,fraction=0.,anytime=True);r,a,z=replay(self.x,self.y,c,'fallback',2,self.head,trace=True)
        self.assertEqual(r['charged'],r['capacity']);self.assertEqual(r['sgd']+r['full'],0);self.assertEqual(r['scored_arrived'],0)
        self.assertEqual(len(replay(self.x,self.y,c,'frozen',2,collect=True)[2]),0)
    def test_anytime_prefix_extension(self):
        c=replace(self.c,anytime=True);n=48*c.block;_,a,_=replay(self.x[:n],self.y[:n],c,'periodic',1,trace=True);_,b,_=replay(self.x,self.y,c,'periodic',1,trace=True)
        # Remaining total cap is a bookkeeping field; admission is based on tokens.
        for u,v in zip(a,b):self.assertEqual(u[:6]+u[7:],v[:6]+v[7:])
    def test_seed_determinism(self):
        _,a,_=replay(self.x,self.y,self.c,'random',7,trace=True);_,b,_=replay(self.x,self.y,self.c,'random',7,trace=True);self.assertEqual(a,b)
    def test_single_class_nonlinear(self):
        c=replace(self.c,nonlinear=True);r,_,_=replay(self.x,np.zeros(len(self.y),int),c,'sgd');self.assertEqual(r['tp']+r['fn'],0);self.assertTrue(np.isfinite(r['f1']))
    def test_bucket(self):
        b=Bucket(2,5);self.assertFalse(b.take(1));b.tick();self.assertFalse(b.take(3));self.assertTrue(b.take(2));b.tick();b.tick();b.tick();self.assertEqual(b.tokens,5);self.assertTrue(b.take(5));self.assertEqual(b.total,7)
if __name__=='__main__':unittest.main(verbosity=2)
