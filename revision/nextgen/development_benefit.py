"""Exploratory multi-stream E03. Never independent confirmation."""
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
W=32; H=(1,4,8); DELAYS=(1,2,4); POLICIES=('retain','periodic','incremental','random')
HASHES={'elec.csv':'cdf901433885f29eca6911f70c0eeafb50d90596c879c30c5b99f5a2e8e734ff','weather.csv':'3c38f05bdc5c4cb115f122414c66976e3662c875d96d7199d9e47fc46aff150e','hour.csv':'e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f'}
ARCHIVE_SHA='64153d12a1736d3c343eab3345c95bf601a99b07dbf86edd26c102d3d48aba13'
FEATS=('age','prev','prev_change','served_err','served_err_change','served_logloss','current_prob','current_uncertainty','margin','mean_shift','std_shift','grad_recent','grad_long','grad_alignment','grad_current_projection','gradient_stability','live_weight','recent_live_err','recent_live_logloss','class_centroid_sep')

def verified(path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected: raise ValueError(f'input hash mismatch: {path}')

def load(inputs,archive):
    for k,v in HASHES.items(): verified(inputs/k,v)
    verified(archive,ARCHIVE_SHA)
    bike=pd.read_csv(inputs/'hour.csv').sort_values(['dteday','hr'],kind='stable');cols=['season','mnth','hr','holiday','weekday','workingday','weathersit','temp','atemp','hum','windspeed'];b=bike[cols].copy();b['class']=(bike.cnt>=200).astype(int)
    e=pd.read_csv(inputs/'elec.csv').drop(columns=['nswprice','vicprice']);w=pd.read_csv(inputs/'weather.csv')
    with zipfile.ZipFile(archive) as z:o=pd.read_csv(z.open('occupancy.csv'))
    return {k:prepare(v.iloc[:-1,:-1].to_numpy(float),v.iloc[1:,-1].to_numpy(int),.6) for k,v in [('BikeSharing',b),('Electricity',e),('Weather',w),('Occupancy',o)]}

def prepare(x,y,fraction=1.):
    n=int((len(y)//W)*fraction);x=x[:n*W];y=y[:n*W];assert len(x)==len(y) and set(np.unique(y))<={0,1}
    s=StandardScaler().fit(x[:32*W]);x=np.ascontiguousarray(np.column_stack([np.clip(s.transform(x),-12,12),np.ones(len(x))]));return x,y

def gradient(m,x,y):
    g=x.T@(expit(x@m)-y)/len(y);g[:-1]+=.001*m[:-1];return g

def train(m,x,y,steps):
    m=m.copy()
    for _ in range(steps):m-=.1*gradient(m,x,y)
    return m

def errors(m,x,y):return int(((x@m>=0)!=y).sum())

def features(m,x,y,t,delay,last,served):
    end=(t-delay+1)*W;latest=x[end-W:end];yr=y[end-W:end];recent=x[max(0,end-4*W):end];yl=y[max(0,end-4*W):end];prev=y[max(0,end-8*W):max(0,end-4*W)];cur=x[t*W:(t+1)*W];p=expit(cur@m)
    g=gradient(m,latest,yr);gl=gradient(m,recent,yl);norm=np.linalg.norm
    err=[];ll=[]
    for j in range(max(0,t-delay-7),t-delay+1):
        if j in served:
            truth=y[j*W:(j+1)*W];z=served[j];err.append(float(((z>=0)!=truth).mean()));ll.append(float(np.mean(np.logaddexp(0,z)-truth*z)))
    split=max(1,len(err)//2);re=np.mean(err[-split:]) if err else .5;oe=np.mean(err[:-split]) if len(err)>split else re
    z=recent@m;sep=norm(recent[yl==1].mean(0)-recent[yl==0].mean(0))/np.sqrt(x.shape[1]) if len(np.unique(yl))==2 else 0.
    return np.array([min(t-last,128)/128,yl.mean(),yl.mean()-(prev.mean() if len(prev) else yl.mean()),re,re-oe,np.mean(ll) if ll else np.log(2),p.mean(),np.mean(2*np.minimum(p,1-p)),np.mean(abs(cur@m)),norm(cur.mean(0)-recent.mean(0))/np.sqrt(x.shape[1]),norm(cur.std(0)-recent.std(0))/np.sqrt(x.shape[1]),norm(g),norm(gl),float(g@gl)/(norm(g)*norm(gl)+1e-9),float(gl@cur.mean(0)),norm(g-gl),norm(m),np.mean((z>=0)!=yl),np.mean(np.logaddexp(0,z)-yl*z),sep],dtype=float)

def states(x,y,delay,policy,seed=11):
    n=len(y)//W;rng=np.random.default_rng(seed);m=train(np.zeros(x.shape[1]),x[:32*W],y[:32*W],20);last=31;served={}
    for t in range(32+delay,n-1):
        end=(t-delay+1)*W;f=features(m,x,y,t,delay,last,served);sgd=train(m,x[end-W:end],y[end-W:end],1);full=train(np.zeros_like(m),x[max(0,end-32*W):end],y[max(0,end-32*W):end],20)
        c={'retain':m,'sgd':sgd,'full':full};a='retain'
        if policy=='periodic' and t%8==0:a='full'
        if policy=='incremental' and t%2==0:a='sgd'
        if policy=='random' and t%4==0:a=str(rng.choice(['retain','sgd','full']))
        yield t,f,c,a
        m=c[a];last=t if a!='retain' else last;served[t+1]=x[(t+1)*W:(t+2)*W]@m
        if t-12 in served:del served[t-12]

def collect(x,y,domain,delays=DELAYS):
    n=len(y)//W;rows=[]
    for delay in delays:
        for policy in POLICIES:
            for t,f,c,a in states(x,y,delay,policy):
                for h in H:
                    if t+h>=n:continue
                    xx=x[(t+1)*W:(t+h+1)*W];yy=y[(t+1)*W:(t+h+1)*W];base=errors(c['retain'],xx,yy)
                    for action in ('sgd','full'):rows.append((domain,n,delay,t,t+h+delay,h,policy,action,(base-errors(c[action],xx,yy))/(h*W),*f))
    return pd.DataFrame(rows,columns=['domain','nblocks','delay','t','release','horizon','policy','action','gain',*FEATS])

def selftest(x,y):
    from itertools import islice
    for delay in DELAYS:
        for policy in POLICIES:
            a=list(islice(states(x,y,delay,policy),13));t=a[-1][0];xx=x.copy();yy=y.copy();xx[(t+1)*W:]+=7;yy[(t-delay+1)*W:]=1-yy[(t-delay+1)*W:]
            b=list(islice(states(xx,yy,delay,policy),13))
            for (ta,fa,ca,aa),(tb,fb,cb,ab) in zip(a,b):
                assert ta==tb and aa==ab;np.testing.assert_allclose(fa,fb,rtol=0,atol=1e-13)
                for k in ca:np.testing.assert_allclose(ca[k],cb[k],rtol=0,atol=1e-13)
    return 12

class Hurdle:
    def fit(self,x,y):
        self.classes=np.unique(np.sign(y));self.clf=None
        if len(self.classes)>1:self.clf=HistGradientBoostingClassifier(max_leaf_nodes=7,max_iter=40,l2_regularization=2,random_state=11).fit(x,np.sign(y))
        self.mag={}
        for s in (-1,1):
            z=np.sign(y)==s;self.mag[s]=HistGradientBoostingRegressor(max_leaf_nodes=7,max_iter=40,l2_regularization=2,random_state=11).fit(x[z],abs(y[z])) if z.sum()>=40 else float(np.mean(abs(y[z]))) if z.any() else 0.
        return self
    def predict(self,x):
        p=self.clf.predict_proba(x) if self.clf is not None else np.ones((len(x),1));cls=self.clf.classes_ if self.clf is not None else self.classes;pred=np.zeros(len(x))
        for s in (-1,1):
            if s in cls:
                m=self.mag[s];pred+=s*p[:,list(cls).index(s)]*(m.predict(x) if hasattr(m,'predict') else m)
        return pred

def models(x,y):
    return {'zero':lambda a:np.zeros(len(a)),'mean':lambda a:np.full(len(a),np.mean(y)), 'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x,y).predict,'hgb':HistGradientBoostingRegressor(max_leaf_nodes=7,max_iter=60,l2_regularization=2,random_state=11).fit(x,y).predict,'hurdle':Hurdle().fit(x,y).predict}

def splits(d):
    c1=(d.nblocks*.5).astype(int);c2=(d.nblocks*.65).astype(int);c3=(d.nblocks*.8).astype(int)
    return d[d.release<c1],d[(d.t>=c1)&(d.release<c2)],d[(d.t>=c2)&(d.release<c3)],d[d.t>=c3]

def evaluate(d):
    output=[];trials=[]
    for (delay,h,action),q in d.groupby(['delay','horizon','action']):
        tr,va,ca,te=splits(q)
        for domain in q.domain.unique():
            for a,b in [(tr,va),(va,ca),(ca,te)]:assert a[a.domain==domain].release.max()<b[b.domain==domain].t.min()
        preds=models(tr[list(FEATS)].to_numpy(),tr.gain.to_numpy());costs={}
        for name,p in preds.items():
            v=va.assign(ae=np.abs(va.gain.to_numpy()-p(va[list(FEATS)].to_numpy())));costs[name]=float(v.groupby('domain').ae.mean().mean());trials.append((delay,h,action,name,costs[name]))
        selected=min(costs,key=costs.get)
        for name,p in preds.items():
            res=ca.gain.to_numpy()-p(ca[list(FEATS)].to_numpy());lo=min(float(np.quantile(res,.05)),-1/(h*W));hi=max(float(np.quantile(res,.95)),1/(h*W))
            for domain,z in te.groupby('domain'):
                yy=z.gain.to_numpy();pp=np.clip(p(z[list(FEATS)].to_numpy()),-1,1);lower=pp+lo;upper=pp+hi;positive=lower>0
                output.append(dict(delay=delay,horizon=h,action=action,domain=domain,model=name,selected=int(name==selected),n=len(z),mae=float(np.mean(abs(yy-pp))),zero_mae=float(np.mean(abs(yy))),bias=float(np.mean(pp-yy)),sign_accuracy=float(np.mean(np.sign(yy)==np.sign(pp))),coverage=float(np.mean((yy>=lower)&(yy<=upper))),width=hi-lo,positive_lcb=int(positive.sum()),positive_lcb_harm=int((positive&(yy<0)).sum())))
    return pd.DataFrame(output),pd.DataFrame(trials,columns=['delay','horizon','action','model','validation_equal_domain_mae'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input_dir',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    frames=[];checks=0
    for domain,(x,y) in load(a.input_dir,a.archive).items():
        checks+=selftest(x[:64*W],y[:64*W]);q=collect(x,y,domain);frames.append(q);print(domain,len(q),flush=True)
    d=pd.concat(frames,ignore_index=True);d.to_csv(a.out/'counterfactuals.csv',index=False);r,v=evaluate(d);r.to_csv(a.out/'metrics.csv',index=False);v.to_csv(a.out/'validation.csv',index=False)
    s=r[r.selected==1].copy();s['delta']=s.mae-s.zero_mae;summary={'scope':'historical development prefixes only, not confirmation','counterfactual_rows':len(d),'perturbation_checks':checks,'selected_cells':len(s),'wins':int((s.delta<-1e-12).sum()),'ties':int((abs(s.delta)<=1e-12).sum()),'losses':int((s.delta>1e-12).sum()),'mean_mae':float(s.mae.mean()),'mean_zero_mae':float(s.zero_mae.mean()),'coverage_range':[float(s.coverage.min()),float(s.coverage.max())],'positive_lcb':int(s.positive_lcb.sum()),'positive_lcb_harm':int(s.positive_lcb_harm.sum())};(a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
