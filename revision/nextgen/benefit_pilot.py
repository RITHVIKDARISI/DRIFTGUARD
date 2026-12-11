"""Development-only E03 pilot; not a locked or resource-matched experiment."""
import hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

W=32
H=(1,4,8)
POLICIES=('retain','periodic','incremental','random')
SHA='64153d12a1736d3c343eab3345c95bf601a99b07dbf86edd26c102d3d48aba13'

def fit(m,x,y,steps):
    m=m.copy()
    for _ in range(steps):
        m-=.1*(x.T@(expit(x@m)-y)/len(y)+.001*m)
    return m

def actions(x,y,t,delay,m):
    end=(t-delay+1)*W
    assert end<=t*W
    return {'retain':m.copy(), 'sgd':fit(m,x[end-W:end],y[end-W:end],1),
            'full':fit(np.zeros_like(m),x[max(0,end-32*W):end],y[max(0,end-32*W):end],20)}

def states(x,y,delay,policy,seed=11):
    rng=np.random.default_rng(seed)
    m=fit(np.zeros(x.shape[1]),x[:32*W],y[:32*W],20)
    last=31; served={}; snapshots=[]
    for t in range(32+delay,len(y)//W-1):
        k=t-delay; end=(k+1)*W; block=x[t*W:(t+1)*W]
        p=expit(block@m)
        past=[(served[j]!=y[j*W:(j+1)*W]).mean() for j in range(max(0,k-3),k+1) if j in served]
        recent=y[max(0,end-4*W):end]
        f=np.array([t-last, recent.mean(),np.mean(past) if past else .5,len(past),p.mean(),
                    np.mean(2*np.minimum(p,1-p)), np.linalg.norm(block.mean(axis=0)),np.linalg.norm(m)])
        candidates=actions(x,y,t,delay,m)
        a='retain'
        if policy=='periodic' and t%8==0: a='full'
        if policy=='incremental' and t%2==0: a='sgd'
        if policy=='random' and t%4==0: a=str(rng.choice(['retain','sgd','full']))
        snapshots.append((t,f,candidates,a))
        m=candidates[a]
        if a!='retain': last=t
        served[t+1]=(x[(t+1)*W:(t+2)*W]@m>=0).astype(int)
    return snapshots

def collect(x,y,delay):
    rows=[]; n=len(y)//W
    for policy in POLICIES:
        for t,f,candidates,_ in states(x,y,delay,policy):
            for h in H:
                if t+h>=n: continue
                xx=x[(t+1)*W:(t+h+1)*W]; yy=y[(t+1)*W:(t+h+1)*W]
                e0=int(((xx@candidates['retain']>=0)!=yy).sum())
                for a in ('sgd','full'):
                    e1=int(((xx@candidates[a]>=0)!=yy).sum())
                    rows.append(dict(t=t,delay=delay,release=t+h+delay,horizon=h,policy=policy,action=a,gain=e0-e1,**{f'f{i}':v for i,v in enumerate(f)}))
    return pd.DataFrame(rows)

def diagnose(d,n):
    out=[]; f=[f'f{i}' for i in range(8)]; cut1=int(n*.5);cut2=int(n*.75)
    for (delay,h,a),q in d.groupby(['delay','horizon','action']):
        tr=q[q.release<cut1]; ca=q[(q.t>=cut1)&(q.release<cut2)]; te=q[q.t>=cut2]
        assert tr.release.max()<ca.t.min() and ca.release.max()<te.t.min()
        model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(tr[f],tr.gain)
        cp=model.predict(ca[f]); pred=model.predict(te[f]); y=te.gain.to_numpy()
        # Empirical residual quantiles, not distribution-free under shift.
        lo,hi=np.quantile(ca.gain.to_numpy()-cp,[.05,.95]); low=pred+lo; high=pred+hi
        out.append(dict(delay=delay,horizon=h,action=a,train=len(tr),cal=len(ca),eval=len(te),
            mae=float(np.mean(abs(y-pred))),zero_mae=float(np.mean(abs(y))),
            mean_baseline_mae=float(np.mean(abs(y-tr.gain.mean()))),sign_accuracy=float(np.mean(np.sign(y)==np.sign(pred))),
            coverage=float(np.mean((y>=low)&(y<=high))),interval_width=float(hi-lo),
            positive_lcb=int((low>0).sum()),positive_lcb_harm=int(((low>0)&(y<0)).sum())))
    return pd.DataFrame(out)

def self_test(x,y):
    checks=0
    for delay in (1,2,4):
        for policy in POLICIES:
            a=states(x,y,delay,policy); t=a[12][0]; x2=x.copy();y2=y.copy()
            y2[(t-delay+1)*W:]=1-y2[(t-delay+1)*W:]; x2[(t+1)*W:]+=5
            b=states(x2,y2,delay,policy)
            for left,right in zip(a[:13],b[:13]):
                assert left[0]==right[0] and left[3]==right[3] and np.array_equal(left[1],right[1])
                for action in left[2]: assert np.array_equal(left[2][action],right[2][action])
            checks+=1
    return checks

if __name__=='__main__':
    archive=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(archive) as z: raw=pd.read_csv(z.open('occupancy.csv'))
    x=raw.iloc[:,:-1].to_numpy(float)[:-1]; y=raw.iloc[1:,-1].to_numpy(int)
    n=int(.6*(len(y)//W)); x=x[:n*W]; y=y[:n*W]
    x=StandardScaler().fit(x[:32*W]).transform(x);x=np.ascontiguousarray(np.column_stack([x,np.ones(len(x))]))
    checks=self_test(x,y)
    d=pd.concat([collect(x,y,delay) for delay in (1,2,4)],ignore_index=True)
    r=diagnose(d,n); d.to_csv(out/'counterfactuals.csv',index=False);r.to_csv(out/'metrics.csv',index=False)
    print(json.dumps({'development_blocks':n,'counterfactual_rows':len(d),'perturbation_checks':checks,'metrics_rows':len(r)},indent=2));print(r.to_string(index=False))
