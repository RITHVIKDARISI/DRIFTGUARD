"""Exploratory follow-up to the failed E03 ridge pilot, never confirmation."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(d, n):
    f=[f'f{i}' for i in range(8)]
    cut1,cut2,cut3=[int(n*p) for p in (.5,.65,.75)]
    metrics=[]; trials=[]
    for (delay,h,a),q in d.groupby(['delay','horizon','action']):
        tr=q[q.release<cut1]; va=q[(q.t>=cut1)&(q.release<cut2)]; ca=q[(q.t>=cut2)&(q.release<cut3)]; te=q[q.t>=cut3]
        assert tr.release.max()<va.t.min() and va.release.max()<ca.t.min() and ca.release.max()<te.t.min()
        models={'zero':lambda x:np.zeros(len(x)), 'mean':lambda x:np.full(len(x),tr.gain.mean())}
        for alpha in (10,100,1000):
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(tr[f],tr.gain)
            models[f'ridge_{alpha}']=model.predict
        for leaves in (3,7):
            model=HistGradientBoostingRegressor(max_leaf_nodes=leaves,max_iter=50,l2_regularization=10,random_state=11).fit(tr[f],tr.gain)
            models[f'hgb_{leaves}']=model.predict
        costs={name:float(np.mean(abs(va.gain-p(va[f])))) for name,p in models.items()}
        name=min(costs,key=lambda k:(costs[k],list(models).index(k)))
        for k,v in costs.items(): trials.append(dict(delay=delay,horizon=h,action=a,model=k,validation_mae=v,selected=int(k==name)))
        pred=models[name](te[f]); y=te.gain.to_numpy(); res=ca.gain.to_numpy()-models[name](ca[f]); lo,hi=np.quantile(res,[.05,.95]);low=pred+lo;high=pred+hi
        metrics.append(dict(delay=delay,horizon=h,action=a,model=name,train=len(tr),tune=len(va),cal=len(ca),eval=len(te),mae=float(np.mean(abs(y-pred))),zero_mae=float(np.mean(abs(y))),coverage=float(np.mean((y>=low)&(y<=high))),width=float(hi-lo),positive_lcb=int((low>0).sum()),positive_lcb_harm=int(((low>0)&(y<0)).sum())))
    return pd.DataFrame(metrics),pd.DataFrame(trials)

if __name__=='__main__':
    data=pd.read_csv(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False,parents=True)
    m,t=evaluate(data,int(sys.argv[3]));m.to_csv(out/'metrics.csv',index=False);t.to_csv(out/'validation_trials.csv',index=False);print(m.to_string(index=False));print('strict wins vs zero:',int((m.mae<m.zero_mae).sum()),'ties:',int((m.mae==m.zero_mae).sum()),'losses:',int((m.mae>m.zero_mae).sum()))
