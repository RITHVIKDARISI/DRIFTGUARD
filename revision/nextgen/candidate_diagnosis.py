"""E02: development-only fixed-action replay of the historical GuardedHybrid.
Never use this script on new confirmation streams. Original candidate fits and
validation scores are reconstructed; future outcomes are retrospective only.
"""
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

W=32
HORIZONS=(1,4,8)
ARCHIVE_SHA='64153d12a1736d3c343eab3345c95bf601a99b07dbf86edd26c102d3d48aba13'
SOURCE_SHA={
    'Electricity':'cdf901433885f29eca6911f70c0eeafb50d90596c879c30c5b99f5a2e8e734ff',
    'Weather':'3c38f05bdc5c4cb115f122414c66976e3662c875d96d7199d9e47fc46aff150e',
    'BikeSharing':'e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f',
}
BIKE_FEATURES=['season','mnth','hr','holiday','weekday','workingday','weathersit','temp','atemp','hum','windspeed']

def vector(m):
    return m.coef_[0].copy(),float(m.intercept_[0])

def gradient(model,x,y,eta):
    b,c=model
    r=expit(x@b+c)-y
    return b-eta*(x.T@r/len(y)+.001*b),c-eta*r.mean()

def candidate(x,y,end):
    start=max(0,end-32*W)
    ids=np.arange(start,end)
    if len(ids) and np.unique(y[ids]).size==1:
        ids=np.r_[np.flatnonzero(y[:start]!=y[ids[0]])[-W:],ids]
    if np.unique(y[ids]).size<2:
        return None,0
    return vector(LogisticRegression(max_iter=1000).fit(x[ids],y[ids])),len(ids)

def logloss(model,x,y):
    z=x@model[0]+model[1]
    return float(np.mean(np.logaddexp(0,z)-y*z))

def predict(model,x):
    return (x@model[0]+model[1]>=0).astype(int)

def run(data,legacy,domain,mode):
    if domain not in {'BikeSharing','Electricity','Weather','Occupancy'}:
        raise ValueError('Only historical development domains permitted')
    features=data.iloc[:,:-1].copy()
    if mode=='lag1_no_price':
        features=features.drop(columns=['nswprice','vicprice'])
    raw=features.shift(1).iloc[1:].to_numpy(float)
    y=data.iloc[1:,-1].to_numpy(int)
    n=len(y)//W; origin=int(.6*n)
    cuts=(np.array([0,.2,.4,.75,1])*origin).astype(int)
    x=StandardScaler().fit(raw[:cuts[1]*W]).transform(raw[:n*W])
    frozen=vector(LogisticRegression(max_iter=1000).fit(x[:cuts[1]*W],y[:cuts[1]*W]))
    rows=[]; checks=[]
    for delay in (1,2,4):
        q=legacy[(legacy.domain==domain)&(legacy.method=='GuardedHybrid')&np.isclose(legacy.fraction,.125)&(legacy.delay==delay)&(legacy.repeat==0)].sort_values('target_block')
        assert len(q)>0 and q.target_block.tolist()==list(range(origin+max(2,delay)+1,n))
        model=frozen; prev_update=None
        mismatch=0; choice_mismatch=0; error_mismatch=0
        for r in q.itertuples():
            target=int(r.target_block); t=target-1; end=(t-delay+1)*W; stop=end-2*W
            chosen='keep'
            if r.opportunities:
                before=model; full,rows_full=candidate(x,y,stop)
                sgd=gradient(before,x[stop-W:stop],y[stop-W:stop],r.eta)
                options=[('keep',before,0),('sgd',sgd,W)]
                if full is not None: options.append(('full',full,rows_full))
                val={name:logloss(m,x[stop:end],y[stop:end]) for name,m,_ in options}
                rank={'keep':0,'full':1,'sgd':2}
                chosen=min(val,key=lambda a:(val[a],rank[a]))
                model=next(m for name,m,_ in options if name==chosen)
                for name,m,work in options:
                    if name=='keep': continue
                    for h in HORIZONS:
                        if target+h>n: continue
                        xx=x[target*W:(target+h)*W]; yy=y[target*W:(target+h)*W]
                        e0=int((predict(before,xx)!=yy).sum()); e1=int((predict(m,xx)!=yy).sum())
                        rows.append(dict(domain=domain,delay=delay,target_block=target,action=name,horizon=h,
                            selected=int(name==chosen),validation_logloss_gain=val['keep']-val[name],
                            future_mistake_gain=e0-e1,retain_errors=e0,candidate_errors=e1,
                            validation_positives=int(y[stop:end].sum()),future_positives=int(yy.sum()),
                            age_before=None if prev_update is None else target-prev_update,
                            fit_last_block=(stop//W)-1,latest_arrived_block=(end//W)-1,training_rows=work))
                if chosen!='keep': prev_update=target
            pred=predict(model,x[target*W:(target+1)*W]); truth=y[target*W:(target+1)*W]
            mismatch+=int(''.join(map(str,pred))!=r.prediction)
            choice_mismatch+=int(chosen!=r.choice)
            error_mismatch+=int(int((pred!=truth).sum())!=r.errors)
        checks.append(dict(delay=delay,blocks=len(q),opportunities=int(q.opportunities.sum()),prediction_mismatch=mismatch,choice_mismatch=choice_mismatch,error_mismatch=error_mismatch))
    return pd.DataFrame(rows),checks

def summarize(d):
    d=d.copy()
    d['sign_match']=np.sign(d.validation_logloss_gain)==np.sign(d.future_mistake_gain)
    d['val_improves']=d.validation_logloss_gain>0
    d['future_improves']=d.future_mistake_gain>0
    d['val_positive_future_harm']=d.val_improves&(d.future_mistake_gain<0)
    return d.groupby(['domain','delay','action','horizon','selected']).agg(
        n=('target_block','size'),mean_gain=('future_mistake_gain','mean'),
        val_improves=('val_improves','sum'),future_improves=('future_improves','sum'),
        sign_matches=('sign_match','sum'),val_positive_future_harm=('val_positive_future_harm','sum')).reset_index()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--domain',default='Occupancy');p.add_argument('--csv',type=Path);p.add_argument('--mode',default='lag1_all',choices=['lag1_all','lag1_no_price'])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    if hashlib.sha256(a.archive.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError('Historical archive hash mismatch')
    with zipfile.ZipFile(a.archive) as z:
        legacy=pd.read_csv(z.open('decisions.csv'),dtype={'prediction':str})
        if a.csv is None and a.domain!='Occupancy': p.error('supply a verified source CSV for this domain')
        if a.csv is not None:
            if a.domain not in SOURCE_SHA: p.error('use archived Occupancy CSV for reproducibility')
            if hashlib.sha256(a.csv.read_bytes()).hexdigest()!=SOURCE_SHA[a.domain]:
                raise ValueError('Historical input CSV hash mismatch')
            data=pd.read_csv(a.csv)
        else:
            data=pd.read_csv(z.open('occupancy.csv'))
    if a.domain=='BikeSharing':
        stamp=pd.to_datetime(data.dteday)+pd.to_timedelta(data.hr,unit='h')
        data=data.assign(timestamp=stamp).sort_values('timestamp',kind='stable')
        assert len(data)==17379 and data.timestamp.is_unique
        raw=data[BIKE_FEATURES].copy();raw['class']=(data.cnt>=200).astype(int);data=raw
    if a.domain=='Electricity' and a.mode!='lag1_no_price':
        p.error('Electricity legacy confirmation used lag1_no_price')
    d,checks=run(data,legacy,a.domain,a.mode)
    d.to_csv(a.out/'candidate_counterfactuals.csv',index=False)
    summarize(d).to_csv(a.out/'candidate_summary.csv',index=False)
    (a.out/'legacy_reproduction.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2));print(summarize(d).to_string(index=False))
    if any(c[k] for c in checks for k in ('prediction_mismatch','choice_mismatch','error_mismatch')):
        raise SystemExit('Legacy mismatch: retain diagnostic as exploratory, investigate environment')
