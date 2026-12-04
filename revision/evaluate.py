"""Reproduce the revision from this directory with python evaluate.py."""
from pathlib import Path
import sys, json, hashlib, platform
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
import sklearn, scipy

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from driftguard.benchmark.streaming_baselines import RealADWINDetector,RealKSWINDetector
W=32
N=160
DELTA=.08
FEATURES=['KS','PSI','RFF','Wasserstein','uncertainty','EDS']
DOMAINS=['location','variance','conditional','mixed']
SEEDS = json.loads((ROOT/'manifest.json').read_text())['synthetic_seeds']
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)

def synth(name,seed,n,stable=False):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,W,4))
    phase=(np.arange(n)+rng.integers(36))%36
    intensity=np.clip(np.minimum((phase-7)/5,(29-phase)/5),0,1)[:,None]
    if stable: intensity*=0
    if name in ('location','mixed'): x[:,:,0]+=1.4*intensity
    if name in ('variance','mixed'): x[:,:,1]*=1+1.5*intensity
    clean=x[:,:,0]-.7*x[:,:,1]+.6*x[:,:,2]+.25*rng.normal(size=(n,W))
    # A conditional change accompanies each stress mechanism, including the X-invariant control.
    logits=clean*(1-1.8*intensity)+1.05*intensity*x[:,:,3]
    return x.reshape(-1,4),(logits.ravel()>0).astype(int)

def block_f1(pred,y):
    return 2*(pred*y).sum(1)/np.maximum(1,pred.sum(1)+y.sum(1))

def measure(model,ref,xy):
    x,y=xy; n=len(x)//W
    x=x[:n*W].reshape(n,W,-1); y=y[:n*W].reshape(n,W)
    p=expit(x@model.coef_[0]+model.intercept_[0])
    f1=block_f1(p>=.5,y)
    sr=np.sort(ref,axis=0); sx=np.sort(x,axis=1)
    # Compare empirical distributions on their pooled support, including ties.
    ks=[]; psi=[]
    for j in range(x.shape[2]):
        a=sr[:,j]; b=sx[:,:,j]; af=np.arange(len(a))/len(a)
        b_right=np.searchsorted(a,b,side='right')/len(a)
        b_left=np.searchsorted(a,b,side='left')/len(a)
        grid=np.arange(W)/W
        ks.append(np.maximum((grid+1/W-b_right).max(1),(b_left-grid).max(1)))
        edges=np.unique(np.quantile(a,np.arange(1,10)/10))
        ar=np.bincount(np.searchsorted(edges,a),minlength=len(edges)+1)+.5
        ar/=ar.sum()
        ids=np.searchsorted(edges,b)+np.arange(n)[:,None]*(len(edges)+1)
        br=np.bincount(ids.ravel(),minlength=n*(len(edges)+1)).reshape(n,-1)+.5
        br/=br.sum(1,keepdims=True);psi.append(((br-ar)*np.log(br/ar)).sum(1))
    # Equal-mass order statistics give exact empirical W1 for a reference of size 256 and W=32.
    dif=np.abs(np.repeat(sx,len(ref)//W,axis=1)-sr).mean(1)
    beta=model.coef_[0]; mu=ref.mean(0)
    rf=rankdata(np.abs((ref-mu)*beta).mean(0))
    rc=rankdata(np.abs((x-mu)*beta).mean(1),axis=1)
    rf=rf-rf.mean();rc=rc-rc.mean(1,keepdims=True)
    rho=(rc@rf)/np.maximum(1e-12,np.linalg.norm(rc,axis=1)*np.linalg.norm(rf))
    dist=(dif*np.abs(beta)).mean(1)
    scale=np.abs((ref-mu)*beta).mean()
    eds=.6*dist/(dist+scale+1e-12)+.2*(1-rho)
    rng=np.random.default_rng(918)
    omega=rng.normal(size=(ref.shape[1],32))/np.sqrt(ref.shape[1])
    shift=rng.uniform(0,2*np.pi,32)
    rff=np.linalg.norm(np.cos(x@omega+shift).mean(1)-np.cos(ref@omega+shift).mean(0),axis=1)/4
    v=np.column_stack([np.mean(ks,axis=0),np.mean(psi,axis=0),rff,dif.mean(1),np.minimum(p,1-p).mean(1),eds])
    return v,f1

def dataset(name,seed):
    if name in DOMAINS:
        return [synth(name,seed*100+k,n,stable=k<2) for k,n in enumerate([32,32,N,N,N])]
    df=pd.read_csv(ROOT/'data'/({'Electricity':'elec','Weather':'weather'}[name]+'.csv'))
    x=df.iloc[:,:-1].to_numpy(float);y=df.iloc[:,-1].to_numpy(int)
    m=len(x)//W; cuts=(np.array([0,.12,.24,.52,.72,1])*m).astype(int)*W
    return [(x[a:b],y[a:b]) for a,b in zip(cuts,cuts[1:])]

def supervised(v,f,ref):
    # At t the latest available performance is t-1; y is measured entirely in t+1.
    e=(ref-f>DELTA).astype(int)
    return np.column_stack([v[2:-1],v[1:-2],v[:-3],f[1:-2]]),e[3:],e[1:-2],e[2:-1]

def estim(x,y):
    if np.unique(y).size<2: return lambda q:np.full(len(q),y.mean())
    mod=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=1000)).fit(x,y)
    return lambda q:mod.predict_proba(q)[:,1]

def metrics(y,p):
    ix=np.minimum(9,(p*10).astype(int))
    ece=sum(abs((p[ix==b]-y[ix==b]).sum()) for b in range(10))/len(y)
    return dict(brier=np.mean((p-y)**2),ece=ece,auc=roc_auc_score(y,p) if len(set(y))==2 else np.nan,ap=average_precision_score(y,p) if len(set(y))==2 else np.nan)

def update_bias(raw, future_events, lookback=24, shrinkage=12):
    """Only use forecast residuals whose outcome has arrived by this decision."""
    raw = np.asarray(raw)
    adjusted = raw.copy()
    for index in range(2, len(raw)):
        end = index - 1  # Exclusive. The outcome for index-2 is now available.
        start = max(0, end - lookback)
        residuals = future_events[start:end] - raw[start:end]
        adjusted[index] = np.clip(raw[index] + residuals.sum() / (len(residuals) + shrinkage), 0, 1)
    return adjusted


def outcomes(alarm,current,y):
    # e[i] describes current block; alarm at its close. Score only complete incidents.
    last=np.r_[current[1:],y[-1]];on=np.flatnonzero((current[:-1]==0)&(current[1:]==1))+1
    before=[];after=[];miss=0
    for j in on:
        end=j
        while end<len(current) and current[end]:end+=1
        if end==len(current) or j<2: continue
        pre=[j-k for k in range(max(0,j-2),j) if alarm[k] and not current[k] and not current[k:j].any()]
        post=np.flatnonzero(alarm[j:end])
        before.append(max(pre)*W if pre else np.nan);after.append(post[0]*W if len(post) else np.nan)
        miss+=not(pre or len(post))
    return dict(episodes=len(before),early=sum(np.isfinite(before)),post=sum(np.isfinite(after)),miss=miss,lead_sum=np.nansum(before),delay_sum=np.nansum(after))

def run(name,seed):
    chunks=dataset(name,seed)
    sc=StandardScaler().fit(chunks[0][0])
    chunks=[(sc.transform(x),y) for x,y in chunks]
    mod=LogisticRegression(max_iter=1000).fit(*chunks[0])
    ref=chunks[0][0][:256]; ref_f1=block_f1(mod.predict(chunks[1][0])[None,:],chunks[1][1][None,:])[0]
    vs=[measure(mod,ref,q) for q in chunks[2:]]
    a,b,c=[supervised(v,f,ref_f1) for v,f in vs]
    # Independent stationary pseudo-streams are resampled from the stable reference, with independent RNGs.
    sts=[]
    for k in [8001,8002]:
        rng=np.random.default_rng(k+seed*10);idx=rng.integers(0,len(chunks[0][0]),(120*W,))
        if name in DOMAINS:
            nx,ny=synth(name,100000+k+seed*10,120,stable=True)
            null=(sc.transform(nx),ny)
        else:
            null=(chunks[0][0][idx],chunks[0][1][idx])
        sts.append(measure(mod,ref,null)[0][:,5])
    ed_cut=np.quantile(sts[0],.95,method='higher')
    rec={'domain':name,'seed':seed,'ref_f1':ref_f1,'threshold':ed_cut,'stationary_alerts':sum(sts[1]>ed_cut),'stationary_n':len(sts[1])}
    for lab,part in zip(['train','cal','test'],[a,b,c]):rec[lab+'_n']=len(part[1]);rec[lab+'_pos']=int(part[1].sum())
    counts.append(rec)
    scores={}
    for lab,idx in {'Confidence':[4],'DelayedOnly':[18],'Current':list(range(6)),'History':list(range(18)),'Full':list(range(19)),'NoEDS':[i for i in range(19) if i not in (5,11,17)]}.items():
        pred=estim(a[0][:,idx],a[1])
        pb,pc=pred(b[0][:,idx]),pred(c[0][:,idx]);scores[lab]=(pb,pc)
        if lab=='Full':
            # One-dimensional sigmoid calibration on the raw log odds, validation block only.
            def logit(p):return np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1))[:,None]
            cal=estim(logit(pb),b[1]);scores['Calibrated']=(cal(logit(pb)),cal(logit(pc)))
            # Gap of four blocks prevents target/history overlap between calibration and selection.
            mid=len(pb)//2; valid=slice(mid+4,None)
            candidate=estim(logit(pb[:mid]),b[1][:mid])
            raw_hold=pb[valid]; adjusted=candidate(logit(raw_hold)); observed=b[1][valid]
            use=bool(candidate(np.array([[-1.],[1.]]))[1]>candidate(np.array([[-1.],[1.]]))[0] and np.mean((adjusted-observed)**2)<np.mean((raw_hold-observed)**2))
            scores['Guarded']=(candidate(logit(pb)),candidate(logit(pc))) if use else (pb,pc)
            rec['guard_used']=use
    scores['Online'] = tuple(update_bias(raw, part[1]) for raw, part in zip(scores['Full'], (b, c)))
    scores['Prior']=(np.full(len(b[1]),a[1].mean()),np.full(len(c[1]),a[1].mean()))
    for i,lab in [(0,'KS'),(1,'PSI'),(2,'RFF'),(5,'EDS')]: scores[lab]=(b[0][:,i],c[0][:,i])
    y=c[1]; df=pd.DataFrame({'domain':name,'seed':seed,'block':np.arange(2,2+len(y)),'event_next':y,'event_current':c[3],'event_available':c[2]})
    for lab,(pb,pc) in scores.items():
        df[lab]=pc
        if lab in ['Online','Guarded','Calibrated','Full','History','Current','Prior','NoEDS','Confidence','DelayedOnly']:results.append(dict(domain=name,seed=seed,model=lab,**metrics(y,pc)))
        if lab not in ['KS','PSI','History','Current','EDS']:continue
        for rate in [.01,.05,.10]:
            cut=ed_cut if lab=='EDS' and rate==.05 else np.quantile(sts[0] if lab=='EDS' else pb[b[1]==0],1-rate,method='higher') if lab=='EDS' or np.any(b[1]==0) else np.inf
            alarms=pc>cut
            detections.append(dict(domain=name,seed=seed,model=lab,rate=rate,cut=cut,fp=sum(alarms&(y==0)),neg=sum(y==0),**outcomes(alarms,c[3],y)))
    if len(a[1])>=40:
        # Native streaming comparators are warm at test entry; tune parameters on calibration outcomes.
        for lab,make,grid in [('ADWIN',lambda a:RealADWINDetector(delta=a,max_window=100),[.005,.05,.2]),('KSWIN',lambda a:RealKSWINDetector(alpha=a,window_size=40,stat_size=15),[.005,.05,.2])]:
            paths=[]
            for param in grid:
                detector=make(param)
                for val in a[0][:,0]:detector.update(val)
                al=np.array([detector.update(s) for s in b[0][:,0]],bool)
                at=np.array([detector.update(s) for s in c[0][:,0]],bool)
                paths.append((abs((al[b[1]==0].mean() if np.any(b[1]==0) else 0)-.05),param,at))
            _,param,at=min(paths,key=lambda q:q[0])
            detections.append(dict(domain=name,seed=seed,model=lab,rate=.05,cut=param,fp=sum(at&(y==0)),neg=sum(y==0),**outcomes(at,c[3],y)))
    ledger.append(df)
    p=scores['Guarded'][1]
    for cost in [.1,.3,.6]:
        for loss in [.5,1,2]:
            for residual in [.05,.3,.6]:
                for lab,action in {'OnlineRisk':scores['Online'][1]*loss*(1-residual)>cost,'Economic':p*loss*(1-residual)>cost,'FixedHalf':p>.5,'Delayed':c[2]>0,'Always':np.ones(len(y),bool),'Never':np.zeros(len(y),bool),'Oracle':(y*loss*(1-residual)>cost)}.items():
                    total=cost*action+y*loss*np.where(action,residual,1)
                    costs.append(dict(domain=name,seed=seed,policy=lab,cost=cost,loss=loss,residual=residual,mean=total.mean(),actions=int(action.sum()),n=len(y)))
if __name__=='__main__':
    results=[];counts=[];detections=[];costs=[];ledger=[]
    for d in DOMAINS+['Electricity','Weather']:
        for seed in (SEEDS if d in DOMAINS else [0]):run(d,seed)
    for n,rows in [('metrics',results),('counts',counts),('alarms',detections),('cost',costs)]:pd.DataFrame(rows).to_csv(OUT/(n+'.csv'),index=False)
    pd.concat(ledger).to_csv(OUT/'predictions.csv',index=False)
    print('Saved',len(ledger),'test trajectories.')
