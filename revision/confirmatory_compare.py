"""Locked follow-up: candidate-gated adaptation and per-stage replay costs.
See CONFIRMATORY_PROTOCOL.md. Do not tune on final test outcomes.
"""
from pathlib import Path
import argparse, hashlib, io, json, resource, urllib.request, zipfile
from time import process_time_ns, perf_counter_ns
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from budget_retrain import ROOT,W,DELTA,lagged,Replay,fixed_slots,tune,design,estim,adaptive_scores
from evaluate import measure,block_f1,metrics
from budget_report import bootstrap
from occupancy_stream import prepare

OUT=ROOT/"results"/"confirmatory_revision"
FEATURES=["season","mnth","hr","holiday","weekday","workingday","weathersit","temp","atemp","hum","windspeed"]
RATES=(.005,.02,.1,.5)
PHASES=(0.,.25,.5,.75)
FRACTIONS=(.05,.125,.25,.5)
METHODS=("Periodic","OnlineSGD","Adaptive","GuardedHybrid")

def bike():
    url="https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
    with urllib.request.urlopen(url,timeout=90) as r: raw=r.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name=next(n for n in z.namelist() if Path(n).name=="hour.csv")
        csv=z.read(name)
    d=pd.read_csv(io.BytesIO(csv))
    stamp=pd.to_datetime(d.dteday)+pd.to_timedelta(d.hr,unit="h")
    d=d.assign(timestamp=stamp).sort_values("timestamp",kind="stable")
    assert len(d)==17379 and d.timestamp.is_unique and d.timestamp.is_monotonic_increasing
    assert not d[FEATURES+["cnt"]].isna().any().any()
    data=d[FEATURES].copy()
    data["class"]=(d.cnt>=200).astype(int)
    x,y=lagged(data,"lag1_all")
    return x,y,dict(url=url,zip_sha256=hashlib.sha256(raw).hexdigest(),
        csv_sha256=hashlib.sha256(csv).hexdigest(),rows=len(d),
        first=str(d.timestamp.iloc[0]),last=str(d.timestamp.iloc[-1]),threshold=200,
        features=FEATURES)

def clock():return process_time_ns(),perf_counter_ns()
def elapsed(t):return (process_time_ns()-t[0])/1e6,(perf_counter_ns()-t[1])/1e6
def logloss(z,y):return float(np.mean(np.logaddexp(0,z)-y*z))
def vector(m):return m.coef_[0].copy(),float(m.intercept_[0])
def gradient(b,c,x,y,eta):
    r=expit(x@b+c)-y
    return b-eta*(x.T@r/len(y)+.001*b),c-eta*r.mean()

def candidate(x,y,end):
    start=max(0,end-32*W)
    ids=np.arange(start,end)
    if len(ids) and np.unique(y[ids]).size==1:
        ids=np.r_[np.flatnonzero(y[:start]!=y[ids[0]])[-W:],ids]
    if np.unique(y[ids]).size<2:return None,0
    return vector(LogisticRegression(max_iter=1000).fit(x[ids],y[ids])),len(ids)

def replay(x,y,frozen,times,delay,k,method,eta=.1,phase=.5,scores=None,threshold=.5,
           monitor=None,serve=None):
    b,c=vector(frozen); n=len(times); used=0
    slots=fixed_slots(n,k,phase)
    rows=[]
    # Monitor callable consumes current and arrived data, never target labels.
    for i,t in enumerate(times):
        mt=clock()
        if monitor is not None:
            risk=monitor(int(t))
        else:
            risk=float(scores[i]) if scores is not None else 0.
        mc,mw=elapsed(mt)
        at=clock()
        avail=int(t-delay);end=(avail+1)*W
        if method=="Adaptive":
            allowance=min(k,int(np.ceil(k*(i+1)/n))+1)
            request=used<k and (n-i<=k-used or (used<allowance and risk>=threshold))
        else:request=i in slots
        accepted=full=sgd=work=0;choice="keep"
        if request:
            used+=1
            if method=="OnlineSGD":
                b,c=gradient(b,c,x[end-W:end],y[end-W:end],eta)
                sgd=accepted=1;work=W;choice="sgd"
            elif method=="GuardedHybrid":
                stop=end-2*W
                options=[(logloss(x[stop:end]@b+c,y[stop:end]),0,b,c,"keep")]
                q,work_full=candidate(x,y,stop)
                if q is not None:
                    full=1;work+=work_full
                    options.append((logloss(x[stop:end]@q[0]+q[1],y[stop:end]),1,*q,"full"))
                qb,qc=gradient(b,c,x[stop-W:stop],y[stop-W:stop],eta)
                sgd=1;work+=W
                options.append((logloss(x[stop:end]@qb+qc,y[stop:end]),2,qb,qc,"sgd"))
                _,_,b,c,choice=min(options,key=lambda o:o[:2]);accepted=int(choice!="keep")
            else:
                q,work=candidate(x,y,end)
                if q is not None:b,c=q;full=accepted=1;choice="full"
        ac,aw=elapsed(at)
        pt=clock()
        target=slice((t+1)*W,(t+2)*W)
        features=x[target] if serve is None else serve(target)
        pred=(features@b+c>=0).astype(int)
        pc,pw=elapsed(pt)
        truth=y[target]
        tp=int(((pred==1)&(truth==1)).sum());fp=int(((pred==1)&(truth==0)).sum())
        fn=int(((pred==0)&(truth==1)).sum())
        rows.append(dict(target_block=int(t+1),latest_label_block=avail,opportunities=int(request),
            accepted=accepted,full_fits=full,sgd_steps=sgd,training_rows=work,choice=choice,
            tp=tp,fp=fp,fn=fn,errors=fp+fn,prediction="".join(map(str,pred)),risk=risk,
            monitor_cpu_ms=mc,monitor_wall_ms=mw,adapt_cpu_ms=ac,adapt_wall_ms=aw,
            predict_cpu_ms=pc,predict_wall_ms=pw,total_cpu_ms=mc+ac+pc,total_wall_ms=mw+aw+pw))
    assert used==k
    return pd.DataFrame(rows)

class OnlineRisk:
    """Single-block reproduction of the frozen-shadow Full/Prior mixture."""
    def __init__(self,raw,scaler,y,shadow,predictor,prior,ref_f1,lo,delay):
        self.raw,self.scaler,self.y,self.shadow=raw,scaler,y,shadow
        self.predictor,self.prior,self.ref_f1=predictor,prior,ref_f1
        self.delay=delay;self.lo=lo;self.signals={};self.forecasts={};self.arrived_f1={}
        self.background=scaler.transform(raw[:256])
    def f1(self,t):
        if t not in self.arrived_f1:
            s=slice(t*W,(t+1)*W)
            self.arrived_f1[t]=block_f1(self.shadow.predict(self.scaler.transform(self.raw[s]))[None,:],self.y[s][None,:])[0]
        return self.arrived_f1[t]
    def __call__(self,t):
        for j in range(t-2,t+1):
            if j not in self.signals:
                s=slice(j*W,(j+1)*W)
                self.signals[j]=measure(self.shadow,self.background,
                    (self.scaler.transform(self.raw[s]),np.zeros(W,dtype=int)))[0][0]
        a=np.r_[self.signals[t],self.signals[t-1],self.signals[t-2],self.f1(t-self.delay)]
        p=float(self.predictor(a[None,:])[0])
        resolved=[j for j in self.forecasts if j+1+self.delay<=t][-48:]
        loss=np.zeros(2)
        for j in resolved:
            event=int(self.ref_f1-self.f1(j+1)>DELTA)
            loss+=(np.array([self.forecasts[j],self.prior])-event)**2
        w=np.exp(-2*(loss-loss.min()));w/=w.sum()
        self.forecasts[t]=p
        for j in list(self.signals):
            if j<t-2:del self.signals[j]
        for j in list(self.forecasts):
            if j<t-self.delay-48:del self.forecasts[j]
        for j in list(self.arrived_f1):
            if j<t-self.delay-48:del self.arrived_f1[j]
        return float(w@np.array([p,self.prior]))

def choose(x,y,frozen,vt,delay,k,method,scores):
    if method=="Adaptive":
        cut,phase=tune(Replay(x,y,frozen,vt,delay),method,scores,k,1000)
        return .1,phase,cut
    trials=[]
    for eta in (RATES if method!="Periodic" else (.1,)):
        for phase in PHASES:
            r=replay(x,y,frozen,vt,delay,k,method,eta,phase)
            tp,fp,fn=r[["tp","fp","fn"]].sum()
            trials.append((int(r.errors.sum()),-2*tp/max(1,2*tp+fp+fn),eta,phase))
    _,_,eta,phase=min(trials)
    return eta,phase,.5

def evaluate(domain,raw,y,delay):
    start=clock()
    n=len(y)//W;origin=int(.6*n)
    cuts=(np.array([0,.2,.4,.75,1])*origin).astype(int)
    scaler=StandardScaler().fit(raw[:cuts[1]*W])
    x=scaler.transform(raw[:n*W])
    frozen=LogisticRegression(max_iter=1000).fit(x[:cuts[1]*W],y[:cuts[1]*W])
    ref=slice(cuts[1]*W,cuts[2]*W)
    ref_f1=block_f1(frozen.predict(x[ref])[None,:],y[ref][None,:])[0]
    tx,ty,_,_=design(frozen,x[:256],x,y,cuts[2],cuts[3],ref_f1,delay)
    vx,vy,_,vt=design(frozen,x[:256],x,y,cuts[3],origin,ref_f1,delay)
    predictor=estim(tx,ty);prior=float(ty.mean())
    vs=adaptive_scores(predictor(vx),prior,vy,delay)
    qt=np.arange(origin+max(2,delay),n-1)
    setup_cpu,setup_wall=elapsed(start)
    ledgers=[];forecasts=[]
    # All policy parameters selected before scoring any test policy.
    settings=[]
    for frac in FRACTIONS:
        kv=int(frac*len(vt));kt=int(frac*len(qt))
        for method in METHODS:
            tick=clock()
            eta,phase,threshold=choose(x,y,frozen,vt,delay,kv,method,vs)
            vc,vw=elapsed(tick)
            settings.append((frac,kt,method,eta,phase,threshold,vc,vw))
    for frac,kt,method,eta,phase,threshold,vc,vw in settings:
        for repeat in range(3):
            monitor=OnlineRisk(raw,scaler,y,frozen,predictor,prior,ref_f1,origin,delay) if method=="Adaptive" else None
            r=replay(x,y,frozen,qt,delay,kt,method,eta,phase,threshold=threshold,monitor=monitor,
                     serve=lambda s:scaler.transform(raw[s]))
            r=r.assign(domain=domain,delay=delay,fraction=frac,method=method,repeat=repeat,
                budget=kt,eta=eta,phase=phase,threshold=threshold,setup_cpu_ms=setup_cpu,
                setup_wall_ms=setup_wall,validation_cpu_ms=vc,validation_wall_ms=vw,
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            ledgers.append(r)
        if method=="Adaptive" and frac==.125:
            qx,qy,_,_=design(frozen,x[:256],x,y,origin,n,ref_f1,delay)
            expected=adaptive_scores(predictor(qx),prior,qy,delay)
            assert np.allclose(r.risk.to_numpy(),expected,atol=1e-10)
            forecasts.append(dict(domain=domain,delay=delay,n=len(qy),events=int(qy.sum()),
                prior_brier=metrics(qy,np.full(len(qy),prior))["brier"],**metrics(qy,expected)))
    return pd.concat(ledgers,ignore_index=True),pd.DataFrame(forecasts)

def self_test():
    rng=np.random.default_rng(21);x=rng.normal(size=(90*W,4));y=(x[:,0]+x[:,1]>0).astype(int)
    frozen=LogisticRegression().fit(x[:10*W],y[:10*W])
    times=np.arange(45,65)
    for delay in (1,2,4):
        for method in METHODS:
            k=5;score=np.linspace(0,1,len(times))
            a=replay(x,y,frozen,times,delay,k,method,scores=score)
            assert a.opportunities.sum()==k and a.accepted.sum()<=k
            assert (a.latest_label_block==a.target_block-1-delay).all()
            for i,t in enumerate(times[::4]):
                changed=y.copy();changed[(t-delay+1)*W:]=1-changed[(t-delay+1)*W:]
                b=replay(x,changed,frozen,times,delay,k,method,scores=score)
                j=i*4
                assert a.prediction.iloc[j]==b.prediction.iloc[j] and a.choice.iloc[j]==b.choice.iloc[j]
            if method=="GuardedHybrid":
                assert a.sgd_steps.sum()==k and a.full_fits.sum()<=k
    print("Passed all candidate selection, delayed-label, and exact opportunity tests")

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args();self_test()
    if args.self_test:return
    OUT.mkdir(parents=True,exist_ok=True)
    # Run new stream only after the protocol and code have been fixed.
    bx,by,prov=bike()
    occ=OUT/"occupancy.csv";prepare(occ)
    datasets=[("BikeSharing",bx,by)]
    for domain,mode,path in [("Electricity","lag1_no_price",ROOT/"data"/"elec.csv"),
                            ("Weather","lag1_all",ROOT/"data"/"weather.csv"),("Occupancy","lag1_all",occ)]:
        x,y=lagged(pd.read_csv(path),mode);datasets.append((domain,x,y))
    ledgers=[];forecasts=[]
    for domain,x,y in datasets:
        for delay in (1,2,4):
            d,f=evaluate(domain,x,y,delay);ledgers.append(d);forecasts.append(f)
    d=pd.concat(ledgers,ignore_index=True);keys=["domain","delay","fraction","method","repeat"]
    assert not d.duplicated(keys+["target_block"]).any()
    a=d.groupby(keys).agg(blocks=("target_block","size"),budget=("budget","first"),
        opportunities=("opportunities","sum"),accepted=("accepted","sum"),full_fits=("full_fits","sum"),
        sgd_steps=("sgd_steps","sum"),training_rows=("training_rows","sum"),errors=("errors","sum"),
        tp=("tp","sum"),fp=("fp","sum"),fn=("fn","sum"),monitor_cpu_ms=("monitor_cpu_ms","sum"),
        adapt_cpu_ms=("adapt_cpu_ms","sum"),predict_cpu_ms=("predict_cpu_ms","sum"),
        total_cpu_ms=("total_cpu_ms","sum"),total_wall_ms=("total_wall_ms","sum"),
        median_wall_ms=("total_wall_ms","median"),p95_wall_ms=("total_wall_ms",lambda x:x.quantile(.95)),
        setup_cpu_ms=("setup_cpu_ms","first"),setup_wall_ms=("setup_wall_ms","first"),
        validation_cpu_ms=("validation_cpu_ms","first"),validation_wall_ms=("validation_wall_ms","first"),
        process_peak_rss_kib=("process_peak_rss_kib","max")).reset_index()
    a["pooled_f1"]=2*a.tp/np.maximum(1,2*a.tp+a.fp+a.fn)
    assert (a.opportunities==a.budget).all()
    for _,g in d.groupby(keys[:-1]+["target_block"]):
        assert g.prediction.nunique()==1 and g.choice.nunique()==1
    cmp=[]
    for key,g in d[d.repeat==0].groupby(keys[:3]):
        p=g.pivot(index="target_block",columns="method",values="errors")
        for m in ("Periodic","OnlineSGD","Adaptive"):
            diff=(p.GuardedHybrid-p[m]).to_numpy()
            for length in (4,8,16):
                lo,hi=bootstrap([diff],length)
                cmp.append(dict(zip(keys[:3],key),baseline=m,delta_errors=int(diff.sum()),
                    delta_errors_per_block=float(diff.mean()),length=length,ci_low=lo,ci_high=hi))
    d.to_csv(OUT/"decisions.csv",index=False);a.to_csv(OUT/"aggregate.csv",index=False)
    pd.DataFrame(cmp).to_csv(OUT/"paired.csv",index=False)
    pd.concat(forecasts).to_csv(OUT/"forecast.csv",index=False)
    (OUT/"bike_provenance.json").write_text(json.dumps(prov,indent=2))
    print("Scored",len(d),"records;",len(a),"exact opportunity comparisons")
    print(a[(a.delay==1)&(a.fraction==.125)&(a.repeat==0)].to_string(index=False))
    print(pd.DataFrame(cmp).query("delay==1 and fraction==0.125 and length==8").to_string(index=False))

if __name__=="__main__":main()
