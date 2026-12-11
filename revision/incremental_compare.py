"""Delayed online logistic learning comparator, independent of the budget experiment.
All policies start with the identical frozen classifier; labels are consumed only
through t-delay. Update counts are NOT equivalent to full refit counts.
"""
from time import process_time_ns
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from budget_retrain import ROOT, W, lagged, Replay, fixed_slots, tune
from occupancy_stream import prepare

OUT=ROOT/"results"/"incremental_revision"
RATES=(.005,.02,.1,.5)
FRACTIONS=(0.,.05,.125,.25,.5,1.)

def online(x,y,frozen,times,delay,k,eta,phase):
    beta=frozen.coef_[0].copy()
    intercept=float(frozen.intercept_[0])
    slots=fixed_slots(len(times),k,phase)
    rows=[]
    for i,t in enumerate(times):
        tick=process_time_ns()
        update=i in slots
        update_ms=0.
        available=int(t-delay)
        if update:
            start=process_time_ns()
            a=x[available*W:(available+1)*W]
            b=y[available*W:(available+1)*W]
            residual=expit(a@beta+intercept)-b
            beta-=eta*(a.T@residual/len(b)+.001*beta)
            intercept-=eta*residual.mean()
            update_ms=(process_time_ns()-start)/1e6
        target=slice((t+1)*W,(t+2)*W)
        pred=(x[target]@beta+intercept>=0).astype(int)
        decision_ms=(process_time_ns()-tick)/1e6
        truth=y[target]
        tp=int(((pred==1)&(truth==1)).sum())
        fp=int(((pred==1)&(truth==0)).sum())
        fn=int(((pred==0)&(truth==1)).sum())
        rows.append(dict(target_block=int(t+1),latest_label_block=available,
                         updates=int(update),full_refits=0,training_rows=W*int(update),
                         errors=fp+fn,tp=tp,fp=fp,fn=fn,update_cpu_ms=update_ms,
                         decision_cpu_ms=decision_ms,prediction="".join(map(str,pred))))
    r=pd.DataFrame(rows)
    assert r.updates.sum()==k
    return r

def select_online(x,y,frozen,times,delay,k):
    trials=[]
    for eta in RATES:
        for phase in (0.,.25,.5,.75):
            r=online(x,y,frozen,times,delay,k,eta,phase)
            tp,fp,fn=r[["tp","fp","fn"]].sum()
            trials.append((r.errors.sum(),-2*tp/max(1,2*tp+fp+fn),eta,phase))
    return min(trials)[2:]

def periodic(x,y,frozen,times,delay,k,phase):
    replay=Replay(x,y,frozen,times,delay)
    slots=fixed_slots(len(times),k,phase)
    live=frozen
    rows=[]
    for i,t in enumerate(times):
        tick=process_time_ns()
        update=0; fit_ms=0.; training_rows=0
        if i in slots:
            live_candidate,fit_ms=replay.fit_at(int(t))
            if live_candidate is not None:
                live=live_candidate;update=1
                end=(t-delay+1)*W
                training_rows=min(32*W,end)+replay.rescue[int(t)]
        target=slice((t+1)*W,(t+2)*W)
        pred=live.predict(x[target])
        decision_ms=(process_time_ns()-tick)/1e6
        truth=y[target]
        tp=int(((pred==1)&(truth==1)).sum())
        fp=int(((pred==1)&(truth==0)).sum())
        fn=int(((pred==0)&(truth==1)).sum())
        rows.append(dict(target_block=int(t+1),latest_label_block=int(t-delay),
                         updates=update,full_refits=update,training_rows=training_rows,
                         errors=fp+fn,tp=tp,fp=fp,fn=fn,update_cpu_ms=fit_ms,
                         decision_cpu_ms=decision_ms,prediction="".join(map(str,pred))))
    return pd.DataFrame(rows)

def evaluate(domain,mode,x,y,delay):
    edges=np.arange(5,11)*(len(y)//W)//10
    rows=[]
    for fold,(origin,end) in enumerate(zip(edges,edges[1:]),1):
        cuts=(np.array([0,.2,.4,.75,1])*origin).astype(int)
        xs=StandardScaler().fit(x[:cuts[1]*W]).transform(x[:end*W])
        frozen=LogisticRegression(max_iter=1000).fit(xs[:cuts[1]*W],y[:cuts[1]*W])
        vt=np.arange(cuts[3]+max(2,delay),origin-1)
        qt=np.arange(origin+max(2,delay),end-1)
        for frac in FRACTIONS:
            kv=int(frac*len(vt)); kt=int(frac*len(qt))
            eta,phase=select_online(xs,y,frozen,vt,delay,kv)
            r=online(xs,y,frozen,qt,delay,kt,eta,phase)
            rows.append(r.assign(domain=domain,mode=mode,delay=delay,fold=fold,
                fraction=frac,method="OnlineSGD",cap=kt,eta=eta,phase=phase))
            _,phase=tune(Replay(xs,y,frozen,vt,delay),"Periodic",np.zeros(len(vt)),kv,1000+fold)
            r=periodic(xs,y,frozen,qt,delay,kt,phase)
            rows.append(r.assign(domain=domain,mode=mode,delay=delay,fold=fold,
                fraction=frac,method="Periodic",cap=kt,eta=0.,phase=phase))
    return pd.concat(rows,ignore_index=True)

def self_test():
    rng=np.random.default_rng(37)
    x=rng.normal(size=(40*W,4));y=(x[:,0]+x[:,1]>.1).astype(int)
    frozen=LogisticRegression().fit(x[:8*W],y[:8*W])
    times=np.arange(12,30)
    for delay in (1,2,4):
        for k in (0,4,len(times)):
            a=online(x,y,frozen,times,delay,k,.1,.5)
            assert a.updates.sum()==k
            assert (a.latest_label_block==a.target_block-1-delay).all()
            for i,t in enumerate(times):
                changed=y.copy()
                changed[(t-delay+1)*W:]=1-changed[(t-delay+1)*W:]
                # Re-evaluate with inaccessible labels flipped.
                b=online(x,changed,frozen,times,delay,k,.1,.5)
                assert a.prediction.iloc[i]==b.prediction.iloc[i]
            if k==0:
                for t,p in zip(times,a.prediction):
                    assert p=="".join(map(str,frozen.predict(x[(t+1)*W:(t+2)*W])))
        a=periodic(x,y,frozen,times,delay,4,.5)
        assert a.full_refits.sum()==4
    print("Incremental comparator: causal perturbation, exact updates, frozen equivalence passed")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    self_test()
    if args.self_test:return
    OUT.mkdir(parents=True,exist_ok=True)
    occ=OUT/"occupancy.csv";prepare(occ)
    rows=[]
    for domain,mode,path in [("Electricity","lag1_no_price",ROOT/"data"/"elec.csv"),
                             ("Electricity","lag1_all",ROOT/"data"/"elec.csv"),
                             ("Weather","lag1_all",ROOT/"data"/"weather.csv"),
                             ("Occupancy","lag1_all",occ)]:
        x,y=lagged(pd.read_csv(path),mode)
        for delay in (1,2,4):rows.append(evaluate(domain,mode,x,y,delay))
    d=pd.concat(rows,ignore_index=True)
    keys=["domain","mode","delay","fraction","method"]
    assert not d.duplicated(keys+["fold","target_block"]).any()
    s=d.groupby(keys).agg(blocks=("target_block","size"),errors=("errors","sum"),
          updates=("updates","sum"),full_refits=("full_refits","sum"),
          training_rows=("training_rows","sum"),tp=("tp","sum"),fp=("fp","sum"),fn=("fn","sum"),
          update_cpu_ms=("update_cpu_ms","sum"),decision_cpu_ms=("decision_cpu_ms","sum")).reset_index()
    s["pooled_f1"]=2*s.tp/np.maximum(1,2*s.tp+s.fp+s.fn)
    origin=d.groupby(keys+["fold"]).agg(updates=("updates","sum"),cap=("cap","first"))
    assert (origin.updates<=origin.cap).all()
    d.to_csv(OUT/"decisions.csv",index=False)
    s.to_csv(OUT/"aggregate.csv",index=False)
    origin.to_csv(OUT/"budget_audit.csv")
    print("Scored",len(d),"decisions;",int((origin.updates==origin.cap).sum()),"/",len(origin),"origin-policy update caps filled")
    print(s[(s.delay==1)&s.fraction.isin([.125,1.])].to_string(index=False))

if __name__=="__main__":main()
