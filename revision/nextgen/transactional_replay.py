"""Measured CPU transaction integration pilot on exposed historical episodes.
No hard resource bound; actual overdrafts, failures, deadline misses and residuals
are retained. Direct updates are comparator controls, not a cap-enforced policy.
"""
import argparse, gzip, hashlib, json, os, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from river import forest
from measured_transaction import MeasuredBudget
from raw_boundary_audit import load_raw
from replay_v2 import Config, feedback
from development_benefit import train
from official_arf_audit import dependencies

W=32; WARMUP=12; CAPS=(100_000,500_000)
# Fixed exploratory estimates, not proven upper bounds. Direct control receives the
# same declared estimate for audit; its update executes even if over budget.
ESTIMATE={'sgd':100_000,'arf':10_000_000}

def replay(raw,y,method,mode,cap,*,clock=None,cpu=time.process_time_ns,wall=time.perf_counter_ns,profile=None):
    raw=np.ascontiguousarray(raw,float);y=np.asarray(y,int);n=len(y)//W;raw=raw[:n*W];y=y[:n*W];c=Config(warmup=WARMUP)
    assert n>WARMUP+2 and method in ESTIMATE and mode in ('direct','transaction')
    clock=feedback(len(y),c,11) if clock is None else clock
    count=(n-WARMUP-1)*W
    b=MeasuredBudget(int(cap*count),cpu,wall);seen=np.zeros(len(y),bool);issued=np.full(len(y),-1,int);cache=np.empty((len(y),raw.shape[1]+1));seen_features=np.zeros(len(y),bool)
    def scale_setup():
        mu=raw[:WARMUP*W].mean(0);sd=raw[:WARMUP*W].std(0);return mu,np.where(sd>0,sd,1.)
    (mu,sd),_=b.perform('scale','setup',0,scale_setup,mandatory=True)
    def expose(ids):
        ids=np.asarray(ids,int);cache[ids,:-1]=np.clip((raw[ids]-mu)/sd,-8,8);cache[ids,-1]=1;seen_features[ids]=True
    initial=clock.arrived(WARMUP-1)
    def initialize():
        expose(np.arange(WARMUP*W));assert seen_features[initial].all()
        if method=='sgd':return train(np.zeros(cache.shape[1]),cache[initial],y[initial],20) if len(initial) else np.zeros(cache.shape[1])
        model=forest.ARFClassifier(n_models=10,max_depth=8,seed=11)
        for j in initial:model.learn_one(dict(enumerate(cache[j,:-1])),int(y[j]))
        return model
    model,ev=b.perform('initialize','setup',0,initialize,mandatory=True);assert ev.outcome=='committed';seen[initial]=True
    rows=[];recent=[];version=0;order=np.argsort(clock.label_time,kind='stable');cursor=0
    for t in range(WARMUP,n-1):
        # A deadline of 20ms per block is an exploratory engineering parameter;
        # no claim about production arrivals. Only optional training can be rejected.
        start_wall=wall();deadline=start_wall+20_000_000
        def monitor():
            nonlocal cursor,recent
            ids=np.arange(t*W,(t+1)*W);expose(ids[~seen_features[ids]])
            arrived=[]
            while cursor<len(order) and clock.label_time[order[cursor]]<=t:
                j=int(order[cursor]);cursor+=1;recent.append(j)
                if not seen[j]:seen[j]=True;arrived.append(j)
            recent=sorted(recent)[-W:];assert all(seen_features[j] and clock.label_time[j]<=t for j in recent+arrived)
            return arrived,list(recent) if method=='sgd' else arrived
        (arrived,used),e=b.perform(f'{t}:monitor','monitor',0,monitor,mandatory=True);assert e.outcome=='committed'
        def fit(m):
            if method=='sgd':
                z=cache[used];g=z.T@(expit(z@m)-y[used])/len(used);g[:-1]+=.001*m[:-1];return m-.05*g
            for j in used:m.learn_one(dict(enumerate(cache[j,:-1])),int(y[j]))
            return m
        if not used:
            _,e=b.perform(f'{t}:empty','adaptation',0,lambda:None,mandatory=True);outcome='no_labels'
        elif mode=='transaction':
            # Keep a prospective allowance for mandatory work in remaining blocks.
            # This is heuristic, not a certified bound. Rejected work is charged.
            reserve=(n-t-1)*W*2_000
            bound=ESTIMATE[method]
            available=b.remaining
            if profile is not None:
                # Include actual uncharged orchestration elapsed so far. Reserve
                # the validation-calibrated mandatory and closing work estimate.
                reserve=(n-t-1)*profile['mandatory_per_block_ns']+profile['closing_ns']
                bound=profile['update_ns']
                available=b.capacity_ns-(cpu()-b.start_cpu)
            if available-reserve<bound:
                _,e=b.perform(f'{t}:reserve','admission',max(0,b.remaining)+1,lambda:None)
            else:model,e=b.transact(f'{t}:update',model,bound,fit,deadline_ns=deadline)
            outcome=e.outcome;version+=int(outcome=='committed')
        else:
            model,e=b.perform(f'{t}:update','adaptation',ESTIMATE[method],lambda:fit(model),mandatory=True);assert e.outcome=='committed';outcome=e.outcome;version+=1
        target=np.arange((t+1)*W,(t+2)*W)
        def predict():
            expose(target)
            if method=='sgd':return (cache[target]@model>=0).astype(int)
            return np.array([int(v) if (v:=model.predict_one(dict(enumerate(cache[j,:-1])))) is not None else 0 for j in target],int)
        pred,e=b.perform(f'{t}:predict','prediction',0,predict,mandatory=True);assert e.outcome=='committed';issued[target]=pred
        rows.append({'t':t,'arrived':arrived,'attempted':used,'committed':used if outcome=='committed' else [],'outcome':outcome,'model_version':version,'target':target.tolist(),'predictions':pred.tolist(),'block_deadline_missed':wall()>deadline})
    def score():
        ids=np.flatnonzero(issued>=0);assert len(ids)==count;p=issued[ids];a=y[ids];return dict(records=count,errors=int((p!=a).sum()),tp=int(((p==1)&(a==1)).sum()),fp=int(((p==1)&(a==0)).sum()),fn=int(((p==0)&(a==1)).sum()),tn=int(((p==0)&(a==0)).sum()))
    metrics,e=b.perform('score','retrospective_scoring',0,score,mandatory=True);assert e.outcome=='committed'
    _,e=b.perform('encode','ledger_encoding',0,lambda:json.dumps(rows,separators=(',',':')),mandatory=True);assert e.outcome=='committed'
    account=b.close();events=account.pop('events');assert sum(e['actual_cpu_ns'] for e in events)+account['unattributed_cpu_ns']==account['measured_total_cpu_ns']
    from collections import Counter
    outcomes=Counter(r['outcome'] for r in rows)
    summary=dict(method=method,mode=mode,cap_ns_per_record=cap,**metrics,**account,committed_updates=outcomes['committed'],denied_updates=outcomes['denied_budget']+outcomes['denied_deadline'],failed_updates=outcomes['failed'],late_updates=outcomes['late'],overrun_updates=outcomes['overrun'],block_deadline_misses=sum(r['block_deadline_missed'] for r in rows),cpu_ns_per_record=account['measured_total_cpu_ns']/count)
    return summary,rows,events

def run(inputs,archive,out):
    out.mkdir(parents=True,exist_ok=False);deps=dependencies();load0=time.process_time_ns();streams=load_raw(inputs,archive);load_cpu=time.process_time_ns()-load0
    if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    results=[];ledgers=[]
    for dom,(x,y) in streams.items():
        e=int(.75*(len(y)//W))*W;raw=np.ascontiguousarray(x[e:,:-1]);truth=y[e:]
        for cap in CAPS:
            for method in ESTIMATE:
                for mode in ('direct','transaction'):
                    r,rows,events=replay(raw,truth,method,mode,cap);r['domain']=dom;results.append(r);ledgers.append(dict(summary=r,steps=rows,events=events));print(dom,cap,method,mode,r['errors'],r['committed_updates'],r['observed_overrun_ns'],flush=True)
    p=out/'ledgers.jsonl.gz';t=time.process_time_ns()
    with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:
        for row in ledgers:f.write((json.dumps(row,separators=(',',':'))+'\n').encode())
    serialization_cpu=time.process_time_ns()-t
    pd.DataFrame(results).to_csv(out/'runs.csv',index=False)
    summary=dict(scope='development only; 32 replay trajectories; single timing repetition; measured estimates not hard caps; transaction policy timing-dependent',dependencies=deps,shared_input_load_cpu_ns=load_cpu,external_gzip_cpu_ns=serialization_cpu,run_count=len(results),observed_total_cap_violations=sum(r['observed_overrun_ns']>0 for r in results),ledger_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.out)
