"""Official River ARF delayed replay and observed resource audit (development only).
No original-paper reproduction claim; no independent holdout. CPU caps are observed,
not hard bounds. Each run uses common raw records, warmup and label-release clock.
"""
import argparse, csv, hashlib, importlib.metadata as im, json, os, platform, random, resource, time
from dataclasses import dataclass, asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from scipy.special import expit
from raw_boundary_audit import load_raw
from replay_v2 import Config, feedback, design
from development_benefit import train
from river import forest
from packaging.requirements import Requirement

@dataclass(frozen=True)
class Spec:
    method: str
    eta: float=.05
    trees: int=3
    stride: int=1
    depth: int=8

SPECS=[Spec('sgd',eta=e) for e in (.025,.05,.1,.2,.4)]+[Spec('arf',trees=k,stride=s) for k,s in ((3,1),(5,1),(10,1),(3,2),(5,2))]
# Chosen before any run here: common observed total online CPU per target,
# not a deterministic hardware upper bound. Results beyond cap remain visible.
CAPS=(100_000,500_000) # ns per prediction record
W=32

def dependencies():
    v=im.version('river');assert v=='0.27.0',v
    rows={}
    for s in im.requires('river'):
        r=Requirement(s)
        if r.marker is None or r.marker.evaluate({'extra':''}):
            actual=im.version(r.name);assert r.specifier.contains(actual), (r.name,actual,str(r.specifier));rows[r.name]=actual
    return {'river':v,**rows}

def replay(raw,y,s,c=Config(warmup=12),clock=None,seed=11):
    w=c.block;n=len(y)//w;raw=np.ascontiguousarray(raw[:n*w]);y=np.asarray(y[:n*w],int);start=c.warmup;assert n>start+2
    clock=feedback(len(y),c,seed) if clock is None else clock
    t0=time.perf_counter_ns();p0=time.process_time_ns();x=design(raw,c)
    initial=clock.arrived(start-1);d=x.shape[1];init_n=0
    if s.method=='sgd':
        model=train(np.zeros(d),x[initial],y[initial],20) if len(initial) else np.zeros(d);init_n=len(initial)*20
    else:
        model=forest.ARFClassifier(n_models=s.trees,max_depth=s.depth,seed=seed)
        for j in initial:
            if int(j)%s.stride==0:model.learn_one(dict(enumerate(x[j,:-1])),int(y[j]));init_n+=1
    setup_wall=time.perf_counter_ns()-t0;setup_cpu=time.process_time_ns()-p0
    order=np.argsort(clock.label_time,kind='stable');cursor=0;recent=[];issued=np.full(len(y),-1,int);seen=set(int(j) for j in initial);ledger=[];trained=0;denied=0
    start_wall=time.perf_counter_ns();start_cpu=time.process_time_ns()
    for t in range(start,n-1):
        step_wall=time.perf_counter_ns();step_cpu=time.process_time_ns();p=time.process_time_ns();a=time.perf_counter_ns();arr=[]
        while cursor<len(order) and clock.label_time[order[cursor]]<=t:
            j=int(order[cursor]);cursor+=1
            if j not in seen:arr.append(j);seen.add(j)
            recent.append(j)
        recent=sorted(recent)[-w:];assert all(clock.label_time[j]<=t for j in recent+arr)
        monitor_cpu=time.process_time_ns()-p;monitor_wall=time.perf_counter_ns()-a
        p=time.process_time_ns();a=time.perf_counter_ns();used=[];skips=[]
        if s.method=='sgd':
            if recent:
                used=list(recent);z=x[used];g=z.T@(expit(z@model)-y[used])/len(used);g[:-1]+=.001*model[:-1];model=model-s.eta*g
        else:
            for j in arr:
                if j%s.stride==0:model.learn_one(dict(enumerate(x[j,:-1])),int(y[j]));used.append(j)
                else:skips.append(j)
        trained+=len(used);denied+=len(skips);update_cpu=time.process_time_ns()-p;update_wall=time.perf_counter_ns()-a
        p=time.process_time_ns();a=time.perf_counter_ns();ids=np.arange((t+1)*w,(t+2)*w)
        if s.method=='sgd':issued[ids]=(x[ids]@model>=0).astype(int)
        else:
            for j in ids:
                v=model.predict_one(dict(enumerate(x[j,:-1])));issued[j]=0 if v is None else int(v)
        pred_cpu=time.process_time_ns()-p;pred_wall=time.perf_counter_ns()-a
        # Logging and orchestration remain in total replay CPU; not hidden in stage sum.
        ledger.append(dict(t=t,arrived=arr,train_ids=used,skipped=skips,target_ids=ids.tolist(),predictions=issued[ids].tolist(),monitor_cpu_ns=monitor_cpu,update_cpu_ns=update_cpu,pred_cpu_ns=pred_cpu,monitor_wall_ns=monitor_wall,update_wall_ns=update_wall,pred_wall_ns=pred_wall,step_cpu_ns=time.process_time_ns()-step_cpu,step_wall_ns=time.perf_counter_ns()-step_wall))
    online_cpu=time.process_time_ns()-start_cpu;online_wall=time.perf_counter_ns()-start_wall
    ids=np.flatnonzero(issued>=0);pred=issued[ids];truth=y[ids];tp=int(((pred==1)&(truth==1)).sum());fp=int(((pred==1)&(truth==0)).sum());fn=int(((pred==0)&(truth==1)).sum());tn=len(ids)-tp-fp-fn
    stage=sum(r['monitor_cpu_ns']+r['update_cpu_ns']+r['pred_cpu_ns'] for r in ledger);assert stage<=online_cpu
    assert sum(len(r['train_ids']) for r in ledger)==trained and sum(len(r['skipped']) for r in ledger)==denied
    assert [j for r in ledger for j in r['target_ids']]==ids.tolist();assert sum(int(p!=y[j]) for r in ledger for j,p in zip(r['target_ids'],r['predictions']))==fp+fn
    result=dict(errors=fp+fn,records=len(ids),tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/max(1,2*tp+fp+fn),setup_cpu_ns=setup_cpu,setup_wall_ns=setup_wall,init_training_visits=init_n,online_cpu_ns=online_cpu,online_wall_ns=online_wall,monitor_cpu_ns=sum(r['monitor_cpu_ns'] for r in ledger),update_cpu_ns=sum(r['update_cpu_ns'] for r in ledger),pred_cpu_ns=sum(r['pred_cpu_ns'] for r in ledger),unattributed_cpu_ns=online_cpu-stage,train_calls=trained,skipped_calls=denied,p95_block_wall_ns=float(np.quantile([r['step_wall_ns'] for r in ledger],.95)),max_block_wall_ns=max(r['step_wall_ns'] for r in ledger),p95_prediction_block_wall_ns=float(np.quantile([r['pred_wall_ns'] for r in ledger],.95)),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return result,ledger

def task(args):
    domain,stage,rep,raw,y,s,c,cpu=args
    if cpu is not None:os.sched_setaffinity(0,{cpu})
    r,l=replay(raw,y,s,c);r.update(domain=domain,stage=stage,repeat=rep,spec=str(s),method=s.method,eta=s.eta,trees=s.trees,stride=s.stride,depth=s.depth,cpu=cpu)
    return r,l

def signature(l):
    return [(r['t'],r['arrived'],r['train_ids'],r['skipped'],r['target_ids'],r['predictions']) for r in l]

def causal_check(raw,y,s,c):
    cl=feedback(len(y),c,11);t=c.warmup+6;a,b=replay(raw,y,s,c,cl);xx=raw.copy();yy=y.copy();xx[cl.feature_time>t]+=10000;yy[cl.label_time>t]=1-yy[cl.label_time>t];_,z=replay(xx,yy,s,c,cl)
    assert [r for r in signature(b) if r[0]<t]==[r for r in signature(z) if r[0]<t]
    return True

def run(inputs,archive,out):
    out.mkdir(parents=True,exist_ok=False);deps=dependencies();t=time.perf_counter_ns();p=time.process_time_ns();streams={k:(x[:,:-1],y) for k,(x,y) in load_raw(inputs,archive).items()};load_wall=time.perf_counter_ns()-t;load_cpu=time.process_time_ns()-p
    c=Config(warmup=12);cpu=min(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
    jobs=[];episodes={}
    for dom,(x,y) in streams.items():
        n=len(y)//W;v=int(.6*n)*W;e=int(.75*n)*W;episodes[dom]={'validation':(x[v:e],y[v:e]),'evaluation':(x[e:],y[e:])}
        for s in SPECS:
            # 3 timing repetitions for validation, 5 for selected evaluation.
            for rep in range(3):jobs.append((dom,'validation',rep,*episodes[dom]['validation'],s,c,cpu))
    random.Random(20261211).shuffle(jobs);rows=[];eval_ledgers=[]
    # New spawned process per trajectory; sequential single CPU avoids concurrent timing contamination.
    ctx=get_context('spawn')
    with ProcessPoolExecutor(max_workers=1,mp_context=ctx,max_tasks_per_child=1) as ex:
        for j,(r,l) in enumerate(ex.map(task,jobs)):
            rows.append(r)
            if (j+1)%20==0:print('validation completed',j+1,'/',len(jobs),flush=True)
    df=pd.DataFrame(rows);keys=['domain','spec'];assert (df.groupby(keys)[['errors','records','train_calls']].nunique()==1).all().all()
    med=df.groupby(keys).agg(errors=('errors','first'),records=('records','first'),online_cpu_ns=('online_cpu_ns','median'),method=('method','first')).reset_index();med['rate']=med.errors/med.records;med['ns_per_record']=med.online_cpu_ns/med.records
    selection=[];jobs=[]
    for cap in CAPS:
        for family in ('sgd','arf'):
            q=med[med.method==family];a=q.groupby('spec').agg(rate=('rate','mean'),worst_cpu=('ns_per_record','max'));a=a[a.worst_cpu<=cap].sort_values(['rate','worst_cpu'],kind='stable')
            if not len(a):selection.append(dict(cap_ns_per_record=cap,method=family,eligible=False));continue
            name=a.index[0];s=next(s for s in SPECS if str(s)==name);selection.append(dict(cap_ns_per_record=cap,method=family,eligible=True,spec=name,validation_error_rate=float(a.loc[name,'rate']),validation_worst_cpu_ns_per_record=float(a.loc[name,'worst_cpu'])))
    # Deduplicate identical selected configurations across caps. All selection based on validation only.
    selected={z['spec'] for z in selection if z['eligible']}
    for dom,eps in episodes.items():
        for s in SPECS:
            if str(s) in selected:
                for rep in range(5):jobs.append((dom,'evaluation',rep,*eps['evaluation'],s,c,cpu))
    random.Random(20261212).shuffle(jobs)
    with ProcessPoolExecutor(max_workers=1,mp_context=ctx,max_tasks_per_child=1) as ex:
        for j,(r,l) in enumerate(ex.map(task,jobs)):
            rows.append(r)
            if r['repeat']==0:eval_ledgers.append({'domain':r['domain'],'spec':r['spec'],'result':r,'ledger':l})
            if (j+1)%10==0:print('evaluation completed',j+1,'/',len(jobs),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'runs.csv',index=False);q=df[df.stage=='evaluation'];assert (q.groupby(keys)[['errors','records','train_calls']].nunique()==1).all().all()
    agg=q.groupby(keys).agg(method=('method','first'),errors=('errors','first'),records=('records','first'),f1=('f1','first'),cpu_median=('online_cpu_ns','median'),cpu_max=('online_cpu_ns','max'),cpu_p95=('online_cpu_ns',lambda x:np.quantile(x,.95)),cpu_q1=('online_cpu_ns',lambda x:np.quantile(x,.25)),cpu_q3=('online_cpu_ns',lambda x:np.quantile(x,.75)),wall_median=('online_wall_ns','median'),rss_median=('peak_rss_kib','median'),p95_block_wall=('p95_block_wall_ns','median')).reset_index();agg.to_csv(out/'timing_summary.csv',index=False)
    paired=[]
    for cap in CAPS:
        ss={z['method']:z['spec'] for z in selection if z['eligible'] and z['cap_ns_per_record']==cap}
        if set(ss)!={'sgd','arf'}:continue
        for dom in streams:
            a=agg[(agg.domain==dom)&(agg.spec==ss['arf'])].iloc[0];b=agg[(agg.domain==dom)&(agg.spec==ss['sgd'])].iloc[0];assert a.records==b.records
            paired.append(dict(domain=dom,cap_ns_per_record=cap,arf_errors=int(a.errors),sgd_errors=int(b.errors),relative=(b.errors-a.errors)/max(1,b.errors),arf_median_cpu_ns_per_record=a.cpu_median/a.records,sgd_median_cpu_ns_per_record=b.cpu_median/b.records,arf_repeat_violations=int((q[(q.domain==dom)&(q.spec==ss['arf'])].online_cpu_ns>cap*a.records).sum()),sgd_repeat_violations=int((q[(q.domain==dom)&(q.spec==ss['sgd'])].online_cpu_ns>cap*b.records).sum())))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    with (out/'evaluation_ledgers.jsonl').open('w') as f:
        for z in eval_ledgers:f.write(json.dumps(z,separators=(',',':'))+'\n')
    checks=0
    for dom,eps in episodes.items():
        for s in SPECS:
            if str(s) in selected:
                for cc in (c,Config(warmup=12,delay=2,variable=True,missing=.3)):
                    raw,y=eps['evaluation'];assert causal_check(raw,y,s,cc);checks+=1
    summary=dict(scope='exposed historical development, official River ARF delayed-wrapper comparison, not original paper replication; observed CPU eligibility only',dependencies=deps,platform=platform.platform(),python=platform.python_version(),load_cpu_ns=load_cpu,load_wall_ns=load_wall,validation_runs=int((df.stage=='validation').sum()),evaluation_runs=int((df.stage=='evaluation').sum()),causal_checks=checks,ledger_count=len(eval_ledgers),selection=selection,paired=paired,mean_relative=float(np.mean([z['relative'] for z in paired])) if paired else None)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.out)
