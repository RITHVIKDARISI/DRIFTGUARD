"""Development-only official adaptive-tree shadow expert with measured optional admission."""
import argparse,gzip,hashlib,json,os,time
from pathlib import Path
from dataclasses import dataclass,asdict
from collections import deque
import numpy as np,pandas as pd
from scipy.special import expit
from river import forest, tree
from replay_v2 import Config,feedback
from raw_boundary_audit import load_raw
from threshold_benefit_v1 import transfer_sources
from development_benefit import train
from measured_transaction import MeasuredBudget
from official_arf_audit import dependencies
W=32; WARM=12; CAPS=(100000,500000)
@dataclass(frozen=True)
class Spec:
    mode:str
    eta:float=.05
    rate:float=.2
    margin:float=0.
    interval:int=1
BASE=[Spec('sgd',eta=.05)] # pinned earlier validation-selected eta
TREES=[Spec('hat',rate=g) for g in (32,128)]
GRID=[Spec(m,rate=g,margin=a,interval=1) for m,g,a in [('always',32,0),('always',128,0),('gate',32,0),('gate',128,0),('gate',32,.02),('gate',128,.02)]]
def replay(raw,y,s,cap,clock=None,cpu=time.process_time_ns,wall=time.perf_counter_ns,profile=None):
    raw=np.ascontiguousarray(raw,float);n=len(y)//W;raw=raw[:n*W];y=np.asarray(y[:n*W],int);assert n>WARM+2
    clock=feedback(len(y),Config(warmup=WARM),11) if clock is None else clock
    count=(n-WARM-1)*W;b=MeasuredBudget(cap*count,cpu,wall);d=raw.shape[1];hy=s.mode in ('gate','always')
    seen=np.zeros(len(y),bool);x=np.zeros((len(y),d+1));served=np.full(len(y),-1,int);linear=served.copy();shadow=served.copy()
    mu=raw[:WARM*W].mean(0);sd=raw[:WARM*W].std(0);sd=np.where(sd>0,sd,1.)
    def expose(ids):
        a=np.clip((raw[ids]-mu)/sd,-8,8);x[ids,:-1]=a;x[ids,-1]=1;seen[ids]=True
    initial=clock.arrived(WARM-1)
    def new_hat():
        h=tree.HoeffdingAdaptiveTreeClassifier(grace_period=int(s.rate),max_depth=8,seed=11)
        for j in initial:h.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
        return h
    def init():
        expose(np.arange(WARM*W))
        if s.mode=='arf':
            m=forest.ARFClassifier(n_models=10,max_depth=8,seed=11)
            for j in initial:m.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
            return m
        if s.mode=='hat':return new_hat()
        return train(np.zeros(d+1),x[initial],y[initial],20) if len(initial) else np.zeros(d+1)
    m,e=b.perform('init','setup',0,init,mandatory=True);assert e.outcome=='committed';v=None
    if hy:
        v,e=b.perform('init_shadow','setup',0,new_hat,mandatory=True);assert e.outcome=='committed'
    order=np.argsort(clock.label_time,kind='stable');cursor=0;recent=[];history=deque(maxlen=8*W);rows=[]
    for t in range(WARM,n-1):
        deadline=wall()+20_000_000
        def observe():
            nonlocal cursor,recent
            ids=np.arange(t*W,(t+1)*W);expose(ids[~seen[ids]]);arr=[]
            while cursor<len(order) and clock.label_time[order[cursor]]<=t:
                j=int(order[cursor]);cursor+=1;recent.append(j)
                if clock.label_time[j]>=WARM:arr.append(j)
                if hy and shadow[j]>=0:history.append(int(linear[j]!=y[j])-int(shadow[j]!=y[j]))
            recent=sorted(recent)[-W:];assert all(seen[j] and clock.label_time[j]<=t for j in recent+arr)
            gain=float(np.mean(history)) if history else 0.;use=hy and (s.mode=='always' or (len(history)>=W and gain>s.margin));return arr,list(recent),gain,use
        (arr,ids,gain,use),e=b.perform(f'{t}:monitor','monitor',0,observe,mandatory=True);assert e.outcome=='committed'
        def base_update():
            if s.mode in ('arf','hat'):
                for j in arr:m.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
                return m
            if not ids:return m
            a=x[ids];g=a.T@(expit(a@m)-y[ids])/len(ids);g[:-1]+=.001*m[:-1];return m-s.eta*g
        m,e=b.perform(f'{t}:base','base_update',0,base_update,mandatory=True);assert e.outcome=='committed'
        outcome='not_due'
        if hy and arr and (t-WARM)%s.interval==0:
            def update(candidate):
                for j in arr:candidate.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
                return candidate
            reserve=(n-t-1)*(profile['mandatory'] if profile else 1000000)+(profile['closing'] if profile else 2000000);bound=profile['optional'] if profile else 5000000
            if b.capacity_ns-(cpu()-b.start_cpu)-reserve<bound:_,e=b.perform(f'{t}:optional','admission',max(0,b.remaining)+1,lambda:None)
            else:v,e=b.transact(f'{t}:optional',v,bound,update,deadline_ns=deadline)
            outcome=e.outcome
        target=np.arange((t+1)*W,(t+2)*W)
        def predict():
            expose(target)
            if s.mode in ('arf','hat'):
                p=np.array([int(k) if (k:=m.predict_one(dict(enumerate(x[j,:-1])))) is not None else 0 for j in target],int);return p,p,p
            a=x[target]@m;p=(a>=0).astype(int);r=np.array([int(k) if (k:=v.predict_one(dict(enumerate(x[j,:-1])))) is not None else 0 for j in target],int) if hy else p;return (r if use else p),p,r
        (p,l,r),e=b.perform(f'{t}:predict','prediction',0,predict,mandatory=True);assert e.outcome=='committed';served[target]=p;linear[target]=l;shadow[target]=r
        rows.append(dict(t=t,arrived=arr,train_ids=arr if s.mode in ('arf','hat') else ids,target=target.tolist(),pred=p.tolist(),linear=l.tolist(),shadow=r.tolist(),gain=gain,support=len(history),use=bool(use),optional=outcome,deadline_missed=wall()>deadline))
    def score():
        ids=np.flatnonzero(served>=0);assert len(ids)==count;p=served[ids];a=y[ids];tp=int(((p==1)&(a==1)).sum());fp=int(((p==1)&(a==0)).sum());fn=int(((p==0)&(a==1)).sum());return dict(records=count,errors=fp+fn,tp=tp,fp=fp,fn=fn,tn=count-tp-fp-fn,f1=2*tp/max(1,2*tp+fp+fn),linear_errors=int((linear[ids]!=a).sum()),shadow_errors=int((shadow[ids]!=a).sum()))
    metrics,e=b.perform('score','retrospective_scoring',0,score,mandatory=True);assert e.outcome=='committed';_,e=b.perform('encode','ledger_encoding',0,lambda:json.dumps(rows,separators=(',',':')),mandatory=True);assert e.outcome=='committed';account=b.close();events=account.pop('events');assert sum(e['actual_cpu_ns'] for e in events)+account['unattributed_cpu_ns']==account['measured_total_cpu_ns']
    result=dict(spec=str(s),mode=s.mode,cap=cap,**metrics,**account,cpu_per_record=account['measured_total_cpu_ns']/count,selected_blocks=sum(r['use'] for r in rows),optional_commits=sum(r['optional']=='committed' for r in rows),optional_denials=sum(r['optional'].startswith('denied') for r in rows),optional_overruns=sum(r['optional']=='overrun' for r in rows),deadline_misses=sum(r['deadline_missed'] for r in rows))
    return result,rows,events
class Tick:
    def __init__(self):self.n=0
    def __call__(self):self.n+=100;return self.n
def causal(raw,y,s,c):
    n=min(len(y)//W,64)*W;raw=raw[:n].copy();y=y[:n].copy();t=WARM+4;cl=feedback(n,c,11);xx=raw.copy();yy=y.copy();xx[cl.feature_time>t]+=999;yy[cl.label_time>t]=1-yy[cl.label_time>t]
    def get(x,y):return replay(x,y,s,CAPS[1],cl,Tick(),Tick())[1]
    assert [r for r in get(raw,y) if r['t']<t]==[r for r in get(xx,yy) if r['t']<t],s

def profile_for(records):
    stage=[];close=[];opt=[]
    for r,rows,events in records:
        by={};res=r['unattributed_cpu_ns']/len(rows)
        for e in events:
            if e['stage'] in ('monitor','prediction','base_update'):t=e['key'].split(':')[0];by[t]=by.get(t,0)+e['actual_cpu_ns']
            if e['stage']=='adaptation' and not e['outcome'].startswith('denied'):opt.append(e['actual_cpu_ns'])
        stage.extend(v+res for v in by.values());close.append(sum(e['actual_cpu_ns'] for e in events if e['stage'] in ('retrospective_scoring','ledger_encoding'))+2*res)
    return dict(mandatory=int(np.ceil(1.5*max(stage))),closing=int(np.ceil(1.5*max(close))),optional=max(5000000,int(np.ceil(1.5*max(opt,default=0)))))

def run(inputs,archive,datasets,out):
    out.mkdir(parents=True,exist_ok=False);deps=dependencies();streams={k:(x[:,:-1],y) for k,(x,y) in load_raw(inputs,archive).items()};new,src=transfer_sources(datasets)
    if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    protocol=dict(scope='all six histories already exposed development only',caps=CAPS,block=W,warmup=WARM,delay=1,base=[asdict(s) for s in BASE],tree_grid=[asdict(s) for s in TREES],grid=[asdict(s) for s in GRID],arf=dict(trees=10,depth=8,seed=11),gate='>=3% equal-history mean relative reduction against best feasible reference, no >5% worse single history, all observed caps respected',selection='fixed prior validation-selected SGD and ARF; standalone HAT, gate and always selected by mean validation error; same measured cap; reserve calibrated on validation; no retuning on evaluation',source=src)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');rows=[];led=[];cal={}
    def episode(x,y,stage):
        n=len(y)//W;a=int(n*.6)*W;b=int(n*.75)*W;return (x[a:b],y[a:b]) if stage=='validation' else (x[b:],y[b:])
    def do(dom,x,y,s,stage,cap,profile=None):
        r,l,e=replay(x,y,s,cap,profile=profile);r.update(domain=dom,stage=stage);rows.append(r);led.append(dict(summary=r,steps=l,events=e));return r,l,e
    def val(s):
        rec=[do(dom,*episode(x,y,'validation'),s,'validation',CAPS[0]) for dom,(x,y) in streams.items()];cal[str(s)]=rec;return float(np.mean([r['errors']/r['records'] for r,_,_ in rec]))
    rates={str(s):val(s) for s in BASE};base=min(BASE,key=lambda s:rates[str(s)]);arf=Spec('arf');rates[str(arf)]=val(arf);rates.update({str(s):val(s) for s in TREES});hat=min(TREES,key=lambda s:rates[str(s)]);grid=[Spec(s.mode,base.eta,s.rate,s.margin,s.interval) for s in GRID];rates.update({str(s):val(s) for s in grid});gate=min((s for s in grid if s.mode=='gate'),key=lambda s:rates[str(s)]);always=min((s for s in grid if s.mode=='always'),key=lambda s:rates[str(s)]);chosen=[base,arf,hat,always,gate];profiles={str(s):profile_for(cal[str(s)]) for s in (always,gate)}
    lock=dict(selected=[asdict(s) for s in chosen],validation_rates=rates,profiles=profiles,validation_cpu_eligible={str(s):all(r['observed_overrun_ns']==0 for r,_,_ in cal[str(s)]) for s in chosen});(out/'selection.json').write_text(json.dumps(lock,indent=2)+'\n');print('selection',lock,flush=True)
    for dom,(x,y) in {**streams,**new}.items():
        x,y=episode(x,y,'evaluation') if dom in streams else (x,y)
        for s in chosen:
            for cap in CAPS:do(dom,x,y,s,'evaluation',cap,profiles.get(str(s)))
        print('evaluation',dom,flush=True)
    checks=0
    for dom,(x,y) in {**streams,**new}.items():
        for s in chosen:
            for c in (Config(warmup=WARM),Config(warmup=WARM,delay=2,variable=True,missing=.3)):causal(x,y,s,c);checks+=1
    df=pd.DataFrame(rows);df.to_csv(out/'runs.csv',index=False);paired=[]
    for (dom,cap),g in df[df.stage=='evaluation'].groupby(['domain','cap']):
        a=g[g['mode']=='sgd'].iloc[0];f=g[g['mode']=='arf'].iloc[0];h=g[g['mode']=='hat'].iloc[0];feasible=[r for r in (a,f,h) if r.observed_overrun_ns==0];ref=min(feasible,key=lambda r:r.errors) if feasible else None
        for _,r in g.iterrows():paired.append(dict(domain=dom,cap=int(cap),mode=r['mode'],errors=int(r.errors),records=int(r.records),sgd_errors=int(a.errors),arf_errors=int(f.errors),reference=None if ref is None else ref['mode'],reference_errors=None if ref is None else int(ref.errors),rel_sgd=(a.errors-r.errors)/max(1,a.errors),rel_arf=(f.errors-r.errors)/max(1,f.errors),rel_best=None if ref is None else (ref.errors-r.errors)/max(1,ref.errors),cpu_per_record=r.cpu_per_record,overrun_ns=int(r.observed_overrun_ns),selected_blocks=int(r.selected_blocks),optional_commits=int(r.optional_commits)))
    p=pd.DataFrame(paired);p.to_csv(out/'paired.csv',index=False)
    with gzip.GzipFile(filename=str(out/'ledgers.jsonl.gz'),mode='wb',mtime=0) as f:
        for r in led:f.write((json.dumps(r,separators=(',',':'))+'\n').encode())
    agg=p.groupby(['mode','cap']).agg(mean_rel_sgd=('rel_sgd','mean'),mean_rel_arf=('rel_arf','mean'),mean_rel_best=('rel_best','mean'),worst_rel_best=('rel_best','min'),violations=('overrun_ns',lambda x:int((x>0).sum())),mean_cpu=('cpu_per_record','mean')).reset_index();agg.to_csv(out/'aggregate.csv',index=False)
    summary=dict(scope=protocol['scope'],dependencies=deps,validation_runs=int((df.stage=='validation').sum()),evaluation_runs=int((df.stage=='evaluation').sum()),causal_checks=checks,ledger_sha256=hashlib.sha256((out/'ledgers.jsonl.gz').read_bytes()).hexdigest(),selection=lock,aggregate=agg.to_dict('records'),limitations=['one timing run per condition; actual admission timing-dependent','same observed caps not hard equality; input loading, gzip serialization and offline selection outside replay cap','both shadow predictions and optional cloned HAT training charged; standalone HAT/ARF are mandatory training observed-cap controls, not enforced hard caps; not multi-horizon action estimator','all data exposed; short additional histories full episodes, four old tails; no independent inference'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('datasets',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.datasets,a.out)
