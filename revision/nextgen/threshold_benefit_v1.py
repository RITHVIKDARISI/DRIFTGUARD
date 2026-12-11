"""Development-only low-cost delayed paired action utility for threshold correction.
Same SGD model across policies; threshold correction is a new exploratory action,
not a replacement of the master-plan refit method or a superiority claim.
New transfer histories are permanently development-only.
"""
import argparse, hashlib, json, time
from pathlib import Path
from dataclasses import dataclass
from collections import deque
import numpy as np
import pandas as pd
from scipy.special import expit
from raw_boundary_audit import load_raw
from replay_v2 import Config, feedback, design
from development_benefit import train

# Protocol selected without examining new source labels. Small fixed search grid.
# Per-block bias from 8 blocks of previously issued base logits and arrived truth;
# gate based on differences between historical issued candidate predictions, not
# retrospectively selecting the threshold on those same labels.
@dataclass(frozen=True)
class Spec:
    mode:str
    eta:float=.05
    margin:float=.02
    support:int=32
    window_blocks:int=8

SPECS=[Spec('sgd',eta=e) for e in (.025,.05,.1,.2,.4)]
CANDIDATES=[Spec('always'),Spec('paired',margin=0.,support=32),Spec('paired',margin=.02,support=32),Spec('paired',margin=.05,support=32),Spec('paired',margin=.02,support=64)]

def replay(raw,y,c,s,clock=None,seed=11,trace=False):
    w=c.block;n=len(y)//w;raw=np.ascontiguousarray(raw[:n*w],dtype=float);y=np.asarray(y[:n*w],int);start=c.warmup
    assert n>start+2 and len(raw)==len(y);clock=feedback(len(y),c,seed) if clock is None else clock
    setup=time.process_time_ns();x=design(raw,c);initial=clock.arrived(start-1);d=x.shape[1];m=train(np.zeros(d),x[initial],y[initial],20) if len(initial) else np.zeros(d);setup=time.process_time_ns()-setup
    order=np.argsort(clock.label_time,kind='stable');cursor=0;seen=[];issued=np.full(len(y),np.nan);candidate=np.full(len(y),-1,int);served=np.full(len(y),-1,int);recent=deque(maxlen=s.window_blocks*w);led=[];mon=fit=pred=0;work=0;chosen=0;full_cpu=time.process_time_ns();full_wall=time.perf_counter_ns()
    for t in range(start,n-1):
        tick=time.process_time_ns();arr=[]
        while cursor<len(order) and clock.label_time[order[cursor]]<=t:
            j=int(order[cursor]);cursor+=1;seen.append(j)
            if np.isfinite(issued[j]):arr.append(j)
        seen=sorted(seen)[-w:];ids=np.asarray(seen,int)
        assert all(clock.label_time[j]<=t for j in arr) and (not len(ids) or np.all(clock.label_time[ids]<=t))
        bias=0.;use=False;gain=0.;support=0
        if s.mode!='sgd':
            for j in arr:recent.append((float(issued[j]),int(y[j]),int(candidate[j])))
            if recent:
                a=np.asarray(recent,float);p=expit(a[:,0]);res=a[:,1]-p
                # One regularized intercept Newton step; bounded to prevent extreme correction.
                bias=float(np.clip(res.sum()/(np.sum(p*(1-p))+max(1.,.05*len(a))),-2.,2.))
                gain=float(np.mean(((a[:,0]>=0)!=a[:,1]).astype(int)-(a[:,2]!=a[:,1]).astype(int)))
                support=len(a);use=s.mode=='always' or (support>=s.support and gain>s.margin)
                work+=12*len(a)+16
        mon+=time.process_time_ns()-tick;tick=time.process_time_ns()
        if len(ids):
            z=x[ids];g=z.T@(expit(z@m)-y[ids])/len(ids);g[:-1]+=.001*m[:-1];m=m-s.eta*g
        fit+=time.process_time_ns()-tick;tick=time.process_time_ns();ids=np.arange((t+1)*w,(t+2)*w);z=x[ids]@m;issued[ids]=z
        if s.mode!='sgd':candidate[ids]=(z+bias>=0);work+=2*w
        served[ids]=candidate[ids] if use else (z>=0);chosen+=int(use);pred+=time.process_time_ns()-tick
        if trace:led.append((t,tuple(arr),float(bias),float(gain),support,use,tuple(served[ids]),tuple(issued[ids]),tuple(candidate[ids])))
    elapsed=time.process_time_ns()-full_cpu;wall=time.perf_counter_ns()-full_wall;target=np.flatnonzero(served>=0);p=served[target];truth=y[target];tp=int(((p==1)&(truth==1)).sum());fp=int(((p==1)&(truth==0)).sum());fn=int(((p==0)&(truth==1)).sum());tn=len(p)-tp-fp-fn
    return dict(errors=fp+fn,records=len(p),tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/max(1,2*tp+fp+fn),selected_blocks=chosen,monitor_proxy=work,monitor_cpu_ns=mon,fit_cpu_ns=fit,pred_cpu_ns=pred,online_cpu_ns=elapsed,wall_ns=wall,setup_cpu_ns=setup),led

def transfer_sources(dataset_dir):
    # New short histories chosen by source/task metadata, not observed results.
    # No new confirmation history accessed. SP500 target already refers to next day.
    p=dataset_dir/'sp500.csv.gz';a=pd.read_csv(p);dates=pd.to_datetime(a['date'],errors='raise');assert dates.is_monotonic_increasing and dates.is_unique
    tickers=['AAPL','AMZN','IBM','INTC','JNJ','JPM','KO','MSFT','WMT','XOM'];x=a[tickers].to_numpy(float);y=(a['next_day_return'].to_numpy(float)>0).astype(int)
    out={'SP500Direction':(x,y)};source={'SP500Direction':dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(y),task='next trading-day equal-weight portfolio return >0, features same-day ten returns',date_min=str(dates.min()),date_max=str(dates.max()))}
    p=dataset_dir/'water-flow.csv';a=pd.read_csv(p);dates=pd.to_datetime(a['Time'],utc=True,errors='raise');assert dates.is_monotonic_increasing and dates.is_unique
    v=a['Water flow [l/s]'].to_numpy(float);f=[];y=[]
    for j in range(24,len(v)-1):
        # Causal trailing quantities; no interpolation or centered window.
        past=v[j-23:j+1];f.append([v[j],v[j]-v[j-1],v[j]-v[j-6],past.mean(),past.std(),v[j]-past.mean(),np.sin(2*np.pi*dates.iloc[j].hour/24),np.cos(2*np.pi*dates.iloc[j].hour/24)]);y.append(int(v[j+1]>v[j]))
    out['WaterFlowDirection']=(np.asarray(f,float),np.asarray(y,int));source['WaterFlowDirection']=dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(y),task='next observed flow value strictly greater than current, causal past 24 observations',date_min=str(dates.min()),date_max=str(dates.max()),nonhourly_gaps=int((dates.diff().dropna()!=pd.Timedelta(hours=1)).sum()))
    for k,(x,y) in out.items():assert np.isfinite(x).all() and len(x)==len(y)
    return out,source

def causal(raw,y,c,s):
    cl=feedback(len(y),c,11);t=c.warmup+6;_,a=replay(raw,y,c,s,cl,trace=True);xx=raw.copy();yy=y.copy();xx[cl.feature_time>t]+=5000;yy[cl.label_time>t]=1-yy[cl.label_time>t];_,b=replay(xx,yy,c,s,cl,trace=True);assert [z for z in a if z[0]<t]==[z for z in b if z[0]<t]

def run(inputs,archive,dataset_dir,out):
    out.mkdir(parents=True,exist_ok=False);rows=[];streams={k:(x[:,:-1],y) for k,(x,y) in load_raw(inputs,archive).items()};c=Config(warmup=12);w=c.block
    # Validation selection on old known histories only; no repeated tuning on old tails.
    def ep(k):
        x,y=streams[k];n=len(y)//w;a=int(n*.6)*w;b=int(n*.75)*w;return x[a:b],y[a:b]
    def val(s):
        rr=[]
        for k in streams:
            x,y=ep(k);r,_=replay(x,y,c,s);rr.append(r['errors']/r['records']);rows.append(dict(domain=k,stage='old_validation',spec=str(s),method=s.mode,**r))
        return float(np.mean(rr))
    best=min(SPECS,key=val);base_rate=float(np.mean([r['errors']/r['records'] for r in rows if r['spec']==str(best)]));grid=[Spec(z.mode,best.eta,z.margin,z.support,z.window_blocks) for z in CANDIDATES];rates={str(s):val(s) for s in grid};always=grid[0];gate=min(grid[1:],key=lambda z:rates[str(z)])
    # Lock the exploratory transfer settings BEFORE reading the new source data.
    lock=dict(scope='development-only transfer study; never confirmation',sgd=str(best),always=str(always),paired=str(gate),old_validation_rates={str(best):base_rate,**rates},new_sources=['SP500Direction','WaterFlowDirection'],transfer_block=8,transfer_warmup=12,delay=1,seed=11,practical_gate=float(rates[str(gate)])<=.97*base_rate)
    (out/'development_transfer_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    new,sources=transfer_sources(dataset_dir);ct=Config(block=8,warmup=12);checks=0;paired=[]
    for k,(x,y) in new.items():
        # use first complete blocks, retain chronology; new histories are exposed dev data.
        n=len(y)//ct.block;x=x[:n*ct.block];y=y[:n*ct.block]
        for s in (best,always,gate):
            r,_=replay(x,y,ct,s);rows.append(dict(domain=k,stage='new_development_transfer',spec=str(s),method=s.mode,**r));causal(x,y,ct,s);causal(x,y,Config(block=8,warmup=12,delay=2,variable=True,missing=.3),s);checks+=2
        a=[z for z in rows if z['domain']==k];b=next(z for z in a if z['method']=='sgd')
        for r in a:paired.append(dict(domain=k,method=r['method'],errors=r['errors'],sgd_errors=b['errors'],records=r['records'],relative=(b['errors']-r['errors'])/max(1,b['errors']),monitor_proxy=r['monitor_proxy'],selected_blocks=r['selected_blocks']))
    pd.DataFrame(rows).to_csv(out/'trajectories.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired.csv',index=False);summary=dict(scope=lock['scope'],source_provenance=sources,old_validation_trajectories=sum(r['stage']=='old_validation' for r in rows),new_development_trajectories=len(paired),causal_checks=checks,selection=lock,paired=paired,limitations=['new threshold action exploratory; not claimed novel or final','two short real chronological histories permanently designated development; no confirmation','different block size for short histories; no pooling with old streams','no equal actual resource cap guarantee; measured timing descriptive','always and paired compute same candidate even when bypassed; SGD avoids candidate cost','historical comparison uses middle validation only; new transfer rates cannot be used to lock a superior method without further development evidence']);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('dataset_dir',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.dataset_dir,a.out)
