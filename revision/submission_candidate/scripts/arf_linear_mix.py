"""Exploratory delayed ARF/SGD mixture on exposed development histories.
Both experts run continuously in mixtures. CPU eligibility is observational, not a hard cap.
"""
import argparse,gzip,json,time,os,hashlib
from pathlib import Path
from collections import deque
import numpy as np,pandas as pd
from scipy.special import expit
from river import forest
from state_selector_audit import data,episode
from live_selector import Tick,clock
W=32;WARM=12;CAPS=(100000,500000);BASE=('sgd','arf');GRID=('mix25','mix50','hedge','switch')

def replay(raw,y,mode,cap,stress=False,cpu=time.process_time_ns,wall=time.perf_counter_ns):
    raw=np.ascontiguousarray(raw,float);n=len(y)//W;y=np.asarray(y[:n*W],int);raw=raw[:len(y)];ft,lt=clock(len(y),stress);count=(n-WARM-1)*W;assert count>0
    st=cpu();ws=wall();events=[];rows=[];order=np.argsort(lt,kind='stable');cursor=0;seen=[];prior=deque(maxlen=8*W);issued=np.full((len(y),2),np.nan);x=np.zeros((len(y),raw.shape[1]+1));lin=mode!='arf';arf=mode!='sgd';mix=lin and arf
    def event(key,fn):
        t=cpu();w=wall();v=fn();events.append(dict(key=key,cpu_ns=cpu()-t,wall_ns=wall()-w));return v
    def setup():
        mu=raw[:WARM*W].mean(0);sd=raw[:WARM*W].std(0);sd=np.where(sd>0,sd,1.)
        def expose(ids):x[ids,:-1]=np.clip((raw[ids]-mu)/sd,-8,8);x[ids,-1]=1
        expose(np.arange(WARM*W));ids=np.flatnonzero(lt<=WARM-1);m=np.zeros(x.shape[1]) if lin else None
        if lin and len(ids):
            for _ in range(20):
                g=x[ids].T@(expit(x[ids]@m)-y[ids])/len(ids);g[:-1]+=.001*m[:-1];m-=.1*g
        a=forest.ARFClassifier(n_models=10,max_depth=8,seed=11) if arf else None
        if arf:
            for j in ids:a.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
        return expose,m,a
    expose,m,a=event('setup',setup)
    for t in range(WARM,n-1):
        deadline=wall()+20_000_000
        def observe():
            nonlocal cursor,seen
            expose(np.arange(t*W,(t+1)*W));arr=[]
            while cursor<len(order) and lt[order[cursor]]<=t:
                j=int(order[cursor]);cursor+=1;seen.append(j)
                if lt[j]>=WARM:arr.append(j)
                if mix and np.isfinite(issued[j]).all():
                    p=np.clip(issued[j],1e-6,1-1e-6);z=int(y[j]);loss=-np.log(p if z else 1-p);prior.append((float(loss[0]-loss[1]),int((p[0]>=.5)!=z)-int((p[1]>=.5)!=z)))
            seen=sorted(seen)[-W:];assert all(lt[j]<=t and ft[j]<=t for j in seen+arr);return arr,list(seen)
        arr,ids=event(f'{t}:observe',observe)
        def update():
            nonlocal m
            if arf:
                for j in arr:a.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
            if lin and ids:
                z=x[ids];g=z.T@(expit(z@m)-y[ids])/len(ids);g[:-1]+=.001*m[:-1];m=m-.05*g
        event(f'{t}:update',update);target=np.arange((t+1)*W,(t+2)*W)
        def predict():
            expose(target);l=expit(x[target]@m) if lin else None
            if arf:
                probs=[a.predict_proba_one(dict(enumerate(x[j,:-1]))) for j in target];q=np.array([float(v.get(1,0)) for v in probs]);ap=np.array([int(max(v,key=v.get)) if v else 0 for v in probs])
            else:q=ap=None
            if mode=='sgd':return (l>=.5).astype(int),l,None,1.
            if mode=='arf':return ap,None,q,0.
            if mode=='mix25':w=.25
            elif mode=='mix50':w=.5
            elif mode=='hedge':w=float(expit(-4*np.mean([v[0] for v in prior]))) if len(prior)>=W else 0.
            elif mode=='switch':w=float(len(prior)>=W and np.mean([v[1] for v in prior])<-.02)
            else:raise ValueError(mode)
            p=ap if w==0 else (l>=.5).astype(int) if w==1 else (w*l+(1-w)*q>=.5).astype(int)
            issued[target,0]=l;issued[target,1]=q;return p,l,q,w
        p,l,q,w=event(f'{t}:predict',predict)
        rows.append(dict(t=t,arrived=arr,linear_train_ids=ids if lin else [],arf_train_ids=arr if arf else [],target=target.tolist(),pred=p.tolist(),linear_p=l.tolist() if lin else None,arf_p=q.tolist() if arf else None,linear_weight=w,deadline_missed=wall()>deadline))
    def score():
        p=np.concatenate([r['pred'] for r in rows]);z=y[np.concatenate([r['target'] for r in rows])];tp=int(((p==1)&(z==1)).sum());fp=int(((p==1)&(z==0)).sum());fn=int(((p==0)&(z==1)).sum());tn=len(p)-tp-fp-fn;return dict(records=len(p),errors=fp+fn,tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/max(1,2*tp+fp+fn))
    s=event('score',score);event('encode',lambda:json.dumps(rows,separators=(',',':')));elapsed=cpu()-st;wt=wall()-ws;res=elapsed-sum(e['cpu_ns'] for e in events);assert res>=0
    return dict(summary=dict(mode=mode,cap=cap,**s,cpu_ns=elapsed,wall_ns=wt,cpu_per_record=elapsed/count,residual_ns=res,overrun_ns=max(0,elapsed-cap*count),deadline_misses=sum(r['deadline_missed'] for r in rows)),steps=rows,events=events)

def main(inputs,archive,datasets,out,part):
    out.mkdir(parents=True,exist_ok=True);d=data(inputs,archive,datasets);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});rng=np.random.default_rng(20261215);allr=[]
    if part=='validation':
        protocol=dict(scope='development only; no new holdout',modes=BASE+GRID,caps=CAPS,selection='four original middle episodes; eligible if observed CPU/record <= cap on all; lowest equal-history error rate; grid order tie',evaluation='six exposed histories; one trajectory per selected mode/cap',weight='fixed .25/.5, hedge sigmoid -4 mean arrived logloss difference, switch if arrived linear error advantage >.02, window 8 blocks/support32',mandatory='both experts updated and predicted; CPU eligibility not hard cap',deadline_ns=20000000)
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');jobs=[(dom,CAPS[1],m) for dom in list(d)[:4] for m in BASE+GRID]
    elif part=='checks':
        checks=0
        for dom,(x,y) in d.items():
            k=min(48,len(y)//W)*W;x=np.ascontiguousarray(x[:k]);y=y[:k].copy()
            for stress in (False,True):
                ft,lt=clock(len(y),stress);t=WARM+4;xx=x.copy();yy=y.copy();xx[ft>t]+=999;yy[lt>t]=1-yy[lt>t]
                for m in BASE+GRID:
                    a=replay(x,y,m,CAPS[1],stress,Tick(),Tick());b=replay(xx,yy,m,CAPS[1],stress,Tick(),Tick());assert [s for s in a['steps'] if s['t']<t]==[s for s in b['steps'] if s['t']<t],(dom,m,stress);checks+=1
        (out/'checks.json').write_text(json.dumps(dict(causal_checks=checks))+'\n');print('checks',checks);return
    else:
        sel=json.loads((out/'selection.json').read_text());jobs=[(part,c,m) for c in CAPS for m in BASE+((sel[str(c)]['selected'],) if sel[str(c)]['selected'] else ())]
    rng.shuffle(jobs)
    for dom,c,m in jobs:
        stage='validation' if part=='validation' else 'evaluation';x,y=episode(d,dict(domain=dom,stage=stage));r=replay(x,y,m,c);r['summary'].update(domain=dom,stage=stage);allr.append(r);print(dom,c,m,r['summary']['errors'],r['summary']['overrun_ns'],flush=True)
    with gzip.GzipFile(filename=str(out/f'{part}.jsonl.gz'),mode='wb',mtime=0) as f:
        for r in allr:f.write((json.dumps(r,separators=(',',':'))+'\n').encode())
    if part=='validation':
        v=pd.DataFrame([r['summary'] for r in allr]);selection={}
        for c in CAPS:
            stats={m:dict(rate=float((g.errors/g.records).mean()),max_cpu=float(g.cpu_per_record.max()),eligible=bool((g.cpu_per_record<=c).all())) for m,g in v.groupby('mode')};elig=[m for m in GRID if stats[m]['eligible']];selection[str(c)]=dict(selected=min(elig,key=lambda m:(stats[m]['rate'],GRID.index(m))) if elig else None,reference=min([m for m in BASE if stats[m]['eligible']],key=lambda m:stats[m]['rate']),stats=stats)
        (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n');print('selection',[(c,z['selected'],z['reference']) for c,z in selection.items()])
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ('inputs','archive','datasets','out')];p.add_argument('part');main(**vars(p.parse_args()))
