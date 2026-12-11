"""Exploratory E05 deterministic work-charge pilot, not full compute parity or confirmation.
No new datasets. All source data are already inspected development prefixes.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from development_benefit import W,FEATS,load,train,features
from budget import WorkBudget
from clock import ObservationClock

H=4;DELAY=1;FRACTIONS=(.025,.125);BASES=('frozen','periodic','sgd','random','loss','cusum')

def learn(d):
    d=d[(d.delay==DELAY)&(d.horizon==H)].copy();a=(d.nblocks*.4).astype(int);b=(d.nblocks*.5).astype(int)
    tr=d[d.release<a];ca=d[(d.t>=a)&(d.release<b)]
    for name in d.domain.unique():assert tr[tr.domain==name].release.max()<ca[ca.domain==name].t.min()
    models={};bounds={};support={}
    for action in ('sgd','full'):
        t=tr[tr.action==action];c=ca[ca.action==action];x=t[list(FEATS)].to_numpy();z=c[list(FEATS)].to_numpy()
        m=HistGradientBoostingRegressor(max_leaf_nodes=7,max_iter=60,l2_regularization=2,random_state=11).fit(x,t.gain)
        res=c.gain.to_numpy()-m.predict(z);lo=min(float(np.quantile(res,.05)),-1/(H*W));hi=max(float(np.quantile(res,.95)),1/(H*W));models[action]=m;bounds[action]=(lo,hi);support[action]=(np.quantile(x,.005,axis=0),np.quantile(x,.995,axis=0))
    return models,bounds,support

def settings():
    out=[('frozen',0)]
    out += [('periodic',p) for p in (0.,.5)]
    out += [('sgd',p) for p in (1,2,4)]
    out += [('random',p) for p in (.02,.10)]
    out += [('loss',p) for p in (.20,.35,.50)]
    out += [('cusum',p) for p in (.15,.30,.60)]
    return out

def choose_base(mode,p,i,n,frac,err,cusum,rng):
    if mode=='frozen':return 'retain'
    if mode=='sgd':return 'sgd' if i%int(p)==0 else 'retain'
    if mode=='periodic':
        interval=max(1,round(1/frac));return 'full' if i%interval==int(p*interval) else 'retain'
    if mode=='random':return 'full' if rng.random()<p else 'sgd' if rng.random()<.5 else 'retain'
    if mode=='loss':return 'full' if err>p else 'sgd' if err>p/2 else 'retain'
    if mode=='cusum':return 'full' if cusum>p else 'sgd' if err>.35 else 'retain'
    raise ValueError(mode)

def replay(x,y,start,stop,frac,mode,p,heads,baseline=None,seed=11,trace=False):
    """Each decision at t observes features through t and fixed-delay labels through t-1.
    Ledger charges declared deterministic resource units, not measured CPU/FLOPs.
    Work caps are equal across policies. The common initial fit is reported separately.
    """
    assert start>=33 and stop<len(y)//W;d=x.shape[1];n=stop-start;rng=np.random.default_rng(seed)
    # Common model and available rows at evaluation entry, all labels arrived.
    cut=start*W;ids=np.arange(max(0,cut-32*W),cut);tick=time.process_time_ns();m=train(np.zeros(d),x[ids],y[ids],20);setup_ns=time.process_time_ns()-tick
    fullmax=2*20*32*W*d;common=4*W*d*n;disc=int(frac*fullmax*n);b=WorkBudget(common+disc);assert b.reserve('mandatory_common',common)
    clock=ObservationClock(np.repeat(np.arange(len(y)//W),W),np.repeat(np.arange(len(y)//W)+DELAY,W));served={};last=start-1;cusum=0.;predictions=[];records=[];monitor_ns=fit_ns=serve_ns=0;monitor_charge=adapt_charge=0;actions={'retain':0,'sgd':0,'full':0};fallbacks=0;previous=[];heads_m,bounds,support=heads
    for i,t in enumerate(range(start,stop)):
        end=(t-DELAY+1)*W;assert clock.label_time[end-1]<=t and clock.label_time[end]>t
        # Conservative per-decision charge for online scoring/monitoring. Mandatory common reserved.
        learnmode=mode in ('point','lcb','fallback');cheap=mode in ('loss','cusum') or mode=='fallback';mcharge=(64*W*d+2*60*7) if learnmode else (8*W*d if cheap else 0)
        # Fixed, common pacing with one-full-fit burst; never exceed the total cap.
        pace=min(disc, int(disc*(i+1)/n)+min(fullmax,disc));spent=b.spent;available=max(0,min(b.remaining,pace-spent))
        tick=time.process_time_ns();err=.5
        if t-DELAY in served:
            z=served[t-DELAY];truth=y[(t-DELAY)*W:(t-DELAY+1)*W];previous.append(float(np.mean((z>=0)!=truth)));previous=previous[-8:];err=float(np.mean(previous[-4:]));baseerr=float(np.mean(previous[:-4])) if len(previous)>4 else err;cusum=max(0.,cusum+err-baseerr-.02)
        a='retain';preds={};supported=True;fallback=False
        if mcharge and mcharge<=available and b.reserve(f'mon:{t}',mcharge):
            if learnmode:
                f=features(m,x,y,t,DELAY,last,served).reshape(1,-1);costs={'sgd':2*W*d,'full':2*20*min(32*W,end)*d};scores={}
                for act,model in heads_m.items():
                    pred=float(model.predict(f)[0]);lo,hi=bounds[act];preds[act]=pred;low,high=support[act];supported=supported and bool(np.sum((f[0]<low)|(f[0]>high))<=2)
                    gain=pred if mode=='point' else pred+lo;scores[act]=gain*H*W-float(p)*costs[act]/(2*W*d)
                if mode=='fallback' and (not supported or max(scores.values())<=0):
                    fallback=True;a=choose_base(*baseline,i,n,frac,err,cusum,rng)
                else:
                    affordable=[act for act in scores if costs[act]<=available-mcharge and scores[act]>0]
                    if affordable:a=max(affordable,key=lambda act:scores[act])
            else:a=choose_base(mode,p,i,n,frac,err,cusum,rng)
            b.settle(f'mon:{t}',mcharge);monitor_charge+=mcharge
        elif not mcharge:a=choose_base(mode,p,i,n,frac,err,cusum,rng)
        elif learnmode and mode=='fallback':
            # Budget exhausted: only zero-extra-monitor baselines may execute without a charge.
            fallback=True
            if baseline[0] in ('frozen','periodic','sgd','random'):a=choose_base(*baseline,i,n,frac,err,cusum,rng)
        monitor_ns+=time.process_time_ns()-tick
        cost=0 if a=='retain' else 2*W*d if a=='sgd' else 2*20*min(32*W,end)*d
        tick=time.process_time_ns();attempt=a
        if a!='retain':
            if cost<=max(0,min(b.remaining,pace-b.spent)) and b.reserve(f'fit:{t}',cost):
                try:
                    m=train(m if a=='sgd' else np.zeros_like(m),x[end-W:end] if a=='sgd' else x[max(0,end-32*W):end],y[end-W:end] if a=='sgd' else y[max(0,end-32*W):end],1 if a=='sgd' else 20)
                    b.settle(f'fit:{t}',cost);adapt_charge+=cost;last=t;cusum=0. if a=='full' else cusum
                except Exception:
                    b.charge_failed_bound(f'fit:{t}');raise
            else:a='retain';cost=0
        fit_ns+=time.process_time_ns()-tick;actions[a]+=1;fallbacks+=int(fallback)
        tick=time.process_time_ns();z=x[(t+1)*W:(t+2)*W]@m;serve_ns+=time.process_time_ns()-tick;served[t+1]=z;predictions.append(z.copy())
        if t-12 in served:del served[t-12]
        if trace:records.append((t,attempt,a,int(last),int(b.spent),int(b.remaining),int(cost),bool(fallback),preds))
    b.settle('mandatory_common',common);spent=b.audit();assert spent==common+monitor_charge+adapt_charge and spent<=b.capacity
    # Retrospective scoring only after decisions; identical target IDs across policies.
    z=np.concatenate(predictions);truth=y[(start+1)*W:(stop+1)*W];pred=z>=0;tp=int((pred&(truth==1)).sum());fp=int((pred&(truth==0)).sum());fn=int((~pred&(truth==1)).sum());err=int((pred!=truth).sum());tn=len(truth)-tp-fp-fn
    result=dict(mode=mode,param=p,blocks=n,records=len(truth),errors=err,pooled_f1=2*tp/max(1,2*tp+fp+fn),tp=tp,fp=fp,fn=fn,tn=tn,capacity=b.capacity,charged=spent,unused=b.capacity-spent,mandatory=common,monitor=monitor_charge,adapt=adapt_charge,setup_charge=2*20*len(ids)*d,setup_ns=setup_ns,monitor_ns=monitor_ns,fit_ns=fit_ns,serve_ns=serve_ns,fallbacks=fallbacks,**actions)
    return result,records,z

def run(inputs,archive,counterfactual,out):
    d=pd.read_csv(counterfactual);heads=learn(d);allrows=[];trials=[];checks=0
    for name,(x,y) in load(inputs,archive).items():
        n=len(y)//W;vstart=int(n*.5);vend=int(n*.65)-1;estart=int(n*.8);eend=n-1
        for frac in FRACTIONS:
            vals=[]
            for mode,p in settings():
                r,_,_=replay(x,y,vstart,vend,frac,mode,p,heads);r.update(domain=name,fraction=frac,split='validation');vals.append(r);trials.append(r)
            bas=min(vals,key=lambda r:(r['errors'],r['charged'],r['mode'],r['param']));base=(bas['mode'],bas['param']);candidates=[(m,p) for m in ('point','lcb','fallback') for p in (0.,.002,.01)]
            picked=[]
            for mode in ('point','lcb','fallback'):
                v=[]
                for mm,p in candidates:
                    if mm!=mode:continue
                    r,_,_=replay(x,y,vstart,vend,frac,mode,p,heads,base);r.update(domain=name,fraction=frac,split='validation');v.append(r);trials.append(r)
                best=min(v,key=lambda r:(r['errors'],r['charged'],r['param']));picked.append((mode,best['param']))
            # all baseline families: choose family parameters on validation, never eval.
            picks=[]
            for mode in BASES:
                r=min([z for z in vals if z['mode']==mode],key=lambda r:(r['errors'],r['charged'],r['param']));picks.append((mode,r['param']))
            for mode,p in picks+picked:
                r,_,_=replay(x,y,estart,eend,frac,mode,p,heads,base);r.update(domain=name,fraction=frac,split='exploratory_eval',baseline_selected=int((mode,p)==base),baseline_mode=base[0],baseline_param=base[1]);allrows.append(r)
            # Causal perturbation across every evaluated policy family, one prefix per condition.
            t=estart+5;xx=x.copy();yy=y.copy();xx[(t+1)*W:]+=3;yy[(t-DELAY+1)*W:]=1-yy[(t-DELAY+1)*W:]
            for mode,p in picks+picked:
                _,a,z=replay(x,y,estart,eend,frac,mode,p,heads,base,trace=True);_,b,w=replay(xx,yy,estart,eend,frac,mode,p,heads,base,trace=True)
                # actions through t; predictions through block t only.
                assert a[:6]==b[:6],(name,frac,mode,'action');np.testing.assert_allclose(z[:5*W],w[:5*W],rtol=0,atol=1e-12);checks+=1
            print(name,frac,base,flush=True)
    r=pd.DataFrame(allrows);v=pd.DataFrame(trials);r.to_csv(out/'metrics.csv',index=False);v.to_csv(out/'validation.csv',index=False)
    paired=[]
    for (name,frac),q in r.groupby(['domain','fraction']):
        b=q[q.baseline_selected==1].iloc[0]
        for mode in ('point','lcb','fallback'):
            a=q[q['mode']==mode].iloc[0];paired.append(dict(domain=name,fraction=frac,method=mode,baseline=b['mode'],errors=int(a.errors),baseline_errors=int(b.errors),delta=int(a.errors-b.errors),relative_reduction=float((b.errors-a.errors)/max(1,b.errors)),charged=int(a.charged),baseline_charged=int(b.charged),capacity=int(a.capacity),budget_violation=bool(a.charged>a.capacity)))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    p=pd.DataFrame(paired);summary={'scope':'historical development only; deterministic declared work charges, no CPU parity claim','causal_policy_checks':checks,'eval_trajectories':len(r),'validation_trajectories':len(v),'budget_violations':int((pd.concat([r,v]).charged>pd.concat([r,v]).capacity).sum()),'per_method':p.groupby('method').agg(wins=('delta',lambda x:int((x<0).sum())),ties=('delta',lambda x:int((x==0).sum())),losses=('delta',lambda x:int((x>0).sum())),mean_relative_reduction=('relative_reduction','mean')).reset_index().to_dict('records')};(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input_dir',type=Path);p.add_argument('archive',type=Path);p.add_argument('counterfactual',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);run(a.input_dir,a.archive,a.counterfactual,a.out)
