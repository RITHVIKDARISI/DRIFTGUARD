"""Independent delayed, capped adaptation of DWM (Kolter & Maloof, JMLR 2007).
Not original-paper reproduction. Block-arrival updates, logistic experts, explicit max pool.
"""
from dataclasses import dataclass
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from replay_v2 import Config,design,feedback,cost,make_action,Bucket
from budget import WorkBudget
from development_benefit import load
from sparse_override import replay as sgd_replay,Spec
@dataclass(frozen=True)
class Policy:
    beta:float=.5
    theta:float=.01
    period:int=8
    max_experts:int=4
    eta:float=.025

def replay(raw,y,c,p,seed=11,clock=None,trace=False):
    w=c.block;n=len(y)//w;y=np.asarray(y[:n*w],int);x=design(np.asarray(raw[:n*w]),c);d=x.shape[1];s=c.warmup;count=n-s-1;clock=feedback(len(y),c,seed) if clock is None else clock;init=clock.arrived(s-1);m=make_action('full',np.zeros(d),x,y,init,w)
    experts={0:m};weights={0:1.};nextid=1;issued={};pred=np.full(len(y),-1,int);cursor=0;order=np.argsort(clock.label_time,kind='stable');recent=[];global_err=[];expert_err={};added=removed=0;led=[]
    # Conservative per-block declared proxy for max pool serving and processing:
    # count additional expert predictions, weighting, delayed-score bookkeeping, gradient work.
    mandatory=4*w*d;rate=int(c.fraction*40*32*w*d);maxk=p.max_experts;per_expert_pred=2*w*d;per_expert_fit=2*w*d;meta=8*w*maxk+16*maxk
    reserve=mandatory+max(0,maxk-1)*per_expert_pred+meta
    if reserve-mandatory>rate:raise ValueError('pool serving proxy exceeds cap')
    b=WorkBudget(count*(mandatory+rate));assert b.reserve('serve',count*reserve);bucket=Bucket(rate-(reserve-mandatory),max(rate,40*32*w*d));adapt=0;monitor=0
    for t in range(s,n-1):
        bucket.tick();new=[]
        while cursor<len(order) and clock.label_time[order[cursor]]<=t:
            j=int(order[cursor]);cursor+=1;new.append(j)
        for j in new:
            if j in issued:
                for eid,label in issued.pop(j).items():
                    if eid in experts:expert_err.setdefault(eid,[]).append(int(label!=y[j]))
                global_err.append(int(pred[j]!=y[j]))
            recent.append(j)
        recent=sorted(recent)[-32*w:];assert not recent or np.all(clock.label_time[recent]<=t)
        # DWM mechanisms: downweight, normalize, prune, spawn on ensemble error.
        # Adaptation: delayed block batches and fractional error exponent; no error on current future targets.
        if (t-s)%p.period==0 and global_err:
            for eid in list(experts):
                if expert_err.get(eid):weights[eid]*=p.beta**float(np.mean(expert_err[eid]))
            mx=max(weights.values());weights={k:v/mx for k,v in weights.items()}
            for eid in list(experts):
                if weights[eid]<p.theta and len(experts)>1:del experts[eid];del weights[eid];removed+=1
            if np.mean(global_err)>.5 and len(experts)<maxk:
                experts[nextid]=np.zeros(d);weights[nextid]=1.;nextid+=1;added+=1
            expert_err={};global_err=[]
        # Train on most recent arrived records, charge each SGD operation before execution.
        ids=np.asarray(recent[-w:],int);step_cost=2*len(ids)*d;spent=0
        for eid in sorted(experts,key=lambda k:(-weights[k],k)):
            if len(ids) and step_cost<=bucket.tokens and b.reserve(f'{t}:{eid}',step_cost):
                assert bucket.take(step_cost);b.settle(f'{t}:{eid}',step_cost);g=x[ids].T@(expit(x[ids]@experts[eid])-y[ids])/len(ids);g[:-1]+=.001*experts[eid][:-1];experts[eid]=experts[eid]-p.eta*g;spent+=step_cost
        adapt+=spent;ids=np.arange((t+1)*w,(t+2)*w);votes={k:(x[ids]@v>=0).astype(int) for k,v in experts.items()};total=sum(weights.values());pred[ids]=(sum(weights[k]*v for k,v in votes.items())>=.5*total).astype(int)
        for i,j in enumerate(ids):
            # Store every issued vote; never use future missingness to decide retention.
            issued[int(j)]={k:int(v[i]) for k,v in votes.items()}
        if trace:led.append((t,tuple(recent),tuple(sorted(weights.items())),tuple(pred[ids]),spent,adapt,bucket.tokens))
    b.settle('serve',count*reserve);charged=b.audit();assert charged==count*reserve+adapt and charged<=b.capacity
    ids=np.flatnonzero(pred>=0);tp=int(np.sum((pred[ids]==1)&(y[ids]==1)));fp=int(np.sum((pred[ids]==1)&(y[ids]==0)));fn=int(np.sum((pred[ids]==0)&(y[ids]==1)))
    return dict(errors=fp+fn,records=len(ids),f1=2*tp/max(1,2*tp+fp+fn),capacity=b.capacity,charged=charged,adapt_charge=adapt,conservative_serving_charge=count*reserve,setup_charge=cost('full',init,w,d),added=added,removed=removed,final_experts=len(experts)),led

def run(inputs,archive,out):
    out.mkdir(parents=True,exist_ok=False);streams={k:(x[:,:-1],y) for k,(x,y) in load(inputs,archive).items()};rows=[];sel=[];checks=0
    policies=[Policy(beta=b,theta=.1,period=p,max_experts=k) for b in (.1,.5) for p in (4,8,16) for k in (2,4)];w=32
    for f in (.025,.125):
        c=Config(anytime=True,fraction=f,warmup=12)
        for domain,(x,y) in streams.items():
            n=len(y)//w;a=int(.6*n);b=int(.75*n);xx=x[a*w:b*w];yy=y[a*w:b*w]
            for p in policies:
                r,_=replay(xx,yy,c,p);rows.append(dict(domain=domain,fraction=f,stage='validation',method='dwm_cap',policy=str(p),**r))
        q=pd.DataFrame(rows);q=q[(q.stage=='validation')&(q.fraction==f)].copy();q['rate']=q.errors/q.records;best=q.groupby('policy').rate.mean().sort_values(kind='stable').index[0];p=next(p for p in policies if str(p)==best);sel.append(dict(fraction=f,policy=best))
        for domain,(x,y) in streams.items():
            n=len(y)//w;b=int(.75*n);xx=x[b*w:];yy=y[b*w:];r,led=replay(xx,yy,c,p,trace=True);rows.append(dict(domain=domain,fraction=f,stage='evaluation',method='dwm_cap',policy=str(p),**r));r,_,_=sgd_replay(xx,yy,c,Spec(eta=.025),'sgd');rows.append(dict(domain=domain,fraction=f,stage='evaluation',method='sgd',policy='eta=.025',**r))
            cl=feedback(len(yy),c,11);t=c.warmup+8;xxx=xx.copy();yyy=yy.copy();xxx[cl.feature_time>t]+=10;yyy[cl.label_time>t]=1-yyy[cl.label_time>t];_,m=replay(xxx,yyy,c,p,clock=cl,trace=True)
            for u,v in zip(led,m):
                if u[0]>=t:break
                assert u==v
            checks+=1
    d=pd.DataFrame(rows);assert (d.charged<=d.capacity).all();d.to_csv(out/'trajectories.csv',index=False);p=[]
    for (domain,f),q in d[d.stage=='evaluation'].groupby(['domain','fraction']):
        a=q[q.method=='dwm_cap'].iloc[0];b=q[q.method=='sgd'].iloc[0];assert a.records==b.records and a.capacity==b.capacity;p.append(dict(domain=domain,fraction=f,dwm=int(a.errors),sgd=int(b.errors),relative=(b.errors-a.errors)/max(1,b.errors),dwm_charge=int(a.charged),sgd_charge=int(b.charged),added=int(a.added)))
    pd.DataFrame(p).to_csv(out/'paired.csv',index=False);summary=dict(scope='DWM-inspired delayed block adaptation; original paper not reproduced; previously inspected real histories; conservative declared proxy',selected=sel,validation=int((d.stage=='validation').sum()),evaluation=int((d.stage=='evaluation').sum()),causal_checks=checks,cap_violations=0,mean_relative=float(np.mean([z['relative'] for z in p])),paired=p);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.out)
