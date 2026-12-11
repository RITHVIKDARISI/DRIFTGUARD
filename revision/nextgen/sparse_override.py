"""Development-only sparse override of a baseline SGD policy. No holdout.
Paired fixed-horizon gain of full refit versus SGD, declared proxy work only.
"""
from dataclasses import dataclass
from bisect import insort
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge
from development_benefit import load
from replay_v2 import Config,design,feedback,cost,make_action,Bucket
from budget import WorkBudget
@dataclass(frozen=True)
class Spec:
    interval:int=8
    threshold:float=.02
    eta:float=.1
    alpha:float=10.
    lower:bool=False
class Head:
    def fit(self,tr,ca,alpha):
        x=np.stack([r[1] for r in tr]);y=np.array([r[2] for r in tr]);self.mu=x.mean(0);self.sd=np.maximum(x.std(0),1e-8);self.m=Ridge(alpha=alpha).fit((x-self.mu)/self.sd,y)
        z=np.stack([r[1] for r in ca]);u=np.array([r[2] for r in ca]);self.q=float(min(0,np.quantile(u-self.m.predict((z-self.mu)/self.sd),.1)));return self
    def predict(self,f):return float(np.clip(((f-self.mu)/self.sd)@self.m.coef_+self.m.intercept_,-1,1))
def replay(raw,y,c,spec,mode,head=None,seed=11,clock=None,collect=False,trace=False):
    w=c.block;n=len(y)//w;raw=np.asarray(raw[:n*w]);y=np.asarray(y[:n*w],int);assert n>c.warmup+2
    clock=feedback(len(y),c,seed) if clock is None else clock;assert len(clock.label_time)==len(y)
    tick=time.perf_counter_ns();x=design(raw,c);d=x.shape[1];start=c.warmup;initial=clock.arrived(start-1);m=make_action('full',np.zeros(d),x,y,initial,w);setup_ns=time.perf_counter_ns()-tick
    fullmax=40*32*w*d;mandatory=4*w*d;sgdmax=2*w*d;rate=int(c.fraction*fullmax);count=n-start-1
    reserve=min(rate,sgdmax);extra=rate-reserve;bucket=Bucket(extra,max(extra,fullmax));b=WorkBudget(count*(mandatory+rate));assert b.reserve('serving',count*mandatory);assert b.reserve('baseline',count*reserve)
    order=np.argsort(clock.label_time,kind='stable');cur=0;seen=[];issued=np.full(len(y),np.nan);err=[];pre=[];last=start-1;mon=adapt=mon_ns=fit_ns=pred_ns=base_spent=fulls=sgds=0;ledger=[];targets=[]
    def optional(key,amount):
        if amount>bucket.tokens or not b.reserve(key,amount):return False
        assert bucket.take(amount);b.settle(key,amount);return True
    for t in range(start,n-1):
        tick=time.perf_counter_ns();bucket.tick();new=[]
        while cur<len(order) and clock.label_time[order[cur]]<=t:
            k=int(order[cur]);cur+=1;insort(seen,k);new.append(k)
            if len(seen)>32*w:seen.pop(0)
        idx=np.asarray(seen,int);obs=[k for k in new if np.isfinite(issued[k])]
        if obs:
            err.append(float(np.mean((issued[obs]>=0)!=y[obs])));pre.append(float(np.mean(y[obs])))
        err=err[-8:];pre=pre[-8:];sc=cost('sgd',idx,w,d);fc=cost('full',idx,w,d);inc=max(0,fc-sc);mc=128;a='retain';f=None;refit=False;monitor_charge=0;action_charge=0
        check=(t-start)%spec.interval==0 and len(idx)>0 and (collect or (mode=='sparse' and sc<=reserve and inc+mc<=bucket.tokens and inc+mc<=b.remaining))
        if check:
            if not collect:assert optional(f'monitor:{t}',mc);mon+=mc;monitor_charge=mc
            e=float(np.mean(err[-4:])) if err else .5;eo=float(np.mean(err[:-4])) if len(err)>4 else e;p=float(np.mean(pre[-4:])) if pre else .5;po=float(np.mean(pre[:-4])) if len(pre)>4 else p
            f=np.array([min(t-last,128)/128,e,e-eo,p,p-po,len(obs)/w])
            if not collect and head.predict(f)+(head.q if spec.lower else 0)>spec.threshold:refit=optional(f'override:{t}',inc)
        mon_ns+=time.perf_counter_ns()-tick;tick=time.perf_counter_ns()
        if sc and sc<=reserve:
            base_spent+=sc
            if refit:m=make_action('full',m,x,y,idx,w);a='full';fulls+=1;last=t;adapt+=inc;action_charge=fc
            else:
                ids=idx[-w:];g=x[ids].T@(expit(x[ids]@m)-y[ids])/len(ids);g[:-1]+=.001*m[:-1];m=m-spec.eta*g;a='sgd';sgds+=1;action_charge=sc
        fit_ns+=time.perf_counter_ns()-tick;tick=time.perf_counter_ns();ids=np.arange((t+1)*w,(t+2)*w);issued[ids]=x[ids]@m;pred_ns+=time.perf_counter_ns()-tick
        if collect and f is not None and t+c.horizon<n and a=='sgd':
            ids=np.arange((t+1)*w,(t+c.horizon+1)*w);release=clock.reward_release(ids)
            if np.isfinite(release):
                # Full refit initializes at zero, so the post-SGD input is irrelevant.
                alt=make_action('full',m,x,y,idx,w);gain=float(np.mean((x[ids]@m>=0)!=y[ids])-np.mean((x[ids]@alt>=0)!=y[ids]));targets.append((t,f,gain,release))
        if trace:ledger.append((t,a,tuple(idx),monitor_charge,action_charge,base_spent,mon,adapt,bucket.tokens,tuple(issued[(t+1)*w:(t+2)*w])))
    b.settle('baseline',base_spent);b.settle('serving',count*mandatory);spent=b.audit();assert spent==base_spent+count*mandatory+mon+adapt and spent<=b.capacity
    ids=np.flatnonzero(np.isfinite(issued));p=issued[ids]>=0;truth=y[ids];tp=int(np.sum(p&(truth==1)));fp=int(np.sum(p&(truth==0)));fn=int(np.sum(~p&(truth==1)))
    return dict(errors=fp+fn,records=len(ids),f1=2*tp/max(1,2*tp+fp+fn),charged=spent,capacity=b.capacity,monitor_charge=mon,adapt_charge=base_spent+adapt,setup_charge=cost('full',initial,w,d),monitor_ns=mon_ns,fit_ns=fit_ns,pred_ns=pred_ns,setup_ns=setup_ns,fulls=fulls,sgds=sgds),ledger,targets

def run(inputs,archive,out):
    out.mkdir(exist_ok=False,parents=True);streams=load(inputs,archive);rows=[];targets={};split={}
    for domain,(x,y) in streams.items():
        x=x[:,:-1];c=Config(anytime=True);n=len(y)//c.block;split[domain]=(int(.45*n),int(.6*n),int(.75*n),n)
        end=split[domain][1]*c.block;_,_,r=replay(x[:end],y[:end],c,Spec(interval=1),'sgd',collect=True);targets[domain]=r
    tr=[r for d,rs in targets.items() for r in rs if r[3]<split[d][0]];ca=[r for d,rs in targets.items() for r in rs if r[0]>=split[d][0] and r[3]<split[d][1]];heads={a:Head().fit(tr,ca,a) for a in (10.,100.)}
    specs=[Spec(interval=i,threshold=t,alpha=a,lower=l) for i in (4,8,16) for t in (0.,.02,.05) for a in (10.,100.) for l in (False,True)];bases=[Spec(eta=e) for e in (.025,.05,.1,.2,.4)]
    for fraction in (.025,.125):
        c=Config(anytime=True,fraction=fraction,warmup=12)
        for domain,(x,y) in streams.items():
            x=x[:,:-1];a,b,e,n=split[domain]
            for mode,spec in [('sgd',v) for v in bases]+[('sparse',v) for v in specs]:
                z,_,_=replay(x[b*c.block:e*c.block],y[b*c.block:e*c.block],c,spec,mode,heads[spec.alpha] if mode=='sparse' else None);rows.append(dict(stage='validation',domain=domain,fraction=fraction,mode=mode,spec=str(spec),**z))
        v=pd.DataFrame(rows);q=v[(v.stage=='validation')&(v.fraction==fraction)];sel={}
        for mode in ('sgd','sparse'):
            p=q[q['mode']==mode].copy();p['rate']=p.errors/p.records;s=p.groupby('spec').rate.mean();name=s.sort_values(kind='stable').index[0];sel[mode]=next(z for z in (bases if mode=='sgd' else specs) if str(z)==name)
        for domain,(x,y) in streams.items():
            x=x[:,:-1];a,b,e,n=split[domain]
            for mode,spec in sel.items():
                z,_,_=replay(x[e*c.block:n*c.block],y[e*c.block:n*c.block],c,spec,mode,heads[spec.alpha] if mode=='sparse' else None);rows.append(dict(stage='evaluation',domain=domain,fraction=fraction,mode=mode,spec=str(spec),**z))
        print(fraction,sel,flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'trajectories.csv',index=False);assert (df.charged<=df.capacity).all();p=[]
    for (domain,budget),q in df[df.stage=='evaluation'].groupby(['domain','fraction']):
        b=q[q['mode']=='sgd'].iloc[0];a=q[q['mode']=='sparse'].iloc[0];p.append(dict(domain=domain,fraction=budget,sgd=int(b.errors),sparse=int(a.errors),relative=(b.errors-a.errors)/max(1,b.errors),sgd_charge=int(b.charged),sparse_charge=int(a.charged),sparse_monitor=int(a.monitor_charge),fulls=int(a.fulls)))
    pd.DataFrame(p).to_csv(out/'paired.csv',index=False);meta=dict(scope='all histories previously exposed; development only; no holdout; fixed-horizon reward relative to SGD; proxy charge only',train=len(tr),calibration=len(ca),validation=int((df.stage=='validation').sum()),evaluation=int((df.stage=='evaluation').sum()),splits=split,cap_violations=0,paired=p);(out/'summary.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.out)
