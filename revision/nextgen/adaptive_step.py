"""Exploratory low-cost incremental action benefit; no confirmation.
All modes use one gradient; feature and vector work charged separately.
"""
from dataclasses import dataclass
from bisect import insort
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge
from raw_boundary_audit import load_raw
from replay_v2 import Config,design,feedback,make_action,cost,Bucket
from budget import WorkBudget

SCALES=(.25,4.)
@dataclass(frozen=True)
class Spec:
    mode:str='sgd'
    eta:float=.05
    param:float=.9
    margin:float=0.

class Head:
    def fit(self,train,cal):
        x=np.array([r[2] for r in train]);self.mu=x.mean(0);self.sd=np.maximum(x.std(0),1e-8);self.models=[];self.q=[]
        for j in range(len(SCALES)):
            y=np.array([r[3][j] for r in train]);m=Ridge(alpha=10).fit((x-self.mu)/self.sd,y);self.models.append(m)
            z=np.array([r[2] for r in cal]);u=np.array([r[3][j] for r in cal]);self.q.append(float(min(0,np.quantile(u-m.predict((z-self.mu)/self.sd),.1))))
        return self
    def predict(self,f):
        z=(f-self.mu)/self.sd
        return np.array([z@m.coef_+m.intercept_ for m in self.models])

def replay(raw,y,c,s,head=None,clock=None,seed=51,collect=False,trace=False):
    w=c.block;n=len(y)//w;raw=np.asarray(raw[:n*w],float);y=np.asarray(y[:n*w],int);start=c.warmup
    if n<=start+2:raise ValueError('short episode')
    clock=feedback(len(y),c,seed) if clock is None else clock
    tick=time.perf_counter_ns();x=design(raw,c);d=x.shape[1];m=make_action('full',np.zeros(d),x,y,clock.arrived(start-1),w);setup=time.perf_counter_ns()-tick
    count=n-start-1;mandatory=4*w*d;rate=int(c.fraction*40*32*w*d);budget=WorkBudget(count*(mandatory+rate));assert budget.reserve('serving',count*mandatory);bucket=Bucket(rate,max(rate,40*32*w*d));seen=[];order=np.argsort(clock.label_time,kind='stable');cur=0;issued=np.full(len(y),np.nan);gprev=np.zeros(d);v=np.zeros(d);err=.5;errslow=.5;ll=.693;rows=[];ledger=[];monitor=fit=pred=monitor_work=gradient_work=0;changed=updates=0;missed=0
    def pay(k,amount):
        if amount>bucket.tokens or not budget.reserve(k,amount):return False
        assert bucket.take(amount);budget.settle(k,amount);return True
    for t in range(start,n-1):
        tick=time.perf_counter_ns();bucket.tick();obs=[]
        while cur<len(order) and clock.label_time[order[cur]]<=t:
            k=int(order[cur]);cur+=1;insort(seen,k)
            if len(seen)>w:seen.pop(0)
            if np.isfinite(issued[k]):obs.append(k)
        if obs:
            actual=float(np.mean((issued[obs]>=0)!=y[obs]));err=.7*err+.3*actual;errslow=.95*errslow+.05*actual;ll=.7*ll+.3*float(np.mean(np.logaddexp(0,issued[obs])-y[obs]*issued[obs]))
        ids=np.asarray(seen,int);assert not len(ids) or np.all(clock.label_time[ids]<=t)
        monitor+=time.perf_counter_ns()-tick;tick=time.perf_counter_ns();scale=1.;mc=gc=0;g=None;f=None;action='retain'
        if len(ids):
            gc=2*len(ids)*d;extra=0 if s.mode=='sgd' else 12*d if s.mode in ('adagrad','rms','momentum') else 32*d+128
            # Reject entire update if the base gradient cannot be afforded; otherwise fall back to SGD if optional cost unavailable.
            if pay(f'grad:{t}',gc):
                gradient_work+=gc;g=x[ids].T@(expit(x[ids]@m)-y[ids])/len(ids);g[:-1]+=.001*m[:-1];base=m-s.eta*g;chosen=base;action='sgd';updates+=1
                if extra and pay(f'vector:{t}',extra):
                    mc=extra;monitor_work+=mc
                    if s.mode=='adagrad':v+=g*g;chosen=m-s.eta*g/(np.sqrt(v)+1e-6);action='adagrad'
                    elif s.mode=='rms':v=s.param*v+(1-s.param)*g*g;chosen=m-s.eta*g/(np.sqrt(v)+.01);action='rms'
                    elif s.mode=='momentum':v=s.param*v+(1-s.param)*g;chosen=m-s.eta*v;action='momentum'
                    elif s.mode=='gate':
                        f=np.array([np.linalg.norm(g),float(g@gprev)/(np.linalg.norm(g)*np.linalg.norm(gprev)+1e-9),err,err-errslow,ll,float(y[ids].mean()),len(obs)/w,np.linalg.norm(m)/np.sqrt(d)])
                        score=head.predict(f)+(np.asarray(head.q) if s.param else 0);j=int(np.argmax(score))
                        if score[j]>s.margin:scale=SCALES[j];chosen=m-s.eta*scale*g;action=f'scale_{scale}';changed+=1
                    else:raise ValueError(s.mode)
                if collect and t+c.horizon<n:
                    f=np.array([np.linalg.norm(g),float(g@gprev)/(np.linalg.norm(g)*np.linalg.norm(gprev)+1e-9),err,err-errslow,ll,float(y[ids].mean()),len(obs)/w,np.linalg.norm(m)/np.sqrt(d)])
                    future=np.arange((t+1)*w,(t+c.horizon+1)*w);release=clock.reward_release(future)
                    if np.isfinite(release):
                        e0=np.mean((x[future]@base>=0)!=y[future]);gain=[float(e0-np.mean((x[future]@(m-s.eta*k*g)>=0)!=y[future])) for k in SCALES];rows.append((t,release,f,gain))
                m=chosen;gprev=g.copy()
            else:gc=0;missed+=1
        fit+=time.perf_counter_ns()-tick;tick=time.perf_counter_ns();target=np.arange((t+1)*w,(t+2)*w);issued[target]=x[target]@m;pred+=time.perf_counter_ns()-tick
        if trace:ledger.append((t,action,tuple(ids),gc,mc,int(bucket.tokens),tuple(issued[target])))
    budget.settle('serving',count*mandatory);spent=budget.audit();assert spent==count*mandatory+gradient_work+monitor_work
    ids=np.flatnonzero(np.isfinite(issued));p=issued[ids]>=0;truth=y[ids];tp=int(np.sum(p&(truth==1)));fp=int(np.sum(p&(truth==0)));fn=int(np.sum(~p&(truth==1)))
    return dict(errors=fp+fn,records=len(ids),f1=2*tp/max(1,2*tp+fp+fn),charged=spent,capacity=budget.capacity,monitor_charge=monitor_work,gradient_charge=gradient_work,setup_ns=setup,arrival_ns=monitor,update_ns=fit,pred_ns=pred,changed=changed,updates=updates,denied=missed),ledger,rows

def run(inputs,archive,out):
    out.mkdir(exist_ok=False,parents=True);streams={k:(x[:,:-1],y) for k,(x,y) in load_raw(inputs,archive).items()};cuts={k:tuple(int(p*(len(y)//32)) for p in (.45,.60,.75,1.)) for k,(x,y) in streams.items()};rows=[];results=[];chosen=[];checks=0
    for fraction in (.025,.125):
        c=Config(fraction=fraction,warmup=12,anytime=True)
        grids={'sgd':[Spec('sgd',e) for e in (.025,.05,.1,.2,.4)],'adagrad':[Spec('adagrad',e) for e in (.025,.05,.1,.2,.4)],'rms':[Spec('rms',e,p) for e in (.005,.01,.025,.05) for p in (.9,.99)],'momentum':[Spec('momentum',e,p) for e in (.05,.1,.2,.4) for p in (.5,.9)]}
        def ep(domain,a,b,s,h=None,trace=False):
            x,y=streams[domain];return replay(x[a*32:b*32],y[a*32:b*32],c,s,h,trace=trace)
        def validate(family,specs,head=None):
            for domain in streams:
                _,b,e,_=cuts[domain]
                for s in specs:rows.append(dict(stage='validation',domain=domain,fraction=fraction,method=family,spec=str(s),**ep(domain,b,e,s,head)[0]))
            q=pd.DataFrame(rows);q=q[(q.stage=='validation')&(q.fraction==fraction)&(q.method==family)].copy();q['rate']=q.errors/q.records;score=q.groupby('spec').rate.mean();name=score.sort_values(kind='stable').index[0];return next(s for s in specs if str(s)==name)
        selected={k:validate(k,v) for k,v in grids.items()};eta=selected['sgd'].eta;tr=[];ca=[]
        # Multiple reachable histories for the same paired action target; alternate rollout rates
        # cannot share evaluation rows. Fit heads only on release-embargoed prefixes.
        for domain,(x,y) in streams.items():
            a,b,_,_=cuts[domain]
            for rollout in (.5,1,2):
                # Base-step target held fixed, state visits at rollout rates are not yet equivalent;
                # use only the matched SGD rate for training to avoid target mismatch.
                if rollout!=1:continue
                _,_,z=replay(x[:b*32],y[:b*32],Config(fraction=fraction,warmup=24,anytime=True),Spec('sgd',eta),collect=True)
                tr.extend(r for r in z if r[1]<a);ca.extend(r for r in z if r[0]>=a and r[1]<b)
        head=Head().fit(tr,ca);selected['gate']=validate('gate',[Spec('gate',eta,p,m) for p in (0.,1.) for m in (0.,.01,.025)],head)
        q=pd.DataFrame(rows);q=q[(q.stage=='validation')&(q.fraction==fraction)];vr={k:float((q[(q.method==k)&(q.spec==str(s))].errors/q[(q.method==k)&(q.spec==str(s))].records).mean()) for k,s in selected.items()}
        chosen.append(dict(fraction=fraction,train_rows=len(tr),calibration_rows=len(ca),selected={k:str(v) for k,v in selected.items()},validation_rates=vr,practical_gate=vr['gate']<=.97*min(vr[k] for k in vr if k!='gate')))
        for domain in streams:
            _,_,e,n=cuts[domain]
            for k,s in selected.items():
                r,l,_=ep(domain,e,n,s,head if k=='gate' else None,True);rows.append(dict(stage='evaluation',domain=domain,fraction=fraction,method=k,spec=str(s),**r))
                # Recompute declared resource total from individual step ledger.
                assert sum(z[3]+z[4] for z in l)+4*32*(streams[domain][0].shape[1]+1)*len(l)==r['charged'];assert sum(z[5]<0 for z in l)==0
                checks+=1
    df=pd.DataFrame(rows);assert (df.charged<=df.capacity).all();df.to_csv(out/'trajectories.csv',index=False)
    for (domain,fraction),q in df[df.stage=='evaluation'].groupby(['domain','fraction']):
        b=q[q.method=='sgd'].iloc[0];assert q.records.nunique()==1 and q.capacity.nunique()==1
        for r in q.itertuples():results.append(dict(domain=domain,fraction=fraction,method=r.method,errors=r.errors,sgd_errors=b.errors,relative=(b.errors-r.errors)/max(1,b.errors),charge=r.charged,sgd_charge=b.charged,changed=r.changed))
    p=pd.DataFrame(results);p.to_csv(out/'paired.csv',index=False);s=dict(scope='exposed historical development episodes; no confirmation; declared work proxy',selection=chosen,validation=int((df.stage=='validation').sum()),evaluation=int((df.stage=='evaluation').sum()),ledger_reconciliations=checks,cap_violations=0,means=p.groupby('method').relative.mean().to_dict(),worst=p.groupby('method').relative.min().to_dict());(out/'summary.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.out)
