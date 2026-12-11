"""Causal per-record delayed replay, development only. Declared work units, not CPU guarantees."""
from dataclasses import dataclass
import time
from bisect import insort
import numpy as np
from scipy.special import expit
from development_benefit import train
from clock import ObservationClock
from budget import WorkBudget

@dataclass(frozen=True)
class Config:
    block:int=32
    delay:int=1
    missing:float=0.
    variable:bool=False
    horizon:int=4
    fraction:float=.125
    anytime:bool=False
    nonlinear:bool=False
    noise:float=0.
    imbalance:float=0.
    warmup:int=24
    lam:float=.002
    rccda_v:float=1.0
    def __post_init__(self):
        if self.block<2 or self.delay<1 or not 0<=self.missing<=1 or self.horizon<1 or not 0<=self.fraction<=1 or self.warmup<4 or not 0<=self.noise<=1 or not 0<=self.imbalance<=1 or self.lam<0 or self.rccda_v<0:raise ValueError('invalid config')

# A deterministic nonlinear quadratic map; still gradient-based, not a tree baseline.
def design(raw,c):
    raw=np.asarray(raw,float);n=c.warmup*c.block;mu=raw[:n].mean(0);sd=raw[:n].std(0);z=np.clip((raw-mu)/np.where(sd>0,sd,1),-8,8)
    if c.nonlinear:z=np.column_stack([z,z*z-1,*[z[:,i]*z[:,j] for i in range(z.shape[1]) for j in range(i+1,z.shape[1])]])
    return np.ascontiguousarray(np.column_stack([z,np.ones(len(z))]))

def feedback(n,c,seed):
    rng=np.random.default_rng(seed);ft=np.arange(n)//c.block;lt=ft+(rng.integers(1,2*c.delay+1,n) if c.variable else c.delay);lt=lt.astype(float);lt[rng.random(n)<c.missing]=np.inf;return ObservationClock(ft,lt)

FEATURES=('age','prevalence','recent_error','recent_loss','margin','entropy_proxy','shift','gradient_norm','gradient_alignment','frozen_error','frozen_margin','recent_support','error_change')
MASKS={'live':(0,1,2,3,4,5,6,7,8,11,12),'frozen':(1,6,9,10,11),'combined':tuple(range(len(FEATURES))), 'no_explanation':(0,1,2,3,4,5,9,10,11,12),'no_history':(4,5,6,7,8,10)}

class Bucket:
    """Online optional work token balance, replenished per block; no future horizon in admission."""
    def __init__(self,rate,burst):self.rate=int(rate);self.burst=int(burst);self.tokens=0;self.total=0
    def tick(self):self.tokens=min(self.burst,self.tokens+self.rate)
    def take(self,cost):
        if cost>self.tokens:return False
        self.tokens-=cost;self.total+=cost;return True

class DDM:
    """Classical DDM-style Bernoulli error detector; explicit min-sample guard/reset."""
    def __init__(self):self.reset()
    def reset(self):self.n=0;self.e=0;self.pmin=1.;self.smin=1.;self.trigger=False
    def add(self,e):
        self.n+=1;self.e+=int(e);p=self.e/self.n;s=np.sqrt(p*(1-p)/self.n)
        if self.n>=30:
            if p+s<self.pmin+self.smin:self.pmin=p;self.smin=s
            self.trigger=self.trigger or p+s>self.pmin+3*self.smin+1e-12

def state(m,frozen,x,y,idx,cur,age,errhist):
    recent=idx[-128:];latest=idx[-32:];z=x[recent]@m;zz=x[recent]@frozen;pp=expit(cur@m)
    prev=y[recent];norm=np.linalg.norm
    g=x[latest].T@(expit(x[latest]@m)-y[latest])/max(1,len(latest));gl=x[recent].T@(expit(z)-prev)/max(1,len(recent));half=max(1,len(errhist)//2)
    err=float(np.mean(errhist[-half:])) if errhist else .5;old=float(np.mean(errhist[:-half])) if len(errhist)>half else err
    return np.array([min(age,128)/128,prev.mean() if len(prev) else .5,err,float(np.mean(np.logaddexp(0,z)-prev*z)) if len(z) else np.log(2),np.mean(abs(cur@m)),np.mean(2*np.minimum(pp,1-pp)),norm(cur.mean(0)-x[recent].mean(0))/np.sqrt(x.shape[1]) if len(recent) else 0.,norm(gl),float(g@gl)/(norm(g)*norm(gl)+1e-9),float(np.mean((zz>=0)!=prev)) if len(zz) else .5,np.mean(abs(cur@frozen)),len(recent)/128,err-old])

def make_action(a,m,x,y,idx,w):
    if a=='retain' or not len(idx):return m.copy()
    ids=idx[-w:] if a=='sgd' else idx[-32*w:];return train(m if a=='sgd' else np.zeros_like(m),x[ids],y[ids],1 if a=='sgd' else 20)

def cost(a,idx,w,d):return 0 if a=='retain' else 2*min(len(idx),w)*d if a=='sgd' else 40*min(len(idx),32*w)*d

@dataclass
class Head:
    weight:np.ndarray
    intercept:float
    lower:float
    upper:float
    lo:np.ndarray
    hi:np.ndarray
    mask:tuple
    scale:np.ndarray
    mean:np.ndarray
    def predict(self,f):
        z=f[list(self.mask)];return float(np.clip(((z-self.mean)/self.scale)@self.weight+self.intercept,-1,1)),bool(np.sum((z<self.lo)|(z>self.hi))<=2)

def fit_heads(tr,ca,mask='combined'):
    from sklearn.linear_model import Ridge
    heads={};mask=MASKS[mask]
    for a in ('sgd','full'):
        x=np.stack([f[list(mask)] for aa,f,g in tr if aa==a]);y=np.array([g for aa,f,g in tr if aa==a]);z=np.stack([f[list(mask)] for aa,f,g in ca if aa==a]);u=np.array([g for aa,f,g in ca if aa==a]);mu=x.mean(0);sd=x.std(0);sd=np.where(sd>1e-10,sd,1);m=Ridge(alpha=10).fit((x-mu)/sd,y);r=u-m.predict((z-mu)/sd);heads[a]=Head(m.coef_,float(m.intercept_),min(float(np.quantile(r,.05)),-.005),max(float(np.quantile(r,.95)),.005),np.quantile(x,.005,axis=0),np.quantile(x,.995,axis=0),mask,sd,mu)
    return heads

def replay(raw,y,c,mode,seed=0,heads=None,base='sgd',clock=None,collect=False,trace=False):
    y=np.asarray(y,int).copy();raw=np.asarray(raw,float);n=len(y)//c.block;w=c.block;assert len(raw)==len(y) and n>c.warmup+2 and set(np.unique(y))<={0,1};raw=raw[:n*w];y=y[:n*w]
    # Synthetic stress transformations are deterministic and independent of decisions.
    rng=np.random.default_rng(seed+111);y^=(rng.random(len(y))<c.noise).astype(int);y[(y==1)&(rng.random(len(y))<c.imbalance)]=0
    clock=feedback(len(y),c,seed+222) if clock is None else clock;assert len(clock.label_time)==len(y)
    setup=time.perf_counter_ns();x=design(raw,c);d=x.shape[1];start=c.warmup;initial=clock.arrived(start-1);m=make_action('full',np.zeros(d),x,y,initial,w);frozen=m.copy();setup_ns=time.perf_counter_ns()-setup;last=start-1
    mandatory=4*w*d;fullmax=40*32*w*d;rate=int(c.fraction*fullmax);count=n-start-1;budget=WorkBudget(count*(mandatory+rate));assert budget.reserve('serving',count*mandatory);bucket=Bucket(rate,max(rate,fullmax));det=DDM();arrivals=np.argsort(clock.label_time,kind='stable');cursor=0;seen=[];issued=np.full(len(y),np.nan);versions=np.full(len(y),-1,dtype=int);version=0;errhist=[];ledger=[];targets=[];work=0;monitor=fit_ns=pred_ns=0;adapts={'retain':0,'sgd':0,'full':0};fallbacks=0;denied=0;monitor_charged=adapt_charged=0
    queue=0.;best_loss=None;prev_loss=None;current_loss=None
    learned={'point','lcb','fallback','no_cost','no_fallback','fixed_margin','live','frozen_state','no_explanation','no_history'}
    # Avoid exposing unavailable data even in preprocessing: only prefix normalization.
    for i,t in enumerate(range(start,n-1)):
        tick=time.perf_counter_ns();bucket.tick();new=[]
        while cursor<len(arrivals) and clock.label_time[arrivals[cursor]]<=t:
            k=int(arrivals[cursor]);insort(seen,k);new.append(k);cursor+=1
            if len(seen)>32*w:seen.pop(0)
        idx=np.array(seen,int);assert not len(idx) or (clock.label_time[idx]<=t).all()
        observed=[k for k in new if np.isfinite(issued[k])]
        if mode=='ddm' or base=='ddm':
            for k in observed:det.add((issued[k]>=0)!=y[k])
        if observed:errhist.append(float(np.mean((issued[observed]>=0)!=y[observed])));errhist=errhist[-8:]
        err=float(np.mean(errhist[-4:])) if errhist else .5
        if mode=='rccda_cap' and observed:
            z=issued[observed];truth_new=y[observed];current_loss=float(np.mean(np.logaddexp(0,z)-truth_new*z))
            if best_loss is None:best_loss=current_loss
            if prev_loss is None:prev_loss=current_loss
        def base_action(b):
            if b=='frozen':return 'retain'
            if b=='rccda_cap':
                if current_loss is None or not observed:return 'retain'
                score=(current_loss-best_loss)+(current_loss-prev_loss)
                return 'full' if c.rccda_v*score>queue+.5-c.fraction else 'retain'
            if b=='sgd':return 'sgd' if len(idx) else 'retain'
            if b=='periodic':return 'full' if i%max(1,round(1/max(c.fraction,1e-9)))==0 else 'retain'
            if b=='random':return 'full' if rng.random()<c.fraction else 'retain'
            if b=='loss':return 'full' if err>.35 else 'sgd' if err>.2 else 'retain'
            if b=='ddm':return 'full' if det.trigger else 'sgd' if err>.35 else 'retain'
            if b=='cusum':return 'full' if len(errhist)>=4 and np.mean(errhist[-2:])-np.mean(errhist[:2])>.08 else 'sgd' if err>.35 else 'retain'
            raise ValueError(b)
        def available():return min(budget.remaining,bucket.tokens) if c.anytime else budget.remaining
        def pay(key,cost_):
            if cost_>available():return False
            if not budget.reserve(key,cost_):return False
            if c.anytime:assert bucket.take(cost_)
            budget.settle(key,cost_);return True
        f=None;action='retain';fb=False;mc=0
        if mode in learned or collect:
            # Full state proxy charged before feature construction; cheap fallback avoids monitoring if unaffordable.
            mc=64*w*d+2*len(FEATURES)
            if collect or pay(f'monitor:{t}',mc):
                f=state(m,frozen,x,y,idx,x[t*w:(t+1)*w],t-last,errhist)
                if not collect:monitor_charged+=mc
            else:mc=0;fb=True
        if collect:
            # Offline labels only, never passed into decisions; known future missing labels censor rewards.
            if t+c.horizon<n:
                future=np.arange((t+1)*w,(t+c.horizon+1)*w);release=clock.reward_release(future)
                if np.isfinite(release):
                    for a in ('sgd','full'):
                        alt=make_action(a,m,x,y,idx,w);gain=float(np.mean((x[future]@m>=0)!=y[future])-np.mean((x[future]@alt>=0)!=y[future]));targets.append((a,f.copy(),gain))
            action=base_action(base)
        elif mode in learned:
            if f is not None:
                scores={};supported=True
                for a,h in heads.items():
                    val,ok=h.predict(f);supported &= ok;lower=0. if mode=='point' else -.03 if mode=='fixed_margin' else h.lower
                    scores[a]=(val+lower)*c.horizon*w-(0. if mode=='no_cost' else c.lam*cost(a,idx,w,d)/max(1,2*w*d))
                feasible=[a for a,s in scores.items() if s>0 and cost(a,idx,w,d)<=available()]
                if feasible and (supported or mode=='point'):action=max(feasible,key=lambda a:scores[a])
                elif mode in ('fallback','live','frozen_state','no_explanation','no_history','no_cost','fixed_margin'):fb=True
            if fb and mode in ('fallback','live','frozen_state','no_explanation','no_history','no_cost','fixed_margin'):
                bc=8*w*d if base in ('loss','ddm','cusum') else 0
                if pay(f'fallback:{t}',bc):monitor_charged+=bc;action=base_action(base)
        else:
            bc=8*w*d if mode in ('loss','ddm','cusum','rccda_cap') else 0
            if pay(f'base:{t}',bc):monitor_charged+=bc;action=base_action(mode)
        monitor+=time.perf_counter_ns()-tick;attempt=action;charge=cost(action,idx,w,d);tick=time.perf_counter_ns()
        if action!='retain' and len(idx) and pay(f'fit:{t}',charge):
            # Charge work before execution, even when a fit raises an exception.
            m=make_action(action,m,x,y,idx,w);adapt_charged+=charge;last=t;version+=1
            if action=='full':det.reset()
        else:denied+=int(action!='retain');action='retain';charge=0
        if mode=='rccda_cap':
            queue=max(0.,queue+int(action=='full')-c.fraction)
            if observed and current_loss is not None:
                best_loss=min(best_loss,current_loss);prev_loss=current_loss
        fit_ns+=time.perf_counter_ns()-tick;adapts[action]+=1;fallbacks+=int(fb)
        tick=time.perf_counter_ns();ids=np.arange((t+1)*w,(t+2)*w);issued[ids]=x[ids]@m;versions[ids]=version;pred_ns+=time.perf_counter_ns()-tick
        if trace:ledger.append((t,attempt,action,version,tuple(idx[-32*w:]),budget.spent,budget.remaining,float(bucket.tokens),charge,fb,tuple(issued[ids])))
    budget.settle('serving',count*mandatory);spent=budget.audit();assert spent==count*mandatory+monitor_charged+adapt_charged
    ids=np.flatnonzero(np.isfinite(issued));pred=issued[ids]>=0;truth=y[ids];tp=int(np.sum(pred&(truth==1)));fp=int(np.sum(pred&(truth==0)));fn=int(np.sum(~pred&(truth==1)));tn=len(ids)-tp-fp-fn;arrived=clock.label_time[ids]<=n-1
    result=dict(mode=mode,errors=fp+fn,records=len(ids),scored_arrived=int(arrived.sum()),arrived_errors=int(np.sum((pred!=truth)&arrived)),f1=2*tp/max(1,2*tp+fp+fn),tp=tp,fp=fp,fn=fn,tn=tn,capacity=budget.capacity,charged=spent,monitor_charge=monitor_charged,adapt_charge=adapt_charged,setup_charge=cost('full',initial,w,d),setup_ns=setup_ns,monitor_ns=monitor,fit_ns=fit_ns,pred_ns=pred_ns,denied=denied,fallbacks=fallbacks,**adapts)
    return result,ledger,targets
