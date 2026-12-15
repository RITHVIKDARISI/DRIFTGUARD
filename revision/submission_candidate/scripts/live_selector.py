"""Live, measured development-only experiment; no independent confirmation."""
import copy,pickle,gzip,json,time,os,hashlib,argparse
from pathlib import Path
from collections import deque
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from river import forest,tree
from state_selector_audit import data,episode,features,verify
W=32; WARM=12; CAPS=(100000,500000); MODES=('sgd','arf','old_deep','ridge_deep','ridge_pickle')
def head_fit(d,old):
    p=old/'ledgers.jsonl.gz';verify(p,json.loads((old/'summary.json').read_text())['ledger_sha256']);X=[];Y=[];weights=[]
    for z in map(json.loads,gzip.open(p,'rt')):
        r=z['summary']
        if r['stage']=='validation' and r['mode']=='gate' and 'rate=32, margin=0.02,' in r['spec']:
            _,y=episode(d,r);f,t,_=features(z['steps'],y);X.append(f);Y.append(t);weights.extend([1/len(t)]*len(t))
    assert len(Y)==4 and sum(map(len,Y))==231
    return make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(np.concatenate(X),np.concatenate(Y),ridge__sample_weight=np.array(weights)*len(weights)/4)
def state(a,b,h):
    p=np.asarray(h,float).reshape(-1,3)
    def m(q):return [q[:,0].mean(),q[:,1].mean(),(q[:,0]-q[:,1]).mean(),q[:,2].mean()] if len(q) else [0.]*4
    return np.array([a.mean(),b.mean(),(a!=b).mean(),((a==1)&(b==0)).mean(),((a==0)&(b==1)).mean(),len(h)/(8*W),*m(p),*m(p[-W:]),*m(p[-2*W:])])
def clock(n,stress):
    ft=np.arange(n)//W;rng=np.random.default_rng(11);lt=(ft+(rng.integers(1,5,n) if stress else 1)).astype(float)
    if stress:lt[rng.random(n)<.3]=np.inf
    return ft,lt
class Tick:
    def __init__(self):self.n=0
    def __call__(self):self.n+=100;return self.n
def replay(raw,y,mode,cap,head,profile=None,stress=False,cpu=time.process_time_ns,wall=time.perf_counter_ns):
    raw=np.ascontiguousarray(raw,float);n=len(y)//W;y=np.asarray(y[:n*W],int);raw=raw[:len(y)];ft,lt=clock(len(y),stress);count=(n-WARM-1)*W;capacity=cap*count;start=cpu();ws=wall();events=[];rows=[];hy=mode not in ('sgd','arf');history=deque(maxlen=8*W);linear=np.full(len(y),-1,int);shadow=linear.copy();served=linear.copy();seen=[];cursor=0;order=np.argsort(lt,kind='stable');dim=raw.shape[1];x=np.zeros((len(y),dim+1))
    def event(key,stage,fn,bound=None,deadline=None,reserve=0):
        ts=cpu();w0=wall();outcome='committed';r=None;err=None
        if bound is not None and capacity-(ts-start)-reserve<bound:outcome='denied_budget'
        elif deadline is not None and w0>=deadline:outcome='denied_deadline'
        else:
            try:r=fn()
            except Exception as ex:
                if bound is None:raise
                outcome='failed';err=type(ex).__name__
            if outcome=='committed' and deadline is not None and wall()>deadline:outcome='late'
        dt=cpu()-ts;dw=wall()-w0
        if bound is not None and outcome=='committed' and (dt>bound or ts-start+dt>capacity):outcome='overrun'
        events.append(dict(key=key,stage=stage,cpu_ns=dt,wall_ns=dw,outcome=outcome,bound_ns=bound,error=err));return r if outcome=='committed' else None,outcome
    def setup():
        mu=raw[:WARM*W].mean(0);sd=raw[:WARM*W].std(0);sd=np.where(sd>0,sd,1.)
        def expose(ids):x[ids,:-1]=np.clip((raw[ids]-mu)/sd,-8,8);x[ids,-1]=1
        expose(np.arange(WARM*W));ids=np.flatnonzero(lt<=WARM-1)
        if mode=='arf':
            m=forest.ARFClassifier(n_models=10,max_depth=8,seed=11)
            for j in ids:m.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
        else:
            m=np.zeros(dim+1)
            if len(ids):
                for _ in range(20):
                    g=x[ids].T@(expit(x[ids]@m)-y[ids])/len(ids);g[:-1]+=.001*m[:-1];m-=.1*g
        v=None
        if hy:
            v=tree.HoeffdingAdaptiveTreeClassifier(grace_period=32,max_depth=8,seed=11)
            for j in ids:v.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
        return expose,m,v
    (expose,m,v),_=event('setup','setup',setup)
    for t in range(WARM,n-1):
        deadline=wall()+20_000_000
        def observe():
            nonlocal cursor,seen
            expose(np.arange(t*W,(t+1)*W));arr=[]
            while cursor<len(order) and lt[order[cursor]]<=t:
                j=int(order[cursor]);cursor+=1;seen.append(j)
                if lt[j]>=WARM:arr.append(j)
                if hy and shadow[j]>=0:history.append((int(linear[j]!=y[j]),int(shadow[j]!=y[j]),int(y[j])))
            seen=sorted(seen)[-W:];assert all(lt[j]<=t and ft[j]<=t for j in seen+arr);return arr,list(seen)
        (arr,ids),_=event(f'{t}:observe','monitor',observe)
        def update():
            if mode=='arf':
                for j in arr:m.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
                return m
            if not ids:return m
            a=x[ids];g=a.T@(expit(a@m)-y[ids])/len(ids);g[:-1]+=.001*m[:-1];return m-.05*g
        m,_=event(f'{t}:base','base_update',update);outcome='not_due'
        if hy and arr:
            def adapt():
                c=pickle.loads(pickle.dumps(v,protocol=pickle.HIGHEST_PROTOCOL)) if mode=='ridge_pickle' else copy.deepcopy(v)
                for j in arr:c.learn_one(dict(enumerate(x[j,:-1])),int(y[j]))
                return c
            bound=profile['optional'] if profile else 30_000_000;reserve=(n-t-1)*profile['mandatory']+profile['closing'] if profile else 0
            new,outcome=event(f'{t}:optional','adaptation',adapt,bound,deadline,reserve)
            if outcome=='committed':v=new
        target=np.arange((t+1)*W,(t+2)*W)
        def predict():
            expose(target)
            def pt(c):return np.array([int(k) if (k:=c.predict_one(dict(enumerate(x[j,:-1])))) is not None else 0 for j in target],int)
            a=pt(m) if mode=='arf' else (x[target]@m>=0).astype(int);b=pt(v) if hy else a;f=state(a,b,history) if hy else None
            gain=(float(f[6]-f[7]) if mode=='old_deep' else float(head.predict(f.reshape(1,-1))[0])) if hy else 0.;use=hy and ((len(history)>=W and gain>.02) if mode=='old_deep' else gain>0)
            return a,b,gain,use
        (a,b,gain,use),_=event(f'{t}:predict','prediction',predict);linear[target]=a;shadow[target]=b;served[target]=b if use else a;rows.append(dict(t=t,arrived=arr,train_ids=arr if mode=='arf' else ids,target=target.tolist(),linear=a.tolist(),shadow=b.tolist(),pred=served[target].tolist(),gain=gain,use=bool(use),optional=outcome,deadline_missed=wall()>deadline))
    def score():
        ids=np.flatnonzero(served>=0);z=y[ids];p=served[ids];tp=int(((p==1)&(z==1)).sum());fp=int(((p==1)&(z==0)).sum());fn=int(((p==0)&(z==1)).sum());return dict(records=len(ids),errors=fp+fn,tp=tp,fp=fp,fn=fn,tn=len(ids)-tp-fp-fn,f1=2*tp/max(1,2*tp+fp+fn),linear_errors=int((linear[ids]!=z).sum()),shadow_errors=int((shadow[ids]!=z).sum()))
    metrics,_=event('score','score',score);event('encode','encode',lambda:json.dumps(rows,separators=(',',':')));elapsed=cpu()-start;wall_elapsed=wall()-ws;residual=elapsed-sum(e['cpu_ns'] for e in events);assert residual>=0
    return dict(summary=dict(mode=mode,cap=cap,**metrics,cpu_ns=elapsed,wall_ns=wall_elapsed,cpu_per_record=elapsed/count,residual_ns=residual,overrun_ns=max(0,elapsed-capacity),optional_commits=sum(r['optional']=='committed' for r in rows),optional_denials=sum(r['optional'].startswith('denied') for r in rows),deadline_misses=sum(r['deadline_missed'] for r in rows),selected_blocks=sum(r['use'] for r in rows)),steps=rows,events=events)
def profile(recs):
    m=[];o=[];c=[]
    for r in recs:
        by={};res=r['summary']['residual_ns']/len(r['steps'])
        for e in r['events']:
            if e['stage'] in ('monitor','prediction','base_update'):t=e['key'].split(':')[0];by[t]=by.get(t,0)+e['cpu_ns']
            if e['stage']=='adaptation' and not e['outcome'].startswith('denied'):o.append(e['cpu_ns'])
        m.extend(v+res for v in by.values());c.append(sum(e['cpu_ns'] for e in r['events'] if e['stage'] in ('score','encode'))+2*res)
    return dict(mandatory=int(np.ceil(1.5*max(m))),closing=int(np.ceil(1.5*max(c))),optional=max(1_000_000,int(np.ceil(1.5*max(o,default=0)))))
def run(inputs,archive,datasets,old,out,part):
    out.mkdir(parents=True,exist_ok=True);d=data(inputs,archive,datasets);head=head_fit(d,old);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    if part=='calibrate':
        profiles={};allr=[]
        for mode in MODES[2:]:
            recs=[]
            for dom in list(d)[:4]:
                x,y=episode(d,dict(domain=dom,stage='validation'));r=replay(x,y,mode,CAPS[1],head);r['summary'].update(domain=dom,stage='calibration');allr.append(r);recs.append(r)
            profiles[mode]=profile(recs);print(mode,profiles[mode],flush=True)
        (out/'profiles.json').write_text(json.dumps(profiles,indent=2)+'\n')
    else:
        profiles=json.loads((out/'profiles.json').read_text());allr=[];dom=part;x,y=episode(d,dict(domain=dom,stage='evaluation'))
        for cap in CAPS:
            for mode in MODES:
                r=replay(x,y,mode,cap,head,profiles.get(mode));r['summary'].update(domain=dom,stage='evaluation');allr.append(r)
        x=x[:min(len(x),48*W)].copy();y=y[:len(x)].copy();checks=eq=0
        for stress in (False,True):
            ft,lt=clock(len(y),stress);t=WARM+4;xx=x.copy();yy=y.copy();xx[ft>t]+=999;yy[lt>t]=1-yy[lt>t]
            def f(a,b,m):return replay(a,b,m,CAPS[1],head,None,stress,Tick(),Tick())['steps']
            for mode in MODES:
                a=f(x,y,mode);b=f(xx,yy,mode);assert [z for z in a if z['t']<t]==[z for z in b if z['t']<t],(dom,mode,stress);checks+=1
            assert f(x,y,'ridge_deep')==f(x,y,'ridge_pickle'),(dom,stress);eq+=1
        (out/f'{part}_checks.json').write_text(json.dumps(dict(causal=checks,equivalence=eq)))
    with gzip.GzipFile(filename=str(out/f'{part}.jsonl.gz'),mode='wb',mtime=0) as f:
        for r in allr:f.write((json.dumps(r,separators=(',',':'))+'\n').encode())
    print(part,[(r['summary']['mode'],r['summary']['cap'],r['summary']['errors'],r['summary']['overrun_ns']) for r in allr],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ['inputs','archive','datasets','old','out']];p.add_argument('part');a=p.parse_args();run(**vars(a))
