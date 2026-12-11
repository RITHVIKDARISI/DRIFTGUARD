"""E04 controlled-drift development study, NOT locked confirmation.
Thirty independent development generator seeds per mechanism; no true mechanism feature.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from development_benefit import W,FEATS,prepare,states,errors
from resource_replay import replay,H
MECHANISMS=('stationary','benign_covariate','harmful_covariate_conditional','pure_conditional','abrupt','gradual','recurring','mixed')
N=160;D=5;DELAY=1;FRAC=.125;SEEDS=30;CONFIGS=(('frozen',0),('periodic',.5),('sgd',1),('random',.02),('loss',.35),('cusum',.30));LEARNED=(('point',.002),('lcb',.002),('fallback',.002))

def generate(mechanism,seed):
    rng=np.random.default_rng(seed);t=np.repeat(np.arange(N),W);u=t/N;x=rng.normal(size=(len(t),D));base=np.array([1.7,-1.1,.7,.0,.0]);other=np.array([-1.3,1.6,.6,.0,.0]);beta=np.tile(base,(len(t),1));bias=np.zeros(len(t));mix=np.zeros(len(t));sigma=np.ones(len(t))
    if mechanism=='benign_covariate':x[:,3:]+=2.5*(u>=.45)[:,None]
    elif mechanism=='harmful_covariate_conditional':
        s=np.clip((u-.35)/.25,0,1);x[:,0]+=2*s;beta=(1-s[:,None])*base+s[:,None]*other;bias=-.8*s
    elif mechanism=='pure_conditional':
        s=np.clip((u-.35)/.35,0,1);beta=(1-s[:,None])*base+s[:,None]*other
    elif mechanism=='abrupt':
        s=(u>=.45).astype(float);beta=(1-s[:,None])*base+s[:,None]*(-base);bias=.4*s
    elif mechanism=='gradual':mix=np.clip((u-.35)/.35,0,1)
    elif mechanism=='recurring':
        s=((t//40)%2).astype(float);beta=(1-s[:,None])*base+s[:,None]*other
    elif mechanism=='mixed':
        s=np.select([u<.25,u<.43,u<.68,u<.82],[0.,1.,.3,1.],default=0.);beta=(1-s[:,None])*base+s[:,None]*other;x[:,1]+=1.2*np.sin(8*np.pi*u);bias=.8*np.sin(4*np.pi*u);sigma=1+.6*(u>.5)
    elif mechanism!='stationary':raise ValueError(mechanism)
    prob=expit((np.sum(beta*x,axis=1)+bias)/sigma)
    if mechanism=='gradual':prob=(1-mix)*prob+mix*expit(x@other-.3)
    y=(rng.random(len(t))<prob).astype(int)
    return prepare(x,y), {'positives':int(y.sum()),'records':len(y)}

def cases():
    for j,reg in enumerate(MECHANISMS):
        for i in range(SEEDS):yield reg,10000+j*1000+i,('train' if i<10 else 'calibration' if i<15 else 'validation' if i<20 else 'eval')

def cf(x,y,reg,seed):
    rows=[];n=len(y)//W
    for policy in ('retain','periodic','incremental','random'):
        for t,f,c,a in states(x,y,DELAY,policy,seed=seed):
            if t+H>=n:continue
            xx=x[(t+1)*W:(t+H+1)*W];yy=y[(t+1)*W:(t+H+1)*W];base=errors(c['retain'],xx,yy)
            for action in ('sgd','full'):rows.append((reg,seed,t,policy,action,(base-errors(c[action],xx,yy))/(H*W),*f))
    return pd.DataFrame(rows,columns=['mechanism','seed','t','policy','action','gain',*FEATS])

def learn(train,cal):
    models={};bounds={};support={}
    for a in ('sgd','full'):
        tr=train[train.action==a];ca=cal[cal.action==a];x=tr[list(FEATS)].to_numpy();z=ca[list(FEATS)].to_numpy();m=HistGradientBoostingRegressor(max_leaf_nodes=7,max_iter=60,l2_regularization=2,random_state=11).fit(x,tr.gain);r=ca.gain.to_numpy()-m.predict(z);models[a]=m;bounds[a]=(min(float(np.quantile(r,.05)),-1/(H*W)),max(float(np.quantile(r,.95)),1/(H*W)));support[a]=(np.quantile(x,.005,axis=0),np.quantile(x,.995,axis=0))
    return models,bounds,support

def benefit_eval(d,heads):
    rows=[];m,b,_=heads
    for (reg,seed,a),q in d.groupby(['mechanism','seed','action']):
        y=q.gain.to_numpy();p=m[a].predict(q[list(FEATS)].to_numpy());lo,hi=b[a];pos=p+lo>0
        rows.append(dict(mechanism=reg,seed=int(seed),action=a,n=len(y),mae=float(np.mean(abs(y-p))),zero_mae=float(np.mean(abs(y))),coverage=float(np.mean((y>=p+lo)&(y<=p+hi))),positive_lcb=int(pos.sum()),harm=int((pos&(y<0)).sum())))
    return rows

def eval_policies(cases_,heads,configs,base=None):
    rows=[]
    for reg,seed,(x,y) in cases_:
        for mode,p in configs:
            r,_,_=replay(x,y,33,N-1,FRAC,mode,p,heads,base,seed);r.update(mechanism=reg,seed=seed);rows.append(r)
    return pd.DataFrame(rows)

def paired(e,base,configs):
    rows=[]
    for (reg,seed),q in e.groupby(['mechanism','seed']):
        b=q[(q['mode']==base[0])&(q.param==base[1])].iloc[0]
        for mode,p in configs:
            a=q[(q['mode']==mode)&(q.param==p)].iloc[0];rows.append(dict(mechanism=reg,seed=int(seed),method=mode,param=p,errors=int(a.errors),baseline_errors=int(b.errors),delta=int(a.errors-b.errors),relative_reduction=float((b.errors-a.errors)/max(1,b.errors)),charged=int(a.charged),baseline_charged=int(b.charged),capacity=int(a.capacity)))
    return pd.DataFrame(rows)

def summarize(p):
    rng=np.random.default_rng(20261211);out=[]
    for method,q in p.groupby('method'):
        groups=[z.relative_reduction.to_numpy() for _,z in q.groupby('mechanism')];boot=np.stack([rng.choice(a,size=(3000,len(a)),replace=True).mean(1) for a in groups]).mean(0);out.append(dict(method=method,n=len(q),wins=int((q.delta<0).sum()),ties=int((q.delta==0).sum()),losses=int((q.delta>0).sum()),equal_regime_mean=float(np.mean([a.mean() for a in groups])),descriptive_seed_bootstrap_95=[float(v) for v in np.quantile(boot,[.025,.975])],worst_seed=float(q.relative_reduction.min())))
    return out

def main(out):
    out.mkdir(parents=True,exist_ok=False);splits={k:[] for k in ('train','calibration','validation','eval')};manifest=[]
    for reg,seed,split in cases():
        data,meta=generate(reg,seed);splits[split].append((reg,seed,data));manifest.append(dict(mechanism=reg,seed=seed,split=split,**meta))
    pd.DataFrame(manifest).to_csv(out/'seed_manifest.csv',index=False);print('generated',len(manifest),'histories',flush=True)
    assert len({x['seed'] for x in manifest})==len(manifest)
    tr=pd.concat([cf(*data,reg,seed) for reg,seed,data in splits['train']],ignore_index=True);print('train',len(tr),flush=True)
    ca=pd.concat([cf(*data,reg,seed) for reg,seed,data in splits['calibration']],ignore_index=True);heads=learn(tr,ca);print('calibration',len(ca),flush=True)
    # Fit the reference only on validation seeds, aggregated equally over mechanisms.
    v=eval_policies(splits['validation'],heads,CONFIGS);scores=v.groupby(['mode','param']).errors.mean();mode,p=min(scores.index,key=lambda k:(scores[k],k));base=(str(mode),float(p));print('baseline',base,flush=True)
    vl=eval_policies(splits['validation'],heads,LEARNED,base);v=pd.concat([v,vl],ignore_index=True);v.to_csv(out/'validation.csv',index=False)
    # Development-only validation gate with 3% practical improvement and no extra charge.
    vmean=v.groupby(['mode','param'])[['errors','charged']].mean();b=vmean.loc[base];eligible=[]
    for k in LEARNED:
        z=vmean.loc[k];gain=(b.errors-z.errors)/max(1,b.errors)
        if gain>=.03 and z.charged<=b.charged:eligible.append((k,gain))
    bypass=max(eligible,key=lambda z:z[1])[0] if eligible else base;print('bypass',bypass,flush=True)
    erows=[];benefit=[]
    for reg,seed,data in splits['eval']:
        benefit+=benefit_eval(cf(*data,reg,seed),heads);erows.append(eval_policies([(reg,seed,data)],heads,CONFIGS+LEARNED,base))
    e=pd.concat(erows,ignore_index=True);e.to_csv(out/'evaluation.csv',index=False);bdf=pd.DataFrame(benefit);bdf.to_csv(out/'benefit_by_seed.csv',index=False);p=paired(e,base,LEARNED);bp=paired(e,base,(bypass,));bp['method']='validation_bypass';p=pd.concat([p,bp],ignore_index=True);p.to_csv(out/'paired.csv',index=False)
    # Compare all methods under a common cap on identical record counts for each seed.
    assert (e.charged<=e.capacity).all() and (v.charged<=v.capacity).all()
    assert (e.groupby(['mechanism','seed']).records.nunique()==1).all();assert (e.groupby(['mechanism','seed']).capacity.nunique()==1).all()
    # Distinct generator seeds are statistical units; overlapping actions/horizons are not.
    summary=dict(scope='controlled synthetic development, not confirmation',mechanisms=list(MECHANISMS),seeds_per_mechanism=SEEDS,split_counts={k:len(v) for k,v in splits.items()},training_cf_rows=len(tr),calibration_cf_rows=len(ca),evaluation_benefit_rows=int(bdf.n.sum()),benefit_mean_mae=float(bdf.mae.mean()),benefit_zero_mae=float(bdf.zero_mae.mean()),benefit_coverage_mean=float(bdf.coverage.mean()),benefit_harm=int(bdf.harm.sum()),benefit_positive_lcb=int(bdf.positive_lcb.sum()),reference=list(base),bypass=list(bypass),validation_trajectories=len(v),evaluation_trajectories=len(e),cap_violations=0,methods=summarize(p));(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('out',type=Path);a=pa.parse_args();main(a.out)
