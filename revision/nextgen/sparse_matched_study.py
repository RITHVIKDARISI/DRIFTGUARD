"""Matched SGD step-size development study; previously inspected histories only.
Train and select on chronological prefixes, preserve all results. No confirmation.
"""
import argparse,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from sparse_override import replay,Head,Spec
from replay_v2 import Config
from development_benefit import load

class Constant:
    q=0.
    def predict(self,f):return 1.

def run(inputs,archive,out):
    out.mkdir(exist_ok=False,parents=True);streams={k:(x[:,:-1],y) for k,(x,y) in load(inputs,archive).items()};w=32;cuts={k:tuple(int(p*(len(y)//w)) for p in (.45,.60,.75,1.)) for k,(x,y) in streams.items()};rows=[];sel=[]
    etas=(.025,.05,.1,.2,.4);configs={f:Config(anytime=True,fraction=f,warmup=12) for f in (.025,.125)}
    def episode(d,lo,hi,c,s,mode,h=None):
        x,y=streams[d];return replay(x[lo*w:hi*w],y[lo*w:hi*w],c,s,mode,h)[0]
    for fraction,c in configs.items():
        for d in streams:
            _,b,e,_=cuts[d]
            for eta in etas:rows.append(dict(stage='validation',domain=d,fraction=fraction,method='sgd',spec=str(Spec(eta=eta)),eta=eta,**episode(d,b,e,c,Spec(eta=eta),'sgd')))
        q=pd.DataFrame(rows);q=q[(q.fraction==fraction)&(q.stage=='validation')&(q.method=='sgd')].copy();q['rate']=q.errors/q.records;eta=float(q.groupby('eta').rate.mean().idxmin());base=Spec(eta=eta)
        # Heads use the identical, validation-selected baseline step size. Training and calibration are prefix-only.
        tr=[];ca=[]
        for d,(x,y) in streams.items():
            a,b,_,_=cuts[d];r=replay(x[:b*w],y[:b*w],replace(c,warmup=24),Spec(interval=1,eta=eta),'sgd',collect=True)[2];tr.extend(z for z in r if z[3]<a);ca.extend(z for z in r if z[0]>=a and z[3]<b)
        heads={a:Head().fit(tr,ca,a) for a in (10.,100.)};learned=[Spec(i,t,eta,a,l) for i in (4,8,16) for t in (0.,.02,.05) for a in (10.,100.) for l in (False,True)];periodic=[Spec(i,0.,eta) for i in (4,8,16,32)]
        # Bypass (SGD) is the explicit reference, never hidden as a learned win.
        for d in streams:
            _,b,e,_=cuts[d]
            for method,specs in [('sparse',learned),('periodic_override',periodic)]:
                for s in specs:rows.append(dict(stage='validation',domain=d,fraction=fraction,method=method,spec=str(s),eta=eta,**episode(d,b,e,c,s,'sparse',heads[s.alpha] if method=='sparse' else Constant())))
        q=pd.DataFrame(rows);q=q[(q.fraction==fraction)&(q.stage=='validation')].copy();q['rate']=q.errors/q.records
        selected={'sgd':base};rates={}
        for method,specs in [('sgd',[base]),('sparse',learned),('periodic_override',periodic)]:
            p=q[(q.method==method)&(q.eta==eta)];s=p.groupby('spec').rate.mean();name=s.sort_values(kind='stable').index[0];selected[method]=next(z for z in specs if str(z)==name);rates[method]=float(s.loc[name])
        # Predefined 3% validation benefit criterion and per-domain 5% downside margin.
        qbase=q[(q.method=='sgd')&(q.spec==str(base))].set_index('domain');qs=q[(q.method=='sparse')&(q.spec==str(selected['sparse']))].set_index('domain');rel=(qbase.errors-qs.errors)/qbase.errors.clip(lower=1);gate=bool(rates['sparse']<=.97*rates['sgd'] and rel.min()>=-.05)
        sel.append(dict(fraction=fraction,eta=eta,train_rows=len(tr),calibration_rows=len(ca),validation_rates=rates,validation_relative_by_domain=rel.to_dict(),sparse_passes_gate=gate,selected={k:str(v) for k,v in selected.items()}))
        for d in streams:
            _,_,e,n=cuts[d]
            for method,s in selected.items():rows.append(dict(stage='evaluation',domain=d,fraction=fraction,method=method,spec=str(s),eta=eta,**episode(d,e,n,c,s,'sgd' if method=='sgd' else 'sparse',heads[s.alpha] if method=='sparse' else Constant() if method=='periodic_override' else None)))
    df=pd.DataFrame(rows);assert (df.charged<=df.capacity).all();df.to_csv(out/'trajectories.csv',index=False);p=[]
    for (d,f),q in df[df.stage=='evaluation'].groupby(['domain','fraction']):
        b=q[q.method=='sgd'].iloc[0];assert q.records.nunique()==1 and q.capacity.nunique()==1
        for r in q.itertuples():p.append(dict(domain=d,fraction=f,method=r.method,errors=r.errors,sgd_errors=b.errors,relative=(b.errors-r.errors)/max(1,b.errors),charged=r.charged,sgd_charged=b.charged,monitor_charge=r.monitor_charge,fulls=r.fulls))
    p=pd.DataFrame(p);p.to_csv(out/'paired.csv',index=False);summary=dict(scope='exploratory: previously exposed chronological histories; equal SGD step size; proxy cost not measured parity',selection=sel,validation=int((df.stage=='validation').sum()),evaluation=int((df.stage=='evaluation').sum()),cap_violations=0,means=p.groupby('method').relative.mean().to_dict(),worst=p.groupby('method').relative.min().to_dict());(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.out)
