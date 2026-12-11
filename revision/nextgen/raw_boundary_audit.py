"""Audit raw-data causal boundary; preserve original experimental results."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from development_benefit import HASHES,ARCHIVE_SHA,verified,prepare
from sparse_override import replay,Spec
from replay_v2 import Config

def load_raw(inputs,archive):
    for name,digest in HASHES.items():verified(inputs/name,digest)
    verified(archive,ARCHIVE_SHA)
    bike=pd.read_csv(inputs/'hour.csv').sort_values(['dteday','hr'],kind='stable')
    b=bike[['season','mnth','hr','holiday','weekday','workingday','weathersit','temp','atemp','hum','windspeed']].copy();b['class']=(bike.cnt>=200).astype(int)
    e=pd.read_csv(inputs/'elec.csv').drop(columns=['nswprice','vicprice']);w=pd.read_csv(inputs/'weather.csv')
    with zipfile.ZipFile(archive) as z:o=pd.read_csv(z.open('occupancy.csv'))
    out={}
    for name,df in [('BikeSharing',b),('Electricity',e),('Weather',w),('Occupancy',o)]:
        x=df.iloc[:-1,:-1].to_numpy(float);y=df.iloc[1:,-1].to_numpy(int);n=int((len(y)//32)*.6)*32;x=x[:n];y=y[:n]
        if not np.isfinite(x).all() or not set(np.unique(y))<={0,1}:raise ValueError(name)
        # trailing intercept for compatibility with matched-study input schema
        out[name]=(np.ascontiguousarray(np.column_stack([x,np.ones(n)])),y)
    return out

def boundary_checks(streams):
    rows=[]
    for name,(x,y) in streams.items():
        y=y[:64*32];x=x[:len(y),:-1].copy()
        for warmup in (12,24):
            t=warmup+2;cfg=Config(warmup=warmup,anytime=True);xx=x.copy();xx[(t+1)*32:32*32,0]+=10000
            y2=y.copy();y2[(t+1)*32:]=1-y2[(t+1)*32:]
            def logits(z,v):
                _,a,_=replay(z,v,cfg,Spec(eta=.025),'sgd',trace=True)
                return np.asarray([r[-1] for r in a if r[0]<t])
            a=logits(prepare(x,y)[0][:,:-1],y);b=logits(prepare(xx,y2)[0][:,:-1],y2);c=logits(x,y);d=logits(xx,y2)
            np.testing.assert_array_equal(c,d)
            rows.append(dict(domain=name,warmup=warmup,cutoff=t,served_prefix_records=int(a.size),old_max_logit_delta=float(np.max(abs(a-b))),old_prediction_mismatches=int(np.sum((a>=0)!=(b>=0))),raw_max_logit_delta=float(np.max(abs(c-d))),raw_prediction_mismatches=int(np.sum((c>=0)!=(d>=0)))))
    return rows

def main(inputs,archive,out):
    out.mkdir(parents=True,exist_ok=False);rows=boundary_checks(load_raw(inputs,archive));pd.DataFrame(rows).to_csv(out/'boundary_checks.csv',index=False)
    meta=dict(scope='known development histories; raw boundary correction',checks_passed=len(rows),old_noninvariant=sum(r['old_max_logit_delta']>0 for r in rows),boundary_checks=rows)
    (out/'audit.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2),flush=True)
    import sparse_matched_study
    sparse_matched_study.load=load_raw
    sparse_matched_study.run(inputs,archive,out/'raw_matched')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.inputs,a.archive,a.out)
