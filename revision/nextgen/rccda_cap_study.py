"""Independent reimplementation of RCCDA's published PD queue rule, capped adaptation only.
No upstream code copied, no claim of original PACS reproduction.
"""
from dataclasses import replace
import argparse,json
from pathlib import Path
import pandas as pd
from stress_v2 import NOM,cases,data
from replay_v2 import replay

def run(out):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for frac in (.025,.125):
        for reg,seed in cases([15,16]):
            x,y=data(reg,seed)
            for v in (.25,1.,4.,16.):
                c=replace(NOM,fraction=frac,rccda_v=v);r,_,_=replay(x,y,c,'rccda_cap',seed);r.update(split='validation',mechanism=reg,seed=seed,fraction=frac,v=v);rows.append(r)
    val=pd.DataFrame(rows);val.to_csv(out/'validation.csv',index=False);selected={}
    for frac,q in val.groupby('fraction'):
        z=q.groupby('v').errors.mean();selected[float(frac)]=float(min(z.index,key=lambda k:(z[k],k)))
    rows=[];checks=0
    for frac,v in selected.items():
        c=replace(NOM,fraction=frac,rccda_v=v)
        for reg,seed in cases([20,21]):
            x,y=data(reg,seed)
            for mode in ('rccda_cap','sgd','cusum','periodic','ddm'):
                r,_,_=replay(x,y,c,mode,seed);r.update(mechanism=reg,seed=seed,fraction=frac,v=v);rows.append(r)
            from replay_v2 import feedback
            import numpy as np
            clock=feedback(len(y),c,seed+222);t=c.warmup+5;xx=x.copy();yy=y.copy();xx[clock.feature_time>t]+=5;yy[clock.label_time>t]=1-yy[clock.label_time>t]
            _,a,_=replay(x,y,c,'rccda_cap',seed,clock=clock,trace=True);_,b,_=replay(xx,yy,c,'rccda_cap',seed,clock=clock,trace=True)
            for u,w in zip(a,b):
                if u[0]>t:break
                assert u[:-1]==w[:-1]
                if u[0]<t:np.testing.assert_allclose(u[-1],w[-1],atol=1e-12,rtol=0)
            checks+=1
    e=pd.DataFrame(rows);e.to_csv(out/'evaluation.csv',index=False);assert (e.charged<=e.capacity).all() and (val.charged<=val.capacity).all();s=e.groupby(['fraction','mode'])[['errors','charged']].mean().reset_index();s.to_csv(out/'aggregate.csv',index=False);summary={'scope':'RCCDA-cap delayed adaptation; not original setting','validation':len(val),'evaluation':len(e),'causal_checks':checks,'selected_V':selected,'cap_violations':0,'results':s.to_dict('records')};(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run(p.parse_args().out)
