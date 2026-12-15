"""Fixed protocol 598cb872. Exploratory full-information shadow selection."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED='6694d7362ac18247ef8957b9a9cfb5387b82a258cac01a9e0046d9bd1efbb195'

def weights(loss,delay,method):
    n,m=loss.shape;r=delay+1;eta=np.sqrt(8*np.log(m)*r/n);p=np.empty_like(loss)
    totals=np.zeros((r,m))
    for i in range(n):
        end=max(0,i-delay)
        if method=='Uniform':w=np.ones(m)
        elif method in ('FTL','Rolling16'):
            a=loss[max(0,end-16) if method=='Rolling16' else 0:end].sum(axis=0)
            w=(a==a.min()).astype(float)
        elif method=='InterleavedHedge':
            if i>=r:totals[i%r]+=loss[i-r]
            z=-eta*totals[i%r];w=np.exp(z-z.max())
        else:raise ValueError(method)
        p[i]=w/w.sum()
    return p

def main():
    ap=argparse.ArgumentParser();ap.add_argument('decisions',type=Path);ap.add_argument('--out',type=Path,default=Path(__file__).parent);args=ap.parse_args()
    assert hashlib.sha256(args.decisions.read_bytes()).hexdigest()==EXPECTED
    d=pd.read_csv(args.decisions);d=d[d.repeat==0];methods=['Uniform','FTL','Rolling16','InterleavedHedge'];rows=[];checks=0
    for (domain,delay,fraction),g in d.groupby(['domain','delay','fraction']):
        assert not g.duplicated(['target_block','method']).any()
        p=g.pivot(index='target_block',columns='method',values='errors').sort_index();assert not p.isna().any().any() and len(p.columns)==4 and (np.diff(p.index)==1).all()
        assert (g.latest_label_block==g.target_block-1-delay).all()
        l=p.to_numpy(float)/32;n,m=l.shape;assert ((l>=0)&(l<=1)).all()
        best=float(p.sum().min());oracle=float(p.min(axis=1).sum());bound=float(32*np.sqrt(n*(delay+1)*np.log(m)/2));r=dict(domain=domain,delay=int(delay),fraction=float(fraction),blocks=n,best_fixed=best,best_method=str(p.sum().idxmin()),oracle=oracle,oracle_gap=best-oracle,regret_bound=bound,shadow_training_rows=int(g.training_rows.sum()),shadow_full_fits=int(g.full_fits.sum()),shadow_sgd_steps=int(g.sgd_steps.sum()),shadow_replay_cpu_ms=float(g.total_cpu_ms.sum()))
        for method in methods:
            w=weights(l,int(delay),method);r[method]=float(32*np.sum(w*l));assert np.allclose(w.sum(axis=1),1)
            for i in (0,n//2,n-1):
                changed=l.copy();changed[max(0,i-int(delay)):]=1-changed[max(0,i-int(delay)):];assert np.allclose(weights(changed,int(delay),method)[i],w[i]);checks+=1
        assert r['InterleavedHedge']-best<=bound+1e-8
        rows.append(r)
    a=pd.DataFrame(rows);assert len(a)==48;args.out.mkdir(parents=True,exist_ok=True);a.to_csv(args.out/'selector_results.csv',index=False)
    s=a.query('delay==1 and fraction==0.125');summary={'protocol_commit':'598cb8728764603b02bc0fbd37f5057b6fc74d32','configurations':len(a),'causality_checks':checks,'regret_bound_checks':len(a),'hedge_beats_best_fixed':int((a.InterleavedHedge<a.best_fixed-1e-8).sum()),'hedge_beats_uniform':int((a.InterleavedHedge<a.Uniform-1e-8).sum()),'primary':s.to_dict('records')};(args.out/'selector_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(s.to_string(index=False));print(json.dumps({k:v for k,v in summary.items() if k!='primary'},indent=2))
if __name__=='__main__':main()
