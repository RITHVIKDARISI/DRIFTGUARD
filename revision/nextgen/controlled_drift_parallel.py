"""Parallel driver for the original E04 development protocol (no seed/setting changes)."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
import controlled_drift as c

def cf_job(case):
    reg,seed,data=case
    return c.cf(*data,reg,seed)

def policy_job(args):
    case,heads,configs,base=args
    return c.eval_policies([case],heads,configs,base)

def main(out,workers):
    out.mkdir(parents=True,exist_ok=False);splits={k:[] for k in ('train','calibration','validation','eval')};manifest=[]
    for reg,seed,split in c.cases():
        data,meta=c.generate(reg,seed);splits[split].append((reg,seed,data));manifest.append(dict(mechanism=reg,seed=seed,split=split,**meta))
    pd.DataFrame(manifest).to_csv(out/'seed_manifest.csv',index=False);assert len({x['seed'] for x in manifest})==len(manifest)
    print('generated',len(manifest),'histories',flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tr=pd.concat(pool.map(cf_job,splits['train']),ignore_index=True);print('train',len(tr),flush=True)
        ca=pd.concat(pool.map(cf_job,splits['calibration']),ignore_index=True);heads=c.learn(tr,ca);print('calibration',len(ca),flush=True)
        def policies(split,configs,base=None):return pd.concat(pool.map(policy_job,[(case,heads,configs,base) for case in splits[split]]),ignore_index=True)
        v=policies('validation',c.CONFIGS);scores=v.groupby(['mode','param']).errors.mean();mode,p=min(scores.index,key=lambda k:(scores[k],k));base=(str(mode),float(p));print('baseline',base,flush=True)
        v=pd.concat([v,policies('validation',c.LEARNED,base)],ignore_index=True);v.to_csv(out/'validation.csv',index=False)
        vmean=v.groupby(['mode','param'])[['errors','charged']].mean();b=vmean.loc[base];eligible=[]
        for k in c.LEARNED:
            z=vmean.loc[k];gain=(b.errors-z.errors)/max(1,b.errors)
            if gain>=.03 and z.charged<=b.charged:eligible.append((k,gain))
        bypass=max(eligible,key=lambda z:z[1])[0] if eligible else base;print('bypass',bypass,flush=True)
        e=policies('eval',c.CONFIGS+c.LEARNED,base);e.to_csv(out/'evaluation.csv',index=False)
        benefit=[]
        for q in pool.map(cf_job,splits['eval']):benefit+=c.benefit_eval(q,heads)
    bdf=pd.DataFrame(benefit);bdf.to_csv(out/'benefit_by_seed.csv',index=False);p=c.paired(e,base,c.LEARNED);bp=c.paired(e,base,(bypass,));bp['method']='validation_bypass';p=pd.concat([p,bp],ignore_index=True);p.to_csv(out/'paired.csv',index=False)
    assert (e.charged<=e.capacity).all() and (v.charged<=v.capacity).all()
    assert (e.groupby(['mechanism','seed']).records.nunique()==1).all() and (e.groupby(['mechanism','seed']).capacity.nunique()==1).all()
    summary=dict(scope='controlled synthetic development, not confirmation; parallel stage timing not isolated',mechanisms=list(c.MECHANISMS),seeds_per_mechanism=c.SEEDS,split_counts={k:len(v) for k,v in splits.items()},training_cf_rows=len(tr),calibration_cf_rows=len(ca),evaluation_benefit_rows=int(bdf.n.sum()),benefit_mean_mae=float(bdf.mae.mean()),benefit_zero_mae=float(bdf.zero_mae.mean()),benefit_coverage_mean=float(bdf.coverage.mean()),benefit_harm=int(bdf.harm.sum()),benefit_positive_lcb=int(bdf.positive_lcb.sum()),reference=list(base),bypass=list(bypass),validation_trajectories=len(v),evaluation_trajectories=len(e),cap_violations=0,methods=c.summarize(p));(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=3);a=p.parse_args();main(a.out,a.workers)
