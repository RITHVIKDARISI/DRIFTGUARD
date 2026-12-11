"""Development-only calibrated admission with measured mandatory/residual reserve.
Fit on old validation episodes, freeze estimates before old evaluation replay.
No claim of a deterministic hardware bound or independent confirmation.
"""
import argparse,gzip,hashlib,json,math,os,time
from pathlib import Path
import numpy as np,pandas as pd
from transactional_replay import replay,ESTIMATE,CAPS,W
from raw_boundary_audit import load_raw
from official_arf_audit import dependencies

def derive(records):
    profiles={}
    for method in ESTIMATE:
        mandatory=[];closing=[];updates=[]
        for r,rows,events in records:
            if r['method']!=method:continue
            # Conservative empirical maxima: sum maxima of mandatory stages per block;
            # unassigned CPU spread over blocks, with a separate closure allowance.
            b={}
            for e in events:
                if e['stage'] in ('monitor','prediction'):
                    t=int(e['key'].split(':')[0]);b[t]=b.get(t,0)+e['actual_cpu_ns']
                if e['stage']=='adaptation' and e['outcome'] in ('committed','overrun','late','failed'):updates.append(e['actual_cpu_ns'])
            residual=math.ceil(r['unattributed_cpu_ns']/max(1,len(rows)))
            mandatory.extend(v+residual for v in b.values())
            closing.append(sum(e['actual_cpu_ns'] for e in events if e['stage'] in ('retrospective_scoring','ledger_encoding'))+2*residual)
        profiles[method]=dict(mandatory_per_block_ns=math.ceil(1.5*max(mandatory)),closing_ns=math.ceil(1.5*max(closing)),update_ns=max(ESTIMATE[method],math.ceil(1.5*max(updates))))
    return profiles

def run(inputs,archive,out):
    out.mkdir(parents=True,exist_ok=False);deps=dependencies();streams=load_raw(inputs,archive)
    if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    val=[];rawval=[]
    for dom,(x,y) in streams.items():
        n=len(y)//W;v=int(.6*n)*W;e=int(.75*n)*W;raw=np.ascontiguousarray(x[v:e,:-1]);truth=y[v:e]
        for method in ESTIMATE:
            r,rows,events=replay(raw,truth,method,'transaction',500_000);r['domain']=dom;val.append((r,rows,events));rawval.append(r)
    profiles=derive(val);lock={'scope':'development calibration only; not confirmation lock','factor':1.5,'validation':'60–75% of previously exposed prefix','evaluation':'75–100% of previously exposed prefix','profiles':profiles,'caps_ns_per_record':CAPS,'note':'Empirical maxima do not certify hardware bounds; include all observed overruns.'};(out/'admission_profile.json').write_text(json.dumps(lock,indent=2)+'\n');pd.DataFrame(rawval).to_csv(out/'validation.csv',index=False)
    print(json.dumps(lock,indent=2),flush=True)
    evaluation=[];allrows=[]
    for dom,(x,y) in streams.items():
        e=int(.75*(len(y)//W))*W;raw=np.ascontiguousarray(x[e:,:-1]);truth=y[e:]
        for cap in CAPS:
            for method in ESTIMATE:
                r,rows,events=replay(raw,truth,method,'transaction',cap,profile=profiles[method]);r['domain']=dom;evaluation.append(dict(summary=r,steps=rows,events=events));allrows.append(r);print(dom,cap,method,r['errors'],r['observed_overrun_ns'],r['denied_updates'],flush=True)
    p=out/'ledgers.jsonl.gz'
    with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:
        for r in evaluation:f.write((json.dumps(r,separators=(',',':'))+'\n').encode())
    # Retain calibration ledgers as well for independent recalculation of estimates.
    with gzip.GzipFile(filename=str(out/'validation_ledgers.jsonl.gz'),mode='wb',mtime=0) as f:
        for r,rows,events in val:f.write((json.dumps(dict(summary=r,steps=rows,events=events),separators=(',',':'))+'\n').encode())
    pd.DataFrame(allrows).to_csv(out/'runs.csv',index=False);summary=dict(scope='development only; empirical mandatory reserves, no hard CPU guarantee; one timing repetition; timing-dependent policy',dependencies=deps,validation_runs=len(val),run_count=len(evaluation),observed_total_cap_violations=sum(r['observed_overrun_ns']>0 for r in allrows),ledger_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),validation_ledger_sha256=hashlib.sha256((out/'validation_ledgers.jsonl.gz').read_bytes()).hexdigest(),profiles=profiles);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.out)
