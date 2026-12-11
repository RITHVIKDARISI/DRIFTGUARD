"""Independent ledger arithmetic check. Does not import hybrid replay or fit models."""
import argparse,hashlib,gzip,json,ast
from pathlib import Path
from collections import deque
import numpy as np,pandas as pd
from raw_boundary_audit import load_raw
from threshold_benefit_v1 import transfer_sources
W=32;WARM=12

def verify(inputs,archive,datasets,run,out):
    out.mkdir(exist_ok=False,parents=True);old={k:y for k,(x,y) in load_raw(inputs,archive).items()};new,_=transfer_sources(datasets);truth={**old,**{k:y for k,(x,y) in new.items()}};rows=[]
    p=run/'ledgers.jsonl.gz';summary=json.loads((run/'summary.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==summary['ledger_sha256'];table=pd.read_csv(run/'runs.csv');assert len(table)==summary['validation_runs']+summary['evaluation_runs']
    for i,line in enumerate(gzip.open(p,'rt')):
        rec=json.loads(line);r=rec['summary'];steps=rec['steps'];events=rec['events'];dom=r['domain'];y=truth[dom];n=len(y)//W
        if dom in old:
            a=int(.6*n)*W;b=int(.75*n)*W;y=y[a:b] if r['stage']=='validation' else y[b:]
        y=y[:len(y)//W*W];n=len(y)//W;h=deque(maxlen=8*W);seen={};pair={};errs=0;linear_errs=0;shadow_errs=0;oracle=0;oracle_row=0;train_visits=0;targets=[];conf=[0,0,0,0];is_hybrid=r['mode'] in ('gate','always');spec=dict((kw.arg,ast.literal_eval(kw.value)) for kw in ast.parse(r['spec'],mode='eval').body.keywords)
        for step,t in zip(steps,range(WARM,n-1),strict=True):
            assert step['t']==t;arr=list(range((t-1)*W,t*W));assert step['arrived']==arr and step['train_ids']==arr;train_visits+=len(arr)
            if is_hybrid:
                for j in arr:
                    if j in pair:
                        a,b=pair[j];h.append(int(a!=y[j])-int(b!=y[j]))
            g=float(np.mean(h)) if h else 0.;assert abs(g-step['gain'])<1e-15 and len(h)==step['support'];use=is_hybrid and (r['mode']=='always' or (len(h)>=W and g>spec['margin']));assert use==step['use']
            ids=list(range((t+1)*W,(t+2)*W));assert ids==step['target'];assert len(set(ids)&set(seen))==0;targets.extend(ids);a=np.array(step['linear']);b=np.array(step['shadow']);s=np.array(step['pred']);z=y[ids];assert np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all() and np.array_equal(s,b if use else a)
            for j,v,l,k in zip(ids,s,a,b):seen[j]=int(v);pair[j]=(int(l),int(k))
            ea=int((a!=z).sum());eb=int((b!=z).sum());linear_errs+=ea;shadow_errs+=eb;oracle+=min(ea,eb);oracle_row+=int(((a!=z)&(b!=z)).sum());errs+=int((s!=z).sum());conf[0]+=int(((s==1)&(z==1)).sum());conf[1]+=int(((s==1)&(z==0)).sum());conf[2]+=int(((s==0)&(z==1)).sum());conf[3]+=int(((s==0)&(z==0)).sum())
        assert len(steps)==n-WARM-1 and len(targets)==r['records'] and errs==r['errors'] and linear_errs==r['linear_errors'] and shadow_errs==r['shadow_errors'];assert conf==[r['tp'],r['fp'],r['fn'],r['tn']];assert abs(2*conf[0]/max(1,2*conf[0]+conf[1]+conf[2])-r['f1'])<1e-15
        spent=0;keys=set();events_by_key={}
        for e in events:
            assert e['key'] not in keys;keys.add(e['key']);events_by_key[e['key']]=e;assert e['actual_cpu_ns']>=0;spent+=e['actual_cpu_ns'];remain=r['capacity_ns']-spent;assert e['remaining_ns']==remain and e['overshoot_ns']==max(0,-remain)
            if not e['mandatory'] and e['outcome']=='committed':assert e['actual_cpu_ns']<=e['bound_ns'] and remain>=0
        for s in steps:
            k=f"{s['t']}:optional";assert (k not in keys and s['optional']=='not_due') or (k in keys and events_by_key[k]['outcome']==s['optional'])
        assert spent+r['unattributed_cpu_ns']==r['measured_total_cpu_ns'];assert r['capacity_ns']==r['cap']*r['records'];assert r['observed_overrun_ns']==max(0,r['measured_total_cpu_ns']-r['capacity_ns']);assert r['remaining_ns']==r['capacity_ns']-r['measured_total_cpu_ns'];assert sum(s['optional']=='committed' for s in steps)==r['optional_commits'];assert sum(s['use'] for s in steps)==r['selected_blocks'];assert sum(s['deadline_missed'] for s in steps)==r['deadline_misses']
        a=table.iloc[i];assert (a.domain,a.stage,a['spec'],int(a['cap']),int(a.errors),int(a.records),int(a.measured_total_cpu_ns))==(dom,r['stage'],r['spec'],r['cap'],errs,r['records'],r['measured_total_cpu_ns'])
        rows.append(dict(domain=dom,stage=r['stage'],mode=r['mode'],spec=r['spec'],cap=r['cap'],records=r['records'],errors=errs,linear_errors=linear_errs,shadow_errors=shadow_errs,oracle_block_errors=oracle,oracle_row_errors=oracle_row,blocks=len(steps),train_visits=train_visits,events=len(events),overrun_ns=r['observed_overrun_ns'],cpu_ns=r['measured_total_cpu_ns']))
    df=pd.DataFrame(rows);assert len(df)==len(table);df.to_csv(out/'reconstructed.csv',index=False);q=df[df.stage=='evaluation'];oracles=q[q['mode'].isin(['always','gate'])].merge(q[q['mode']=='arf'][['domain','cap','errors']].rename(columns={'errors':'arf_errors'}),on=['domain','cap']);oracles['oracle_block_rel_arf']=(oracles.arf_errors-oracles.oracle_block_errors)/oracles.arf_errors;oracles['oracle_row_rel_arf']=(oracles.arf_errors-oracles.oracle_row_errors)/oracles.arf_errors;oracles.to_csv(out/'oracle_headroom.csv',index=False)
    ans=dict(trajectories=len(df),predictions=int(df.records.sum()),blocks=int(df.blocks.sum()),train_visits=int(df.train_visits.sum()),resource_events=int(df.events.sum()),observed_total_cap_violations=int((df.overrun_ns>0).sum()),oracle_block_relative_vs_arf=oracles.groupby(['mode','cap']).oracle_block_rel_arf.mean().reset_index().to_dict('records'),note='Oracle selects after observing target labels; diagnostic unattainable best block selection on fixed expert traces, not a deployable policy, not a theoretical bound for different expert training; same-machine arithmetic audit only.');(out/'summary.json').write_text(json.dumps(ans,indent=2)+'\n');print(json.dumps(ans,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('datasets',type=Path);p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();verify(a.inputs,a.archive,a.datasets,a.run,a.out)
