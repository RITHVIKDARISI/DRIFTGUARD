"""Reconcile measured transaction ledger without importing replay engine."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from verify_arf_resource_ledger import truths

def verify(inputs,archive,folder,out):
    ys=truths(inputs,archive);runs=pd.read_csv(folder/'runs.csv');meta=json.loads((folder/'summary.json').read_text());p=folder/'ledgers.jsonl.gz';assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['ledger_sha256'];seen_keys=set();nrecords=nblocks=ntraining=nevents=0;violations=0;counts={};audit=[]
    with gzip.open(p,'rt') as f:
        for line in f:
            z=json.loads(line);r=z['summary'];rows=z['steps'];events=z['events'];key=(r['domain'],r['cap_ns_per_record'],r['method'],r['mode']);assert key not in seen_keys;seen_keys.add(key);y=ys[key[0]];n=len(y)//32
            table=runs[(runs.domain==key[0])&(runs.cap_ns_per_record==key[1])&(runs.method==key[2])&(runs['mode']==key[3])];assert len(table)==1
            for k in ('records','errors','tp','fp','fn','tn','capacity_ns','measured_total_cpu_ns','remaining_ns','observed_overrun_ns','committed_updates','denied_updates','late_updates','overrun_updates','failed_updates'):assert int(table.iloc[0][k])==r[k],(key,k)
            balance=r['capacity_ns'];bykey={}
            for e in events:
                assert e['key'] not in bykey;bykey[e['key']]=e;assert e['actual_cpu_ns']>=0 and e['wall_ns']>=0;balance-=e['actual_cpu_ns'];assert e['remaining_ns']==balance and e['overshoot_ns']==max(0,-balance)
                if not e['mandatory'] and e['outcome']=='committed':assert e['actual_cpu_ns']<=e['bound_ns'] and balance>=0
                if e['outcome']=='overrun':assert not e['mandatory'] and (e['estimate_overrun_ns']>0 or balance<0)
            balance-=r['unattributed_cpu_ns'];assert balance==r['remaining_ns'];assert r['observed_overrun_ns']==max(0,-balance);assert r['capacity_ns']-balance==r['measured_total_cpu_ns'];violations+=int(balance<0)
            ids=[];pred=[];version=0;commits=0;train=0;seen=set(range(11*32));assert len(rows)==n-13
            for t,s in zip(range(12,n-1),rows):
                assert s['t']==t and s['arrived']==list(range((t-1)*32,t*32));seen.update(s['arrived']);assert s['attempted']==s['arrived'];assert all(j in seen and j//32+1<=t for j in s['attempted']);assert s['target']==list(range((t+1)*32,(t+2)*32));assert len(s['predictions'])==32 and set(s['predictions'])<={0,1}
                action=[e for k,e in bykey.items() if k.startswith(f'{t}:') and e['stage'] in ('admission','adaptation')];assert len(action)==1;assert action[0]['outcome']==s['outcome'];outcome=s['outcome'];counts[outcome]=counts.get(outcome,0)+1
                if outcome=='committed':version+=1;commits+=1;assert s['committed']==s['attempted'];train+=len(s['committed'])
                else:assert not s['committed']
                assert s['model_version']==version;ids+=s['target'];pred+=s['predictions']
            assert commits==r['committed_updates'] and ids==list(range(13*32,n*32));pred=np.asarray(pred);a=y[ids];tp=int(((pred==1)&(a==1)).sum());fp=int(((pred==1)&(a==0)).sum());fn=int(((pred==0)&(a==1)).sum());tn=len(pred)-tp-fp-fn;assert (tp,fp,fn,tn)==tuple(r[k] for k in ('tp','fp','fn','tn'));assert fp+fn==r['errors'];nrecords+=len(ids);nblocks+=len(rows);ntraining+=train;nevents+=len(events);audit.append(dict(domain=key[0],cap=key[1],method=key[2],mode=key[3],records=len(ids),blocks=len(rows),committed_training_visits=train,measured_cpu_ns=r['measured_total_cpu_ns'],observed_overrun_ns=r['observed_overrun_ns']))
    assert len(seen_keys)==len(runs)==meta['run_count'];assert violations==meta['observed_total_cap_violations'];out.mkdir(parents=True,exist_ok=False);pd.DataFrame(audit).to_csv(out/'reconstructed.csv',index=False);summary=dict(scope='same-machine independent artifact arithmetic; no external replication',trajectories=len(seen_keys),predictions=nrecords,blocks=nblocks,committed_training_visits=ntraining,events=nevents,observed_cap_violations=violations,outcomes=counts,ledger_sha256=meta['ledger_sha256']);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('folder',type=Path);p.add_argument('out',type=Path);a=p.parse_args();verify(a.inputs,a.archive,a.folder,a.out)
