"""Independent artifact verifier for official_arf_audit development outputs.
Reconstruct task arrays from original bytes, without importing the replay engine.
Validate all retained ledgers and timing/cap summaries; never infer a hard cap.
"""
import argparse, hashlib, json, math, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

W=32
HASHES={'hour.csv':'e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f','elec.csv':'cdf901433885f29eca6911f70c0eeafb50d90596c879c30c5b99f5a2e8e734ff','weather.csv':'3c38f05bdc5c4cb115f122414c66976e3662c875d96d7199d9e47fc46aff150e'}
ARCHIVE='64153d12a1736d3c343eab3345c95bf601a99b07dbf86edd26c102d3d48aba13'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def truths(inputs,archive):
    for k,v in HASHES.items():assert sha(inputs/k)==v,k
    assert sha(archive)==ARCHIVE
    bike=pd.read_csv(inputs/'hour.csv').sort_values(['dteday','hr'],kind='stable');data={'BikeSharing':(bike.cnt>=200).astype(int).to_numpy(),'Electricity':pd.read_csv(inputs/'elec.csv')['class'].to_numpy(int),'Weather':pd.read_csv(inputs/'weather.csv').iloc[:,-1].to_numpy(int)}
    with zipfile.ZipFile(archive) as z:data['Occupancy']=pd.read_csv(z.open('occupancy.csv')).iloc[:,-1].to_numpy(int)
    out={}
    for k,y in data.items():
        y=y[1:];n=int((len(y)//W)*.6);e=int(.75*n);out[k]=y[e*W:n*W]
    return out

def verify(inputs,archive,folder,out):
    ys=truths(inputs,archive);runs=pd.read_csv(folder/'runs.csv');paired=pd.read_csv(folder/'paired.csv');meta=json.loads((folder/'summary.json').read_text());timings=pd.read_csv(folder/'timing_summary.csv');rows=[];total_records=total_training=total_blocks=0
    assert len(runs)==meta['validation_runs']+meta['evaluation_runs'];assert (runs[['setup_cpu_ns','setup_wall_ns','online_cpu_ns','online_wall_ns','monitor_cpu_ns','update_cpu_ns','pred_cpu_ns','unattributed_cpu_ns']]>=0).all().all()
    assert (runs.online_cpu_ns==runs.monitor_cpu_ns+runs.update_cpu_ns+runs.pred_cpu_ns+runs.unattributed_cpu_ns).all()
    assert (runs.errors==runs.fp+runs.fn).all();assert (runs.records==runs.tp+runs.fp+runs.fn+runs.tn).all()
    np.testing.assert_allclose(runs.f1,2*runs.tp/(2*runs.tp+runs.fp+runs.fn).clip(lower=1),rtol=0,atol=1e-14)
    all_keys=set()
    for line in (folder/'evaluation_ledgers.jsonl').read_text().splitlines():
        item=json.loads(line);d=item['domain'];s=item['spec'];r=item['result'];l=item['ledger'];y=ys[d];key=(d,s);assert key not in all_keys;all_keys.add(key)
        record=runs[(runs.domain==d)&(runs.spec==s)&(runs.stage=='evaluation')&(runs.repeat==0)];assert len(record)==1
        for k in ['errors','records','tp','fp','fn','tn','online_cpu_ns','train_calls','skipped_calls']:assert r[k]==int(record.iloc[0][k]),(key,k)
        n=len(y)//W;assert len(l)==n-12-1
        expected_targets=list(range(13*W,n*W));actual_targets=[];actual_preds=[];training=0;skipped=0;used_all=set();seen=set(range(11*W));last_arrived=-1
        stage={name:0 for name in ('monitor','update','pred')};step_cpu=0
        for t,z in zip(range(12,n-1),l):
            assert z['t']==t;expected_arrived=list(range(last_arrived+1,(t-1+1)*W));expected_arrived=[j for j in expected_arrived if j not in seen]
            assert z['arrived']==expected_arrived,(key,t,z['arrived'],expected_arrived);seen.update(z['arrived']);last_arrived=t*W-1
            assert z['target_ids']==list(range((t+1)*W,(t+2)*W));assert set(z['predictions'])<={0,1};assert len(z['predictions'])==W
            actual_targets+=z['target_ids'];actual_preds+=z['predictions'];training+=len(z['train_ids']);skipped+=len(z['skipped']);assert all(j in seen and j//W+1<=t for j in z['train_ids'])
            if r['method']=='arf':
                assert not used_all.intersection(z['train_ids']);assert z['train_ids']==[j for j in z['arrived'] if j%r['stride']==0];assert z['skipped']==[j for j in z['arrived'] if j%r['stride']!=0];used_all.update(z['train_ids'])
            else:
                assert z['train_ids']==list(range(t*W-W,t*W));assert not z['skipped']
            for k in stage:stage[k]+=z[k+'_cpu_ns'];assert z[k+'_cpu_ns']>=0 and z[k+'_wall_ns']>=0
            step_cpu+=z['step_cpu_ns'];assert sum(z[k+'_cpu_ns'] for k in stage)<=z['step_cpu_ns']
        assert actual_targets==expected_targets;pred=np.asarray(actual_preds);truth=y[actual_targets];tp=int(((pred==1)&(truth==1)).sum());fp=int(((pred==1)&(truth==0)).sum());fn=int(((pred==0)&(truth==1)).sum());tn=len(pred)-tp-fp-fn
        assert (tp,fp,fn,tn)==tuple(r[k] for k in ('tp','fp','fn','tn'));assert training==r['train_calls'] and skipped==r['skipped_calls'];assert all(stage[k]==r[k+'_cpu_ns'] for k in stage);assert step_cpu<=r['online_cpu_ns']
        total_records+=len(pred);total_training+=training;total_blocks+=len(l);rows.append(dict(domain=d,spec=s,blocks=len(l),records=len(pred),errors=fp+fn,train_calls=training,skipped_calls=skipped,stage_sum_cpu_ns=sum(stage.values()),online_cpu_ns=r['online_cpu_ns'],residual_cpu_ns=r['unattributed_cpu_ns'],step_sum_cpu_ns=step_cpu))
    expected=set(zip(timings.domain,timings.spec));assert expected==all_keys;assert len(rows)==meta['ledger_count']
    violations=0
    for row in paired.itertuples():
        for family in ('sgd','arf'):
            sel=next(z for z in meta['selection'] if z['cap_ns_per_record']==row.cap_ns_per_record and z['method']==family and z['eligible']);r=runs[(runs.domain==row.domain)&(runs.spec==sel['spec'])&(runs.stage=='evaluation')];assert len(r)==5
            assert int((r.online_cpu_ns>row.cap_ns_per_record*r.records).sum())==getattr(row,family+'_repeat_violations')
            assert int(r.errors.iloc[0])==getattr(row,family+'_errors');assert math.isclose(float((r.online_cpu_ns/r.records).median()),getattr(row,family+'_median_cpu_ns_per_record'),rel_tol=1e-12)
            violations+=getattr(row,family+'_repeat_violations')
    out.mkdir(parents=True,exist_ok=False);pd.DataFrame(rows).to_csv(out/'reconstructed_ledgers.csv',index=False);summary=dict(scope='artifact arithmetic and delayed label replay verification, same machine only',runs=len(runs),verified_evaluation_ledgers=len(rows),verified_target_predictions=total_records,verified_training_record_visits=total_training,verified_blocks=total_blocks,paired_rows=len(paired),observed_cap_violation_memberships=violations,artifact_sha256={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()},limitations=['one retained ledger per selected domain/config, all timing repetitions checked at summary level','CPU observed cap, no admission reservation or deadline guarantee','setup and data loading separately recorded, not inside observed online CPU cap','peak RSS is process total, not incremental model-only memory','same-machine artifact verification, not external independent reproduction']);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('folder',type=Path);p.add_argument('out',type=Path);a=p.parse_args();verify(a.inputs,a.archive,a.folder,a.out)
