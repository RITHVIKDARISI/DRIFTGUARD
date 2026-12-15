"""Read saved ledgers independently of live replay; validate metrics and resource sums."""
import argparse,gzip,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
from state_selector_audit import data,episode
W=32

def audit(inputs,archive,datasets,out):
    d=data(inputs,archive,datasets);rr=[];count=events=blocks=0
    for f in sorted(out.glob('*.jsonl.gz')):
        for rec in map(json.loads,gzip.open(f,'rt')):
            s=rec['summary'];x,y=episode(d,dict(domain=s['domain'],stage='validation' if s['stage']=='calibration' else 'evaluation'));n=len(y)//W
            pred=[];truth=[];base=[];shadow=[];commits=denials=deadlines=selected=0;cursor=0;seen=[]
            ev={e['key']:e for e in rec['events']};assert len(ev)==len(rec['events'])
            for t,r in enumerate(rec['steps'],12):
                assert r['t']==t;ids=np.arange((t+1)*W,(t+2)*W);assert r['target']==ids.tolist();arr=list(range((t-1)*W,t*W));assert r['arrived']==arr
                assert r['train_ids']==arr; p=r['shadow'] if r['use'] else r['linear'];assert r['pred']==p
                pred.extend(p);truth.extend(y[ids]);base.extend(r['linear']);shadow.extend(r['shadow']);selected+=r['use'];deadlines+=r['deadline_missed']
                for stage in ('observe','base','predict'):assert ev[f'{t}:{stage}']['outcome']=='committed'
                if r['optional']!='not_due':
                    e=ev[f'{t}:optional'];assert e['outcome']==r['optional'];commits+=e['outcome']=='committed';denials+=e['outcome'].startswith('denied')
            p=np.array(pred);y=np.array(truth);assert len(p)==s['records']==(n-13)*W
            assert (p!=y).sum()==s['errors'] and (np.array(base)!=y).sum()==s['linear_errors'] and (np.array(shadow)!=y).sum()==s['shadow_errors']
            tp=int(((p==1)&(y==1)).sum());fp=int(((p==1)&(y==0)).sum());fn=int(((p==0)&(y==1)).sum());tn=len(p)-tp-fp-fn
            assert [tp,fp,fn,tn]==[s[k] for k in ('tp','fp','fn','tn')];assert abs(s['f1']-2*tp/max(1,2*tp+fp+fn))<1e-12
            assert commits==s['optional_commits'] and denials==s['optional_denials'] and deadlines==s['deadline_misses'] and selected==s['selected_blocks']
            for e in ev.values():
                assert e['cpu_ns']>=0 and e['wall_ns']>=0
                if e['bound_ns'] is not None and e['outcome']=='committed':assert e['cpu_ns']<=e['bound_ns']
            assert sum(e['cpu_ns'] for e in ev.values())+s['residual_ns']==s['cpu_ns'];assert max(0,s['cpu_ns']-s['cap']*s['records'])==s['overrun_ns']
            count+=len(p);events+=len(ev);blocks+=len(rec['steps']);rr.append(s)
    df=pd.DataFrame(rr);assert len(df)==72;df.to_csv(out/'runs.csv',index=False);p=[]
    for (dom,cap),g in df[df.stage=='evaluation'].groupby(['domain','cap']):
        a=g[g['mode']=='sgd'].iloc[0];b=g[g['mode']=='arf'].iloc[0];best=min([r for r in (a,b) if r.overrun_ns==0],key=lambda r:r.errors)
        for _,r in g.iterrows():p.append(dict(domain=dom,cap=int(cap),mode=r['mode'],errors=int(r.errors),records=int(r.records),relative_sgd=(a.errors-r.errors)/max(1,a.errors),relative_arf=(b.errors-r.errors)/max(1,b.errors),relative_best=(best.errors-r.errors)/max(1,best.errors),cpu_per_record=r.cpu_per_record,overrun_ns=int(r.overrun_ns),deadline_misses=int(r.deadline_misses),optional_commits=int(r.optional_commits)))
    p=pd.DataFrame(p);p.to_csv(out/'paired.csv',index=False);agg=p.groupby(['cap','mode']).agg(mean_vs_sgd=('relative_sgd','mean'),mean_vs_arf=('relative_arf','mean'),mean_vs_best=('relative_best','mean'),worst_vs_best=('relative_best','min'),cpu_per_record=('cpu_per_record','mean'),cap_violations=('overrun_ns',lambda x:int((x>0).sum())),deadline_misses=('deadline_misses','sum'),commits=('optional_commits','sum')).reset_index();agg.to_csv(out/'aggregate.csv',index=False)
    checks=[json.loads(f.read_text()) for f in out.glob('*_checks.json')];assert len(checks)==6
    summary=dict(scope='same-machine arithmetic ledger verification, not external reproduction; all histories exposed development only',trajectories=len(df),calibration=int((df.stage=='calibration').sum()),evaluation=int((df.stage=='evaluation').sum()),predictions=count,events=events,blocks=blocks,causal_checks=sum(c['causal'] for c in checks),clone_trace_equivalence_checks=sum(c['equivalence'] for c in checks),ledger_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob('*.jsonl.gz')},aggregate=agg.to_dict('records'))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ['inputs','archive','datasets','out']];a=p.parse_args();audit(**vars(a))
