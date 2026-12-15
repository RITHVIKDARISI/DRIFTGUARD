"""Separate ledger reconstruction; does not import the mixture replay engine."""
import argparse,gzip,hashlib,json
from collections import deque
from pathlib import Path
import numpy as np,pandas as pd
from state_selector_audit import data,episode
W=32

def run(inputs,archive,datasets,out):
    d=data(inputs,archive,datasets);rows=[];count=events=blocks=0
    for f in sorted(out.glob('*.jsonl.gz')):
        for r in map(json.loads,gzip.open(f,'rt')):
            s=r['summary'];_,y=episode(d,s);mode=s['mode'];lin=mode!='arf';arf=mode!='sgd';mix=lin and arf;p=[];z=[];hist=deque(maxlen=8*W);pending={};keys=[]
            for t,b in enumerate(r['steps'],12):
                ids=np.arange((t+1)*W,(t+2)*W);arr=list(range((t-1)*W,t*W));assert b['t']==t and b['target']==ids.tolist() and b['arrived']==arr
                assert b['linear_train_ids']==(arr if lin else []) and b['arf_train_ids']==(arr if arf else [])
                a=np.array(b['linear_p']) if lin else None;q=np.array(b['arf_p']) if arf else None;pred=np.array(b['pred']);truth=y[ids]
                if mix:
                    for j in arr:
                        if j in pending:
                            v=np.clip(np.array(pending.pop(j)),1e-6,1-1e-6);loss=-np.log(v if y[j] else 1-v);hist.append((float(loss[0]-loss[1]),int((v[0]>=.5)!=y[j])-int((v[1]>=.5)!=y[j])))
                    if mode=='mix25':weight=.25
                    elif mode=='mix50':weight=.5
                    elif mode=='hedge':weight=1/(1+np.exp(4*np.mean([v[0] for v in hist]))) if len(hist)>=W else 0.
                    else:weight=float(len(hist)>=W and np.mean([v[1] for v in hist])<-.02)
                    assert abs(weight-b['linear_weight'])<1e-12
                    v=weight*a+(1-weight)*q
                    for j,aa,qq in zip(ids,a,q):pending[int(j)]=(aa,qq)
                else:v=a if lin else q
                # ARF's class tie is determined by its dict order. Check all non-ties.
                keep=v!=.5;assert np.array_equal(pred[keep],(v[keep]>=.5).astype(int));assert np.isfinite(v).all() and ((v>=0)&(v<=1)).all()
                p.extend(pred);z.extend(truth);keys.extend(f'{t}:{k}' for k in ('observe','update','predict'))
            p=np.array(p);z=np.array(z);tp=int(((p==1)&(z==1)).sum());fp=int(((p==1)&(z==0)).sum());fn=int(((p==0)&(z==1)).sum());tn=len(p)-tp-fp-fn;assert len(p)==s['records'] and [tp,fp,fn,tn]==[s[k] for k in ('tp','fp','fn','tn')] and fp+fn==s['errors'] and abs(s['f1']-2*tp/max(1,2*tp+fp+fn))<1e-12
            ev=r['events'];assert [e['key'] for e in ev]==['setup',*keys,'score','encode'];assert all(e['cpu_ns']>=0 and e['wall_ns']>=0 for e in ev);assert sum(e['cpu_ns'] for e in ev)+s['residual_ns']==s['cpu_ns'];assert s['overrun_ns']==max(0,s['cpu_ns']-len(p)*s['cap']);assert s['deadline_misses']==sum(b['deadline_missed'] for b in r['steps']);count+=len(p);events+=len(ev);blocks+=len(r['steps']);rows.append(s)
    df=pd.DataFrame(rows);sel=json.loads((out/'selection.json').read_text());assert len(df[df.stage=='validation'])==24
    for c,s in sel.items():
        c=int(c);v=df[df.stage=='validation'];eligible={m for m,g in v.groupby('mode') if (g.cpu_per_record<=c).all()};assert eligible=={m for m,z in s['stats'].items() if z['eligible']};rates={m:float((g.errors/g.records).mean()) for m,g in v.groupby('mode')};assert all(abs(rates[m]-s['stats'][m]['rate'])<1e-12 for m in rates);assert s['selected']==min([m for m in eligible if m not in ('sgd','arf')],key=lambda m:rates[m],default=None)
    df.to_csv(out/'runs.csv',index=False);paired=[]
    for (dom,cap),g in df[df.stage=='evaluation'].groupby(['domain','cap']):
        a=g[g['mode']=='sgd'].iloc[0];b=g[g['mode']=='arf'].iloc[0];ref=min([r for r in (a,b) if r.overrun_ns==0],key=lambda r:r.errors)
        for _,r in g.iterrows():paired.append(dict(domain=dom,cap=int(cap),mode=r['mode'],errors=int(r.errors),records=int(r.records),rel_sgd=(a.errors-r.errors)/max(1,a.errors),rel_arf=(b.errors-r.errors)/max(1,b.errors),rel_best=(ref.errors-r.errors)/max(1,ref.errors),cpu_per_record=r.cpu_per_record,overrun_ns=int(r.overrun_ns),deadline_misses=int(r.deadline_misses)))
    p=pd.DataFrame(paired);p.to_csv(out/'paired.csv',index=False);a=p.groupby(['cap','mode']).agg(mean_vs_sgd=('rel_sgd','mean'),mean_vs_arf=('rel_arf','mean'),mean_vs_best=('rel_best','mean'),worst_vs_best=('rel_best','min'),cpu_per_record=('cpu_per_record','mean'),cap_violations=('overrun_ns',lambda x:int((x>0).sum())),deadline_misses=('deadline_misses','sum')).reset_index();a.to_csv(out/'aggregate.csv',index=False)
    # Compare exact reference issued bits with the previously committed live traces.
    old=out.parent/'live';same=0
    for f in sorted(out.glob('*.jsonl.gz')):
        if f.stem.startswith('validation'):continue
        oldrec=list(map(json.loads,gzip.open(old/f.name,'rt')))
        for r in map(json.loads,gzip.open(f,'rt')):
            s=r['summary'];
            if s['mode'] not in ('sgd','arf'):continue
            q=[z for z in oldrec if z['summary']['mode']==s['mode'] and z['summary']['cap']==s['cap']];assert len(q)==1;assert [b['pred'] for b in q[0]['steps']]==[b['pred'] for b in r['steps']];same+=1
    summary=dict(scope='same-machine ledger audit, development only',trajectories=len(df),validation=int((df.stage=='validation').sum()),evaluation=int((df.stage=='evaluation').sum()),predictions=count,blocks=blocks,events=events,exact_previous_reference_traces=same,causal_checks=json.loads((out/'checks.json').read_text())['causal_checks'],selection=sel,aggregate=a.to_dict('records'),ledger_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob('*.jsonl.gz')});(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ('inputs','archive','datasets','out')];run(**vars(p.parse_args()))
