"""Independent summary/trace digest audit for isolated repeats, not retraining."""
import argparse,gzip,hashlib,json
from pathlib import Path
import pandas as pd

def run(results):
    rep=results/'repeated_cost_new';rows=pd.read_csv(rep/'runs.csv');summary=json.loads((rep/'summary.json').read_text());assert len(rows)==198 and not rows.duplicated(['domain','harness','cap','mode','repeat']).any()
    refs={}
    for h,root in [('live',results/'live'),('mixture',results/'arf_mix_new')]:
        for f in sorted(root.glob('*.jsonl.gz')):
            for r in map(json.loads,gzip.open(f,'rt')):
                s=r['summary'];
                if s['stage']!='evaluation':continue
                refs[(h,s['domain'],s['cap'],s['mode'])]=(hashlib.sha256(json.dumps([b['pred'] for b in r['steps']],separators=(',',':')).encode()).hexdigest(),s['errors'],s['records'])
    exact=0;dynamic=0
    for _,r in rows.iterrows():
        assert r.errors==r.fp+r.fn and r.records==r.tp+r.fp+r.fn+r.tn;assert abs(r.f1-2*r.tp/max(1,2*r.tp+r.fp+r.fn))<1e-12
        assert abs(r.cpu_per_record-r.cpu_ns/r.records)<1e-7 and r.overrun_ns==max(0,r.cpu_ns-r.cap*r.records) and r.residual_ns>=0
        if r.harness=='mixture' or r['mode'] in ('sgd','arf'):
            q=refs[(r.harness,r.domain,r.cap,r['mode'])];assert (r.trace_sha256,r.errors,r.records)==q;exact+=1
        else:dynamic+=1
    assert (rows.overrun_ns>0).sum()==summary['cap_violations'] and rows.deadline_misses.sum()==summary['deadline_misses'];assert rows.groupby(['domain','harness','cap','mode']).size().eq(3).all()
    s=dict(scope='same-machine summary and prior-issued-prediction digest comparison, not per-repeat full event ledger or external reproduction',rows=len(rows),exact_reference_trace_repeats=exact,timing_dependent_live_selector_repeats=dynamic,cap_violations=int((rows.overrun_ns>0).sum()),deadline_misses=int(rows.deadline_misses.sum()),records=int(rows.records.sum()));(rep/'audit.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);run(p.parse_args().results)
