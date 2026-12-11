"""Recompute calibration-only reserve profile from retained validation ledgers."""
import argparse,gzip,hashlib,json,math
from pathlib import Path

def verify(p):
    meta=json.loads((p/'summary.json').read_text());vals=[json.loads(s) for s in gzip.open(p/'validation_ledgers.jsonl.gz','rt')];assert hashlib.sha256((p/'validation_ledgers.jsonl.gz').read_bytes()).hexdigest()==meta['validation_ledger_sha256'];assert len(vals)==8
    for method in ['sgd','arf']:
        maxima=[];close=[];updates=[]
        for z in vals:
            r=z['summary'];es=z['events'];steps=z['steps']
            if r['method']!=method:continue
            assert sum(e['actual_cpu_ns'] for e in es)+r['unattributed_cpu_ns']==r['measured_total_cpu_ns'];res=math.ceil(r['unattributed_cpu_ns']/len(steps));by={e['key']:e for e in es};maxima.extend(by[f"{s['t']}:monitor"]['actual_cpu_ns']+by[f"{s['t']}:predict"]['actual_cpu_ns']+res for s in steps);close.append(by['score']['actual_cpu_ns']+by['encode']['actual_cpu_ns']+2*res);updates.extend(e['actual_cpu_ns'] for e in es if e['stage']=='adaptation' and e['outcome'] in ('committed','overrun','late','failed'))
        actual={'mandatory_per_block_ns':math.ceil(1.5*max(maxima)),'closing_ns':math.ceil(1.5*max(close)),'update_ns':max({'sgd':100000,'arf':10000000}[method],math.ceil(1.5*max(updates)))};assert actual==meta['profiles'][method]
    print('8 calibration ledgers and exact empirical admission profiles verified')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);verify(p.parse_args().folder)
