"""Repeated actual CPU measurements; each trajectory isolated in a fresh fork.
Fixed previous profiles, fixed validation-selected mix25, no new holdout.
Forked children inherit imports/data/ridge head; startup+IPC wall measured separately.
"""
import argparse,hashlib,json,os,time,multiprocessing as mp
from pathlib import Path
import numpy as np,pandas as pd
from live_selector import data,episode,head_fit,replay as live
from arf_linear_mix import replay as mixture
CAPS=(100000,500000); MODES=('sgd','arf','ridge_deep','ridge_pickle')

def run(inputs,archive,datasets,old,profile_path,out,domain):
    out.mkdir(parents=True,exist_ok=True);d=data(inputs,archive,datasets);h=head_fit(d,old);profiles=json.loads(profile_path.read_text());os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});ctx=mp.get_context('fork');rng=np.random.default_rng(20261215)
    if domain=='summarize':
        allr=pd.concat([pd.read_csv(out/f'{k}.csv') for k in d],ignore_index=True);assert len(allr)==198 and not allr.duplicated(['domain','harness','mode','cap','repeat']).any();allr.to_csv(out/'runs.csv',index=False)
        a=allr.groupby(['domain','harness','cap','mode']).agg(median_cpu=('cpu_per_record','median'),min_cpu=('cpu_per_record','min'),max_cpu=('cpu_per_record','max'),min_errors=('errors','min'),max_errors=('errors','max'),cap_violations=('overrun_ns',lambda x:int((x>0).sum())),deadline_misses=('deadline_misses','sum')).reset_index();a.to_csv(out/'condition_summary.csv',index=False)
        p=a[a.harness=='live'].pivot(index=['domain','cap'],columns='mode',values='median_cpu').reset_index();p['pickle_to_deep']=p.ridge_pickle/p.ridge_deep;p['pickle_to_arf']=p.ridge_pickle/p.arf;p.to_csv(out/'paired_live.csv',index=False)
        q=a[a.harness=='mixture'].pivot(index=['domain','cap'],columns='mode',values='median_cpu').reset_index();q['mix_to_arf']=q.mix25/q.arf;q.to_csv(out/'paired_mix.csv',index=False)
        s=dict(trajectories=len(allr),conditions=len(a),repeats=3,cap_violations=int((allr.overrun_ns>0).sum()),deadline_misses=int(allr.deadline_misses.sum()),nonconstant_error_conditions=int((a.min_errors!=a.max_errors).sum()),live_ratios=p.groupby('cap')[['pickle_to_deep','pickle_to_arf']].median().reset_index().to_dict('records'),mixture_cpu_ratio_median=float(q.mix_to_arf.median()),by_mode=allr.groupby(['harness','cap','mode']).agg(runs=('errors','size'),cap_violations=('overrun_ns',lambda x:int((x>0).sum())),deadline_misses=('deadline_misses','sum')).reset_index().to_dict('records'),scope='same-machine, fixed prior calibration profiles, no accuracy independence or hard cap');(out/'summary.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2));return
    jobs=[('live',c,m,i) for i in range(3) for c in CAPS for m in MODES]+[('mixture',500000,m,i) for i in range(3) for m in ('sgd','arf','mix25')];rng.shuffle(jobs);rows=[]
    protocol=dict(scope='exposed development, no retune',repeats=3,seed=20261215,profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),harnesses=['live (fixed prior profiles)','mixture (fixed selected 25% linear)'],environment='one affinity CPU, BLAS one thread, fresh forked child, inherited imports/data/head',deadline='observed; replay-specific cost, startup and IPC separate')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def child(conn,kind,cap,mode,i):
        try:
            x,y=episode(d,dict(domain=domain,stage='evaluation'));r=live(x,y,mode,cap,h,profiles.get(mode)) if kind=='live' else mixture(x,y,mode,cap);s=r['summary'];s.update(domain=domain,harness=kind,repeat=i,trace_sha256=hashlib.sha256(json.dumps([b['pred'] for b in r['steps']],separators=(',',':')).encode()).hexdigest());conn.send(s)
        finally:conn.close()
    for j,(kind,c,m,i) in enumerate(jobs):
        rd,wr=ctx.Pipe(False);t=time.perf_counter_ns();p=ctx.Process(target=child,args=(wr,kind,c,m,i));p.start();wr.close();s=rd.recv();p.join();rd.close();assert p.exitcode==0;s['fork_ipc_wall_ns']=time.perf_counter_ns()-t;rows.append(s)
    pd.DataFrame(rows).to_csv(out/f'{domain}.csv',index=False);print(domain,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ('inputs','archive','datasets','old','profile_path','out')];p.add_argument('domain');run(**vars(p.parse_args()))
