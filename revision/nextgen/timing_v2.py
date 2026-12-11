"""Development timing harness: sequential fresh child processes, one CPU affinity, 5 repeats.
Timing and peak RSS are descriptive; no measured-resource admission guarantee.
"""
import argparse,json,os,platform,random,resource,time,multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
from development_benefit import load
from replay_v2 import Config,replay
from stress_v2 import train_heads,NOM

def worker(conn,x,y,mode,heads,seed,cpu):
    try:
        if cpu is not None:os.sched_setaffinity(0,{cpu})
        wall=time.perf_counter_ns();cpu0=time.process_time_ns();r,_,_=replay(x,y,NOM,mode,seed,heads,base='sgd');r.update(end_to_end_replay_wall_ns=time.perf_counter_ns()-wall,end_to_end_replay_cpu_ns=time.process_time_ns()-cpu0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,pid=os.getpid());conn.send(('ok',r))
    except BaseException as e:conn.send(('error',repr(e)))
    finally:conn.close()

def run(inputs,archive,out,reps):
    out.mkdir(parents=True,exist_ok=False);start=time.perf_counter_ns();streams=load(inputs,archive);load_ns=time.perf_counter_ns()-start;start=time.perf_counter_ns();heads,tr,ca=train_heads(NOM);training_ns=time.perf_counter_ns()-start;heads=heads['combined'];ctx=mp.get_context('fork');cpu=min(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
    schedule=[(domain,mode,rep) for domain in streams for mode in ('sgd','periodic','point','fallback') for rep in range(reps)];random.Random(20261211).shuffle(schedule);rows=[]
    for i,(name,mode,rep) in enumerate(schedule):
        x,y=streams[name];pconn,cconn=ctx.Pipe(False);p=ctx.Process(target=worker,args=(cconn,x[:,:-1],y,mode,heads,11,cpu));t=time.perf_counter_ns();p.start();cconn.close()
        if not pconn.poll(60):p.terminate();p.join();raise RuntimeError('timing worker timeout')
        status,r=pconn.recv();pconn.close();p.join();assert status=='ok' and p.exitcode==0,(name,mode,r)
        r.update(domain=name,repeat=rep,order=i,process_wall_ns=time.perf_counter_ns()-t);rows.append(r)
        if (i+1)%10==0:print('timed',i+1,'/',len(schedule),flush=True)
    d=pd.DataFrame(rows);d.to_csv(out/'timings.csv',index=False);assert (d.charged<=d.capacity).all();assert (d.groupby(['domain','mode'])[['errors','charged','records']].nunique()==1).all().all()
    keys=['end_to_end_replay_wall_ns','end_to_end_replay_cpu_ns','setup_ns','monitor_ns','fit_ns','pred_ns','peak_rss_kib','process_wall_ns'];stats=[]
    for (domain,mode),q in d.groupby(['domain','mode']):
        for k in keys:stats.append(dict(domain=domain,mode=mode,metric=k,median=float(q[k].median()),q25=float(q[k].quantile(.25)),q75=float(q[k].quantile(.75)),p95=float(q[k].quantile(.95))))
    pd.DataFrame(stats).to_csv(out/'aggregate.csv',index=False);meta={'scope':'isolated fork children, parent-loaded inputs and trained heads; warm process image, not cold import or complete production I/O','repetitions':reps,'runs':len(d),'cpu_affinity':cpu,'platform':platform.platform(),'python':platform.python_version(),'threads':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},'shared_input_loading_and_initial_scaling_ns':load_ns,'offline_training_and_calibration_ns':training_ns,'training_rows':tr,'calibration_rows':ca,'cap_violations':0,'caution':'RSS includes inherited pages; stage times aggregate over replay; no per-example p95 or deadline guarantee; no independent accuracy replication'};(out/'summary.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);p.add_argument('--reps',type=int,default=5);a=p.parse_args();run(a.inputs,a.archive,a.out,a.reps)
