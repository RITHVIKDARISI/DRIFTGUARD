"""Same-machine isolated timing of matched sparse vs SGD episodes. Development only."""
import argparse,json,os,platform,random,time,multiprocessing as mp,resource
from pathlib import Path
import numpy as np,pandas as pd
from development_benefit import load
from replay_v2 import Config
from sparse_override import Head,Spec,replay

def worker(conn,x,y,c,s,h,mode,cpu):
    try:
        if cpu is not None:os.sched_setaffinity(0,{cpu})
        t=time.perf_counter_ns();p=time.process_time_ns();r,_,_=replay(x,y,c,s,mode,h);r.update(wall_ns=time.perf_counter_ns()-t,cpu_ns=time.process_time_ns()-p,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);conn.send(('ok',r))
    except BaseException as e:conn.send(('error',repr(e)))
    finally:conn.close()

def run(inputs,archive,out):
    out.mkdir(exist_ok=False,parents=True);start=time.perf_counter_ns();streams={k:(x[:,:-1],y) for k,(x,y) in load(inputs,archive).items()};load_ns=time.perf_counter_ns()-start;tr=[];ca=[];start=time.perf_counter_ns();w=32
    for d,(x,y) in streams.items():
        n=len(y)//w;a=int(.45*n);b=int(.6*n);r=replay(x[:b*w],y[:b*w],Config(anytime=True),Spec(interval=1,eta=.025),'sgd',collect=True)[2];tr.extend(z for z in r if z[3]<a);ca.extend(z for z in r if z[0]>=a and z[3]<b)
    h=Head().fit(tr,ca,10.);fit_ns=time.perf_counter_ns()-start;ctx=mp.get_context('fork');cpu=min(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None;rows=[];schedule=[(d,f,m,k) for d in streams for f in (.025,.125) for m in ('sgd','sparse') for k in range(5)];random.Random(20261211).shuffle(schedule)
    for d,f,m,k in schedule:
        x,y=streams[d];e=int(.75*(len(y)//w))*w;c=Config(anytime=True,fraction=f,warmup=12);s=Spec(eta=.025) if m=='sgd' else Spec(interval=4 if f==.025 else 16,threshold=0.,eta=.025);a,b=ctx.Pipe(False);p=ctx.Process(target=worker,args=(b,x[e:],y[e:],c,s,h,m,cpu));t=time.perf_counter_ns();p.start();b.close()
        if not a.poll(30):p.terminate();p.join();raise RuntimeError('worker timeout')
        status,r=a.recv();a.close();p.join();assert status=='ok' and p.exitcode==0,r;r.update(domain=d,fraction=f,mode=m,repeat=k,process_wall_ns=time.perf_counter_ns()-t);rows.append(r)
    d=pd.DataFrame(rows);assert (d.charged<=d.capacity).all();assert (d.groupby(['domain','fraction','mode'])[['errors','charged','fulls']].nunique()==1).all().all();d.to_csv(out/'timings.csv',index=False);agg=d.groupby(['domain','fraction','mode'])[['wall_ns','cpu_ns','monitor_ns','fit_ns','pred_ns','setup_ns','rss_kib','process_wall_ns']].median().reset_index();agg.to_csv(out/'median.csv',index=False);m=[]
    for (dom,f),q in agg.groupby(['domain','fraction']):
        a=q[q['mode']=='sparse'].iloc[0];b=q[q['mode']=='sgd'].iloc[0];m.append(dict(domain=dom,fraction=f,monitor_ratio=a.monitor_ns/b.monitor_ns,wall_ratio=a.wall_ns/b.wall_ns,cpu_ratio=a.cpu_ns/b.cpu_ns))
    meta=dict(scope='fresh fork children; parent loaded and trained; CPU affinity; no hard measured deadline or CPU cap',runs=len(d),cpu=cpu,python=platform.python_version(),platform=platform.platform(),input_load_ns=load_ns,offline_training_ns=fit_ns,cap_violations=0,ratios=m,median_monitor_ratio=float(np.median([r['monitor_ratio'] for r in m])),median_wall_ratio=float(np.median([r['wall_ratio'] for r in m])));(out/'summary.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.inputs,a.archive,a.out)
