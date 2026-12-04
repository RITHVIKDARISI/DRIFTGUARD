"""Bootstrap the stationary input reference and inspect legacy zero-event mechanisms."""
import os
import tempfile
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from evaluate import ROOT, OUT, W, dataset, measure, synth
from driftguard.core.domain_data import DomainDataGenerator
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.evaluation.performance_tracker import WindowPerformanceTracker

def null_replay(seed):
    chunks=dataset('conditional',seed)
    scale=StandardScaler().fit(chunks[0][0])
    x=scale.transform(chunks[0][0]);y=chunks[0][1]
    model=LogisticRegression(max_iter=1000).fit(x,y)
    ids=np.random.default_rng(47000+seed).integers(256,len(x),120*W)
    dev=measure(model,x[:256],(x[ids],y[ids]))[0][:,5]
    fresh,labels=synth('conditional',100000+8002+seed*10,120,stable=True)
    test=measure(model,x[:256],(scale.transform(fresh),labels))[0][:,5]
    cut=np.quantile(dev,.95,method='higher')
    return dict(seed=seed,threshold=cut,alerts=int((test>cut).sum()),n=len(test))

def old_run(domain,seed):
    gen=DomainDataGenerator(seed)
    ref=gen.get_domain_dataset(domain,500,False)
    train=gen.get_domain_dataset(domain,800,True,1.0)
    test=gen.get_domain_dataset(domain,1000,True,1.2)
    cols=[c for c in ref if c not in ['target','label','timestamp']]
    tracker=WindowPerformanceTracker(random_state=seed)
    tracker.fit_reference(ref[cols].values,ref.target.values)
    def target(blocks):
        f=[tracker.evaluate_window(part[cols].values,part.target.values) for part in blocks]
        return tracker.build_future_degradation_labels(f,forecast_horizon=2)[1][:-2]
    def windows(df):
        return [df.iloc[i:i+150] for i in range(0,len(df)-150,25)]
    y=target(windows(train));yt=target(windows(test))
    cutoff=int(.70*len(y))
    engine=MultiMetricDriftEngine()
    fallback=[]
    for group in windows(test)[:-2]:
        v=engine.compute_drift_vector(ref[cols],group[cols])
        fallback.append(np.clip(np.mean([v[k] for k in ['mean_ks','max_ks','mean_psi','max_psi']]),0,1))
    single=np.unique(y[:cutoff]).size==1
    return dict(domain=domain,seed=seed,fit_pos=y[:cutoff].sum(),fit_n=cutoff,
                validation_pos=y[cutoff:].sum(),validation_n=len(y)-cutoff,
                test_pos=yt.sum(),test_n=len(yt),fallback_active=single,
                fallback_mean=np.mean(fallback) if single else None,
                fallback_brier=np.mean((yt-fallback)**2) if single else None)

if __name__=='__main__':
    pd.DataFrame(null_replay(seed) for seed in range(21,41)).to_csv(OUT/'review_stationary_bootstrap.csv',index=False)
    # Isolate synthetic fallbacks from optional local real-data imports.
    original=os.getcwd()
    with tempfile.TemporaryDirectory() as blank:
        try:
            os.chdir(blank)
            records=[old_run(domain,seed) for domain in ['Fraud','Healthcare','Transportation'] for seed in [1,2,3]]
            raw_dir=Path('data/transportation/raw')
            raw_dir.mkdir(parents=True)
            shutil.copyfile(ROOT/'data'/'taxi_replay_edges.csv',raw_dir/'edge.csv')
            taxi_records=[old_run('Transportation',seed) for seed in [1,2,3]]
            pd.DataFrame(taxi_records).to_csv(OUT/'historical'/'taxi_input_replay.csv',index=False)
        finally:
            os.chdir(original)
    pd.DataFrame(records).to_csv(OUT/'historical'/'zero_event_replay.csv',index=False)
