"""Rebuild the legacy Finance single-metric scores with the 3f72aad input pipeline."""
import numpy as np
import pandas as pd
from evaluate import ROOT, OUT, metrics
from driftguard.core.domain_data import DomainDataGenerator
from driftguard.drift.engine import MultiMetricDriftEngine
from driftguard.evaluation.performance_tracker import WindowPerformanceTracker

rows = []
for seed in [1,2,3]:
    gen = DomainDataGenerator(seed)
    ref = gen.get_domain_dataset('Finance', n_samples=500, drift=False)
    gen.get_domain_dataset('Finance', n_samples=800, drift=True, drift_severity=1.0)
    test = gen.get_domain_dataset('Finance', n_samples=1000, drift=True, drift_severity=1.2)
    cols = [c for c in ref if c not in ['timestamp','target','label']]
    target = 'target' if 'target' in ref else 'label'
    tracker = WindowPerformanceTracker(random_state=seed, degradation_threshold=.08)
    tracker.fit_reference(ref[cols].values,ref[target].values)
    signals, performance = [], []
    engine = MultiMetricDriftEngine()
    for start in range(0,len(test)-150,25):
        block = test.iloc[start:start+150]
        signals.append(engine.compute_drift_vector(ref[cols].fillna(0),block[cols].fillna(0)))
        performance.append(tracker.evaluate_window(block[cols].values,block[target].values))
    _,events,_ = tracker.build_future_degradation_labels(performance,forecast_horizon=2)
    for i, vector in enumerate(signals[:-2]):
        row = {'seed':seed,'decision':i,'event':events[i]}
        for name,key,scale in [('KS','mean_ks',.5),('MMD','mmd',.8),('PSI','mean_psi',.5)]:
            row[name+'_raw'] = vector[key]
            row[name] = np.clip(vector[key]/scale,0,1)
        rows.append(row)
replay = pd.DataFrame(rows)
dest = OUT/'historical'
dest.mkdir(exist_ok=True)
replay.to_csv(dest/'finance_single_metric_predictions.csv',index=False)
table = []
for seed,g in replay.groupby('seed'):
    for name in ['KS','MMD','PSI']:
        table.append(dict(seed=seed, model=name, distinct=g[name].nunique(),
                          saturated=(g[name]==1).sum(), **metrics(g.event.values,g[name].values)))
pd.DataFrame(table).to_csv(dest/'finance_single_metric_replay.csv',index=False)
print(pd.DataFrame(table).groupby('model')[['auc','saturated','distinct']].mean())
