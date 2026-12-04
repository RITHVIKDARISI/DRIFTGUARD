"""Check information timing and cross-check the published ledgers."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import ROOT, OUT, DOMAINS, supervised, update_bias, metrics, outcomes

# Replace all observations at and after the decision with arbitrary new labels.
# The feature row must be identical; the next-block target is allowed to change.
rng = np.random.default_rng(119)
views = rng.normal(size=(35, 6))
f1 = rng.random(35)
base_x, target, lagged, current = supervised(views, f1, .8)
for t in range(2, 34):
    changed_f1 = f1.copy()
    changed_f1[t:] = 1.0
    changed_views = views.copy()
    changed_views[t+1:] = 10
    row = t-2
    np.testing.assert_array_equal(base_x[row], supervised(changed_views, changed_f1, .8)[0][row])
    assert target[row] == (.8 - f1[t+1] > .08)
    assert lagged[row] == (.8 - f1[t-1] > .08)
    assert current[row] == (.8 - f1[t] > .08)
    assert base_x[row,-1] == f1[t-1]
    np.testing.assert_array_equal(base_x[row,:18], views[[t,t-1,t-2]].ravel())
raw = rng.random(90)
future = rng.integers(2,size=len(raw))
original = update_bias(raw, future)
for t in range(len(raw)):
    changed = future.copy()
    changed[max(0,t-1):] = 1 - changed[max(0,t-1):]
    assert original[t] == update_bias(raw,changed)[t]

# A complete incident can have both an early and an onset alert. A silent one is a miss.
state = np.array([0,0,1,1,0,0,1,0,0])
alarm = np.array([1,0,1,0,0,0,0,0,0], dtype=bool)
example = outcomes(alarm,state,np.r_[state[1:],0])
assert (example['episodes'],example['early'],example['post'],example['miss']) == (2,1,1,1)
assert example['lead_sum']==64 and example['delay_sum']==0

pred = pd.read_csv(OUT/'predictions.csv')
counts = pd.read_csv(OUT/'counts.csv').set_index(['domain','seed'])
scores = pd.read_csv(OUT/'metrics.csv').set_index(['domain','seed','model']).sort_index()
cost = pd.read_csv(OUT/'cost.csv')
assert len(counts)==82 and (counts.test_pos.between(1, counts.test_n-1)).all()
for (domain, seed), g in pred.groupby(['domain','seed']):
    rec = counts.loc[domain,seed]
    assert len(g)==rec.test_n and g.event_next.sum()==rec.test_pos
    np.testing.assert_array_equal(g.event_next.values[:-1],g.event_current.values[1:])
    np.testing.assert_array_equal(g.event_current.values[:-1],g.event_available.values[1:])
    for model, row in scores.loc[(domain,seed)].iterrows():
        actual = metrics(g.event_next.values,g[model].values)
        np.testing.assert_allclose([actual[k] for k in row.index],row.values,rtol=1e-10,atol=1e-12)
    check = cost[(cost.domain==domain)&(cost.seed==seed)&(cost.cost==.3)&(cost.loss==1)&(cost.residual==.3)].set_index('policy')
    for method,values in [('Economic',g.Guarded),('OnlineRisk',g.Online),('Delayed',g.event_available)]:
        act = values>.3/.7
        assert act.sum()==check.loc[method,'actions']
        observed = .3*act + g.event_next*np.where(act,.3,1)
        np.testing.assert_allclose(observed.mean(),check.loc[method,'mean'])
manifest = json.loads((ROOT / 'manifest.json').read_text())
for name, expected in manifest['historical_csv_sha256'].items():
    archived = ROOT.parent / 'results' / 'raw' / name
    assert hashlib.sha256(archived.read_bytes()).hexdigest() == expected, name
for record in manifest['public_files']:
    assert hashlib.sha256((ROOT/'data'/record['filename']).read_bytes()).hexdigest()==record['sha256']
print(f'Passed timing, incident and ledger checks on {len(counts)} trajectories and {len(pred):,} test decisions.')
