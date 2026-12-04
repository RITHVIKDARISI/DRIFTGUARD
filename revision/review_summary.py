"""Verify added experiments against the main ledgers and summarize seed-paired contrasts."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from evaluate import DOMAINS, OUT, SEEDS

def load(filename):
    return pd.read_csv(OUT/(filename+'.csv'))

keys=['domain','seed']
base=load('metrics').query("model=='Full'").sort_values(keys)
stages=load('review_stages')
new=stages.query("stage=='PlusExplanation'").sort_values(keys)
sensitivity=load('review_sensitivity')
central=sensitivity.query("delta==.08 and horizon==1").sort_values(keys)
for frame in [new,central]:
    assert list(frame[keys].itertuples(index=False,name=None))==list(base[keys].itertuples(index=False,name=None))
    for metric in ['brier','ece','auc','ap']:
        np.testing.assert_allclose(frame[metric],base[metric],atol=1e-12)

cost=load('cost_sensitivity')
tuned=load('review_tuned_cost')
tuned['scope']=tuned.domain.where(~tuned.domain.isin(DOMAINS),'Synthetic')
grid=['scope','cost','loss','residual']
summary=cost.merge(tuned.groupby(grid,as_index=False)[['mean','half_raw']].mean().rename(columns={'mean':'ValidationTunedRaw','half_raw':'FixedHalfRaw'}),on=grid,validate='one_to_one')
summary['Economic_beats_both']=summary.Economic+1e-10<summary[['Always','Never']].min(axis=1)
summary.to_csv(OUT/'review_policy_regimes.csv',index=False)
assert len(tuned)==82*27 and len(sensitivity)==82*9
assert all(stages.groupby('stage').size()==82)
assert len(load('review_feedback_alarms'))==82*3

# Equal weights for the four regimes within each of the 20 paired seed units.
x=stages[stages.domain.isin(DOMAINS)].pivot_table(index='seed',columns='stage',values='brier')
assert list(x.index)==SEEDS
rows=[]
prior='Distribution'
for next_stage in ['PlusUncertainty','PlusTemporal','PlusExplanation']:
    diff=(x[prior]-x[next_stage]).to_numpy()
    rng=np.random.default_rng(771)
    lo,hi=np.quantile(rng.choice(diff,(5000,len(diff))).mean(axis=1),[.025,.975])
    rows.append(dict(start=prior,end=next_stage,gain=diff.mean(),ci_low=lo,ci_high=hi,
                     p=wilcoxon(diff).pvalue))
    prior=next_stage
paired=pd.DataFrame(rows)
order=np.argsort(paired.p.to_numpy())
corrected=np.maximum.accumulate(np.minimum(1,paired.p.to_numpy()[order]*np.arange(len(rows),0,-1)))
paired.loc[order,'p_holm']=corrected
paired.to_csv(OUT/'review_paired_contrasts.csv',index=False)
print(paired.round(6).to_string(index=False))
print('Verified feature and horizon reconstructions, 82 trajectories, 9 targets and 27 cost settings.')
