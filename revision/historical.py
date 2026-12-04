"""Reconstruct submitted table aggregates directly from the deposited, rounded CSVs."""
from pathlib import Path
import pandas as pd
import json
from evaluate import ROOT
from experiments.statistics.hypothesis_testing import StatisticalEvaluator

original = ROOT.parent / 'results' / 'raw'
dest = ROOT / 'results' / 'historical'
dest.mkdir(exist_ok=True)
timing = pd.read_csv(original/'rq1_detection_raw.csv')
expected_seeds = json.loads((ROOT/'manifest.json').read_text())['historical_recorded_call_parameters']['seeds']
assert sorted(timing.seed.unique()) == expected_seeds
rows = []
for name, group in timing.groupby('detector'):
    rows.append(dict(detector=name, **StatisticalEvaluator.compute_bootstrap_ci(group.detection_delay),
                     total=len(group), silent=int(group.first_alert_index.isna().sum())))
pd.DataFrame(rows).to_csv(dest/'table2_timing.csv',index=False)
risk = pd.read_csv(original/'rq2_calibration_raw.csv')
risk[risk.domain.eq('Finance')].groupby('model')[['brier_score','ece','auc_roc','auprc']].mean().to_csv(dest/'table3_finance.csv')
risk.groupby('model').brier_score.mean().to_csv(dest/'rq2_macro_brier.csv')
eds = pd.read_csv(original/'rq3_eds_raw.csv')
eds.groupby('scenario')[['lead_time_eds','final_eds_score','rank_correlation']].mean().to_csv(dest/'table4_explanation.csv')
costs = pd.read_csv(original/'rq4_economic_raw.csv')
costs.groupby('policy')[['total_cost_usd','cumulative_regret_usd','unnecessary_interventions','missed_degradations']].mean().to_csv(dest/'table5_policy.csv')
pd.read_csv(original/'ablation_raw.csv').groupby('ablation_config')[['brier_score','ece']].mean().to_csv(dest/'ablation.csv')
