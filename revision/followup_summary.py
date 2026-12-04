"""Validate follow-up ledgers and generate manuscript text from their values."""
import numpy as np
import pandas as pd

from followup import BUDGETS, MODELS, SETTINGS, mixture_weights
from evaluate import DOMAINS, OUT, ROOT

alarms = pd.read_csv(OUT / "followup_detectors.csv")
keys = ["domain", "seed", "detector", "budget", "matching_split"]
assert len(alarms) == 82 * 7 * len(BUDGETS) * 2
assert not alarms.duplicated(keys).any()
for split, column in (("validation", "val_fpr"), ("test", "test_fpr")):
    a = alarms[alarms.matching_split == split]
    np.testing.assert_allclose(a[column], a.budget, atol=1e-12)
assert (alarms.early <= alarms.episodes + 1e-10).all()
assert (alarms.post <= alarms.episodes + 1e-10).all()
assert (alarms.miss <= alarms.episodes + 1e-10).all()

losses = np.random.default_rng(20).random((100, len(MODELS)))
weights = mixture_weights(losses, 2)
np.testing.assert_allclose(weights.sum(axis=1), 1)
for t in range(len(losses)):
    changed = losses.copy()
    changed[max(0, t-1):] += 1
    np.testing.assert_array_equal(weights[t], mixture_weights(changed, 2)[t])

cost = pd.read_csv(OUT / "followup_cost.csv")
assert len(cost) == 82 * len(SETTINGS)
assert not cost.duplicated(["domain", "seed", "direct", "loss", "residual"]).any()
cost["domain"] = cost.domain.where(~cost.domain.isin(DOMAINS), "Synthetic")
grid = cost.groupby(["domain", "direct", "loss", "residual"]).mean(numeric_only=True)
trivial = grid[["Always", "Never"]].min(axis=1)
wins = grid[["Full", "Online", "Adaptive"]].add(1e-10).lt(trivial, axis=0).groupby("domain").sum()

syn = alarms[alarms.domain.isin(DOMAINS) & (alarms.budget == .05)]
valid = syn[syn.matching_split == "validation"].groupby("detector").mean(numeric_only=True)
test = syn[syn.matching_split == "test"].groupby("detector").agg(
    test_tpr=("test_tpr", "mean"), early=("early", "sum"), miss=("miss", "sum"))
paired = syn[syn.matching_split == "test"].pivot_table(index="seed", columns="detector", values="test_tpr")
diff = (paired.Full - paired.PageHinkley).to_numpy()
indices = np.random.default_rng(771).integers(len(diff), size=(5000, len(diff)))
low, high = np.quantile(diff[indices].mean(axis=1), (.025, .975))
test["test_fpr"] = .05
print(test.round(4).to_string())
print("Full minus Page-Hinkley, paired sensitivity gap:", diff.mean(), (low, high))

ci = pd.read_csv(OUT / "followup_cost_intervals.csv").query("block==16 and comparator=='Guarded'")
assert (ci.ci_low < 0).all() and (ci.ci_high > 0).all()
paper = ROOT / "paper"
alarm_text = (
    r"At an exact 5\% expected validation FPR, Full and Page--Hinkley reached "
    f"test FPRs of {valid.loc['Full', 'test_fpr']:.3f} and {valid.loc['PageHinkley', 'test_fpr']:.3f} "
    r"in simulation. Using test outcomes to match 5\% FPR instead, their next-block sensitivities were "
    f"{test.loc['Full', 'test_tpr']:.3f} and {test.loc['PageHinkley', 'test_tpr']:.3f} "
    f"(paired gap {diff.mean():.3f}, seed bootstrap interval {low:.3f} to {high:.3f}). "
    f"They missed an expected {test.loc['Full', 'miss']:.1f} and {test.loc['PageHinkley', 'miss']:.1f} "
    "of 626 incidents. Each point mixes two whole-stream rules, allowing always and never as endpoints. "
    "The test-matched results describe discrimination and incident coverage in hindsight."
)
cost_text = (
    "Using raw Full risk in the economic rule beat both trivial policies in "
    f"{wins.loc['Electricity', 'Full']}/27 Electricity settings, compared with 3/27 for Guarded. "
    f"On Weather, Online did so in {wins.loc['Weather', 'Online']}/27 settings. "
    "An adaptive mixture of seven rules weighted by recent resolved losses won "
    f"{wins.loc['Electricity', 'Adaptive']}/27 and {wins.loc['Weather', 'Adaptive']}/27 settings, respectively. "
    "At the central setting, paired 16-block bootstrap intervals for its loss difference from Economic "
    "included zero on both streams. These comparisons use assumed intervention effects."
)
(paper / "followup_detector_text.tex").write_text(alarm_text + "\n")
(paper / "followup_cost_text.tex").write_text(cost_text + "\n")
