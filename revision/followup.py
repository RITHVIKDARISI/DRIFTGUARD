"""Replay detector rules at matched validation FPR and compare delayed-feedback policies."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate import DOMAINS, OUT, W, block_f1, dataset, estim, measure, outcomes, supervised
from driftguard.benchmark.streaming_baselines import (
    RealADWINDetector, RealDDMDetector, RealKSWINDetector, RealPageHinkleyDetector,
)
from review_experiments import per_block_alerts

BUDGETS = (.01, .05, .10)
SETTINGS = list(product((.1, .3, .6), (.5, 1, 2), (.05, .3, .6)))
MODELS = ("Guarded", "Full", "Online", "Confidence", "DelayedOnly", "Never", "Always")


def match_budget(fpr, tpr, budget):
    """Maximize validation recall using a mixture of at most two whole-stream rules."""
    i, j = np.where((fpr[:, None] <= budget) & (fpr[None, :] >= budget))
    span = fpr[j] - fpr[i]
    weight = np.divide(budget - fpr[i], span, out=np.zeros(len(i)), where=span > 0)
    best = np.argmax(tpr[i] + weight * (tpr[j] - tpr[i]))
    return i[best], j[best], weight[best]


def detector_paths(chunks, model, parts):
    fit, val, test = parts
    rules = {}
    for name, features in (
        ("Full", list(range(19))), ("History", list(range(18))),
        ("DelayedOnly", [18]),
    ):
        predictor = estim(fit[0][:, features], fit[1])
        v, t = [predictor(part[0][:, features]) for part in (val, test)]
        rules[name] = [(str(cut), v > cut, t > cut) for cut in np.unique(v)]
    errors = [(model.predict(x) != y).reshape(-1, W) for x, y in chunks[2:]]
    factories = {
        "ADWIN": (lambda p: RealADWINDetector(delta=p, max_window=100), [.005, .05, .2, .5, .9], False),
        "KSWIN": (lambda p: RealKSWINDetector(alpha=p, window_size=40, stat_size=15), [.005, .05, .2, .5, .9], False),
        "DDM": (lambda p: RealDDMDetector(out_control_level=p, warning_level=min(2, p)), [1.5, 2, 3, 4, 6], True),
        "PageHinkley": (lambda p: RealPageHinkleyDetector(delta=.01, threshold=p), [2, 5, 15, 30, 60, 120], True),
    }
    for name, (factory, grid, error_input) in factories.items():
        rules[name] = []
        for param in grid:
            detector = factory(param)
            if error_input:
                _, v, t = [per_block_alerts(detector, block) for block in errors]
            else:
                _, v, t = [np.array([detector.update(x) for x in part[0][:, 0]]) for part in parts]
            rules[name].append((str(param), v, t))
    quiet = [np.zeros(len(part[1]), dtype=bool) for part in (val, test)]
    for candidates in rules.values():
        candidates.extend([("never", *quiet), ("always", *(~a for a in quiet))])
    return rules


def compare_detectors(domain, seed):
    chunks = dataset(domain, seed)
    scale = StandardScaler().fit(chunks[0][0])
    chunks = [(scale.transform(x), y) for x, y in chunks]
    model = LogisticRegression(max_iter=1000).fit(*chunks[0])
    reference = block_f1(model.predict(chunks[1][0])[None, :], chunks[1][1][None, :])[0]
    parts = [supervised(*measure(model, chunks[0][0][:256], chunk), reference) for chunk in chunks[2:]]
    _, val, test = parts
    vy, ty, current = val[1], test[1], test[3]
    for name, candidates in detector_paths(chunks, model, parts).items():
        _, valid_alarms, test_alarms = zip(*candidates)
        valid_alarms, test_alarms = np.array(valid_alarms), np.array(test_alarms)
        val_fpr = valid_alarms[:, vy == 0].mean(axis=1)
        val_tpr = valid_alarms[:, vy == 1].mean(axis=1)
        test_fpr = test_alarms[:, ty == 0].mean(axis=1)
        test_tpr = test_alarms[:, ty == 1].mean(axis=1)
        for split, fpr, tpr in (("validation", val_fpr, val_tpr), ("test", test_fpr, test_tpr)):
            for budget in BUDGETS:
                left, right, weight = match_budget(fpr, tpr, budget)
                np.testing.assert_allclose((1 - weight) * fpr[left] + weight * fpr[right],
                                           budget, atol=1e-12)
                mixture = []
                for i in (left, right):
                    mixture.append(dict(val_fpr=val_fpr[i], test_fpr=test_fpr[i],
                                        test_tpr=test_tpr[i], **outcomes(test_alarms[i], current, ty)))
                yield dict(domain=domain, seed=seed, detector=name, budget=budget,
                           matching_split=split, val_negatives=int(sum(vy == 0)),
                           rule_a=candidates[left][0], rule_b=candidates[right][0],
                           weight_b=weight, **{
                               key: (1 - weight) * value + weight * mixture[1][key]
                               for key, value in mixture[0].items()
                           })


def mixture_weights(losses, scale, lookback=48):
    """At index t the latest known loss is from the forecast issued at t-2."""
    weights = np.full_like(losses, 1 / losses.shape[1], dtype=float)
    for t in range(2, len(losses)):
        end = t - 1
        past = losses[max(0, end - lookback):end]
        logits = -4 * past.mean(axis=0) / scale
        weight = np.exp(logits - logits.max())
        weights[t] = weight / weight.sum()
    return weights


def compare_costs(group):
    event = group.event_next.to_numpy()
    risk = np.column_stack([group[m].to_numpy() for m in MODELS[:-2]] +
                           [np.zeros(len(event)), np.ones(len(event))])
    for direct, loss, residual in SETTINGS:
        action = risk * loss * (1 - residual) > direct
        action[:, -1] = True
        losses = direct * action + event[:, None] * loss * np.where(action, residual, 1)
        weights = mixture_weights(losses, loss + direct)
        yield (direct, loss, residual), losses, action, weights


def bootstrap_mean(values, block_size):
    """Paired circular block bootstrap of the realized loss difference on one trace."""
    n = len(values)
    rng = np.random.default_rng(771)
    starts = rng.integers(n, size=(5000, (n + block_size - 1) // block_size))
    indices = ((starts[..., None] + np.arange(block_size)) % n).reshape(5000, -1)[:, :n]
    return np.quantile(values[indices].mean(axis=1), (.025, .975))


def write_costs(predictions):
    rows, intervals = [], []
    for (domain, seed), group in predictions.groupby(["domain", "seed"]):
        for setting, losses, action, weights in compare_costs(group):
            direct, loss, residual = setting
            adaptive = (weights * losses).sum(axis=1)
            score = dict(zip(MODELS, losses.mean(axis=0)))
            rows.append(dict(domain=domain, seed=seed, direct=direct, loss=loss, residual=residual,
                             Adaptive=adaptive.mean(), action_rate=(weights * action).sum(axis=1).mean(),
                             **score))
            if domain in DOMAINS or setting != (.3, 1, .3):
                continue
            for comparator in ("Guarded", "DelayedOnly", "Always", "Never"):
                diff = adaptive - losses[:, MODELS.index(comparator)]
                for block in (8, 16, 32):
                    low, high = bootstrap_mean(diff, block)
                    intervals.append(dict(domain=domain, comparator=comparator, block=block,
                                          difference=diff.mean(), ci_low=low, ci_high=high))
    pd.DataFrame(rows).to_csv(OUT / "followup_cost.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUT / "followup_cost_intervals.csv", index=False)


if __name__ == "__main__":
    predictions = pd.read_csv(OUT / "predictions.csv")
    write_costs(predictions)
    streams = list(predictions.groupby(["domain", "seed"]).groups)
    rows = [row for domain, seed in streams for row in compare_detectors(domain, seed)]
    pd.DataFrame(rows).to_csv(OUT / "followup_detectors.csv", index=False)
