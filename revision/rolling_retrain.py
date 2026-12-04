"""Five expanding-history origins with one-block label lag and persistent refits."""
from time import process_time_ns

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluate import ROOT, OUT, W, block_f1, estim, measure, supervised


def replay(x, y, frozen, risks, start, policy, threshold):
    live = frozen
    rows = []
    for i, probability in enumerate(risks):
        t = start + 2 + i
        target = slice((t + 1) * W, (t + 2) * W)
        requested = (policy == "Always" or (policy == "Periodic8" and i % 8 == 0)
                     or (policy == "Risk" and probability > threshold))
        fitted = False
        elapsed = 0
        if requested:
            train = slice(max(0, t - 32) * W, t * W)
            if np.unique(y[train]).size == 2:
                tick = process_time_ns()
                live = LogisticRegression(max_iter=1000).fit(x[train], y[train])
                elapsed = process_time_ns() - tick
                fitted = True
        pred = live.predict(x[target])
        truth = y[target]
        rows.append(dict(target_block=t+1, risk=probability, requested=int(requested),
                         fits=int(fitted), fit_cpu_ms=elapsed / 1e6, errors=int((pred != truth).sum()),
                         f1=block_f1(pred[None, :], truth[None, :])[0]))
    return pd.DataFrame(rows)


def evaluate(domain, filename):
    data = pd.read_csv(ROOT / "data" / filename)
    x = data.iloc[:, :-1].to_numpy(float)
    y = data.iloc[:, -1].to_numpy(int)
    edges = np.arange(5, 11) * (len(y) // W) // 10
    ledgers, forecasts = [], []
    for fold, (origin, end) in enumerate(zip(edges, edges[1:]), 1):
        cuts = (np.array([0, .2, .4, .75, 1.]) * origin).astype(int)
        xs = StandardScaler().fit(x[:cuts[1]*W]).transform(x[:end*W])
        frozen = LogisticRegression(max_iter=1000).fit(xs[:cuts[1]*W], y[:cuts[1]*W])
        ref = slice(cuts[1]*W, cuts[2]*W)
        reference_f1 = block_f1(frozen.predict(xs[ref])[None, :], y[ref][None, :])[0]

        def design(lo, hi):
            rows = slice(lo*W, hi*W)
            signals, performance = measure(frozen, xs[:256], (xs[rows], y[rows]))
            return supervised(signals, performance, reference_f1)[:2]

        train_x, train_y = design(cuts[2], cuts[3])
        val_x, _ = design(cuts[3], origin)
        test_x, event = design(origin, end)
        predictor = estim(train_x, train_y)
        val_risk, risk = predictor(val_x), predictor(test_x)
        options = []
        for cut in (0., .25, .5, .75, 1.):
            valid = replay(xs, y, frozen, val_risk, cuts[3], "Risk", cut)
            options.append((valid.errors.sum(), valid.fits.sum(), -cut))
        threshold = -min(options)[2]
        forecasts.append(dict(domain=domain, fold=fold, start=origin, end_exclusive=end,
                              n=len(event), events=event.sum(), threshold=threshold,
                              brier=np.mean((risk-event)**2), prior_brier=np.mean((train_y.mean()-event)**2)))
        for policy in ("Never", "Always", "Periodic8", "Risk"):
            run = replay(xs, y, frozen, risk, origin, policy, threshold)
            assert (run.target_block.min(), run.target_block.max()) == (origin+3, end-1)
            ledgers.append(run.assign(domain=domain, fold=fold, policy=policy))
    return pd.concat(ledgers), pd.DataFrame(forecasts)


if __name__ == "__main__":
    runs = [evaluate(n, f) for n, f in [("Electricity","elec.csv"), ("Weather","weather.csv")]]
    ledger = pd.concat([r[0] for r in runs], ignore_index=True)
    folds = pd.concat([r[1] for r in runs], ignore_index=True)
    assert not ledger.duplicated(["domain","target_block","policy"]).any()
    assert ledger.groupby(["domain","target_block"]).policy.nunique().eq(4).all()
    ledger.to_csv(OUT/"rolling_retrain_decisions.csv", index=False)
    folds.to_csv(OUT/"rolling_forecast.csv", index=False)
    summary = ledger.groupby(["domain","fold","policy"]).agg(
        blocks=("target_block","size"), errors=("errors","sum"), fits=("fits","sum"),
        mean_block_f1=("f1","mean"), fit_cpu_ms=("fit_cpu_ms","sum")).reset_index()
    summary.to_csv(OUT/"rolling_retrain.csv", index=False)
    print(summary.groupby(["domain","policy"])[["blocks","errors","fits","fit_cpu_ms"]].sum())
