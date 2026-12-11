"""Prospective rolling comparison: explicit feature lag, delayed labels, equal refit caps.

This does not overwrite the archived experiments. Run from the repository root:
python revision/budget_retrain.py --self-test
python revision/budget_retrain.py
"""
from pathlib import Path
from time import process_time_ns
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from evaluate import ROOT, W, DELTA, measure, block_f1, estim, metrics

OUT = ROOT / "results" / "budget_revision"
FRACTIONS = (.05, .125, .25, .5)
POLICIES = ("Periodic", "Random", "DelayedF1", "LiveDelayed", "Full", "Adaptive")


def lagged(data, mode):
    """All retained measurements precede the target row. Never backfill."""
    x = data.iloc[:, :-1].copy()
    if mode == "lag1_no_price":
        x = x.drop(columns=["nswprice", "vicprice"])
    elif mode != "lag1_all":
        raise ValueError(mode)
    return x.shift(1).iloc[1:].to_numpy(float), data.iloc[1:, -1].to_numpy(int)


def design(model, background, x, y, lo, hi, ref_f1, delay):
    v, f = measure(model, background, (x[lo*W:hi*W], y[lo*W:hi*W]))
    t = np.arange(max(2, delay), len(f)-1)
    e = (ref_f1-f > DELTA).astype(int)
    a = np.column_stack((v[t], v[t-1], v[t-2], f[t-delay]))
    return a, e[t+1], f[t-delay], lo+t


def adaptive_scores(raw, prior, outcomes, delay):
    """Exponential weighting of full and prior forecasts using arrived outcomes only."""
    raw = np.asarray(raw)
    expert = np.column_stack((raw, np.full(len(raw), prior)))
    scores = np.empty(len(raw))
    for i in range(len(raw)):
        # forecast at t predicts t+1; outcome arrives at t+1+delay.
        stop = max(0, i-delay)
        start = max(0, stop-48)
        loss = ((expert[start:stop] - outcomes[start:stop, None])**2).sum(axis=0)
        weights = np.exp(-2 * (loss-loss.min()))
        scores[i] = expert[i] @ (weights/weights.sum())
    return scores


def fixed_slots(n, k, phase):
    if not k:
        return set()
    return set(np.floor((np.arange(k)+phase)*n/k).astype(int))


class Replay:
    """Models are fit lazily at decision time and reused across counterfactual policies."""
    def __init__(self, x, y, frozen, times, delay):
        self.x, self.y, self.frozen, self.times, self.delay = x, y, frozen, times, delay
        self.cache = {}

    def fit_at(self, t):
        if t not in self.cache:
            # Available blocks through t-delay inclusive; half-open slice.
            end = (t-self.delay+1)*W
            train = slice(max(0, end-32*W), end)
            if np.unique(self.y[train]).size < 2:
                self.cache[t] = (None, 0)
            else:
                tick = process_time_ns()
                model = LogisticRegression(max_iter=1000).fit(self.x[train], self.y[train])
                self.cache[t] = (model, (process_time_ns()-tick)/1e6)
        return self.cache[t]

    def run(self, policy, score, k, threshold=.5, phase=.5, seed=0):
        n = len(self.times)
        assert 0 <= k <= n
        slots = (fixed_slots(n, k, phase) if policy == "Periodic" else
                 set(np.random.default_rng(seed).choice(n, k, replace=False)) if policy == "Random" else set())
        live = self.frozen
        rows = []
        observed = {}
        used = 0
        for i, t in enumerate(self.times):
            remaining = k-used
            # Strict online budget. Force a request when all remaining slots are needed.
            # Adaptive rules may spend at most one fit ahead of uniform pacing.
            allowance = min(k, int(np.ceil(k*(i+1)/n))+1)
            current_score = score[i]
            if policy == "LiveDelayed":
                available = int(t-self.delay)
                if available in observed:
                    current_score = 1-observed[available]
                else:
                    prev = slice(available*W,(available+1)*W)
                    current_score = 1-block_f1(self.frozen.predict(self.x[prev])[None,:],self.y[prev][None,:])[0]
            request = remaining > 0 and (n-i <= remaining or
                      (i in slots if policy in ("Periodic", "Random") else
                       used < allowance and current_score >= threshold))
            fitted, cpu = False, 0.
            if request:
                candidate, cpu = self.fit_at(int(t))
                if candidate is not None:
                    live = candidate
                    used += 1
                    fitted = True
            target = slice((t+1)*W, (t+2)*W)
            pred, truth = live.predict(self.x[target]), self.y[target]
            tp = int(((pred==1)&(truth==1)).sum())
            fp = int(((pred==1)&(truth==0)).sum())
            fn = int(((pred==0)&(truth==1)).sum())
            observed[int(t+1)] = 2*tp/max(1,2*tp+fp+fn)
            rows.append(dict(target_block=int(t+1), latest_label_block=int(t-self.delay),
                             requested=int(request), fits=int(fitted), fit_cpu_ms=cpu,
                             errors=fp+fn, tp=tp, fp=fp, fn=fn,
                             f1=2*tp/max(1,2*tp+fp+fn)))
        assert used <= k
        return pd.DataFrame(rows)


def tune(val, policy, scores, k, seed):
    if policy == "Periodic":
        options = [(0., p) for p in (0., .25, .5, .75)]
    elif policy == "Random":
        options = [(0., .5)]
    elif policy == "LiveDelayed":
        options = [(q,.5) for q in (0.,.25,.5,.75,.9,1.,1.01)]
    else:
        options = [(float(q), .5) for q in np.unique(np.r_[0., np.quantile(scores, [.25,.5,.75,.9,.95]), 1.01])]
    trials = []
    for threshold, phase in options:
        r = val.run(policy, scores, k, threshold, phase, seed)
        # Select on errors, then pooled F1, never on held-out decisions.
        tp, fp, fn = r[["tp","fp","fn"]].sum()
        f1 = 2*tp/max(1,2*tp+fp+fn)
        trials.append((k-int(r.fits.sum()), int(r.errors.sum()), -f1, -threshold, phase))
    _, _, _, neg_threshold, phase = min(trials)
    return -neg_threshold, phase


def evaluate(domain, mode, x, y, delay, stream_id):
    assert np.isfinite(x).all() and set(np.unique(y)) == {0,1}
    edges = np.arange(5,11)*(len(y)//W)//10
    ledgers, forecasts = [], []
    for fold, (origin,end) in enumerate(zip(edges,edges[1:]),1):
        cuts = (np.array([0,.2,.4,.75,1])*origin).astype(int)
        xs = StandardScaler().fit(x[:cuts[1]*W]).transform(x[:end*W])
        frozen = LogisticRegression(max_iter=1000).fit(xs[:cuts[1]*W],y[:cuts[1]*W])
        ref = slice(cuts[1]*W,cuts[2]*W)
        ref_f1 = block_f1(frozen.predict(xs[ref])[None,:],y[ref][None,:])[0]
        def d(lo,hi):
            return design(frozen,xs[:256],xs,y,lo,hi,ref_f1,delay)
        tx, ty, _, _ = d(cuts[2],cuts[3])
        vx, vy, vf, vt = d(cuts[3],origin)
        qx, qy, qf, qt = d(origin,end)
        predictor = estim(tx,ty)
        delayed = estim(tx[:,-1:],ty)
        noeds_idx = [i for i in range(tx.shape[1]) if i not in (5,11,17)]
        noeds = estim(tx[:,noeds_idx],ty)
        prior = float(ty.mean())
        def scores(a,b,f):
            raw = predictor(a)
            return {"Full":raw, "Prior":np.full(len(b),prior),
                    "DelayedF1":delayed(a[:,-1:]),
                    "NoEDS":noeds(a[:,noeds_idx]),
                    "Adaptive":adaptive_scores(raw,prior,b,delay)}
        vs, qs = scores(vx,vy,vf), scores(qx,qy,qf)
        meta = dict(domain=domain, mode=mode, delay=delay, stream_id=stream_id, fold=fold)
        for method,p in qs.items():
            forecasts.append(dict(**meta, method=method, n=len(qy), events=int(qy.sum()),
                                  **metrics(qy,p)))
        val, test = Replay(xs,y,frozen,vt,delay), Replay(xs,y,frozen,qt,delay)
        for frac in (0.,)+FRACTIONS+(1.,):
            kv, kt = int(np.floor(frac*len(vt))), int(np.floor(frac*len(qt)))
            methods = POLICIES if 0 < frac < 1 else ("Periodic",)
            for policy in methods:
                a,b = vs.get(policy,np.zeros(len(vt))),qs.get(policy,np.zeros(len(qt)))
                threshold,phase = tune(val,policy,a,kv,seed=1000+fold)
                r = test.run(policy,b,kt,threshold,phase,seed=2000+fold)
                ledgers.append(r.assign(**meta, budget_fraction=frac, budget=kt,
                                        policy=policy, threshold=threshold, phase=phase))
    return pd.concat(ledgers,ignore_index=True), pd.DataFrame(forecasts)


def summarize(ledger):
    group = ["domain","mode","delay","stream_id","fold","budget_fraction","policy"]
    s = ledger.groupby(group).agg(blocks=("target_block","size"),budget=("budget","first"),
        errors=("errors","sum"),fits=("fits","sum"),tp=("tp","sum"),fp=("fp","sum"),
        fn=("fn","sum"),mean_block_f1=("f1","mean"),fit_cpu_ms=("fit_cpu_ms","sum")).reset_index()
    s["pooled_f1"] = 2*s.tp/np.maximum(1,2*s.tp+s.fp+s.fn)
    s["exact_budget"] = s.fits==s.budget
    assert (s.fits<=s.budget).all()
    return s


def self_test():
    data = pd.DataFrame({"nswprice":[1,2,3,4],"vicprice":[2,3,4,5],"demand":[8,9,10,11],"class":[0,1,0,1]})
    a,b = lagged(data,"lag1_no_price")
    assert a.ravel().tolist()==[8,9,10] and b.tolist()==[1,0,1]
    changed = data.copy()
    changed.iloc[3,0:3]=999
    assert np.array_equal(lagged(changed,"lag1_all")[0],lagged(data,"lag1_all")[0])
    y=np.array([0,1,1,0,0,1,0,1])
    raw=np.linspace(.1,.9,len(y))
    for delay in (1,2,4):
        for i in range(len(y)):
            altered=y.copy()
            altered[max(0,i-delay):]=1-altered[max(0,i-delay):]
            assert adaptive_scores(raw,.5,y,delay)[i]==adaptive_scores(raw,.5,altered,delay)[i]
    for n in range(1,25):
        for k in range(n+1):
            for phase in (0.,.25,.5,.75):
                slots=fixed_slots(n,k,phase)
                assert len(slots)==k and all(0<=i<n for i in slots)
    rng=np.random.default_rng(71)
    x=rng.normal(size=(30*W,3)); y=(x[:,0]>0).astype(int)
    model=LogisticRegression().fit(x[:8*W],y[:8*W])
    times=np.arange(10,25)
    replay=Replay(x,y,model,times,2)
    for policy in POLICIES:
        r=replay.run(policy,np.linspace(0,1,len(times)),4)
        assert r.fits.sum()==4
        assert (r.latest_label_block==r.target_block-3).all()
    altered=y.copy(); altered[(times[0]-2+1)*W:]=1-altered[(times[0]-2+1)*W:]
    other=Replay(x,altered,model,times,2)
    assert np.allclose(replay.fit_at(times[0])[0].coef_,other.fit_at(times[0])[0].coef_)
    print("Passed lag, delayed-outcome perturbation, quota, and refit-label tests")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    self_test()
    if args.self_test:
        return
    OUT.mkdir(parents=True,exist_ok=True)
    from occupancy_stream import prepare
    occupancy = OUT/"occupancy.csv"
    source = prepare(occupancy)
    datasets=[("Electricity","elec.csv","lag1_no_price"),
              ("Electricity","elec.csv","lag1_all"),("Weather","weather.csv","lag1_all"),
              ("Occupancy","occupancy.csv","lag1_all")]
    ledgers,forecasts,provenance=[],[],[]
    for domain,filename,mode in datasets:
        path=occupancy if domain=="Occupancy" else ROOT/"data"/filename
        x,y=lagged(pd.read_csv(path),mode)
        provenance.append(dict(domain=domain,mode=mode,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(y)))
        for delay in (1,2,4):
            a,b=evaluate(domain,mode,x,y,delay,filename)
            ledgers.append(a);forecasts.append(b)
    ledger=pd.concat(ledgers,ignore_index=True)
    summary=summarize(ledger)
    ledger.to_csv(OUT/"decisions.csv",index=False)
    summary.to_csv(OUT/"retrain.csv",index=False)
    pd.concat(forecasts,ignore_index=True).to_csv(OUT/"forecast.csv",index=False)
    (OUT/"provenance.json").write_text(json.dumps({"streams":provenance,"occupancy_source":source},indent=2))
    print(summary.groupby(["domain","mode","delay","budget_fraction","policy"])[["errors","fits","budget"]].sum().to_string())


if __name__=="__main__":
    main()
