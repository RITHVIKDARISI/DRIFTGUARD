"""Generate audit tables, matched-budget paired intervals, and Pareto figures.

Intervals resample paired blocks within each origin, not independent real streams.
The two Electricity feature modes are sensitivity analyses of the same history.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results" / "budget_revision"
KEYS = ["domain","mode","delay","stream_id","budget_fraction"]


def bootstrap(diffs, length, seed=902, draws=2000):
    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    count = 0
    for d in diffs:
        n = len(d)
        starts = rng.integers(0,n,size=(draws,int(np.ceil(n/length))))
        ix = (starts[:,:,None]+np.arange(length))%n
        total += d[ix.reshape(draws,-1)[:,:n]].sum(axis=1)
        count += n
    return np.quantile(total/count,[.025,.975])


def main():
    d = pd.read_csv(OUT/"decisions.csv")
    s = pd.read_csv(OUT/"retrain.csv")
    assert not d.duplicated(KEYS+["fold","policy","target_block"]).any()
    assert (s.fits<=s.budget).all()
    agg = s.groupby(KEYS+["policy"]).agg(blocks=("blocks","sum"),
        errors=("errors","sum"),fits=("fits","sum"),budget=("budget","sum"),
        tp=("tp","sum"),fp=("fp","sum"),fn=("fn","sum"),
        fit_cpu_ms=("fit_cpu_ms","sum"),all_origins_exact=("exact_budget","all")).reset_index()
    agg["pooled_f1"] = 2*agg.tp/np.maximum(1,2*agg.tp+agg.fp+agg.fn)
    agg.to_csv(OUT/"aggregate.csv",index=False)
    comparisons=[]
    for key, g in d.groupby(KEYS):
        if key[-1] in (0.,1.):
            continue
        p=g.pivot(index=["fold","target_block"],columns="policy",values="errors")
        assert not p.isna().any().any()
        for method in ("Random","DelayedF1","Full","Adaptive"):
            paired=p[method]-p["Periodic"]
            diffs=[v.to_numpy() for _,v in paired.groupby(level=0)]
            a=agg
            for name,val in zip(KEYS,key):
                a=a[a[name]==val]
            a=a.set_index("policy")
            for length in (4,8,16):
                lo,hi=bootstrap(diffs,length)
                comparisons.append(dict(zip(KEYS,key),method=method,baseline="Periodic",
                    difference_errors=int(paired.sum()),difference_errors_per_block=paired.mean(),
                    ci_low=lo,ci_high=hi,resample_block_length=length,
                    difference_pooled_f1=a.loc[method,"pooled_f1"]-a.loc["Periodic","pooled_f1"],
                    difference_refits=int(a.loc[method,"fits"]-a.loc["Periodic","fits"]),
                    matched_exact=bool(a.loc[method,"all_origins_exact"] and a.loc["Periodic","all_origins_exact"])))
    pd.DataFrame(comparisons).to_csv(OUT/"paired_periodic.csv",index=False)
    for (domain,mode,delay),g in agg.groupby(["domain","mode","delay"]):
        fig,ax=plt.subplots(figsize=(6.5,4))
        for policy,q in g.groupby("policy"):
            q=q.sort_values("fits")
            ax.plot(q.fits,q.errors,marker="o",label=policy)
        ax.set(xlabel="Completed refits",ylabel="Prediction mistakes",
               title=f"{domain}: {mode}; label delay {delay} blocks")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT/f"pareto_{domain}_{mode}_d{delay}.png",dpi=180)
        plt.close(fig)
    print("Audited",len(d),"decisions;",int(s.exact_budget.sum()),"/",len(s),"origin-policy budgets filled.")
    print(agg[agg.delay==1].to_string(index=False))


if __name__=="__main__":
    main()
