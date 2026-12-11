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



def paper_tables(agg):
    """Report every primary policy; never select only winning cases."""
    main=agg[(agg.delay==1)&(agg.budget_fraction==.125)].copy()
    main=main[~((main.domain=="Electricity")&(main["mode"]=="lag1_all"))]
    lines=[r"\begin{tabular}{llrrr}",r"\hline",
           r"Stream & Policy & Errors & Fits / cap & F1 \\",r"\hline"]
    for _,r in main.iterrows():
        lines.append(f"{r.domain} & {r.policy.replace(chr(95),chr(92)+chr(95))} & {r.errors} & {r.fits}/{r.budget} & {r.pooled_f1:.3f} "+r"\\")
    lines += [r"\hline",r"\end{tabular}"]
    (OUT/"primary_retrain.tex").write_text("\n".join(lines)+"\n")
    f=pd.read_csv(OUT/"forecast.csv")
    f=f[(f.delay==1)&~((f.domain=="Electricity")&(f["mode"]=="lag1_all"))].copy()
    f["weighted"]=f.brier*f.n
    f=f.groupby(["domain","method"])[["weighted","n"]].sum().reset_index()
    f["brier"]=f.weighted/f.n
    p=f.pivot(index="domain",columns="method",values="brier")
    methods=["Prior","DelayedF1","NoEDS","Full","Adaptive"]
    lines=[r"\begin{tabular}{lrrrrr}",r"\hline",
           "Stream & "+" & ".join(methods)+r" \\",r"\hline"]
    for domain,r in p.iterrows():
        lines.append(domain+" & "+" & ".join(f"{r[m]:.3f}" for m in methods)+r" \\")
    lines += [r"\hline",r"\end{tabular}"]
    (OUT/"primary_forecast.tex").write_text("\n".join(lines)+"\n")
    a=main.pivot(index="domain",columns="policy",values="errors")
    b=main.pivot(index="domain",columns="policy",values="all_origins_exact")
    messages=[]
    for method in ("Adaptive","Benefit","Portfolio","RCCDA_cap"):
        matched=[d for d in a.index if b.loc[d,method] and b.loc[d,"Periodic"]]
        wins=sum(a.loc[d,method]<a.loc[d,"Periodic"] for d in matched)
        losses=sum(a.loc[d,method]>a.loc[d,"Periodic"] for d in matched)
        label = method.replace("_", "-")
        messages.append(f"{label} made fewer mistakes than Periodic on {wins} of {len(matched)} streams with all origin budgets filled, and more on {losses}; {len(a)-len(matched)} streams did not meet exact matching.")
    text=("At the primary 12.5 percent cap, "+" ".join(messages)+
          " These descriptive comparisons do not establish superiority on unseen streams. The paired ledger and feasibility flags accompany the results.")
    (OUT/"primary_interpretation.tex").write_text(text+"\n")

def main():
    d = pd.read_csv(OUT/"decisions.csv")
    d[["domain","mode","delay","fold","budget_fraction","policy","selected_policy"]].drop_duplicates().to_csv(OUT/"policy_selection.csv",index=False)
    s = pd.read_csv(OUT/"retrain.csv")
    assert not d.duplicated(KEYS+["fold","policy","target_block"]).any()
    assert (s.fits<=s.budget).all()
    agg = s.groupby(KEYS+["policy"]).agg(blocks=("blocks","sum"),
        errors=("errors","sum"),fits=("fits","sum"),budget=("budget","sum"),
        tp=("tp","sum"),fp=("fp","sum"),fn=("fn","sum"),
        fit_cpu_ms=("fit_cpu_ms","sum"),rescue_rows=("rescue_rows","sum"),
        offline_benefit_ms=("offline_benefit_ms","sum"),all_origins_exact=("exact_budget","all")).reset_index()
    agg["pooled_f1"] = 2*agg.tp/np.maximum(1,2*agg.tp+agg.fp+agg.fn)
    agg.to_csv(OUT/"aggregate.csv",index=False)
    paper_tables(agg)
    comparisons=[]
    for key, g in d.groupby(KEYS):
        if key[-1] in (0.,1.):
            continue
        p=g.pivot(index=["fold","target_block"],columns="policy",values="errors")
        assert not p.isna().any().any()
        for method in ("Random","DelayedF1","LiveDelayed","Full","Adaptive","Benefit","Portfolio","RCCDA_cap"):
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
