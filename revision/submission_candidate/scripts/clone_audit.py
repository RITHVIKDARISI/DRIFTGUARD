"""Local reachable-state HAT clone microbenchmark; no live policy timing claim."""
import argparse,copy,pickle,random,time,json
from pathlib import Path
import numpy as np,pandas as pd
from river import tree
from state_selector_audit import data

def run(inputs,archive,datasets,out):
    out.mkdir(parents=True,exist_ok=False);rng=random.Random(2026);rows=[];d=data(inputs,archive,datasets)
    for name,(x,y) in d.items():
        n=min(len(y),1024);x=np.asarray(x[:n],float);y=y[:n];mu=x[:128].mean(0);sd=x[:128].std(0);x=np.clip((x-mu)/np.where(sd>0,sd,1),-8,8);xs=[dict(enumerate(v)) for v in x]
        h=tree.HoeffdingAdaptiveTreeClassifier(grace_period=32,max_depth=8,seed=11);last=0
        for end in (128,256,512,768):
            if end+64>n:continue
            for i in range(last,end):h.learn_one(xs[i],int(y[i]))
            last=end;probe=xs[end:end+32];expected=[h.predict_proba_one(q) for q in probe]
            for rep in range(5):
                methods=['deepcopy','pickle'];rng.shuffle(methods);clones={};times={}
                for method in methods:
                    t=time.process_time_ns();c=copy.deepcopy(h) if method=='deepcopy' else pickle.loads(pickle.dumps(h,protocol=pickle.HIGHEST_PROTOCOL));times[method]=time.process_time_ns()-t;clones[method]=c
                    assert [c.predict_proba_one(q) for q in probe]==expected
                for i in range(end,end+32):
                    for c in clones.values():c.learn_one(xs[i],int(y[i]))
                assert [clones['deepcopy'].predict_proba_one(q) for q in xs[end+32:end+64]]==[clones['pickle'].predict_proba_one(q) for q in xs[end+32:end+64]]
                assert [h.predict_proba_one(q) for q in probe]==expected
                rows.append(dict(domain=name,training_records=end,repeat=rep,deepcopy_ns=times['deepcopy'],pickle_ns=times['pickle'],pickle_bytes=len(pickle.dumps(h,protocol=pickle.HIGHEST_PROTOCOL))))
    df=pd.DataFrame(rows);df.to_csv(out/'clones.csv',index=False);m=df.groupby(['domain','training_records'])[['deepcopy_ns','pickle_ns']].median();ratio=m.pickle_ns/m.deepcopy_ns;summary=dict(scope='local clone microbenchmark; trusted internally generated objects only; not a complete model state proof or integrated policy benchmark',paired_trials=len(df),state_conditions=len(m),prediction_equivalence_checks=len(df)*3,median_condition_ratio=float(ratio.median()),ratio_min=float(ratio.min()),ratio_max=float(ratio.max()),conditions_pickle_faster=int((ratio<1).sum()));(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ['inputs','archive','datasets','out']];a=p.parse_args();run(**vars(a))
