"""E06/E07/E08 one-factor development sweep. Existing exposed E04 seeds only."""
import argparse,json
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
import pandas as pd
import controlled_drift as cd
from replay_v2 import Config,replay,fit_heads,MASKS
BASES=('frozen','periodic','sgd','random','loss','ddm','cusum')
ABLATIONS=('point','lcb','fallback','no_cost','no_fallback','fixed_margin','live','frozen_state','no_explanation','no_history')
MASK={'live':'live','frozen_state':'frozen','no_explanation':'no_explanation','no_history':'no_history'}
NOM=Config(anytime=True)
GRID={'nominal':{},'delay2':{'delay':2},'delay4':{'delay':4},'variable':{'delay':4,'variable':True},'missing10':{'missing':.1},'missing30':{'missing':.3},'missing50':{'missing':.5},'noise10':{'noise':.1},'imbalance60':{'imbalance':.6},'block16':{'block':16},'block64':{'block':64},'horizon1':{'horizon':1},'horizon8':{'horizon':8},'tight_budget':{'fraction':.025},'known_cap':{'anytime':False},'nonlinear':{'nonlinear':True},'cost_high':{'lam':.01},'cost_zero':{'lam':0.}}

def data(reg,seed):
    (x,y),_=cd.generate(reg,seed);return x[:,:-1],y

def cases(offsets):return [(reg,10000+j*1000+i) for j,reg in enumerate(cd.MECHANISMS) for i in offsets]

def train_heads(c):
    tr=[];ca=[]
    for split,offsets in [(tr,[0,1]),(ca,[10])]:
        for reg,seed in cases(offsets):
            x,y=data(reg,seed)
            for base in ('frozen','sgd','periodic','random'):
                split.extend(replay(x,y,c,'frozen',seed,collect=True,base=base)[2])
    return {k:fit_heads(tr,ca,k) for k in MASKS},len(tr),len(ca)

def run(out):
    out.mkdir(parents=True,exist_ok=False);(out/'config.json').write_text(json.dumps({'scope':'development only','nominal':asdict(NOM),'grid':GRID,'train_seed_offsets':[0,1],'calibration':[10],'validation':[15,16],'evaluation':[20,21],'stress_note':'fixed nominal heads for transfer, nonlinear heads separately fitted; within-condition caps only'},indent=2)+'\n')
    heads,tr,ca=train_heads(NOM);nh,ntr,nca=train_heads(replace(NOM,nonlinear=True));print('heads',tr,ca,ntr,nca,flush=True)
    rows=[]
    # Select reference before inspecting evaluation, separate learner family.
    selected={};valid=[]
    for family,c,h in [('linear',NOM,heads),('nonlinear',replace(NOM,nonlinear=True),nh)]:
        for reg,seed in cases([15,16]):
            x,y=data(reg,seed)
            for mode in BASES:
                r,_,_=replay(x,y,c,mode,seed);r.update(family=family,mechanism=reg,seed=seed);valid.append(r)
        v=pd.DataFrame([r for r in valid if r['family']==family]);s=v.groupby('mode').errors.mean();selected[family]=min(s.index,key=lambda k:(s[k],k))
    pd.DataFrame(valid).to_csv(out/'validation.csv',index=False);print('selected',selected,flush=True)
    for name,changes in GRID.items():
        c=replace(NOM,**changes);family='nonlinear' if c.nonlinear else 'linear';h=nh if c.nonlinear else heads;base=selected[family];modes=list(dict.fromkeys([base,'point','fallback']+(list(ABLATIONS)+list(BASES) if name=='nominal' else [])))
        for reg,seed in cases([20,21]):
            x,y=data(reg,seed)
            for mode in modes:
                r,_,_=replay(x,y,c,mode,seed,h[MASK.get(mode,'combined')],base=base);r.update(condition=name,family=family,mechanism=reg,seed=seed,reference=base);rows.append(r)
        print(name,len(rows),flush=True)
    r=pd.DataFrame(rows);r.to_csv(out/'evaluation.csv',index=False);assert (r.charged<=r.capacity).all();assert (r.groupby(['condition','mechanism','seed']).records.nunique()==1).all();assert (r.groupby(['condition','mechanism','seed']).scored_arrived.nunique()==1).all();assert (r.groupby(['condition','mechanism','seed']).capacity.nunique()==1).all()
    p=[]
    for key,q in r.groupby(['condition','mechanism','seed']):
        b=q[q['mode']==q.reference.iloc[0]].iloc[0]
        for a in q.itertuples():p.append(dict(condition=key[0],mechanism=key[1],seed=key[2],mode=a.mode,reference=b['mode'],errors=a.errors,baseline_errors=b.errors,relative_reduction=(b.errors-a.errors)/max(1,b.errors),charged=a.charged,baseline_charged=b.charged,capacity=a.capacity))
    p=pd.DataFrame(p);p.to_csv(out/'paired.csv',index=False);s=p.groupby(['condition','mode']).relative_reduction.agg(['mean','min','count']).reset_index();s.to_csv(out/'aggregate.csv',index=False)
    summary={'scope':'exposed synthetic development seeds, fixed nominal heads for stress transfer; one-factor sweep; quadratic model, not official tree comparator','validation_trajectories':len(valid),'evaluation_trajectories':len(r),'conditions':len(GRID),'paired_seed_cases':int(r.groupby(['condition','mechanism','seed']).ngroups),'reference':selected,'training_rows':tr,'calibration_rows':ca,'nonlinear_training_rows':ntr,'nonlinear_calibration_rows':nca,'cap_violations':0,'nominal':s[s.condition=='nominal'].to_dict('records'),'stress':s[s['mode'].isin(['point','fallback'])].to_dict('records')};(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run(p.parse_args().out)
