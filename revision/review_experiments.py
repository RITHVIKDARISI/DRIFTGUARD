"""Additional held-out experiments requested in the complete reviewer report."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from evaluate import (DOMAINS, SEEDS, OUT, W, dataset, block_f1, estim, measure, metrics,
                      outcomes, supervised)
from driftguard.benchmark.streaming_baselines import RealDDMDetector, RealPageHinkleyDetector

def frame(v, perf, ref, delta, horizon):
    times = np.arange(2,len(perf)-horizon)
    features = np.column_stack([v[times],v[times-1],v[times-2],perf[times-1]])
    return features,(ref-perf[times+horizon]>delta).astype(int)

def money(event, action, direct, loss, residual):
    return np.mean(direct*action + event*loss*np.where(action,residual,1))

def per_block_alerts(detector, errors):
    alarms = []
    # Row i is a decision at block i+2; only block i+1 errors have arrived.
    for block in errors[1:-2]:
        fired = [detector.update(int(value)) for value in block]
        alarms.append(any(fired))
    return np.array(alarms)

def evaluate_run(domain,seed,records):
    raw = dataset(domain,seed)
    scale = StandardScaler().fit(raw[0][0])
    chunks = [(scale.transform(x),y) for x,y in raw]
    base = LogisticRegression(max_iter=1000).fit(*chunks[0])
    ref_x = chunks[0][0][:256]
    ref = block_f1(base.predict(chunks[1][0])[None,:],chunks[1][1][None,:])[0]
    measurements = [measure(base,ref_x,part) for part in chunks[2:]]
    fit,cal,test = [supervised(v,f,ref) for v,f in measurements]
    prefix = dict(domain=domain,seed=seed)
    def record(name,**values):
        records.setdefault(name,[]).append(dict(**prefix,**values))

    stage_inputs = {
        'Distribution': [0,1,2,3],
        'PlusUncertainty': list(range(5)),
        'PlusTemporal': [i for i in range(19) if i not in [5,11,17]],
        'PlusExplanation': list(range(19))
    }
    for stage,idx in stage_inputs.items():
        predictor = estim(fit[0][:,idx],fit[1])
        forecast = predictor(test[0][:,idx])
        record('stages',stage=stage,**metrics(test[1],forecast))
    forecast = predictor(test[0])
    validation = predictor(cal[0])
    fit_logits = logit(np.clip(validation,1e-8,1-1e-8))
    test_logits = logit(np.clip(forecast,1e-8,1-1e-8))
    def nll(log_temp):
        z = fit_logits/np.exp(log_temp)
        return np.mean(np.logaddexp(0,z)-cal[1]*z)
    temperature = np.exp(minimize_scalar(nll,bounds=(-4,4),method='bounded').x)
    iso = IsotonicRegression(out_of_bounds='clip').fit(validation,cal[1])
    for method,probs in [('Isotonic',iso.predict(forecast)),
                         ('Temperature',expit(test_logits/temperature))]:
        record('calibration',method=method,temperature=temperature if method=='Temperature' else None,
               **metrics(test[1],probs))

    for delta in [.04,.08,.12]:
        for horizon in [1,2,4]:
            rows = [frame(v,f,ref,delta,horizon) for v,f in measurements]
            train_x,train_y = rows[0]
            test_x,test_y = rows[-1]
            prob = estim(train_x,train_y)(test_x)
            record('sensitivity',delta=delta,horizon=horizon,n=len(test_y),
                   positives=int(test_y.sum()),prior_brier=np.mean((test_y-train_y.mean())**2),
                   **metrics(test_y,prob))
    thresholds = np.r_[np.linspace(0,1,41),-1]
    for direct in [.1,.3,.6]:
        for loss in [.5,1,2]:
            for residual in [.05,.3,.6]:
                losses = [money(cal[1],validation>t,direct,loss,residual) for t in thresholds]
                threshold = max(thresholds[np.isclose(losses,min(losses),rtol=0,atol=1e-12)])
                action = forecast>threshold
                record('tuned_cost',cost=direct,loss=loss,residual=residual,threshold=threshold,
                       mean=money(test[1],action,direct,loss,residual),
                       half_raw=money(test[1],forecast>.5,direct,loss,residual),
                       actions=int(action.sum()),n=len(test[1]))
    errors = [(base.predict(x)!=y).reshape(-1,W) for x,y in chunks[2:]]
    negative = cal[1]==0
    for name,build,grid in [
            ('DDM-error',lambda v:RealDDMDetector(out_control_level=v),[2,3,4,6]),
            ('PH-error',lambda v:RealPageHinkleyDetector(delta=.01,threshold=v),[5,15,30,60,120])]:
        options=[]
        for value in grid:
            det = build(value)
            per_block_alerts(det,errors[0])
            valid_alarm = per_block_alerts(det,errors[1])
            test_alarm = per_block_alerts(det,errors[2])
            options.append((abs(valid_alarm[negative].mean()-.05),value,test_alarm))
        _,choice,alarm = min(options,key=lambda a:(a[0],a[1]))
        record('feedback_alarms',model=name,param=choice,fp=int(sum(alarm&(test[1]==0))),
               neg=int(sum(test[1]==0)),**outcomes(alarm,test[3],test[1]))
    cut = np.quantile(validation[negative],.95,method='higher')
    alarm=forecast>cut
    record('feedback_alarms',model='Full',param=cut,fp=int(sum(alarm&(test[1]==0))),
           neg=int(sum(test[1]==0)),**outcomes(alarm,test[3],test[1]))

if __name__=='__main__':
    records={}
    for domain in DOMAINS+['Electricity','Weather']:
        for seed in (SEEDS if domain in DOMAINS else [0]):
            evaluate_run(domain,seed,records)
    for name,rows in records.items():
        pd.DataFrame(rows).to_csv(OUT/('review_'+name+'.csv'),index=False)
