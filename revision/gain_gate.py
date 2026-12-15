"""Prospective protocol fe41ee85: gain gating with a fixed curvature discount."""
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,statsmodels,plotnine
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from curvature import FAMILIES,series
OUT=Path(__file__).resolve().parent
METHODS=['Frozen','SGD','NormalizedSGD','Adam','BlockNewton','EWMA05','EWMA09','GainSGD','GainAdam','GainNewton']
CURV=['BlockNewton','EWMA05','EWMA09','GainNewton'];RATES=[.02,.1,.5,1.]
def datasets():
    p=Path(statsmodels.__file__).parent/'tsa/stl/tests/results/mstl_elec_vic.csv';d=pd.read_csv(p,parse_dates=['ds']);assert d.ds.is_monotonic_increasing and d.ds.is_unique
    y=d.y.to_numpy()[48:]; t=d.ds.iloc[48:];x=np.column_stack([d.y.shift(j).iloc[48:] for j in [1,2,3,24,48]]+[np.sin(t.dt.hour*2*np.pi/24),np.cos(t.dt.hour*2*np.pi/24),np.sin(t.dt.dayofweek*2*np.pi/7),np.cos(t.dt.dayofweek*2*np.pi/7)]);n=len(y)//16;cut=int(.3*n)*16;thr=float(np.median(y[:cut]));yield 'Victoria2012','real',16,x,(y>thr).astype(int),{'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'threshold':thr}
    p=Path(plotnine.__file__).parent/'data/economics_long.csv';d=pd.read_csv(p).query("variable=='unemploy'").sort_values('date');x,y=series(d.value);yield 'Unemployment','real',16,x,y,{'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    for fi,f in enumerate(FAMILIES):
        for seed in range(8):
            rng=np.random.default_rng(7100+100*fi+seed);n=8192;z=rng.normal(size=(n,12));x=z.copy()
            for j in range(1,12):x[:,j]=.8*x[:,j-1]+.6*z[:,j]
            t=np.arange(n)/n;angle={'stationary':np.zeros(n),'abrupt':np.pi*(t>=.6),'gradual':np.pi*t,'recurring':np.pi*(np.floor(4*t)%2),'covariate-shift':np.zeros(n)}[f]
            if f=='covariate-shift':x[:,:6]*=np.where(t<.6,.4,2.5)[:,None]
            w=2.5*np.array([1,-1,1,-1,1,-1])/np.sqrt(6);p=expit(np.cos(angle)*(x[:,:6]@w)+np.sin(angle)*(x[:,6:]@w));y=(rng.random(n)<p).astype(int)
            yield f'{f}-{seed}',f,32,x,y,{}
def replay(x,y,b0,blocks,W,delay,method,eta,mu,sd):
    b=b0.copy();m=np.zeros_like(b);v=m.copy();I=np.eye(len(b));A=.25*I;k=int(.25*len(blocks));slots=set(np.floor((np.arange(k)+.5)*len(blocks)/k).astype(int)) if k else set();calls=hess=monitor=boosted=0;zema=0.;err=[];loss=[];pred=[];tick=time.process_time_ns()
    for i,t in enumerate(blocks):
        if i in slots and method!='Frozen':
            j=t-1-delay;xx=x[j*W:(j+1)*W];yy=y[j*W:(j+1)*W];logit=xx@b;p=expit(logit);g=xx.T@(p-yy)/W;calls+=1;gain=eta
            if method.startswith('Gain'):
                l=float(np.mean(np.logaddexp(0,logit)-yy*logit));zema=.5*zema+.5*(l-mu)/sd;gain=eta+(1-eta)*np.clip((zema-1)/2,0,1);monitor+=1;boosted+=int(gain>eta+1e-12)
            if method in ('SGD','GainSGD'):u=g
            elif method=='NormalizedSGD':u=g/(np.linalg.norm(g)+.1)
            elif method in ('Adam','GainAdam'):
                m=.9*m+.1*g;v=.999*v+.001*g*g;u=(m/(1-.9**calls))/(np.sqrt(v/(1-.999**calls))+1e-8)
            elif method in CURV:
                H=(xx.T*(p*(1-p)))@xx/W;hess+=1
                if method=='BlockNewton':A=H
                else:
                    rho=.9 if method=='EWMA09' else .5;A=rho*A+(1-rho)*H
                u=np.linalg.solve(A+.05*I,g);u*=min(1.,3/(np.linalg.norm(u)+1e-12))
            b-=gain*u
        xx=x[t*W:(t+1)*W];yy=y[t*W:(t+1)*W];z=xx@b;p=expit(z);err.append(int(((p>=.5)!=yy).sum()));loss.append(float(np.mean(np.logaddexp(0,z)-yy*z)));pred.append(p)
    assert calls==(0 if method=='Frozen' else k);assert hess==(calls if method in CURV else 0);assert monitor==(calls if method.startswith('Gain') else 0)
    return dict(errors=sum(err),logloss=float(np.mean(loss)),gradient_calls=calls,training_rows=calls*W,hessians=hess,solves=hess,monitor_calls=monitor,boosted_updates=boosted,cpu_ms=(time.process_time_ns()-tick)/1e6,pred=np.array(pred))
def main():
    rows=[];prov=[];checks=0
    for name,f,W,raw,y,meta in datasets():
        n=len(y)//W;a=int(.3*n);b=int(.6*n);c=(a+b)//2;raw=raw[:n*W];y=y[:n*W];x=StandardScaler().fit(raw[:a*W]).transform(raw);model=LogisticRegression(max_iter=1000).fit(x[:a*W],y[:a*W]);x=np.c_[x,np.ones(len(x))];b0=np.r_[model.coef_[0],model.intercept_[0]]
        tick=time.process_time_ns();z=x[a*W:c*W]@b0;cl=(np.logaddexp(0,z)-y[a*W:c*W]*z).reshape(-1,W).mean(axis=1);mu=float(cl.mean());sd=max(.02,float(cl.std(ddof=1)));cal_ms=(time.process_time_ns()-tick)/1e6;prov.append(dict(dataset=name,family=f,rows=len(y),sha256=hashlib.sha256(raw.tobytes()+y.tobytes()).hexdigest(),calibration_blocks=len(cl),mu=mu,sd=sd,**meta))
        for delay in (1,2,4):
            val=np.arange(c+delay+1,b);test=np.arange(b+delay+1,n)
            for method in METHODS:
                best=min((replay(x,y,b0,val,W,delay,method,eta,mu,sd)['logloss'],eta) for eta in ([0.] if method=='Frozen' else RATES));r=replay(x,y,b0,test,W,delay,method,best[1],mu,sd);p=r.pop('pred')
                for i in (0,len(test)//2,len(test)-1):
                    yy=y.copy();yy[(test[i]-delay)*W:]=1-yy[(test[i]-delay)*W:];q=replay(x,yy,b0,test,W,delay,method,best[1],mu,sd);assert np.array_equal(q['pred'][i],p[i]);checks+=1
                rows.append(dict(dataset=name,family=f,delay=delay,method=method,eta=best[1],validation_logloss=best[0],test_blocks=len(test),block_size=W,calibration_ms=cal_ms if method.startswith('Gain') else 0.,**r))
        print(name,flush=True)
    d=pd.DataFrame(rows);p=d[d.delay==1];syn=p[p.family!='real'].groupby('method').logloss.mean();real=p[p.family=='real'].pivot(index='dataset',columns='method',values='logloss');paired=p[p.family!='real'].pivot(index=['family','dataset'],columns='method',values='logloss');delta=paired.drop(columns='GainNewton').rsub(paired.GainNewton,axis=0);stationary=float(delta.loc['stationary','EWMA05'].mean());primary=bool((syn.GainNewton<syn.drop(['GainNewton','Frozen'])).all() and stationary<=.005);rng=np.random.default_rng(20261215);boot={}
    for m in delta.columns:
        a=np.vstack([delta.loc[f,m].to_numpy() for f in FAMILIES]);ind=rng.integers(0,8,size=(5000,5,8));draw=a[np.arange(5)[None,:,None],ind].mean(axis=(1,2));boot[m]=dict(mean=float(a.mean()),lo=float(np.quantile(draw,.025)),hi=float(np.quantile(draw,.975)))
    delta.groupby('family').agg(['mean','std','count']).to_csv(OUT/'gain_paired.csv');d.to_csv(OUT/'gain_results.csv',index=False);s=dict(primary_success=primary,stationary_delta_vs_EWMA05=stationary,configurations=len(d),causality_checks=checks,synthetic_mean_logloss=syn.to_dict(),real_logloss=real.to_dict(),bootstrap=boot,provenance=prov,gradient_calls=int(d.gradient_calls.sum()),training_rows=int(d.training_rows.sum()),hessians=int(d.hessians.sum()),solves=int(d.solves.sum()),monitor_calls=int(d.monitor_calls.sum()));(OUT/'gain_summary.json').write_text(json.dumps(s,indent=2));print(syn.to_string(),real.to_string(),json.dumps({k:v for k,v in s.items() if k not in ['provenance','real_logloss','synthetic_mean_logloss']},indent=2),sep='\n')
if __name__=='__main__':main()
