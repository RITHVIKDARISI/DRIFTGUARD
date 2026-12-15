"""Protocol 9b4aaa60: causal scheduled curvature discounting evaluation."""
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm,matplotlib
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
OUT=Path(__file__).resolve().parent
FAMILIES=['stationary','abrupt','gradual','recurring','covariate-shift']
METHODS=['Frozen','SGD','NormalizedSGD','Adam','BlockNewton','EWMA05','EWMA09','AdaptiveCurvature']
CURV=METHODS[4:];RATES=[.02,.1,.5,1.]

def series(s,log=False):
    s=np.asarray(pd.Series(s).dropna(),float);d=np.diff(np.log(s) if log else s)
    return np.column_stack([d[6-j:len(d)-j] for j in range(1,7)]),(d[6:]>0).astype(int)

def datasets():
    yield 'Sunspots','real',8,*series(sm.datasets.sunspots.load_pandas().data.SUNACTIVITY)
    yield 'GDP','real',8,*series(sm.datasets.macrodata.load_pandas().data.realgdp,True)
    p=Path(matplotlib.get_data_path())/'sample_data/Stocks.csv'
    yield 'SP500','real',8,*series(pd.read_csv(p,comment='#')['^GSPC'],True)
    for fi,f in enumerate(FAMILIES):
        for seed in range(8):
            rng=np.random.default_rng(3100+100*fi+seed);n=8192;z=rng.normal(size=(n,12));x=z.copy()
            for j in range(1,12):x[:,j]=.8*x[:,j-1]+.6*z[:,j]
            t=np.arange(n)/n;angle={'stationary':np.zeros(n),'abrupt':np.pi*(t>=.6),'gradual':np.pi*t,'recurring':np.pi*(np.floor(4*t)%2),'covariate-shift':np.zeros(n)}[f]
            if f=='covariate-shift':x[:,:6]*=np.where(t<.6,.4,2.5)[:,None]
            w=2.5*np.array([1,-1,1,-1,1,-1])/np.sqrt(6);p=expit(np.cos(angle)*(x[:,:6]@w)+np.sin(angle)*(x[:,6:]@w));y=(rng.random(n)<p).astype(int)
            yield f'{f}-{seed}',f,32,x,y

def replay(x,y,b0,blocks,W,delay,method,eta):
    b=b0.copy();m=np.zeros_like(b);v=m.copy();prev=m.copy();I=np.eye(len(b));A=.25*I;k=int(.25*len(blocks));slots=set(np.floor((np.arange(k)+.5)*len(blocks)/k).astype(int)) if k else set();calls=hess=0;err=[];loss=[];pred=[];tick=time.process_time_ns()
    for i,t in enumerate(blocks):
        if i in slots and method!='Frozen':
            j=t-1-delay;xx=x[j*W:(j+1)*W];yy=y[j*W:(j+1)*W];p=expit(xx@b);g=xx.T@(p-yy)/W;calls+=1
            if method=='SGD':u=g
            elif method=='NormalizedSGD':u=g/(np.linalg.norm(g)+.1)
            elif method=='Adam':
                m=.9*m+.1*g;v=.999*v+.001*g*g;u=(m/(1-.9**calls))/(np.sqrt(v/(1-.999**calls))+1e-8)
            elif method in CURV:
                H=(xx.T*(p*(1-p)))@xx/W;hess+=1
                if method=='BlockNewton':A=H
                else:
                    rho=.5 if method=='EWMA05' else .9
                    if method=='AdaptiveCurvature' and calls>1:rho=.9-.8*max(0.,float(np.clip(g@prev/(np.linalg.norm(g)*np.linalg.norm(prev)+1e-12),-1,1)))
                    A=rho*A+(1-rho)*H
                u=np.linalg.solve(A+.05*I,g);u*=min(1.,3/(np.linalg.norm(u)+1e-12));prev=g.copy()
            b-=eta*u
        xx=x[t*W:(t+1)*W];yy=y[t*W:(t+1)*W];z=xx@b;p=(z>=0).astype(int);err.append(int((p!=yy).sum()));loss.append(float(np.mean(np.logaddexp(0,z)-yy*z)));pred.append(p)
    assert calls==(0 if method=='Frozen' else k);assert hess==(calls if method in CURV else 0)
    return dict(errors=sum(err),logloss=float(np.mean(loss)),gradient_calls=calls,training_rows=calls*W,hessians=hess,solves=hess,cpu_ms=(time.process_time_ns()-tick)/1e6,pred=np.array(pred))

def main():
    rows=[];prov=[];checks=0
    for name,f,W,raw,y in datasets():
        n=len(y)//W;a=int(.3*n);b=int(.6*n);raw=raw[:n*W];y=y[:n*W];x=StandardScaler().fit(raw[:a*W]).transform(raw);model=LogisticRegression(max_iter=1000).fit(x[:a*W],y[:a*W]);x=np.c_[x,np.ones(len(x))];b0=np.r_[model.coef_[0],model.intercept_[0]];prov.append(dict(dataset=name,family=f,rows=len(y),sha256=hashlib.sha256(raw.tobytes()+y.tobytes()).hexdigest()))
        for delay in (1,2,4):
            val=np.arange(a+delay+1,b);test=np.arange(b+delay+1,n)
            for method in METHODS:
                best=min((replay(x,y,b0,val,W,delay,method,eta)['logloss'],eta) for eta in ([0.] if method=='Frozen' else RATES));r=replay(x,y,b0,test,W,delay,method,best[1]);p=r.pop('pred')
                for i in (0,len(test)//2,len(test)-1):
                    yy=y.copy();yy[(test[i]-delay)*W:]=1-yy[(test[i]-delay)*W:];q=replay(x,yy,b0,test,W,delay,method,best[1]);assert np.array_equal(q['pred'][i],p[i]);checks+=1
                rows.append(dict(dataset=name,family=f,delay=delay,method=method,eta=best[1],validation_logloss=best[0],test_blocks=len(test),block_size=W,**r))
        print(name,flush=True)
    d=pd.DataFrame(rows);p=d[d.delay==1];syn=p[p.family!='real'].groupby('method').logloss.mean();real=p[p.family=='real'].pivot(index='dataset',columns='method',values='logloss');realpass=int((real.AdaptiveCurvature<=real[['EWMA05','EWMA09']].min(axis=1)).sum());primary=bool((syn.AdaptiveCurvature<syn.drop(['AdaptiveCurvature','Frozen'])).all() and realpass>=2);paired=p[p.family!='real'].pivot(index=['family','dataset'],columns='method',values='logloss');delta=paired.drop(columns='AdaptiveCurvature').rsub(paired.AdaptiveCurvature,axis=0);family=delta.groupby('family').agg(['mean','std','count']);family.to_csv(OUT/'curvature_paired.csv');d.to_csv(OUT/'curvature_results.csv',index=False)
    s=dict(primary_success=primary,real_no_worse_than_fixed_count=realpass,configurations=len(d),causality_checks=checks,synthetic_mean_logloss=syn.to_dict(),real_logloss=real.to_dict(),provenance=prov,gradient_calls=int(d.gradient_calls.sum()),training_rows=int(d.training_rows.sum()),hessians=int(d.hessians.sum()),solves=int(d.solves.sum()));(OUT/'curvature_summary.json').write_text(json.dumps(s,indent=2));print(syn.to_string(),real.to_string(),json.dumps({k:v for k,v in s.items() if k not in ['provenance','real_logloss','synthetic_mean_logloss']}),sep='\n')
if __name__=='__main__':main()
