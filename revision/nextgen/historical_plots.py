"""Generate descriptive failure diagnostics from audited historical CSVs only."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def plot(source, out):
    out.mkdir(parents=True,exist_ok=False)
    methods=['Periodic','OnlineSGD','Adaptive','GuardedHybrid']
    domains=['BikeSharing','Electricity','Occupancy','Weather']
    for filename,column,order,title in [
        ('age.csv','age_bin',['entry-censored','0','1-4','5-16','17-64','65+'],'Blocks since last accepted update'),
        ('class_support.csv','support_bin',['0','1-8','9-24','25-31','32'],'Retrospective positive labels per block')]:
        d=pd.read_csv(source/filename)
        fig,axes=plt.subplots(2,2,figsize=(11,7),sharey=True)
        for domain,ax in zip(domains,axes.flat):
            q=d[(d.domain==domain)&(d.delay==1)]
            values=q.pivot(index=column,columns='method',values='mean_errors').reindex(index=order,columns=methods)
            values.plot.bar(ax=ax,width=.8,legend=False)
            ax.set_title(domain);ax.set_ylabel('Mean mistakes / 32 records');ax.set_xlabel(title);ax.tick_params(axis='x',rotation=25)
        handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4)
        fig.suptitle('Observed strata, 12.5% opportunities, delay 1 (not causal)',y=.94)
        fig.tight_layout(rect=[0,0,1,.90]);fig.savefig(out/(column+'.png'),dpi=180);plt.close(fig)
    d=pd.read_csv(source/'choice.csv')
    q=d.groupby(['domain','delay','method'])[['blocks','errors']].sum().reset_index();q['error_rate']=q.errors/(32*q.blocks)
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for domain,ax in zip(domains,axes.flat):
        p=q[q.domain==domain].pivot(index='delay',columns='method',values='error_rate').reindex(columns=methods)
        p.plot(marker='o',ax=ax,legend=False);ax.set_title(domain);ax.set_xlabel('Feedback delay (blocks)');ax.set_ylabel('Mistake rate');ax.set_xticks([1,2,4])
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4)
    fig.suptitle('Historical delay sensitivity, 12.5% opportunities',y=.94)
    fig.tight_layout(rect=[0,0,1,.90]);fig.savefig(out/'delay.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();plot(a.source,a.output)
