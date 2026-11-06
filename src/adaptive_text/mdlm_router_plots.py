"""Render the greedy router study from saved aggregates only."""
import os
from pathlib import Path
import tempfile

import numpy as np


def plot(report,output):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    data=report['cohorts'].get('new',report['cohorts']['combined'])
    aliases=report['aliases']
    def save(fig,name):
        fig.tight_layout();fig.savefig(output/(name+'.png'),dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for grid in ['k128','k256']:
        points=data['models'][aliases[grid]['selected']]['frontier']
        x=[p['mean_nfe'] for p in points]
        ax.plot(x,[100*p['accuracy'] for p in points],'.-',label='Selected '+grid)
        ax.fill_between(x,[100*p['accuracy_ci'][0] for p in points],
                        [100*p['accuracy_ci'][1] for p in points],alpha=.12)
        oracle=data['oracle'][grid]
        ax.plot([p['mean_nfe'] for p in oracle],[100*p['accuracy'] for p in oracle],'--',label='Oracle '+grid)
    baseline=data['independent']
    ax.plot([p['mean_nfe'] for p in baseline],[100*p['accuracy'] for p in baseline],color='black',label='Common independent')
    ax.set(xlabel='Actual total mean NFE',ylabel='Accuracy (%)',title=f"New-question cohort,N={data['questions']}")
    ax.legend(fontsize=8);save(fig,'frontier')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for grid in ['k128','k256']:
        points=data['models'][aliases[grid]['selected']]['frontier'];x=[p['mean_nfe'] for p in points]
        ax.plot(x,[p['gain_pp'] for p in points],label=grid)
        ax.fill_between(x,[p['gain_ci_pp'][0] for p in points],[p['gain_ci_pp'][1] for p in points],alpha=.2)
    ax.axhline(0,color='gray',linewidth=.8)
    ax.set(xlabel='Actual total mean NFE',ylabel='Gain vs matched common independent (pp)');ax.legend()
    save(fig,'gain')
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for ax,grid in zip(axes,['k128','k256']):
        rows=report['selection']['candidates'][grid]
        for group in sorted({r['group'] for r in rows}):
            part=sorted([r for r in rows if r['group']==group],key=lambda r:r['epoch'])
            ax.plot([r['epoch'] for r in part],[r['legacy_gain_pp'] for r in part],'.-',label=group)
        ax.set(xlabel='Epoch',ylabel='Legacy selection gain (pp)',xscale='log',title=grid)
        ax.legend(fontsize=5,ncol=2)
    save(fig,'selection_curves')
    fig,ax=plt.subplots(figsize=(10,7));labels=[];points=[]
    for grid in ['k128','k256']:
        for family,uid in aliases[grid].items():
            if family in ['selected','linear','mlp']:continue
            labels.append(grid+'/'+family);points.append(data['models'][uid])
    values=np.array([p['mean_gain_pp'] for p in points]);ci=np.array([p['gain_ci_pp'] for p in points])
    ax.hlines(np.arange(len(points)),ci[:,0],ci[:,1]);ax.plot(values,np.arange(len(points)),'o')
    ax.set(yticks=np.arange(len(points)),yticklabels=labels,xlabel='Mean gain over primary caps (pp)')
    ax.invert_yaxis();ax.axvline(0,color='gray',linewidth=.8);save(fig,'head_comparison')
    inverse=data['compute_for_accuracy']
    fig,ax=plt.subplots(figsize=(8,4.5));x=[100*p['accuracy'] for p in inverse]
    for field,label in [('independent_nfe','Common independent'),('k128_nfe','Selected k128'),('k256_nfe','Selected k256')]:
        ax.plot(x,[p[field] for p in inverse],label=label)
    ax.set(xlabel='Accuracy (%)',ylabel='Minimum mean NFE',title='Descriptive envelope,point estimates');ax.legend()
    save(fig,'compute_for_accuracy')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for grid in ['k128','k256']:ax.plot(x,[100*p[grid+'_savings'] for p in inverse],label=grid)
    ax.set(xlabel='Accuracy (%)',ylabel='NFE savings (%)',title='Descriptive savings,not measured latency');ax.legend()
    save(fig,'compute_savings')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,grid in zip(axes,['k128','k256']):
        points=data['models'][aliases[grid]['selected']]['frontier']
        actual_k=[32,64,128] if grid=='k128' else [32,64,128,256]
        for j,k in enumerate(actual_k):
            ax.plot([p['mean_nfe'] for p in points],[p['fractions'][j] for p in points],label=f'K={k}')
        ax.set(xlabel='Actual total mean NFE',ylabel='Allocation fraction',title=grid);ax.legend()
    save(fig,'allocations')
    fig,ax=plt.subplots(figsize=(7,4.5))
    for grid in ['k128','k256']:
        points=data['models'][aliases[grid]['selected']]['frontier']
        ax.plot([p['budget_cap'] for p in points],[p['mean_nfe'] for p in points],label=grid)
    b=report['budgets'];ax.plot(b,b,'--',color='gray',label='Nominal cap')
    ax.set(xlabel='Calibration cap',ylabel='Actual dev total NFE',title='Calibration transfer');ax.legend()
    save(fig,'budget_transfer')
