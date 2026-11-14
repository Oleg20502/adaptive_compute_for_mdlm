"""CPU inspection of completed DUO T0.1; saved outputs and independent pools only.

PYTHONPATH=src python docs/analysis/analyze_duo_t01_oracle.py
"""
import argparse
from itertools import combinations
import os
from pathlib import Path
import tempfile

import numpy as np
from adaptive_text.io import atomic_json,file_hash,read_json
from adaptive_text.mdlm_stochastic_analysis import compare

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-report-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def crossfit(table,weights,caps):
    rewards=np.concatenate([table['est'],table['eval']],axis=2)
    if rewards.shape[2]!=256:raise ValueError('Crossfit expects four independent blocks of64')
    blocks=[rewards[:,:,a:a+64].mean(2) for a in range(0,256,64)]
    result={'note':'Exploratory rollout-block crossfit on the same 2048 questions and same256 draws per question/K. Hold out one block64; select on 1/2/3 other blocks. Fold estimates share data; they are averaged with the same paired question weights, not treated as independent replications. CIs conditional on selected policies.'}
    primary_draws={}
    for size in [64,128,192]:
        points=[];primary=[]
        for cap in caps:
            records=[];draws=[]
            for held in range(4):
                other=[i for i in range(4) if i!=held]
                for chosen in combinations(other,size//64):
                    estimate=np.mean([blocks[i] for i in chosen],axis=0)
                    p,_,_,d=compare(estimate,blocks[held],table['costs'],cap,weights)
                    records.append(p);draws.append(d)
            d=np.mean(draws,axis=0);primary.append(d)
            points.append({'budget_cap':cap,'gain_pp':float(100*np.mean([p['accuracy_gain'] for p in records])),
                'gain_ci_pp':(100*np.quantile(d,[.025,.975])).tolist(),
                'mean_nfe':float(np.mean([p['mean_nfe'] for p in records]))})
        primary_draws[size]=np.mean(primary,axis=0)
        result[str(size)]={'points':points,'primary_gain_pp':float(np.mean([p['gain_pp'] for p in points])),
            'primary_gain_ci_pp':(100*np.quantile(primary_draws[size],[.025,.975])).tolist()}
        print('crossfit',size,result[str(size)]['primary_gain_pp'],flush=True)
    result['difference_192_minus_128_ci_pp']=(100*np.quantile(primary_draws[192]-primary_draws[128],[.025,.975])).tolist()
    return result


def inspect(root,t1root,do_crossfit=True):
    root=Path(root);t1root=Path(t1root);oracle=root/'oracle'
    output=root/'inspection';output.mkdir(parents=True,exist_ok=True)
    for path in [oracle,t1root/'oracle']:
        if file_hash(path/'utility_table.npz')!=read_json(path/'utility_table.json')['sha256']:
            raise ValueError('Utility hash mismatch')
    lo=arrays(oracle/'utility_table.npz');hi=arrays(t1root/'oracle/utility_table.npz')
    np.testing.assert_array_equal(lo['ids'],hi['ids']);np.testing.assert_array_equal(lo['is_legacy'],hi['is_legacy'])
    assert lo['est'].shape==(2048,4,128) and lo['eval'].shape==(2048,4,128)
    np.testing.assert_array_equal(lo['costs'],[8,16,32,64])
    lb=read_json(oracle/'backend.json');hb=read_json(t1root/'oracle/backend.json')
    if lb['upstream_config']['sampler']['temperature']!=.1 or hb['upstream_config']['sampler']['temperature']!=1:
        raise ValueError('Unexpected temperature in loaded backend metadata')
    for key in ['checkpoint_sha256','tokenizer_sha256','attention_adapter','package_versions']:
        if lb[key]!=hb[key]:raise ValueError('Backend changed beyond temperature/grid: '+key)
    with np.load(oracle/'bootstrap_combined.npz') as z:
        np.testing.assert_array_equal(z['ids'],lo['ids']);weights=z['counts']/len(lo['ids'])
    report=read_json(oracle/'analysis.json');g=report['cohorts']['combined']['grids']['k64']
    result={'source_experiment_id':report['experiment_id'],'primary_budgets':report['primary_budgets'],
            'primary_gain_pp':g['primary_gain_pp'],'primary_gain_ci_pp':g['primary_gain_ci_pp'],
            'marginal':[],'common_grid_controls':{},'script_sha256':file_hash(__file__)}
    est=lo['est'].mean(2);truth=lo['eval'].mean(2)
    for a,b in [(0,1),(1,2),(2,3)]:
        result['marginal'].append({'K_low':float(lo['costs'][a]),'K_high':float(lo['costs'][b]),
            'mean_gain_pp':float(100*(truth[:,b]-truth[:,a]).mean()),
            'est_eval_correlation':float(np.corrcoef(est[:,b]-est[:,a],truth[:,b]-truth[:,a])[0,1])})
    sensitivity=[]
    for s in sorted({p['est_samples'] for p in g['sensitivity']}):
        points=[p for p in g['sensitivity'] if p['est_samples']==s]
        sensitivity.append({'est':s,'mean_gain_pp':float(100*np.mean([p['accuracy_gain'] for p in points]))})
    result['main_est_sensitivity']=sensitivity
    fig,axs=plt.subplots(2,2,figsize=(12,9))
    for label,points,color in [('Independent',g['independent'],'#666666'),('Finite-est oracle',g['frontier'],'#d47720')]:
        x=[p['mean_nfe'] for p in points]
        axs[0,0].plot(x,[100*p['accuracy'] for p in points],label=label,color=color)
        axs[0,0].fill_between(x,[100*p['accuracy_ci'][0] for p in points],[100*p['accuracy_ci'][1] for p in points],color=color,alpha=.12)
    axs[0,0].scatter([p['K'] for p in g['fixed']],[100*p['accuracy'] for p in g['fixed']],marker='x',color='black',label='Fixed K')
    axs[0,0].set(xlabel='Actual mean NFE',ylabel='Eval accuracy (%)');axs[0,0].legend()
    p=g['frontier'];x=[v['mean_nfe'] for v in p]
    axs[0,1].plot(x,[100*v['accuracy_gain'] for v in p],color='#d47720')
    axs[0,1].fill_between(x,[100*v['gain_ci'][0] for v in p],[100*v['gain_ci'][1] for v in p],alpha=.2,color='#d47720')
    axs[0,1].axhline(0,lw=.7,color='gray');axs[0,1].set(xlabel='Oracle actual mean NFE',ylabel='Matched-cost accuracy gain (pp)')
    inverse=g['compute_for_accuracy'];x=[100*p['accuracy'] for p in inverse]
    for key,label in [('independent_compute','Independent'),('oracle_compute','Oracle / fixed policy envelope')]:
        axs[1,0].plot(x,[p[key] for p in inverse],label=label)
    axs[1,0].set(xlabel='Accuracy (%)',ylabel='Minimum mean NFE (descriptive)');axs[1,0].legend(fontsize=8)
    for cap in report['primary_budgets']:
        points=[p for p in g['sensitivity'] if p['budget_cap']==cap]
        axs[1,1].plot([p['est_samples'] for p in points],[100*p['accuracy_gain'] for p in points],'.-',label=f'B={cap}')
    axs[1,1].set(xlabel='Est rollouts per question/K',ylabel='Matched-cost accuracy gain (pp)',xscale='log',xticks=[1,2,4,8,16,32,64,128])
    axs[1,1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter());axs[1,1].legend(fontsize=8)
    fig.suptitle('DUO ancestral T=0.1, dev2048, est128/eval128; conditional question-bootstrap CI')
    fig.tight_layout();fig.savefig(output/'duo_t01_overview.png',dpi=180);plt.close(fig)
    tempfig,ax=plt.subplots(1,2,figsize=(12,4.5))
    gain_draws={}
    for name,table,color in [('T=1',hi,'#2677b6'),('T=0.1',lo,'#d47720')]:
        tempfigdata=table['eval'].mean(2)
        ax[0].plot(table['costs'],100*tempfigdata.mean(0),'o-',label=name,color=color)
        cols=[table['costs'].tolist().index(k) for k in [32,64]]
        e=table['est'][:,cols,:64].mean(2);v=table['eval'][:,cols,:128].mean(2)
        points=[];gain_draws[name]={}
        for cap in [40,48,56]:
            p,_,_,draws=compare(e,v,np.array([32.,64.]),cap,weights)
            points.append(p);gain_draws[name][cap]=draws
        result['common_grid_controls'][name]={'note':'Common K32/64 only, est64/eval128, same questions. Independent question-paired comparison; generation seeds are not coupled.',
            'points':points,'marginal_correlation':float(np.corrcoef(e[:,1]-e[:,0],v[:,1]-v[:,0])[0,1])}
        ax[1].errorbar([p['mean_nfe'] for p in points],[100*p['accuracy_gain'] for p in points],
            yerr=np.array([[100*(p['accuracy_gain']-p['gain_ci'][0]),100*(p['gain_ci'][1]-p['accuracy_gain'])] for p in points]).T,
            fmt='o-',capsize=3,label=name,color=color)
    result['common_grid_difference_ci_pp']={str(cap):(100*np.quantile(gain_draws['T=0.1'][cap]-gain_draws['T=1'][cap],[.025,.975])).tolist() for cap in [40,48,56]}
    ax[0].set(xlabel='Fixed K / actual NFE',ylabel='Eval accuracy (%)',title='Temperature AND action-grid differ')
    ax[1].set(xlabel='Actual mean NFE',ylabel='Gain over own independent (pp)',title='Common K32/64, est64/eval128')
    for a in ax:a.legend()
    tempfig.tight_layout();tempfig.savefig(output/'duo_temperature_comparison.png',dpi=180);plt.close(tempfig)
    if do_crossfit:result['rollout_crossfit']=crossfit(lo,weights,report['primary_budgets'])
    files=[oracle/name for name in ['analysis.json','utility_table.npz','utility_table.json','bootstrap_combined.npz','backend.json']]
    files += [t1root/'oracle'/name for name in ['utility_table.npz','utility_table.json','backend.json']]
    result['inputs']={str(p):file_hash(p) for p in files}
    atomic_json(output/'inspection.json',result)
    print('inspection saved',output)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='outputs/text_duo_t01_oracle')
    parser.add_argument('--t1-root',default='outputs/text_duo_oracle')
    parser.add_argument('--skip-crossfit',action='store_true')
    args=parser.parse_args();inspect(args.root,args.t1_root,not args.skip_crossfit)
