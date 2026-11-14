"""Paired inspection of append-only DUO est128 -> est256, with the same eval128.

PYTHONPATH=src python docs/analysis/analyze_duo_t01_est_extension.py
"""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
from adaptive_text.io import atomic_json,file_hash,read_json

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-report-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def inspect(oldroot,newroot):
    oldroot,newroot=Path(oldroot),Path(newroot)
    if oldroot.resolve()==newroot.resolve():raise ValueError('Keep the S128 snapshot separate')
    roots=[oldroot/'oracle',newroot/'oracle']
    tables=[];reports=[];draws=[];boot=[]
    files=[]
    for root in roots:
        if file_hash(root/'utility_table.npz')!=read_json(root/'utility_table.json')['sha256']:
            raise ValueError('Utility table hash mismatch')
        tables.append(arrays(root/'utility_table.npz'))
        reports.append(read_json(root/'analysis.json'))
        draws.append(arrays(root/'bootstrap_gains.npz'))
        boot.append(arrays(root/'bootstrap_combined.npz'))
        files += [root/name for name in ['utility_table.npz','utility_table.json','analysis.json',
                                         'bootstrap_gains.npz','bootstrap_combined.npz','scoring.json']]
    old,new=tables
    for key in ['ids','costs','is_legacy','eval']:np.testing.assert_array_equal(old[key],new[key])
    assert old['est'].shape==(2048,4,128) and new['est'].shape==(2048,4,256)
    np.testing.assert_array_equal(old['est'],new['est'][:,:,:128])
    for key in ['ids','counts']:np.testing.assert_array_equal(boot[0][key],boot[1][key])
    if reports[0]['experiment_id']!=reports[1]['experiment_id']:
        raise ValueError('Generation identity changed')
    if read_json(roots[0]/'scoring.json')['scorer_id']!=read_json(roots[1]/'scoring.json')['scorer_id']:
        raise ValueError('Scorer identity changed')
    caps=reports[1]['primary_budgets']
    assert caps==reports[0]['primary_budgets']
    grids=[r['cohorts']['combined']['grids']['k64'] for r in reports]
    keys=[f'combined_k64_B{b}' for b in caps]
    delta_draws=100*np.mean([draws[1][k]-draws[0][k] for k in keys],axis=0)
    result={'questions':2048,'K':new['costs'].tolist(),'eval':128,'old_est':128,'new_est':256,
            'old_est_preserved':True,'eval_bitwise_preserved':True,'experiment_id':reports[1]['experiment_id'],
            'primary_budgets':caps,'primary_gain_pp':[g['primary_gain_pp'] for g in grids],
            'primary_gain_difference_pp':grids[1]['primary_gain_pp']-grids[0]['primary_gain_pp'],
            'primary_gain_difference_ci_pp':np.quantile(delta_draws,[.025,.975]).tolist(),
            'uncertainty':'Paired question bootstrap with identical counts; conditional on est-selected policies. Not a CI for the true oracle ceiling.',
            'script_sha256':file_hash(__file__),'inputs':{str(p):file_hash(p) for p in files},
            'sensitivity':[],'marginal_correlations':{}}
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    axes[0,0].plot([p['mean_nfe'] for p in grids[1]['independent']],
                   [100*p['accuracy'] for p in grids[1]['independent']], '--',color='gray',label='Independent')
    for label,g,color in [('Est128',grids[0],'#d47720'),('Est256',grids[1],'#2677b6')]:
        p=g['frontier'];x=[v['mean_nfe'] for v in p]
        axes[0,0].plot(x,[100*v['accuracy'] for v in p],color=color,label=label+' oracle')
        axes[0,1].plot(x,[100*v['accuracy_gain'] for v in p],color=color,label=label)
        points=[v for v in p if v['budget_cap'] in caps]
        axes[0,1].errorbar([v['mean_nfe'] for v in points],[100*v['accuracy_gain'] for v in points],
            yerr=np.array([[100*(v['accuracy_gain']-v['gain_ci'][0]),100*(v['gain_ci'][1]-v['accuracy_gain'])] for v in points]).T,
            fmt='o',capsize=3,ms=3,color=color)
        inv=g['compute_for_accuracy']
        axes[1,0].plot([100*v['accuracy'] for v in inv],[v['oracle_compute'] for v in inv],color=color,label=label+' envelope')
    fixed=grids[1]['fixed']
    axes[0,0].scatter([p['K'] for p in fixed],[100*p['accuracy'] for p in fixed],color='black',marker='x',label='Fixed K')
    inv=grids[1]['compute_for_accuracy']
    axes[1,0].plot([100*v['accuracy'] for v in inv],[v['independent_compute'] for v in inv], '--',color='gray',label='Independent')
    for count in sorted({p['est_samples'] for p in grids[1]['sensitivity']}):
        points=[p for p in grids[1]['sensitivity'] if p['est_samples']==count]
        gain=float(100*np.mean([p['accuracy_gain'] for p in points]))
        result['sensitivity'].append({'est':count,'mean_primary_gain_pp':gain})
    for cap in caps:
        p=[v for v in grids[1]['sensitivity'] if v['budget_cap']==cap]
        axes[1,1].plot([v['est_samples'] for v in p],[100*v['accuracy_gain'] for v in p],'.-',label=f'B={cap}')
    for label,table in [('est128',old),('est256',new)]:
        e=table['est'].mean(2);v=table['eval'].mean(2)
        result['marginal_correlations'][label]=[float(np.corrcoef(e[:,j+1]-e[:,j],v[:,j+1]-v[:,j])[0,1]) for j in range(3)]
    axes[0,0].set(xlabel='Actual mean NFE',ylabel='Eval accuracy (%)')
    axes[0,1].set(xlabel='Oracle actual mean NFE',ylabel='Gain over matched-cost independent (pp)')
    axes[1,0].set(xlabel='Accuracy (%)',ylabel='Minimum mean NFE (descriptive)')
    axes[1,1].set(xlabel='Est rollouts per question/K',ylabel='Gain at primary cap (pp)',xscale='log',xticks=[1,2,4,8,16,32,64,128,256])
    axes[1,1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    for ax in axes.flat:ax.legend(fontsize=8)
    fig.suptitle('DUO T=0.1: est128 → est256; identical dev2048 and eval128')
    fig.tight_layout()
    output=newroot/'inspection';output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/'est128_vs_est256.png',dpi=180);plt.close(fig)
    atomic_json(output/'extension_comparison.json',result)
    print(result['primary_gain_pp'],result['primary_gain_difference_pp'],result['primary_gain_difference_ci_pp'])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-root',default='outputs/text_duo_t01_oracle')
    parser.add_argument('--new-root',default='outputs/text_duo_t01_oracle_est256')
    args=parser.parse_args();inspect(args.old_root,args.new_root)
