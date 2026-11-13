"""Reconstruct DUO inspection and matched MDLM comparison from saved policies.

PYTHONPATH=src python docs/analysis/analyze_duo_oracle.py
No model, generation, eval-based policy fitting or writes to source artifacts.
"""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from adaptive_text.allocation import evaluate
from adaptive_text.deterministic_allocation import independent_stats
from adaptive_text.io import atomic_json, file_hash, read_json
from adaptive_text.mdlm_stochastic_analysis import compare

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-report-mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def rollout_crossfit(table, weights):
    """Three disjoint 64-rollout blocks; never select on a held-out block.

    This reuses existing data. Fold results share questions/rollouts and are
    averaged with shared question-bootstrap weights, never treated as independent
    experimental replications. The preregistered main analysis stays separate.
    """
    blocks=[table['est'].mean(2), table['eval'][:,:,:64].mean(2),table['eval'][:,:,64:].mean(2)]
    points={64:{},128:{}};all_draws={64:[],128:[]}
    for cap in [48,64,80]:
        records={64:[],128:[]};draws={64:[],128:[]}
        for held in range(3):
            others=[i for i in range(3) if i!=held]
            for size,estimates in [(64,[blocks[i] for i in others]),
                                   (128,[(blocks[others[0]]+blocks[others[1]])/2])]:
                for estimate in estimates:
                    p,_,_,d=compare(estimate,blocks[held],table['costs'],cap,weights)
                    records[size].append(p);draws[size].append(d)
        for size in [64,128]:
            d=np.mean(draws[size],axis=0);all_draws[size].append(d)
            points[size][str(cap)]={'gain_pp':float(100*np.mean([p['accuracy_gain'] for p in records[size]])),
                'gain_ci_pp':(100*np.quantile(d,[.025,.975])).tolist(),
                'mean_nfe':float(np.mean([p['mean_nfe'] for p in records[size]]))}
    output={'note':'Exploratory rollout cross-fit on the same dev2048 and same 192 existing rollouts. Three disjoint blocks of64; hold out one block for evaluation, select on either one or both other blocks. No rollout overlap within a policy. Conditional question bootstrap; folds are correlated, not independent replications.'}
    primary={}
    for size in [64,128]:
        primary[size]=np.mean(all_draws[size],axis=0)
        output[str(size)]={'caps':points[size],
            'primary_gain_pp':float(np.mean([p['gain_pp'] for p in points[size].values()])),
            'primary_gain_ci_pp':(100*np.quantile(primary[size],[.025,.975])).tolist()}
    output['primary_gain_difference_ci_pp']=(100*np.quantile(primary[128]-primary[64],[.025,.975])).tolist()
    return output


def inspect(duo_root,mdlm_root,mdlm_oracle):
    root=Path(duo_root)/'oracle';mdlm_root=Path(mdlm_root);mdlm_oracle=Path(mdlm_oracle)
    output=Path(duo_root)/'inspection';output.mkdir(parents=True,exist_ok=True)
    duo_meta=read_json(root/'utility_table.json')
    if file_hash(root/'utility_table.npz')!=duo_meta['sha256']:
        raise ValueError('DUO utility hash mismatch')
    if file_hash(mdlm_root/'dev.npz')!=read_json(mdlm_root/'study.json')['artifacts']['dev.npz']:
        raise ValueError('MDLM utility hash mismatch')
    duo=arrays(root/'utility_table.npz');mdlm=arrays(mdlm_root/'dev.npz')
    original=arrays(mdlm_oracle/'utility_table.npz')
    for key in ['ids','costs','is_legacy','est']:
        np.testing.assert_array_equal(mdlm[key],original[key])
    for key in ['ids','costs','is_legacy']:
        np.testing.assert_array_equal(duo[key],mdlm[key])
    if duo['est'].shape!=mdlm['est'].shape or duo['eval'].shape!=mdlm['eval'].shape:
        raise ValueError('Comparison requires identical est/eval dimensions')
    if duo['est'].shape[2]!=64 or duo['eval'].shape[2]!=128:
        raise ValueError('Expected est64/eval128 comparison')
    bootstrap=arrays(root/'bootstrap_combined.npz')
    np.testing.assert_array_equal(bootstrap['ids'],duo['ids'])
    weights=bootstrap['counts']/len(duo['ids'])
    input_paths=[root/'utility_table.npz',root/'utility_table.json',root/'analysis.json',root/'policies.npz',
                 root/'bootstrap_combined.npz',mdlm_root/'dev.npz',mdlm_root/'study.json',
                 mdlm_oracle/'utility_table.npz',mdlm_oracle/'policies.npz',mdlm_oracle/'analysis.json']
    result={'questions':len(duo['ids']),'est':64,'eval':128,'bootstrap':len(weights),
        'uncertainty':'Paired question bootstrap conditional on saved est-selected policies; independent rematched to each draw actual mean cost using frozen est means.',
        'comparison':'Same protected question IDs and cost grid. DUO ancestral T1 versus MDLM categorical confidence T1; this changes model AND sampler.',
        'inputs':{str(p):file_hash(p) for p in input_paths},'script_sha256':file_hash(__file__),'models':{}}
    result['rollout_crossfit'] = rollout_crossfit(duo, weights)
    colors={'duo':'#d47720','mdlm':'#2677b6'}
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    scatter,axs=plt.subplots(2,2,figsize=(10,8))
    for row,(name,label,table,source) in enumerate([
            ('duo','DUO ancestral',duo,root),('mdlm','MDLM confidence T1',mdlm,mdlm_oracle)]):
        est=table['est'].mean(2);truth=table['eval'].mean(2);costs=table['costs']
        saved=arrays(source/'policies.npz');report=read_json(source/'analysis.json')
        np.testing.assert_array_equal(saved['ids'],table['ids'])
        grid=report['cohorts']['combined']['grids']['k128']
        frontier=[];independent=[];primary_draws=[]
        for old in grid['frontier']:
            cap=old['budget_cap'];q=saved[f'combined_k128_B{cap:g}_oracle']
            if (np.any(q<-1e-8) or not np.allclose(q.sum(1),1)
                    or np.mean(q@costs)>cap+1e-6
                    or abs(np.mean(np.sum(q*est,1))-old['selection_accuracy'])>1e-8):
                raise ValueError('Saved policy identity/objective/cost mismatch')
            point,values=evaluate(q,truth,costs)
            _,_,mixture=independent_stats(est.mean(0),costs,np.array([point['mean_nfe']]))
            ip=np.broadcast_to(mixture[0,0],est.shape)
            matched,_=evaluate(ip,truth,costs)
            point.update(budget_cap=cap,accuracy_gain=point['accuracy']-matched['accuracy'],independent=matched)
            if cap in [48,64,80]:
                boot_cost=weights@(q@costs)
                _,_,bmix=independent_stats(np.broadcast_to(est.mean(0),(len(weights),len(costs))),costs,boot_cost[:,None])
                draws=weights@values-np.sum(bmix[:,0,:]*(weights@truth),axis=1)
                point['gain_ci']=np.quantile(draws,[.025,.975]).tolist()
                primary_draws.append(draws)
            if name=='duo' and abs(point['accuracy']-old['accuracy'])>1e-10:
                raise ValueError('DUO reconstruction differs')
            frontier.append(point)
            _,_,mix=independent_stats(est.mean(0),costs,np.array([cap]))
            ind,_=evaluate(np.broadcast_to(mix[0,0],est.shape),truth,costs)
            independent.append(ind)
        marginal=[]
        for col,(a,b) in enumerate([(0,1),(1,2)]):
            x=est[:,b]-est[:,a];y=truth[:,b]-truth[:,a]
            corr=float(np.corrcoef(x,y)[0,1])
            se=np.sqrt((table['est'][:,a].var(1,ddof=1)+table['est'][:,b].var(1,ddof=1))/table['est'].shape[2])
            marginal.append({'K_low':float(costs[a]),'K_high':float(costs[b]),
                'eval_mean_gain_pp':float(100*y.mean()),'est_eval_correlation':corr,
                'est_eval_covariance':float(np.cov(x,y,ddof=1)[0,1]),
                'mean_per_question_est_standard_error_pp':float(100*se.mean())})
            ax=axs[row,col];ax.scatter(100*x,100*y,s=7,alpha=.2,color=colors[name],rasterized=True)
            limit=100*max(abs(x).max(),abs(y).max())*1.03
            ax.plot([-limit,limit],[-limit,limit],color='gray',lw=.7)
            ax.set(xlim=(-limit,limit),ylim=(-limit,limit),xlabel='Est utility difference (pp)',
                ylabel='Independent eval difference (pp)',title=f'{label}, {costs[a]:g} → {costs[b]:g}, r={corr:.3f}')
        primary=[p for p in frontier if p['budget_cap'] in [48,64,80]]
        model={'fixed_accuracy':truth.mean(0).tolist(),'frontier':frontier,'independent':independent,
            'primary_gain_pp':float(100*np.mean([p['accuracy_gain'] for p in primary])),
            'primary_gain_ci_pp':(100*np.quantile(np.mean(primary_draws,axis=0),[.025,.975])).tolist(),
            'utility_est_eval_correlations':[float(np.corrcoef(est[:,j],truth[:,j])[0,1]) for j in range(3)],
            'marginal':marginal}
        result['models'][name]=model
        axes[0].plot([p['mean_nfe'] for p in independent],[100*p['accuracy'] for p in independent],
            '--',color=colors[name],label=label+' independent')
        axes[0].plot([p['mean_nfe'] for p in frontier],[100*p['accuracy'] for p in frontier],
            '-',color=colors[name],label=label+' finite-est oracle')
        axes[0].scatter(costs,100*truth.mean(0),marker='x',color=colors[name])
        axes[1].plot([p['mean_nfe'] for p in frontier],[100*p['accuracy_gain'] for p in frontier],
            color=colors[name],label=label)
        axes[1].errorbar([p['mean_nfe'] for p in primary],[100*p['accuracy_gain'] for p in primary],
            yerr=np.array([[100*(p['accuracy_gain']-p['gain_ci'][0]),
                100*(p['gain_ci'][1]-p['accuracy_gain'])] for p in primary]).T,
            fmt='o',ms=3,capsize=3,color=colors[name])
    axes[0].set(xlabel='Actual mean NFE',ylabel='Eval accuracy (%)');axes[0].legend(fontsize=8)
    axes[1].axhline(0,color='gray',lw=.7)
    axes[1].set(xlabel='Oracle actual mean NFE',ylabel='Gain over own matched-cost independent (pp)');axes[1].legend()
    fig.suptitle('Same dev2048, est64 / eval128; frozen est-selected policies')
    fig.tight_layout();fig.savefig(output/'duo_vs_mdlm.png',dpi=180);plt.close(fig)
    scatter.tight_layout();scatter.savefig(output/'utility_gain_reliability.png',dpi=180);plt.close(scatter)
    atomic_json(output/'comparison.json',result)
    for name,m in result['models'].items():
        print(name,'primary gain pp',m['primary_gain_pp'],m['primary_gain_ci_pp'])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duo-root',default='outputs/text_duo_oracle')
    parser.add_argument('--mdlm-root',default='outputs/text_mdlm_stochastic_dataset_s64')
    parser.add_argument('--mdlm-oracle',default='outputs/text_mdlm_stochastic_oracle_k128/oracle')
    args=parser.parse_args();inspect(args.duo_root,args.mdlm_root,args.mdlm_oracle)
