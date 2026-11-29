"""Continuous est/eval utilities, matched-cost LP policies and descriptive curves."""
from pathlib import Path
import csv
import io
import numpy as np
from ..io import atomic_json, atomic_text, read_json, read_jsonl, fingerprint
from ..allocation import optimize, minimum_compute
from .artifacts import valid_samples, score_directory
from .scoring import validate_scores


def domain_policy(utilities, costs, cap, sources):
    # Equal source sizes are guaranteed by data selection, hence equal row weights.
    names = sorted(set(sources))
    groups = [np.flatnonzero(np.asarray(sources)==name) for name in names]
    if len(set(map(len,groups))) != 1:
        raise ValueError('Domain LP requires equal source weights/cohort sizes')
    means = np.stack([utilities[g].mean(0) for g in groups])
    selected = optimize(means,costs,cap)
    policy = np.empty_like(utilities)
    for group,row in zip(groups,selected): policy[group]=row
    return policy


def tables(output,evaluator):
    output=Path(output)
    manifest=read_json(output/'collection.json')
    examples=read_jsonl(output/'data/examples.jsonl')
    ids=manifest['example_ids']; lookup={key:i for i,key in enumerate(ids)}
    ks=manifest['identity']['generation']['budgets']
    arrays={p:np.full((len(ids),len(ks),manifest['rollouts'][p]),np.nan) for p in ['est','eval']}
    scorer_id=fingerprint(read_json(output/f'evaluator_{evaluator}.json'))
    diagnostic_rows=[]
    for job in manifest['jobs']:
        samples=valid_samples(output,job,manifest['experiment_id'])
        path=score_directory(output,evaluator)/(job['job_id']+'.jsonl')
        if samples is None or not path.exists(): raise ValueError(f'Incomplete {evaluator} generation/scoring')
        scores=read_jsonl(path); validate_scores(scores,samples,scorer_id)
        for sample,score in zip(samples,scores):
            cell=(lookup[sample['example_id']],ks.index(job['K']),job['rollout_id'])
            if np.isfinite(arrays[job['pool']][cell]): raise ValueError('Duplicate utility cell')
            arrays[job['pool']][cell]=score['log_score']
            diagnostic_rows.append({'example_id':sample['example_id'],'K':job['K'],'pool':job['pool'],
                                    'eos_count':sample['eos_count'],**score['diagnostics']})
    if any(not np.isfinite(a).all() for a in arrays.values()): raise ValueError('Missing utility cells')
    example_map={r['example_id']:r for r in examples}
    sources=[example_map[key]['source'] for key in ids]
    return manifest,arrays,np.array(ks,dtype=float)+1,sources,diagnostic_rows


def bootstrap_weights(sources,repeats,seed):
    rng=np.random.default_rng(seed)
    n=len(sources); weights=np.zeros((repeats,n))
    for name in sorted(set(sources)):
        indices=np.flatnonzero(np.asarray(sources)==name)
        weights[:,indices]=rng.multinomial(len(indices),np.full(len(indices),1/len(indices)),size=repeats)/n
    return weights


def point(policy,utility,costs,weights):
    values=(policy*utility).sum(1)
    return {'log_score':float(values.mean()),'gen_ppl':float(np.exp(-values.mean())),
            'mean_nfe':float((policy@costs).mean()),'allocation':policy.mean(0).tolist(),
            'log_score_ci':np.quantile(weights@values,[.025,.975]).tolist()},values


def analyze(cfg,output,evaluator='gpt2'):
    output=Path(output); root=output/'analysis'/evaluator
    root.mkdir(parents=True,exist_ok=True)
    manifest,arrays,costs,sources,diagnostics=tables(output,evaluator)
    est,test=arrays['est'].mean(2),arrays['eval'].mean(2)
    n,m=est.shape; names=sorted(set(sources))
    weights=bootstrap_weights(sources,cfg['analysis']['bootstrap'],cfg['analysis']['seed'])
    np.savez_compressed(root/'utility.npz',est_rollouts=arrays['est'],eval_rollouts=arrays['eval'],
                        costs=costs,example_ids=np.asarray(manifest['example_ids']),sources=np.asarray(sources))
    if evaluator=='gpt2':
        caps=sorted(set([*np.arange(costs.min(),costs.max()+1e-9,cfg['analysis']['cap_step']),*costs]))
        saved={'collection_id':manifest['experiment_id'],'gpt2_scorer_id':fingerprint(read_json(output/'evaluator_gpt2.json')),
               'example_ids':manifest['example_ids'],
               'K':manifest['identity']['generation']['budgets'],'points':[]}
        for cap in caps:
            for kind in ['independent','domain_only','oracle']:
                policy=(domain_policy(est,costs,cap,sources) if kind=='domain_only' else optimize(est,costs,cap,kind))
                # Baseline chosen with est only at the adaptive policy's actual cost.
                actual=float((policy@costs).mean())
                independent=optimize(est,costs,actual,'independent')
                saved['points'].append({'kind':kind,'budget_cap':float(cap),'policy':policy.tolist(),
                                         'matched_independent':independent.tolist()})
        atomic_json(root/'policies.json',saved)
    else:
        saved=read_json(output/'analysis/gpt2/policies.json')
        if saved['collection_id']!=manifest['experiment_id'] or saved['example_ids']!=manifest['example_ids']:
            raise ValueError('Frozen GPT-2 policies belong to a different collection')
        if saved['gpt2_scorer_id']!=fingerprint(read_json(output/'evaluator_gpt2.json')):
            raise ValueError('GPT-2 metric changed: rebuild its policies before Qwen analysis')
    report={'evaluator':evaluator,'questions':n,'K':saved['K'],'costs':costs.tolist(),'fixed':[],
            'frontiers':{k:[] for k in ['independent','domain_only','oracle']},'sensitivity':[],
            'uncertainty':'Paired stratified document bootstrap, conditional on frozen est-selected policies; not a CI for true oracle.',
            'interpretation':'Conditional evaluator log-score, not verified factual quality. NFE ratio is not latency speedup.',
            'inverse_curves':'Descriptive eval envelopes; not deployable target-quality policies.',
            'sources':names,'rollouts':{p:a.shape[2] for p,a in arrays.items()}}
    for j,k in enumerate(saved['K']):
        policy=np.zeros_like(est);policy[:,j]=1
        item,_=point(policy,test,costs,weights);item['K']=k
        item['per_source']={name:float(test[np.asarray(sources)==name,j].mean()) for name in names}
        report['fixed'].append(item)
    for entry in saved['points']:
        policy=np.array(entry['policy']);baseline=np.array(entry['matched_independent'])
        item,values=point(policy,test,costs,weights)
        base,base_values=point(baseline,test,costs,weights)
        gain=values-base_values
        item.update(budget_cap=entry['budget_cap'],log_score_gain=float(gain.mean()),
                    gain_ci=np.quantile(weights@gain,[.025,.975]).tolist(),
                    gen_ppl_reduction_percent=float(100*(1-np.exp(-gain.mean()))),
                    matched_independent=base,
                    per_source={name:{'log_score':float(values[np.asarray(sources)==name].mean()),
                                      'gain':float(gain[np.asarray(sources)==name].mean()),
                                      'mean_nfe':float((policy[np.asarray(sources)==name]@costs).mean()),
                                      'allocation':policy[np.asarray(sources)==name].mean(0).tolist()}
                                for name in names})
        report['frontiers'][entry['kind']].append(item)
    if evaluator=='gpt2':
        # A few caps bound CPU cost of the est-size diagnostic.
        selected_caps=sorted({float(x) for x in np.quantile(costs,[.25,.5,.75])}
                             | {float(x) for x in (costs[:-1]+costs[1:])/2})
        sensitivity_policies={'collection_id':saved['collection_id'],
                              'gpt2_scorer_id':saved['gpt2_scorer_id'],'points':[]}
        for size in cfg['analysis']['est_sizes']:
            if size>arrays['est'].shape[2]: continue
            utility=arrays['est'][:,:,:size].mean(2)
            for cap in selected_caps:
                policy=optimize(utility,costs,cap)
                independent=optimize(utility,costs,float((policy@costs).mean()),'independent')
                gain=((policy-independent)*test).sum(1)
                report['sensitivity'].append({'est':size,'budget_cap':cap,'gain':float(gain.mean()),
                    'selection_gain':float(((policy-independent)*utility).sum(1).mean()),
                    'gain_ci':np.quantile(weights@gain,[.025,.975]).tolist()})
                sensitivity_policies['points'].append({'est':size,'budget_cap':cap,
                    'policy':policy.tolist(),'matched_independent':independent.tolist()})
        atomic_json(root/'sensitivity_policies.json',sensitivity_policies)
    else:
        path=output/'analysis/gpt2/sensitivity_policies.json'
        if path.exists():
            sensitivity_policies=read_json(path)
            if (sensitivity_policies['collection_id']!=saved['collection_id']
                    or sensitivity_policies['gpt2_scorer_id']!=saved['gpt2_scorer_id']):
                raise ValueError('Est-size policies have stale provenance; rebuild GPT-2 analysis')
            for entry in sensitivity_policies['points']:
                gain=((np.asarray(entry['policy'])-np.asarray(entry['matched_independent']))*test).sum(1)
                report['sensitivity'].append({'est':entry['est'],'budget_cap':entry['budget_cap'],
                    'gain':float(gain.mean()),'gain_ci':np.quantile(weights@gain,[.025,.975]).tolist()})
    report['marginal_gain_stability']=[]
    for size in cfg['analysis']['est_sizes']:
        if size>arrays['est'].shape[2]: continue
        utility=arrays['est'][:,:,:size].mean(2)
        for j in range(m-1):
            x,y=utility[:,j+1]-utility[:,j],test[:,j+1]-test[:,j]
            covariance=float(np.mean(x*y)-x.mean()*y.mean())
            boot_cov=weights@(x*y)-(weights@x)*(weights@y)
            report['marginal_gain_stability'].append({'est':size,'low':saved['K'][j],
                'high':saved['K'][j+1],'correlation':float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None,
                'cross_pool_covariance':covariance,'covariance_ci':np.quantile(boot_cov,[.025,.975]).tolist(),
                'mean_est_gain':float(x.mean()),'mean_eval_gain':float(y.mean())})
    report['marginal_gains']=[{'low':saved['K'][j],'high':saved['K'][j+1],
        'est':(est[:,j+1]-est[:,j]).tolist(),'eval':(test[:,j+1]-test[:,j]).tolist(),
        'correlation':(float(np.corrcoef(est[:,j+1]-est[:,j],test[:,j+1]-test[:,j])[0,1])
                       if np.std(est[:,j+1]-est[:,j])>0 and np.std(test[:,j+1]-test[:,j])>0 else None)} for j in range(m-1)]
    report['score_uncertainty']=[{'source':name,'K':saved['K'][j],'est':size,
        'mean_rollout_std':float(np.std(arrays['eval'][np.asarray(sources)==name,j,:],axis=1,ddof=1).mean()) if arrays['eval'].shape[2]>1 else None,
        'mean_utility_se':float((np.std(arrays['eval'][np.asarray(sources)==name,j,:],axis=1,ddof=1)/np.sqrt(size)).mean()) if arrays['eval'].shape[2]>1 else None}
        for name in names for j in range(m) for size in cfg['analysis']['est_sizes']]
    source_for_id = dict(zip(manifest['example_ids'], sources))
    diagnostic_groups = {}
    for row in diagnostics:
        if row['pool'] == 'eval':
            diagnostic_groups.setdefault((source_for_id[row['example_id']], row['K']), []).append(row)
    report['diagnostics']=[{'source':name,'K':k,**{field:float(np.mean([r[field] for r in diagnostic_groups[(name,k)]]))
        for field in ['eos_count','repeated_3gram_fraction','repeated_4gram_fraction','longest_repeated_span']}}
        for name in names for k in saved['K']]
    references = []
    for path in sorted(score_directory(output,evaluator).glob('reference-*.jsonl')):
        references.extend(read_jsonl(path))
    report['reference_log_scores'] = {
        name: float(np.mean([r['log_score'] for r in references
                             if source_for_id.get(r['example_id']) == name]))
        for name in names} if references else {}
    all_scores=[p['log_score'] for curve in report['frontiers'].values() for p in curve]
    report['compute_for_quality']=[]
    for quality in np.linspace(min(all_scores),max(all_scores),80):
        item={'log_score':float(quality),'gen_ppl':float(np.exp(-quality))}
        for kind,curve in report['frontiers'].items():
            item[kind]=minimum_compute([{'accuracy':p['log_score'],'mean_nfe':p['mean_nfe']} for p in curve],quality)
        for kind in ['domain_only','oracle']:
            a,b=item['independent'],item[kind]
            item[kind+'_savings_percent']=None if a is None or b is None else 100*(1-b/a)
            item[kind+'_nfe_ratio']=None if a is None or b is None else a/b
        report['compute_for_quality'].append(item)
    atomic_json(root/'report.json',report)
    buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=['kind','budget_cap','mean_nfe','log_score','gen_ppl','log_score_gain','gen_ppl_reduction_percent'])
    writer.writeheader()
    for kind,curve in report['frontiers'].items():
        writer.writerows({'kind':kind,**{key:p[key] for key in writer.fieldnames if key!='kind'}} for p in curve)
    atomic_text(root/'frontiers.csv',buffer.getvalue())
    atomic_json(root/'diagnostics.json',diagnostics)
    examples = read_jsonl(output/'data/examples.jsonl')
    selected_ids = {next(r['example_id'] for r in examples if r['source']==name) for name in names}
    previews = []
    for job in manifest['jobs']:
        if job['pool']=='eval' and job['rollout_id']==0:
            for sample in valid_samples(output,job,manifest['experiment_id']):
                if sample['example_id'] in selected_ids:
                    source_row = next(r for r in examples if r['example_id']==sample['example_id'])
                    previews.append({'source':source_row['source'],'K':job['K'],
                                     'prefix':source_row['prefix'],'output':sample['output'],
                                     'reference':source_row['reference']})
    atomic_json(root/'examples.json',previews)
    plots(report,root)
    atomic_text(root/'report.md',f'# OWT continuation: {evaluator}\n\n{n} documents; K={saved["K"]}; costs={costs.tolist()}.\n\n'
        +report['uncertainty']+'\n\n'+report['interpretation']+'\n\n'
        +'Policies selected on GPT-2 est; evaluated on independent eval rollouts. Qwen policies are not reoptimized.\n\n'
        +'Raw arrays: utility.npz; policies: analysis/gpt2/policies.json; aggregates: report.json and frontiers.csv.\n')
    return report


def plots(report,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(name,xlabel,ylabel,draw):
        fig,ax=plt.subplots(figsize=(7,4.5));draw(ax);ax.set(xlabel=xlabel,ylabel=ylabel)
        handles,_=ax.get_legend_handles_labels()
        if handles: ax.legend()
        ax.grid(alpha=.25);fig.tight_layout();fig.savefig(root/(name+'.png'),dpi=170);plt.close(fig)
    for metric in ['log_score','gen_ppl']:
        def draw(ax):
            for kind,curve in report['frontiers'].items(): ax.plot([p['mean_nfe'] for p in curve],[p[metric] for p in curve],label=kind)
            ax.scatter([p['mean_nfe'] for p in report['fixed']],[p[metric] for p in report['fixed']],c='black',label='fixed K')
        save(metric+'_vs_mean_nfe','Mean actual NFE',metric,draw)
    for metric in ['log_score_gain','gen_ppl_reduction_percent']:
        def draw(ax):
            for kind in ['domain_only','oracle']:
                curve=report['frontiers'][kind];ax.plot([p['mean_nfe'] for p in curve],[p[metric] for p in curve],label=kind)
        save(metric,'Mean actual NFE',metric+' vs matched independent',draw)
    def inverse(ax):
        for kind in report['frontiers']:
            pts=[p for p in report['compute_for_quality'] if p[kind] is not None]
            ax.plot([p['log_score'] for p in pts],[p[kind] for p in pts],label=kind)
    save('compute_for_quality','Log-score target (descriptive)','Mean NFE',inverse)
    for metric in ['savings_percent','nfe_ratio']:
        def draw(ax):
            for kind in ['domain_only','oracle']:
                key=kind+'_'+metric;pts=[p for p in report['compute_for_quality'] if p[key] is not None]
                ax.plot([p['log_score'] for p in pts],[p[key] for p in pts],label=kind)
        save('compute_'+metric,'Log-score target (descriptive)',metric,draw)
    def alloc(ax):
        curve=report['frontiers']['oracle']
        for j,k in enumerate(report['K']): ax.plot([p['mean_nfe'] for p in curve],[p['allocation'][j] for p in curve],label=f'K={k}')
    save('allocations','Mean actual NFE','Oracle allocation fraction',alloc)
    for source in report['sources']:
        def draw(ax):
            for kind,curve in report['frontiers'].items():
                ax.plot([p['per_source'][source]['mean_nfe'] for p in curve],
                        [p['per_source'][source]['log_score'] for p in curve],label=kind)
        save('source_'+source,'Source mean NFE','Source log-score',draw)
    def diag(ax):
        for source in report['sources']:
            pts=[p for p in report['diagnostics'] if p['source']==source]
            ax.plot([p['K'] for p in pts],[p['repeated_4gram_fraction'] for p in pts],label=source)
    save('diagnostics','K','Repeated 4-gram fraction',diag)
    if report['sensitivity']:
        def sensitivity(ax):
            for cap in sorted({p['budget_cap'] for p in report['sensitivity']}):
                pts=[p for p in report['sensitivity'] if p['budget_cap']==cap]
                ax.plot([p['est'] for p in pts],[p['gain'] for p in pts],marker='o',label=f'B={cap:g}')
                ax.fill_between([p['est'] for p in pts],[p['gain_ci'][0] for p in pts],
                                [p['gain_ci'][1] for p in pts],alpha=.12)
            ax.axhline(0,color='gray',lw=.8);ax.set_xscale('log',base=2)
        save('oracle_gain_vs_est','Est rollouts','Eval log-score gain (GPT-2-selected policies)',sensitivity)
    if report['marginal_gain_stability']:
        def correlations(ax):
            for j in range(len(report['K'])-1):
                pts=[p for p in report['marginal_gain_stability'] if p['low']==report['K'][j] and p['correlation'] is not None]
                ax.plot([p['est'] for p in pts],[p['correlation'] for p in pts],marker='o',label=f'{report["K"][j]} -> {report["K"][j+1]}')
            ax.axhline(0,color='gray',lw=.8);ax.set_xscale('log',base=2)
        save('gain_correlation_vs_est','Est rollouts','Marginal gain est/eval correlation',correlations)
    fig,axes=plt.subplots(1,len(report['sources']),figsize=(5*len(report['sources']),4),squeeze=False)
    for ax,source in zip(axes[0],report['sources']):
        for k in report['K']:
            pts=[p for p in report['score_uncertainty'] if p['source']==source and p['K']==k and p['mean_utility_se'] is not None]
            if pts: ax.plot([p['est'] for p in pts],[p['mean_utility_se'] for p in pts],label=f'K={k}')
        ax.set(title=source,xlabel='Rollouts S',ylabel='Estimated utility SE',xscale='log');ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]: ax.legend()
    fig.tight_layout();fig.savefig(root/'utility_se_vs_est.png',dpi=170);plt.close(fig)
    if report['marginal_gains']:
        fig,axes=plt.subplots(1,len(report['marginal_gains']),figsize=(5*len(report['marginal_gains']),4),squeeze=False)
        for ax,item in zip(axes[0],report['marginal_gains']):
            ax.scatter(item['est'],item['eval'],s=8,alpha=.35)
            ax.axhline(0,color='gray',lw=.5);ax.axvline(0,color='gray',lw=.5)
            ax.set(title=f'{item["low"]} -> {item["high"]}',xlabel='Est marginal gain',ylabel='Eval marginal gain')
        fig.tight_layout();fig.savefig(root/'marginal_gains.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,len(report['sources']),figsize=(5*len(report['sources']),4),squeeze=False)
    curve=report['frontiers']['oracle']
    for ax,source in zip(axes[0],report['sources']):
        for j,k in enumerate(report['K']):
            ax.plot([p['mean_nfe'] for p in curve],[p['per_source'][source]['allocation'][j] for p in curve],label=f'K={k}')
        ax.set(title=source,xlabel='Global mean NFE',ylabel='Source allocation fraction');ax.legend();ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(root/'source_allocations.png',dpi=170);plt.close(fig)
