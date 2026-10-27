"""Paired evaluation on the shared dev table; selection is exploratory."""
from collections import defaultdict
import csv
import io
from pathlib import Path

import numpy as np

from ..allocation import optimize, minimum_compute
from ..io import atomic_json, atomic_text, file_hash, fingerprint, read_json
from .policy import probabilities
from . import policy as policy_module


def analyze(cfg,output):
    output=Path(output);r=cfg['router']
    with np.load(output/'dev.npz',allow_pickle=False) as f:
        est,test,costs=f['est'].mean(2),f['eval'].mean(2),f['costs']
    n=len(est)
    rng=np.random.default_rng(r['bootstrap_seed'])
    weights=rng.multinomial(n,np.full(n,1/n),size=r['bootstrap'])/n
    def interval(v):return np.quantile(weights@v,[.025,.975]).tolist()
    reference={};raw_reference={}
    for b in r['budgets']:
        if b<costs.min():continue
        selected={}
        for kind in ['independent','oracle']:
            q=optimize(est,costs,b,kind)
            values=np.sum(q*test,axis=1)
            selected[kind]={'accuracy':float(values.mean()),'mean_nfe':float(np.mean(q@costs)),
                            'accuracy_ci':interval(values),'allocation':q.mean(0).tolist()}
            raw_reference[b,kind]=values
        reference[str(b)]=selected
    summaries=[];groups=defaultdict(list)
    oracle_cache={}
    for row in read_json(output/'train_index.json'):
        run_id=row['run_id'];target=output/'models'/run_id
        desc=read_json(target/'model.json')
        frozen=read_json(target/'policies.json')
        if (file_hash(target/'model.json')!=row['model_sha256'] or
                frozen['model_sha256']!=row['model_sha256'] or
                file_hash(target/'predictions.npz')!=desc['predictions_sha256']):
            raise ValueError('Stale model/prediction/calibration artifacts')
        with np.load(target/'predictions.npz',allow_pickle=False) as f:pred=f['dev']
        fronts=[];differences=[];oracle_differences=[];caps=[];qualities=[];per_costs=[]
        for b in r['budgets']:
            policy=frozen['policies'][str(b)]
            if policy is None:continue
            q=probabilities(policy,pred,costs)
            cost=float(np.mean(q@costs))+desc['extra_dlm_nfe']
            independent=optimize(est,costs,cost,'independent')
            iv=np.sum(independent*test,axis=1)
            key=round(cost,9)
            if key not in oracle_cache:
                op=optimize(est,costs,cost,'oracle')
                oracle_cache[key]=np.sum(op*test,axis=1)
            ov=oracle_cache[key]
            rv=np.sum(q*test,axis=1)
            differences.append(rv-iv);oracle_differences.append(ov-iv);caps.append(b)
            qualities.append(rv);per_costs.append(q@costs+desc['extra_dlm_nfe'])
            fronts.append({'budget_cap':b,'mean_nfe':cost,'generation_mean_nfe':cost-desc['extra_dlm_nfe'],
                'calibration_mean_nfe':policy['calibration_mean_nfe'],
                'budget_deviation':cost-b,'accuracy':float(rv.mean()),'allocation':q.mean(0).tolist(),
                'independent_accuracy':float(iv.mean()),'oracle_accuracy':float(ov.mean()),
                'accuracy_gain':float((rv-iv).mean())})
        # Batch all paired bootstrap comparisons; all policies share question draws.
        ds=np.asarray(differences).T;ods=np.asarray(oracle_differences).T
        if not fronts:raise ValueError('No feasible router budgets')
        draws=weights@ds;odraws=weights@ods
        accuracy_draws=weights@np.asarray(qualities).T
        cost_draws=weights@np.asarray(per_costs).T
        for j,point in enumerate(fronts):
            point['accuracy_ci']=np.quantile(accuracy_draws[:,j],[.025,.975]).tolist()
            point['mean_nfe_ci']=np.quantile(cost_draws[:,j],[.025,.975]).tolist()
            point['gain_ci']=np.quantile(draws[:,j],[.025,.975]).tolist()
            oracle_ci=np.quantile(odraws[:,j],[.025,.975])
            point['oracle_gain_ci']=oracle_ci.tolist()
            denominator=float(ods[:,j].mean())
            reliable=oracle_ci[0]>0
            point['recovered_oracle_gap']=(point['accuracy_gain']/denominator if reliable else None)
            point['recovered_oracle_gap_ci']=(np.quantile(draws[:,j]/odraws[:,j],[.025,.975]).tolist()
                                             if reliable and np.all(np.abs(odraws[:,j])>1e-12) else None)
        ix=[caps.index(b) for b in r['primary_budgets'] if b in caps]
        radius=float(np.quantile(np.max(np.abs(draws[:,ix]-ds.mean(0)[ix]),axis=1),.95)) if ix else None
        for j in ix:fronts[j]['simultaneous_primary_gain_ci']=[fronts[j]['accuracy_gain']-radius,fronts[j]['accuracy_gain']+radius]
        primary=[p['accuracy_gain'] for p in fronts if p['budget_cap'] in r['primary_budgets']]
        if len(primary)!=len(r['primary_budgets']):
            raise ValueError('Primary budgets must be feasible for every compared router')
        score=float(np.mean(primary))
        summary={'run_id':run_id,'spec':row['spec'],'primary_mean_gain':score,'frontier':fronts,
                 'primary_simultaneous_radius':radius}
        atomic_json(target/'analysis.json',summary)
        summaries.append(summary)
        spec=row['spec']
        group={k:v for k,v in spec.items() if k!='seed'}
        groups[fingerprint(group)].append(summary)
    full=[]
    group_records=[]
    for key,members in groups.items():
        spec=members[0]['spec'];scores=[m['primary_mean_gain'] for m in members]
        record={'group':key,'spec':{k:v for k,v in spec.items() if k!='seed'},
                'mean_gain':float(np.mean(scores)),'seed_std':float(np.std(scores)),
                'run_ids':[m['run_id'] for m in members]}
        group_records.append(record)
        if spec['n']==r['questions'] and spec['s']==r['rollouts']:full.append(record)
    best=max(full,key=lambda p:(p['mean_gain'],p['group']))
    winner=next(m for m in summaries if m['run_id'] in best['run_ids'] and m['spec']['seed']==r['runtime_seed'])
    chosen=output/'models'/winner['run_id']
    descriptor=read_json(chosen/'model.json')
    with np.load(chosen/'predictions.npz',allow_pickle=False) as f:predicted=f['dev']
    gain_bins=[]
    for lo in range(len(costs)):
        for hi in range(lo+1,len(costs)):
            marginal=predicted[:,hi]-predicted[:,lo]
            groups_of_questions=np.array_split(np.argsort(marginal,kind='stable'),5)
            for j,ix in enumerate(groups_of_questions):
                if len(ix):gain_bins.append({'K_low':float(costs[lo]),'K_high':float(costs[hi]),'bin':j,
                    'questions':len(ix),'predicted_gain':float(marginal[ix].mean()),
                    'observed_eval_gain':float((test[ix,hi]-test[ix,lo]).mean())})
    bundle={'run_id':winner['run_id'],'model_directory':str(chosen.resolve()),
            'policy_code_sha256':file_hash(policy_module.__file__),
            'model_sha256':file_hash(chosen/'model.json'),'weights_sha256':descriptor['weights_sha256'],
            'policies':read_json(chosen/'policies.json'),'cfg':cfg,
            'source':read_json(output/'source.json'),'selection':best,
            'note':'Development selection; not a final test result. Runtime seed was fixed in advance.'}
    atomic_json(output/'selected_policy.json',bundle)
    fixed=[{'K':int(k),'mean_nfe':float(k),'accuracy':float(test[:,j].mean())} for j,k in enumerate(costs)]
    independent=[reference[str(b)]['independent'] for b in r['budgets'] if str(b) in reference]
    oracle=[reference[str(b)]['oracle'] for b in r['budgets'] if str(b) in reference]
    families={'independent':independent+fixed,'oracle':oracle+fixed,'router':winner['frontier']}
    high=min(max(p['accuracy'] for p in ps) for ps in families.values())
    low=max(min(p['accuracy'] for p in ps) for ps in families.values())
    inverse=[]
    if high>=low:
        for a in np.linspace(low,high,101):
            values={kind:minimum_compute(ps,a) for kind,ps in families.items()}
            if all(v is not None for v in values.values()):
                inverse.append({'accuracy':float(a),**values,'router_savings':1-values['router']/values['independent']})
    report={'mock':cfg['backend']['kind']=='mock','questions':n,'reference':reference,'fixed':fixed,
            'models':summaries,'groups':group_records,'selected':best,'runtime_run_id':winner['run_id'],
            'marginal_gain_bins':gain_bins,
            'compute_for_accuracy':inverse,'primary_budgets':r['primary_budgets'],
            'uncertainty':'Paired question bootstrap conditional on trained models and calibrated policies. '
                'Seed variation is separate. All model selection/results are exploratory development.',
            'cost':'Mean NFE includes one extra forward for DLM features. E5 overhead is measured in runtime latency, not converted to NFE.',
            'inverse_frontier':'Descriptive eval convex envelope; not a test-time selection rule.'}
    atomic_json(output/'analysis.json',report)
    fields=['run_id','kind','encoder','head','n','s','seed','alpha','budget_cap','mean_nfe','accuracy','accuracy_gain']
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
    for model in summaries:
        for point in model['frontier']:
            writer.writerow({'run_id':model['run_id'],**model['spec'],
                             **{k:point[k] for k in ['budget_cap','mean_nfe','accuracy','accuracy_gain']}})
    atomic_text(output/'frontiers.csv',stream.getvalue())
    lines=['# Text router development study','', '**MOCK: pipeline verification only.**' if report['mock'] else 'Frozen DLM, development evaluation only.',
           '',report['uncertainty'],'',report['cost'],'',f"Selected configuration: `{best['spec']}`.",
           f"Mean primary gain across training seeds: {100*best['mean_gain']:.3f} pp; seed std: {100*best['seed_std']:.3f} pp.",
           '', '| B | Actual NFE | Accuracy | Matched independent | Gain (pp) |', '|---:|---:|---:|---:|---:|']
    for p in winner['frontier']:
        if p['budget_cap'] in r['primary_budgets']:
            lines.append(f"| {p['budget_cap']} | {p['mean_nfe']:.3f} | {100*p['accuracy']:.3f}% | {100*p['independent_accuracy']:.3f}% | {100*p['accuracy_gain']:.3f} |")
    lines+=['','Compute-for-accuracy is descriptive. Official test was not read. See benchmark.json for actual latency; no speedup is inferred from NFE alone.','']
    atomic_text(output/'report.md','\n'.join(lines))
    plot(report,output/'plots')
    return report


def plot(report,directory):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    selected=next(m for m in report['models'] if m['run_id']==report['runtime_run_id'])
    def save(fig,name):fig.tight_layout();fig.savefig(directory/name,dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for kind in ['independent','oracle']:
        points=[r[kind] for r in report['reference'].values()]
        ax.plot([p['mean_nfe'] for p in points],[100*p['accuracy'] for p in points],label=kind)
    points=selected['frontier']
    ax.plot([p['mean_nfe'] for p in points],[100*p['accuracy'] for p in points],'.-',label='selected router (fixed runtime seed)')
    ax.set(xlabel='Mean NFE including DLM encoder',ylabel='Accuracy (%)',title='Development frontier'+(' [MOCK]' if report['mock'] else ''))
    ax.legend();save(fig,'frontier.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for b in report['primary_budgets']:
        groups=[g for g in report['groups'] if all(g['spec'][k]==selected['spec'][k] for k in ['kind','encoder','head','alpha']) and g['spec']['n']==selected['spec']['n']]
        groups=sorted(groups,key=lambda g:g['spec']['s'])
        vals=[]
        for g in groups:
            vals.append(np.mean([next(p['accuracy_gain'] for p in m['frontier'] if p['budget_cap']==b) for m in report['models'] if m['run_id'] in g['run_ids']]))
        axes[0].plot([g['spec']['s'] for g in groups],100*np.asarray(vals),'.-',label=f'B={b}')
    axes[0].set(xlabel='Training rollouts per question/K',ylabel='Gain (pp)');axes[0].legend()
    for kind in ['independent','oracle','router']:
        axes[1].plot([100*p['accuracy'] for p in report['compute_for_accuracy']],[p[kind] for p in report['compute_for_accuracy']],label=kind)
    axes[1].set(xlabel='Accuracy (%)',ylabel='Minimum mean NFE (descriptive)');axes[1].legend()
    save(fig,'learning_and_compute.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    x=[p['budget_cap'] for p in points]
    axes[0].plot(x,[100*p['accuracy_gain'] for p in points])
    axes[0].fill_between(x,[100*p['gain_ci'][0] for p in points],[100*p['gain_ci'][1] for p in points],alpha=.2)
    axes[0].axhline(0,color='grey');axes[0].set(xlabel='Budget cap',ylabel='Paired gain (pp)')
    for j,p in enumerate(report['fixed']):axes[1].plot(x,[q['allocation'][j] for q in points],label=f"K={p['K']}")
    axes[1].set(xlabel='Budget cap',ylabel='Allocation fraction');axes[1].legend()
    save(fig,'diagnostics.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for b in report['primary_budgets']:
        groups=[g for g in report['groups'] if all(g['spec'][k]==selected['spec'][k] for k in ['kind','encoder','head','alpha']) and g['spec']['s']==selected['spec']['s']]
        groups=sorted(groups,key=lambda g:g['spec']['n'])
        values=[np.mean([next(p['accuracy_gain'] for p in m['frontier'] if p['budget_cap']==b) for m in report['models'] if m['run_id'] in g['run_ids']]) for g in groups]
        axes[0].plot([g['spec']['n'] for g in groups],100*np.asarray(values),'.-',label=f'B={b}')
    axes[0].set(xlabel='Training questions',ylabel='Mean gain across seeds (pp)');axes[0].legend()
    pairs=sorted(set((p['K_low'],p['K_high']) for p in report['marginal_gain_bins']))
    for lo,hi in pairs:
        bins=[p for p in report['marginal_gain_bins'] if (p['K_low'],p['K_high'])==(lo,hi)]
        axes[1].plot([p['bin']+1 for p in bins],[100*p['observed_eval_gain'] for p in bins],'.-',label=f'{lo:g}->{hi:g}')
    axes[1].set(xlabel='Predicted marginal-gain quintile',ylabel='Observed eval marginal gain (pp)');axes[1].legend()
    save(fig,'question_learning_and_gain_ranking.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for kind in ['independent','oracle','router']:
        axes[0].plot([100*p['accuracy'] for p in report['compute_for_accuracy']],[p[kind] for p in report['compute_for_accuracy']],label=kind)
    axes[0].set(xlabel='Accuracy (%)',ylabel='Minimum mean NFE (descriptive)');axes[0].legend()
    axes[1].plot([100*p['accuracy'] for p in report['compute_for_accuracy']],
                 [100*p['router_savings'] for p in report['compute_for_accuracy']])
    axes[1].set(xlabel='Accuracy (%)',ylabel='Router NFE savings (%)')
    save(fig,'compute_for_accuracy.png')
