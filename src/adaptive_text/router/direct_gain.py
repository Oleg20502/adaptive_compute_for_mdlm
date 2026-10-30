"""Signed two-output ridge regression and held-out allocation diagnostics."""
from contextlib import ExitStack
from pathlib import Path
import fcntl

import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr

from ..allocation import optimize
from ..io import atomic_json, atomic_text, environment, file_hash, fingerprint, read_json
from .data import atomic_npz
from .models import feature_arrays
from .policy import calibrate, probabilities
from .regularization import question_folds
from .trajectory import _csv


PAIRS=[(0,1),(0,2),(1,2)]


def relative_scores(deltas):
    d=np.asarray(deltas)
    return np.c_[np.zeros(len(d)),d[:,0],d.sum(1)]


def pair_mse(scores,truth):
    return np.mean([((scores[...,hi]-scores[...,lo])-(truth[...,hi]-truth[...,lo]))**2
                    for lo,hi in PAIRS],axis=0)


def ridge_path(x,targets,lambdas):
    """Minimize mean squared pair errors + lambda * ||W||_F^2.

    Intercept is unpenalized. Targets are [u1-u0, u2-u1]. For all_pairs,
    errors [e1,e2,e1+e2] are averaged; for adjacent, [e1,e2]. One eigensolve
    of X'X/N supports both losses and the whole regularization path.
    """
    x=np.asarray(x,dtype=float);y=np.asarray(targets,dtype=float)
    if x.ndim!=2 or y.shape!=(len(x),2) or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid ridge arrays')
    xm,ym=x.mean(0),y.mean(0);xc,yc=x-xm,y-ym
    eigen,basis=eigh(xc.T@xc/len(x),check_finite=False)
    eigen=np.maximum(eigen,0);rhs=basis.T@(xc.T@yc/len(x))
    cutoff=max(float(eigen.max()),np.finfo(float).tiny)*1e-12
    result=[]
    for family,a in [('adjacent',np.eye(2)),('all_pairs',np.array([[1.,0],[0,1],[1,1]]))]:
        q=a.T@a/len(a);qe,qv=eigh(q)
        rotated=rhs@qv
        for lam in lambdas:
            if not np.isfinite(lam) or lam<0:raise ValueError('Invalid ridge lambda')
            denominator=eigen[:,None]+lam/qe[None,:]
            inverse=np.divide(1.,denominator,out=np.zeros_like(denominator),
                              where=(denominator>cutoff if lam==0 else denominator>0))
            w=basis@(rotated*inverse)@qv.T;b=ym-xm@w
            result.append(dict(family=family,ridge_lambda=lam,coef=w,intercept=b,
                numerical_rank=int(np.sum(eigen>cutoff)),pseudoinverse_cutoff=cutoff))
    return result


def selection(candidates,baseline,est,test,costs,folds,bootstrap,seed):
    """No eval labels enter candidate selection or independent estimation."""
    all_ids=np.arange(len(est));rules={f'{f}_{criterion}':(f,criterion)
        for f in ['adjacent','all_pairs','joint'] for criterion in ['mse','routing']}
    values={key:np.zeros(len(est)) for key in [*rules,'baseline']};choices=[]
    def gains(c,select,assess,truth):
        result=[]
        for q in c['allocations']:
            cost=float(np.mean(q[assess]@costs))+c['overhead']
            mix=optimize(est[select],costs,cost,'independent').mean(0)
            result.append(np.sum((q[assess]-mix)*truth[assess],axis=1))
        return np.mean(result,axis=0)
    for fold,held in enumerate(folds):
        select=np.setdiff1d(all_ids,held);scores=[]
        for c in candidates:
            mse=float(pair_mse(c['scores'][:,select],est[select]).mean())
            gain=float(gains(c,select,select,est).mean());scores.append((mse,gain))
        winners={'baseline':None}
        for rule,(family,criterion) in rules.items():
            available=[i for i,c in enumerate(candidates) if family=='joint' or c['family']==family]
            # Stronger regularization is preferred on an exact score tie.
            winners[rule]=min(available,key=lambda i:(scores[i][0] if criterion=='mse' else -scores[i][1],
                -candidates[i]['ridge_lambda'],candidates[i]['family']))
        for rule,index in winners.items():
            c=baseline if index is None else candidates[index]
            values[rule][held]=gains(c,select,held,test)
            choices.append(dict(fold=fold,rule=rule,family=c['family'],ridge_lambda=c['ridge_lambda'],
                selection_ids=select.tolist(),assessment_ids=held.tolist(),
                selection_mse=None if index is None else scores[index][0],
                selection_gain_pp=None if index is None else 100*scores[index][1]))
    rng=np.random.default_rng(seed);n=len(est)
    boot=rng.multinomial(n,np.full(n,1/n),size=bootstrap)/n;summaries=[]
    for rule,v in values.items():
        delta=v-values['baseline']
        summaries.append(dict(rule=rule,gain_pp=100*float(v.mean()),
            gain_ci_pp=(100*np.quantile(boot@v,[.025,.975])).tolist(),
            change_pp=100*float(delta.mean()),change_ci_pp=(100*np.quantile(boot@delta,[.025,.975])).tolist()))
    return {'primary_rule':'joint_routing','choices':choices,'summaries':summaries},values


def run(cfg,source,output):
    r=cfg['router'];source,output=Path(source).resolve(),Path(output).resolve()
    if not r['gain_reference']:raise ValueError('Specify router.gain_reference with fixed epoch-200 BCE checkpoints')
    reference=Path(r['gain_reference']).resolve()
    for root in [source,reference]:
        if root==output or root in output.parents or output in root.parents:
            raise ValueError('Gain output must be separate from inputs')
    with ExitStack() as stack:
        for root in sorted({source,reference}):
            h=stack.enter_context((root/'.writer.lock').open('r'))
            try:fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise ValueError('Gain input is being written') from exc
        try:return _run(cfg,source,reference,output)
        except BaseException as exc:
            atomic_json(output/'study.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'})
            raise


def _run(cfg,source,reference,output):
    r=cfg['router']
    if r['heads']!=['linear'] or len(r['encoders'])!=1:raise ValueError('Gain study requires one encoder, linear heads')
    encoder=r['encoders'][0];overhead=int(encoder=='dlm')
    for root in [source,reference]:
        if not read_json(root/'study.json')['complete']:raise ValueError('Gain input is incomplete')
    names=['source.json','questions.json','dev.npz','config.resolved.json','labels/labels.npz','labels/labels.json',
           f'features/{encoder}/features.npz',f'features/{encoder}/metadata.json']
    hashes={name:file_hash(source/name) for name in names}
    for name,digest in read_json(source/'source.json')['artifacts'].items():
        if file_hash(source/name)!=digest:raise ValueError('Corrupt source snapshot')
    ref_identity=read_json(reference/'identity.json')
    if fingerprint(ref_identity['recipe'])!=ref_identity['identity']:raise ValueError('Corrupt reference identity')
    for name,digest in hashes.items():
        if ref_identity['recipe']['source_hashes'].get(name)!=digest:raise ValueError('BCE reference uses different source data: '+name)
    if read_json(reference/'config.resolved.json')['router']['weight_decay']!=.001:
        raise ValueError('BCE control must use original weight_decay=.001')
    if hashes['labels/labels.npz']!=read_json(source/'labels/labels.json')['sha256']:raise ValueError('Corrupt labels')
    questions=read_json(source/'questions.json');seen=set()
    if set(questions)!={'train','dev','calibration'}:raise ValueError('Unexpected question partitions')
    for rows in questions.values():
        keys=[q['question_hash'] for q in rows]
        if len(set(keys))!=len(keys) or seen.intersection(keys):raise ValueError('Overlapping questions')
        seen.update(keys)
    with np.load(source/'labels/labels.npz',allow_pickle=False) as f:
        if f['ids'].tolist()!=[q['example_id'] for q in questions['train']]:raise ValueError('Train label ID mismatch')
        if len(f['ids'])!=r['questions'] or f['outcomes'].shape[2]<r['rollouts']:raise ValueError('Train size mismatch')
        train_y=f['outcomes'][:,:,:r['rollouts']].mean(2);label_costs=f['costs']
    with np.load(source/'dev.npz',allow_pickle=False) as f:
        est,test,costs=f['est'].mean(2),f['eval'].mean(2),f['costs'];ids=f['ids']
    if len(costs)!=3 or not np.array_equal(costs,label_costs) or np.any(np.diff(costs)<=0):raise ValueError('Expected three ordered budgets')
    if ids.tolist()!=[q['example_id'] for q in questions['dev']]:raise ValueError('Dev ID mismatch')
    features,_=feature_arrays(cfg,source,encoder,r['questions'])
    reference_hashes={};baseline_scores=[];baseline_cal=[]
    for seed in r['seeds']:
        folder=reference/'checkpoints'/f'seed_{seed}'/'epoch_200';desc=read_json(folder/'model.json')
        if desc['trajectory_identity']!=ref_identity['identity'] or desc['encoder']!=encoder or desc['n']!=r['questions'] or desc['s']!=r['rollouts']:
            raise ValueError('BCE control metadata differs')
        for kind in ['weights','predictions']:
            if file_hash(folder/f'{kind}.npz')!=desc[kind+'_sha256']:raise ValueError('Corrupt BCE control')
        reference_hashes[str(seed)]=file_hash(folder/'model.json')
        with np.load(folder/'predictions.npz',allow_pickle=False) as f:baseline_scores.append(f['dev']);baseline_cal.append(f['calibration'])
    recipe={'router':r,'source':str(source),'source_hashes':hashes,'reference':str(reference),'reference_hashes':reference_hashes,
            'code':{p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')},
            'allocation_code':file_hash(Path(__file__).parents[1]/'allocation.py')}
    identity=fingerprint(recipe);marker=output/'identity.json'
    if marker.exists() and read_json(marker)['identity']!=identity:raise ValueError('Gain recipe changed; use a new output')
    atomic_json(marker,{'identity':identity,'recipe':recipe});atomic_json(output/'config.resolved.json',cfg)
    atomic_json(output/'questions.json',questions)
    if not (output/'environment.json').exists():atomic_json(output/'environment.json',environment())
    folds=question_folds(len(est),r['regularization_folds'],r['bootstrap_seed']+1)
    atomic_json(output/'folds.json',{'seed':r['bootstrap_seed']+1,'held_out':[v.tolist() for v in folds],'ids':ids.tolist()})
    atomic_json(output/'study.json',{'complete':False,'phase':'fitting'})
    specifications=[(family,lam) for family in ['adjacent','all_pairs'] for lam in r['gain_ridge_lambdas']]
    fitted=None;models=[]
    for family,lam in specifications:
        folder=output/'models'/f'{family}_{lam:g}';marker=folder/'model.json'
        if marker.exists():
            desc=read_json(marker)
            if desc['identity']!=identity:raise ValueError('Cached gain identity differs')
            for kind in ['weights','predictions']:
                if file_hash(folder/f'{kind}.npz')!=desc[kind+'_sha256']:raise ValueError('Corrupt gain checkpoint')
        else:
            if fitted is None:fitted=ridge_path(features['train'],np.diff(train_y,axis=1),r['gain_ridge_lambdas'])
            weights=next(v for v in fitted if v['family']==family and v['ridge_lambda']==lam)
            atomic_npz(folder/'weights.npz',coef=weights['coef'],intercept=weights['intercept'])
            scores={part:relative_scores(np.asarray(x,dtype=float)@weights['coef']+weights['intercept']) for part,x in features.items()}
            atomic_npz(folder/'predictions.npz',**scores)
            desc={'identity':identity,'family':family,'ridge_lambda':lam,'solver':'float64 centered normal eigensolve',
                  'numerical_rank':weights['numerical_rank'],'pseudoinverse_cutoff':weights['pseudoinverse_cutoff'],
                  'weights_sha256':file_hash(folder/'weights.npz'),'predictions_sha256':file_hash(folder/'predictions.npz')}
            atomic_json(marker,desc)
        with np.load(folder/'predictions.npz',allow_pickle=False) as f:scores={k:f[k] for k in f.files}
        models.append(dict(family=family,ridge_lambda=lam,scores=scores,folder=folder))
        print(f'gain ridge: {family}, lambda={lam:g}',flush=True)
    atomic_json(output/'study.json',{'complete':False,'phase':'analysis'})
    baseline=dict(family='bce_baseline',ridge_lambda=None,scores={'dev':np.asarray(baseline_scores),'calibration':np.asarray(baseline_cal)})
    analyze(cfg,output,models,baseline,train_y,est,test,costs,ids,folds,overhead)
    atomic_json(output/'study.json',{'complete':True,'phase':'complete','identity':identity})


def analyze(cfg,output,models,baseline,train_y,est,test,costs,ids,folds,overhead):
    r=cfg['router'];rows=[];candidates=[];independent_cache={}
    for model in [*models,baseline]:
        p=np.asarray(model['scores']['dev']);cal=np.asarray(model['scores']['calibration'])
        if p.ndim==2:p=p[None];cal=cal[None]
        allocations=[];gains=[];cost_vectors=[];accuracies=[];policies=[]
        for pred,cp in zip(p,cal):
            for b in r['primary_budgets']:
                policy=calibrate(cp,costs,b,overhead)
                if policy is None:raise ValueError('Infeasible gain-study primary budget')
                q=probabilities(policy,pred,costs);actual=float(np.mean(q@costs))+overhead
                key=round(actual,10)
                if key not in independent_cache:independent_cache[key]=optimize(est,costs,actual,'independent').mean(0)
                gain=np.sum((q-independent_cache[key])*test,axis=1)
                allocations.append(q);gains.append(gain);cost_vectors.append(q@costs+overhead)
                accuracies.append(np.sum(q*test,axis=1));policies.append(policy)
        candidate=dict(family=model['family'],ridge_lambda=model['ridge_lambda'],scores=p,
            allocations=np.asarray(allocations),overhead=overhead);candidates.append(candidate)
        stats=[]
        for lo,hi in PAIRS:
            observed=test[:,hi]-test[:,lo];predicted=p[:,:,hi]-p[:,:,lo];bins=[];correlations=[]
            for v in predicted:
                correlations.append(float(spearmanr(v,observed).statistic) if np.ptp(v)>0 and np.ptp(observed)>0 else None)
                bins.append([float(observed[ix].mean()) for ix in np.array_split(np.argsort(v,kind='stable'),min(5,len(v)))])
            stats.append(dict(low_k=float(costs[lo]),high_k=float(costs[hi]),
                mse=float(np.mean((predicted-observed)**2)),spearman=correlations,quintile_observed_gain=np.mean(bins,axis=0).tolist()))
        row=dict(family=model['family'],ridge_lambda=model['ridge_lambda'],mean_gain_pp=100*float(np.mean(gains)),
            eval_pair_mse=float(pair_mse(p,test).mean()),est_pair_mse=float(pair_mse(p,est).mean()),
            max_relative_span=float(np.max(np.ptp(p,axis=-1))),
            impossible_span_fraction=float(np.mean(np.ptp(p,axis=-1)>1)))
        row['train_pair_mse']=None if model is baseline else float(pair_mse(model['scores']['train'],train_y).mean())
        for j,b in enumerate(r['primary_budgets']):
            row[f'gain_B{b}_pp']=100*float(np.asarray(gains)[j::len(r['primary_budgets'])].mean())
            row[f'actual_nfe_B{b}']=float(np.asarray(cost_vectors)[j::len(r['primary_budgets'])].mean())
        rows.append(row)
        target=output/'baseline' if model is baseline else model['folder']
        atomic_npz(target/'per_question.npz',ids=ids,allocations=np.asarray(allocations),gain=np.asarray(gains),
            accuracy=np.asarray(accuracies),total_nfe=np.asarray(cost_vectors),budgets=np.asarray(r['primary_budgets']))
        atomic_json(target/'diagnostics.json',{'metrics':row,'pairs':stats,'policies':policies})
    crossfit,values=selection(candidates[:-1],candidates[-1],est,test,costs,folds,r['bootstrap'],r['bootstrap_seed'])
    atomic_json(output/'crossfit.json',crossfit);atomic_npz(output/'crossfit_per_question.npz',ids=ids,**values)
    report={'rows':rows,'crossfit':crossfit,'notes':[
        'Exploratory development; official test not used. Primary comparison: joint_routing versus fixed BCE baseline.',
        'Signed adjacent gains; relative scores [0,d1,d1+d2], without sigmoid, clipping or monotonicity constraints.',
        'No absolute-utility BCE is computed for relative scores. No consistency penalty: addition is exact by construction.',
        'Ridge objective is mean squared specified pair errors + lambda ||W||_F^2; intercept unpenalized.',
        'Deterministic float64 closed-form solver; no SGD epochs or repeated training seeds for ridge.',
        'This changes both objective and function class: linear gains versus differences of sigmoid-linear utilities.',
        'BCE control averages policies from the three fixed epoch-200 checkpoints, not an ensemble of predictions.',
        'Each candidate calibrates on separate gold-free calibration prompts; DLM feature NFE included.',
        'Selection uses est of other questions only. Held-out eval, matched independent fitted on selection est.',
        'Selection MSE always averages all three pairs for both families. Ties prefer larger lambda, then family name.',
        'Bootstrap conditional on models, selected folds and calibration; no selection refitting. Not a final test.',
        'Targets have rollout noise; no assumption that gains are nonnegative. All-pairs provides no new labels.']}
    atomic_json(output/'analysis.json',report);_csv(output/'comparison.csv',rows)
    lines=['# Direct gain regression','',*report['notes'],'',
        '| Family | Lambda | Full-dev gain (pp) | Eval pair MSE |', '|---|---:|---:|---:|']
    lines += [f"| {v['family']} | {v['ridge_lambda']} | {v['mean_gain_pp']:.3f} | {v['eval_pair_mse']:.6f} |" for v in rows]
    lines += ['', '| Selection rule | Held-out gain (pp) | Change vs BCE (pp) | Conditional 95% CI |','|---|---:|---:|---|']
    lines += [f"| {v['rule']} | {v['gain_pp']:.3f} | {v['change_pp']:+.3f} | {v['change_ci_pp']} |" for v in crossfit['summaries']]
    atomic_text(output/'report.md','\n'.join(lines)+'\n');plot(report,output/'plots')


def plot(report,directory):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    directory.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for family in ['adjacent','all_pairs']:
        rows=sorted([r for r in report['rows'] if r['family']==family],key=lambda r:r['ridge_lambda'])
        for ax,field in zip(axes[:2],['mean_gain_pp','eval_pair_mse']):
            ax.plot([r['ridge_lambda'] for r in rows],[r[field] for r in rows],'.-',label=family)
            ax.set_xscale('symlog',linthresh=1e-8);ax.set_xlabel('Ridge lambda');ax.legend()
    baseline=report['rows'][-1]
    axes[0].axhline(baseline['mean_gain_pp'],color='gray',linestyle='--');axes[0].set_ylabel('Full-dev matched-compute gain (pp)')
    axes[1].axhline(baseline['eval_pair_mse'],color='gray',linestyle='--');axes[1].set_ylabel('Dev-eval pair MSE')
    sums=report['crossfit']['summaries'];means=np.array([s['change_pp'] for s in sums]);ci=np.array([s['change_ci_pp'] for s in sums])
    axes[2].errorbar(np.arange(len(sums)),means,yerr=[means-ci[:,0],ci[:,1]-means],fmt='o',capsize=3)
    axes[2].set(xticks=np.arange(len(sums)),xticklabels=[s['rule'] for s in sums],ylabel='Held-out change vs BCE (pp)')
    axes[2].tick_params(axis='x',rotation=70);axes[2].axhline(0,color='gray',linestyle='--')
    fig.tight_layout();fig.savefig(directory/'direct_gain.png',dpi=170);plt.close(fig)
