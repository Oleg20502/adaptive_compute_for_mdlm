"""Weight-decay trajectories and question-held-out checkpoint selection."""
from copy import deepcopy
from pathlib import Path
import fcntl

import numpy as np
from scipy.special import expit

from ..allocation import optimize
from ..collection import exclusive
from ..io import atomic_json, atomic_text, environment, file_hash, fingerprint, read_json
from . import trajectory
from .data import atomic_npz
from .policy import probabilities


def question_folds(n,count,seed):
    if count>n:raise ValueError('More folds than dev questions')
    return np.array_split(np.random.default_rng(seed).permutation(n),count)


def held_out_selection(candidates,est,test,costs,folds,baseline,bootstrap,seed):
    """Select using other questions' est only, then inspect held-out eval.

    Independent utilities are also fitted on selection questions only. Its
    mixture is matched to the evaluated policy's actual, gold-free mean cost.
    No test utility participates in policy or checkpoint selection.
    """
    n=len(est);all_ids=np.arange(n);choices=[];per_question={k:np.zeros(n) for k in ['bce','routing','baseline']}
    def gain(candidate,selection,assessment,truth):
        values=[]
        for q in candidate['allocations']:  # seed × budget, each [questions,K]
            cost=float(np.mean(q[assessment]@costs))+candidate['overhead']
            iq=optimize(est[selection],costs,cost,'independent')
            mix=iq.mean(0)
            values.append(np.sum((q[assessment]-mix)*truth[assessment],axis=1))
        return np.mean(values,axis=0)
    for fold,held in enumerate(folds):
        select=np.setdiff1d(all_ids,held)
        scores=[]
        for c in candidates:
            p=np.clip(c['predictions'][:,select,:],1e-9,1-1e-9)
            bce=float(np.mean(-est[select]*np.log(p)-(1-est[select])*np.log(1-p)))
            routing=float(gain(c,select,select,est).mean())
            scores.append((bce,routing))
        winners={'bce':min(range(len(candidates)),key=lambda i:(scores[i][0],candidates[i]['epoch'],candidates[i]['weight_decay'])),
                 'routing':min(range(len(candidates)),key=lambda i:(-scores[i][1],candidates[i]['epoch'],candidates[i]['weight_decay'])),
                 'baseline':baseline}
        for criterion,i in winners.items():
            c=candidates[i]
            per_question[criterion][held]=gain(c,select,held,test)
            choices.append(dict(fold=fold,criterion=criterion,weight_decay=c['weight_decay'],epoch=c['epoch'],
                selection_ids=select.tolist(),assessment_ids=held.tolist(),
                selection_bce=scores[i][0],selection_routing_gain_pp=100*scores[i][1]))
    rng=np.random.default_rng(seed);w=rng.multinomial(n,np.full(n,1/n),size=bootstrap)/n
    summaries=[]
    for criterion,v in per_question.items():
        delta=v-per_question['baseline']
        summaries.append(dict(criterion=criterion,gain_pp=100*float(v.mean()),
            gain_ci_pp=(100*np.quantile(w@v,[.025,.975])).tolist(),
            change_from_baseline_pp=100*float(delta.mean()),
            change_ci_pp=(100*np.quantile(w@delta,[.025,.975])).tolist()))
    return {'choices':choices,'summaries':summaries},per_question


def run(cfg,source,output):
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('Regularization output must be separate from source')
    with (source/'.writer.lock').open('r') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise ValueError('Source router study is being written') from exc
        try:return _run(cfg,source,output)
        except BaseException as exc:
            atomic_json(output/'study.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'})
            raise


def _run(cfg,source,output):
    r=cfg['router'];saved=read_json(source/'config.resolved.json')['router']
    if saved['weight_decay'] not in r['regularization_weight_decays']:
        raise ValueError('Regularization grid must include original weight_decay control')
    if 200 not in r['trajectory_epochs']:raise ValueError('Regularization requires epoch 200 baseline')
    with np.load(source/'dev.npz',allow_pickle=False) as f:
        est,test,costs=f['est'].mean(2),f['eval'].mean(2),f['costs']
    folds=question_folds(len(est),r['regularization_folds'],r['bootstrap_seed']+1)
    codes={p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')}
    recipe={'router':r,'source':str(source),'source_config_sha256':file_hash(source/'config.resolved.json'),
            'source_dev_sha256':file_hash(source/'dev.npz'),'code':codes}
    identity=fingerprint(recipe)
    marker=output/'identity.json'
    if marker.exists() and read_json(marker)['identity']!=identity:
        raise ValueError('Regularization source/config/code changed; use a new output')
    atomic_json(marker,{'identity':identity,'recipe':recipe})
    atomic_json(output/'config.resolved.json',cfg)
    atomic_json(output/'folds.json',{'seed':r['bootstrap_seed']+1,'held_out':[f.tolist() for f in folds],
        'questions':[q['example_id'] for q in read_json(source/'questions.json')['dev']]})
    if not (output/'environment.json').exists():atomic_json(output/'environment.json',environment())
    reports=[]
    for i,decay in enumerate(r['regularization_weight_decays']):
        sub=deepcopy(cfg);sub['router']['weight_decay']=decay
        child=output/'variants'/f'wd_{decay:g}'
        atomic_json(output/'study.json',{'complete':False,'phase':'trajectories','variant':i,'weight_decay':decay})
        print(f'regularization {i+1}/{len(r["regularization_weight_decays"])}: weight_decay={decay}',flush=True)
        with exclusive(child):trajectory.run(sub,source,child,allow_weight_decay=True)
        reports.append((decay,child,read_json(child/'analysis.json')))
    atomic_json(output/'study.json',{'complete':False,'phase':'comparison'})
    summarize(cfg,source,output,reports,est,test,costs,folds,saved['weight_decay'])
    atomic_json(output/'study.json',{'complete':True,'phase':'complete','identity':identity})


def summarize(cfg,source,output,reports,est,test,costs,folds,baseline_decay):
    r=cfg['router'];candidates=[];rows=[];diagnostics=[]
    encoder=r['encoders'][0]
    with np.load(source/f'features/{encoder}/features.npz',allow_pickle=False) as f:x=f['train']
    with np.load(source/'labels/labels.npz',allow_pickle=False) as f:y=f['outcomes'][:,:,:r['rollouts']].mean(2)
    for decay,child,report in reports:
        for summary in report['summaries']:
            epoch=summary['epoch'];pred=[];allocations=[];train_errors=[];contrasts=[]
            records=[v for v in report['records'] if v['epoch']==epoch]
            for seed in r['seeds']:
                target=child/'checkpoints'/f'seed_{seed}'/f'epoch_{epoch}'
                with np.load(target/'predictions.npz',allow_pickle=False) as f:pred.append(f['dev'])
                with np.load(target/'per_question.npz',allow_pickle=False) as f:allocations.extend(f['allocations'])
                with np.load(target/'weights.npz',allow_pickle=False) as f:
                    w,b=f['weight'],f['bias'];p=expit(x@w.T+b)
                train_errors.append([float(np.mean(((p[:,hi]-p[:,lo])-(y[:,hi]-y[:,lo]))**2))
                    for lo in range(len(costs)) for hi in range(lo+1,len(costs))])
                contrasts.append(float(np.mean((w-w.mean(0))**2)))
            row=dict(weight_decay=decay,epoch=epoch,gain_pp=summary['mean_primary_gain_pp'],
                eval_bce=float(np.mean([v['utility']['eval_bce'] for v in records])),
                est_bce=float(np.mean([v['utility']['est_bce'] for v in records])),
                train_gain_mse=float(np.mean(train_errors)),
                eval_gain_mse=float(np.mean([[p['gain_mse'] for p in v['utility']['pairs']] for v in records])),
                contrast_weight_mse=float(np.mean(contrasts)))
            rows.append(row)
            diagnostics.append({'weight_decay':decay,'epoch':epoch,'train_gain_mse_by_pair':np.mean(train_errors,axis=0).tolist(),
                'eval_gain_mse_by_pair':np.mean([[p['gain_mse'] for p in v['utility']['pairs']] for v in records],axis=0).tolist(),
                'gain_spearman_by_pair':np.mean([[p['spearman'] if p['spearman'] is not None else 0 for p in v['utility']['pairs']] for v in records],axis=0).tolist()})
            candidates.append(dict(weight_decay=decay,epoch=epoch,predictions=np.asarray(pred),
                allocations=np.asarray(allocations),overhead=int(encoder=='dlm')))
    baseline=next(i for i,c in enumerate(candidates) if c['weight_decay']==baseline_decay and c['epoch']==200)
    crossfit,values=held_out_selection(candidates,est,test,costs,folds,baseline,r['bootstrap'],r['bootstrap_seed'])
    atomic_json(output/'crossfit.json',crossfit)
    ids=np.asarray([q['example_id'] for q in read_json(source/'questions.json')['dev']])
    atomic_npz(output/'crossfit_per_question.npz',ids=ids,**values)
    report={'rows':rows,'diagnostics':diagnostics,'crossfit':crossfit,'baseline_weight_decay':baseline_decay,
        'notes':['Exploratory development study; official test is not read.',
                 'AdamW decoupled weight decay, applied to weights AND biases as in the source optimizer; no new loss term.',
                 'All fixed-epoch trajectories preserve source settings except weight_decay. Early stopping disabled.',
                 'Each variant has its own calibration; total NFE includes DLM feature overhead.',
                 'Crossfit selects weight_decay and epoch using OTHER questions est, averages the fixed training seeds.',
                 'Held-out quality uses eval, independent utilities fit only on selection questions; matched to actual held-out NFE.',
                 'Crossfit independent reference differs from full-dev descriptive trajectory reference.',
                 'Bootstrap is conditional on trained models, fold selections and calibration; it does not rerun selection.',
                 'Dev has informed earlier research choices, so crossfit is not a substitute for official test.']}
    atomic_json(output/'analysis.json',report);trajectory._csv(output/'comparison.csv',rows)
    lines=['# Router weight-decay comparison','',*report['notes'],'',
        '| Weight decay | Epoch | Full-dev gain (pp) | Eval BCE | Eval marginal MSE |',
        '|---:|---:|---:|---:|---:|']
    lines += [f"| {v['weight_decay']:g} | {v['epoch']} | {v['gain_pp']:.3f} | {v['eval_bce']:.5f} | {v['eval_gain_mse']:.6f} |" for v in rows]
    lines += ['', '## Question-held-out selection','', '| Rule | Held-out gain (pp) | Change vs fixed baseline (pp) | Conditional 95% CI |',
              '|---|---:|---:|---|']
    lines += [f"| {s['criterion']} | {s['gain_pp']:.3f} | {s['change_from_baseline_pp']:+.3f} | {s['change_ci_pp']} |" for s in crossfit['summaries']]
    atomic_text(output/'report.md','\n'.join(lines)+'\n');plot(report,output/'plots')


def plot(report,directory):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    directory.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for decay in sorted({r['weight_decay'] for r in report['rows']}):
        rows=sorted([r for r in report['rows'] if r['weight_decay']==decay],key=lambda r:r['epoch'])
        x=[r['epoch'] for r in rows]
        for ax,field in zip(axes.flat,['gain_pp','eval_bce','train_gain_mse','eval_gain_mse']):
            ax.plot(x,[r[field] for r in rows],'.-',label=f'wd={decay:g}')
            ax.set(xscale='log',xlabel='Epoch',ylabel=field);ax.axvline(200,color='gray',linestyle='--')
    for ax in axes.flat:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(directory/'regularization.png',dpi=170);plt.close(fig)
