"""Controlled sigmoid-linear loss ablation; new eval never selects a head."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import fcntl
import time

import numpy as np

from ..allocation import optimize
from ..io import atomic_json,atomic_text,environment,file_hash,fingerprint,read_json
from . import models
from .data import atomic_npz
from .direct_gain import pair_mse
from .policy import calibrate,probabilities
from .trajectory import _csv


def run(cfg,source,output,*,prepare_only=False):
    source,output=Path(source).resolve(),Path(output).resolve();r=cfg['router']
    if not all(r[k] for k in ['loss_eval_root','loss_new_features','gain_reference']):
        raise ValueError('Specify loss_eval_root, loss_new_features, gain_reference')
    eval_root,reference=Path(r['loss_eval_root']).resolve(),Path(r['gain_reference']).resolve()
    with ExitStack() as stack:
        for root in sorted({source,eval_root,reference}):
            if root==output or root in output.parents or output in root.parents:
                raise ValueError('Loss output must be separate from inputs')
            h=stack.enter_context((root/'.writer.lock').open('r'))
            try:fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise ValueError('Loss study input is being written') from exc
        try:
            data=prepare(cfg,source,eval_root,reference,output)
            if prepare_only:return data['plan']
            atomic_json(output/'study.json',{'complete':False,'phase':'training'})
            candidates=fit(cfg,output,data)
            frozen=freeze(candidates,data['est'],data['costs'],data['counts']/cfg['router']['rollouts'])
            atomic_json(output/'frozen_selections.json',frozen)
            atomic_json(output/'study.json',{'complete':False,'phase':'confirmation'})
            # New eval outcomes are first opened AFTER the choice file is committed.
            evaluate(cfg,output,data,candidates,frozen)
            atomic_json(output/'study.json',{'complete':True,'phase':'complete','identity':data['identity']})
            return data['plan']
        except BaseException as exc:
            atomic_json(output/'study.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'})
            raise


def prepare(cfg,source,eval_root,reference,output):
    r=cfg['router'];encoder=r['encoders'][0]
    if len(r['encoders'])!=1 or r['heads']!=['linear']:raise ValueError('Loss study requires one encoder and linear heads')
    if max(r['trajectory_epochs'])>r['epochs']:raise ValueError('Checkpoints exceed epochs')
    for root in [source,eval_root,reference]:
        if not read_json(root/'study.json')['complete']:raise ValueError('Loss study input is incomplete')
    source_config=read_json(source/'config.resolved.json')['router']
    for key in ['questions','rollouts','learning_rate','batch_size']:
        if r[key]!=source_config[key]:raise ValueError('Loss study must preserve source '+key)
    hashes={}
    for name,digest in read_json(source/'source.json')['artifacts'].items():
        if file_hash(source/name)!=digest:raise ValueError('Corrupt source snapshot')
    for name in ['source.json','questions.json','dev.npz','config.resolved.json','labels/labels.npz','labels/labels.json',
                 f'features/{encoder}/features.npz',f'features/{encoder}/metadata.json']:
        hashes[name]=file_hash(source/name)
    if hashes['labels/labels.npz']!=read_json(source/'labels/labels.json')['sha256']:raise ValueError('Corrupt train labels')
    questions=read_json(source/'questions.json')
    with np.load(source/'labels/labels.npz',allow_pickle=False) as f:
        if f['ids'].tolist()!=[q['example_id'] for q in questions['train']]:raise ValueError('Train ID mismatch')
        if len(f['ids'])!=r['questions'] or f['outcomes'].shape[2]<r['rollouts']:raise ValueError('Train label size mismatch')
        counts=f['outcomes'][:,:,:r['rollouts']].sum(2).astype(np.float32);label_costs=f['costs']
    with np.load(source/'dev.npz',allow_pickle=False) as f:
        dev_counts=f['est'].sum(2);dev_trials=f['est'].shape[2];costs=f['costs'];old_ids=f['ids']
        if old_ids.tolist()!=[q['example_id'] for q in questions['dev']]:raise ValueError('Old dev ID mismatch')
    if len(costs)!=3 or not np.array_equal(costs,label_costs):raise ValueError('Loss ablation requires three matching budgets')
    features,_=models.feature_arrays(cfg,source,encoder,r['questions'])
    old_meta=read_json(source/f'features/{encoder}/metadata.json')
    new_root=Path(r['loss_new_features']);new_meta=read_json(new_root/'metadata.json')
    if new_meta['sha256']!=file_hash(new_root/'features.npz'):raise ValueError('Corrupt new features')
    if new_meta['encoder']!=old_meta['encoder']:raise ValueError('New feature recipe differs from source encoder')
    eval_meta=read_json(eval_root/'eval.json')
    if eval_meta['eval_sha256']!=file_hash(eval_root/'eval.npz'):raise ValueError('Corrupt expanded eval')
    with np.load(eval_root/'eval.npz',allow_pickle=False) as f:
        ids=f['ids'];is_new=f['is_new'];assert np.array_equal(f['costs'],costs)
    if not np.array_equal(ids[~is_new],old_ids):raise ValueError('Expanded legacy IDs differ')
    cohorts=read_json(eval_root/'cohorts.json')
    if ids.tolist()!=[q['example_id'] for q in cohorts['legacy']+cohorts['new']]:raise ValueError('Expanded ID order differs')
    if not np.array_equal(is_new,np.arange(len(ids))>=len(old_ids)):raise ValueError('Unexpected eval cohort order')
    forbidden={q['question_hash'] for part in ['train','dev','calibration'] for q in questions[part]}
    if forbidden.intersection(q['question_hash'] for q in cohorts['new']):raise ValueError('New dev overlaps source partitions')
    with np.load(new_root/'features.npz',allow_pickle=False) as f:
        if not np.array_equal(f['train_ids'],ids[is_new]):raise ValueError('New feature ID mismatch')
        new_x=f['train']
    if new_x.shape[1]!=features['dev'].shape[1]:raise ValueError('New feature dimension differs')
    ref_identity=read_json(reference/'identity.json')
    if fingerprint(ref_identity['recipe'])!=ref_identity['identity']:raise ValueError('Corrupt reference identity')
    for name,digest in hashes.items():
        if ref_identity['recipe']['source_hashes'].get(name)!=digest:raise ValueError('BCE reference has different inputs')
    if read_json(reference/'config.resolved.json')['router']['weight_decay']!=.001:raise ValueError('Expected fixed BCE weight_decay=.001')
    baseline=[];ref_hashes={}
    for seed in r['seeds']:
        folder=reference/'checkpoints'/f'seed_{seed}'/'epoch_200';desc=read_json(folder/'model.json')
        if desc['trajectory_identity']!=ref_identity['identity'] or desc['encoder']!=encoder:raise ValueError('Reference recipe differs')
        for kind in ['weights','predictions']:
            if file_hash(folder/f'{kind}.npz')!=desc[kind+'_sha256']:raise ValueError('Corrupt reference checkpoint')
        with np.load(folder/'predictions.npz',allow_pickle=False) as f:pred=f['dev']
        with np.load(folder/'weights.npz',allow_pickle=False) as f:w={k:f[k] for k in f.files}
        policies=read_json(folder/'diagnostics.json')['policies']
        if [p['budget_cap'] for p in policies]!=r['primary_budgets']:raise ValueError('Reference primary budgets differ')
        baseline.append(dict(seed=seed,description=desc,weights=w,pred=pred,policies=policies))
        ref_hashes[str(seed)]={name:file_hash(folder/name) for name in ['model.json','diagnostics.json']}
    recipe={'router':r,'source':str(source),'source_hashes':hashes,'reference_hashes':ref_hashes,
        'expanded_eval_sha256':eval_meta['eval_sha256'],'new_features_sha256':new_meta['sha256'],
        'codes':{str(p):file_hash(p) for p in [Path(__file__),Path(models.__file__),Path(__file__).with_name('policy.py'),
                  Path(__file__).parents[1]/'allocation.py']}}
    identity=fingerprint(recipe);marker=output/'identity.json'
    if marker.exists() and read_json(marker)['identity']!=identity:raise ValueError('Loss recipe changed; use a new output')
    atomic_json(marker,{'identity':identity,'recipe':recipe})
    atomic_json(output/'config.resolved.json',cfg)
    trajectories=(2+len(r['loss_mixed_alphas']))*len(r['regularization_weight_decays'])*len(r['seeds'])
    plan={'trajectories':trajectories,'checkpoints':trajectories*len(r['trajectory_epochs']),
        'train_questions':len(counts),'train_rollouts':r['rollouts'],'selection_questions':len(old_ids),
        'confirmation_questions':int(is_new.sum()),'epochs':r['trajectory_epochs'],
        'losses':['BCE','BCE+alpha*gain','gain only'],'new_generations':0,'encoders_loaded':0}
    atomic_json(output/'plan.json',plan)
    if not (output/'environment.json').exists():atomic_json(output/'environment.json',environment())
    if not (output/'study.json').exists():atomic_json(output/'study.json',{'complete':False,'phase':'prepared'})
    return dict(plan=plan,identity=identity,features=features,new_x=new_x,counts=counts,dev_counts=dev_counts,
        dev_trials=dev_trials,est=dev_counts/dev_trials,costs=costs,ids=ids,is_new=is_new,
        baseline=baseline,eval_root=eval_root,source=source,overhead=int(encoder=='dlm'))


def fit(cfg,output,data):
    r=cfg['router'];epochs=r['trajectory_epochs'];settings=deepcopy(r)
    settings.update(epochs=max(epochs),patience=max(epochs)+1)
    variants=[('bce',1.,0.),('gain_only',0.,1.)]+[('bce_gain',1.,a) for a in r['loss_mixed_alphas']]
    candidates=[]
    for family,bce_weight,alpha in variants:
        for wd in r['regularization_weight_decays']:
            variant=f'{family}_a{alpha:g}_wd{wd:g}';variant_root=output/'variants'/variant
            settings['weight_decay']=wd
            for seed in r['seeds']:
                folders=[variant_root/f'seed_{seed}'/f'epoch_{e}' for e in epochs]
                complete=True
                for folder in folders:
                    marker=folder/'model.json'
                    if not marker.exists():complete=False;continue
                    desc=read_json(marker)
                    if desc['identity']!=data['identity']:raise ValueError('Loss checkpoint identity differs')
                    for name in ['weights','predictions']:
                        if file_hash(folder/f'{name}.npz')!=desc[name+'_sha256']:raise ValueError('Corrupt loss checkpoint')
                if complete:print('cached loss trajectory:',variant,seed,flush=True);continue
                started=time.monotonic()
                spec=dict(kind='neural',encoder=r['encoders'][0],head='linear',n=r['questions'],s=r['rollouts'],
                          seed=seed,alpha=alpha,bce_weight=bce_weight,family=family)
                def checkpoint(epoch,model,history):
                    if epoch not in epochs:return
                    folder=variant_root/f'seed_{seed}'/f'epoch_{epoch}'
                    w={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
                    desc={**spec,'weight_decay':wd,'epoch':epoch,'outputs':len(data['costs']),
                        'identity':data['identity'],'network':{k:r[k] for k in ['hidden_size','dropout']},
                        'history':list(history),'seconds':time.monotonic()-started}
                    p={part:models.predict(w,desc,x,r['device']) for part,x in data['features'].items()}
                    atomic_npz(folder/'weights.npz',**w);atomic_npz(folder/'predictions.npz',**p)
                    policies=[calibrate(p['calibration'],data['costs'],b,data['overhead']) for b in r['primary_budgets']]
                    if any(v is None for v in policies):raise ValueError('Infeasible primary loss budget')
                    atomic_json(folder/'policies.json',policies)
                    desc.update(weights_sha256=file_hash(folder/'weights.npz'),predictions_sha256=file_hash(folder/'predictions.npz'),
                                policies_sha256=file_hash(folder/'policies.json'))
                    atomic_json(folder/'model.json',desc)
                    print(f'loss {variant}, seed {seed}, epoch {epoch}',flush=True)
                models.neural_fit(data['features']['train'],data['counts'],r['rollouts'],data['features']['dev'],
                    data['dev_counts'],data['dev_trials'],spec,settings,checkpoint_callback=checkpoint)
            for epoch in epochs:
                members=[]
                for seed in r['seeds']:
                    folder=variant_root/f'seed_{seed}'/f'epoch_{epoch}';desc=read_json(folder/'model.json')
                    if file_hash(folder/'policies.json')!=desc['policies_sha256']:raise ValueError('Corrupt loss policies')
                    with np.load(folder/'predictions.npz',allow_pickle=False) as f:pred=f['dev'];train=f['train']
                    members.append(dict(folder=str(folder),pred=pred,train=train,policies=read_json(folder/'policies.json')))
                candidates.append(dict(family=family,bce_weight=bce_weight,alpha=alpha,weight_decay=wd,epoch=epoch,members=members))
    return candidates


def freeze(candidates,est,costs,train_truth=None):
    scores=[];cache={}
    for c in candidates:
        values=[];nll=[];mse=[];train_mse=[];train_nll=[]
        for member in c['members']:
            p=member['pred'];clipped=np.clip(p.astype(float),1e-9,1-1e-9)
            nll.append(float(np.mean(-est*np.log(clipped)-(1-est)*np.log(1-clipped))))
            mse.append(float(pair_mse(p,est).mean()))
            if train_truth is not None:
                t=np.clip(member['train'].astype(float),1e-9,1-1e-9)
                train_mse.append(float(pair_mse(t,train_truth).mean()))
                train_nll.append(float(np.mean(-train_truth*np.log(t)-(1-train_truth)*np.log(1-t))))
            for policy in member['policies']:
                q=probabilities(policy,p,costs);budget=float(np.mean(q@costs))+policy['extra_dlm_nfe'];key=round(budget,10)
                if key not in cache:cache[key]=optimize(est,costs,budget,'independent').mean(0)
                values.append(float(np.sum((q-cache[key])*est,axis=1).mean()))
        scores.append(dict(family=c['family'],alpha=c['alpha'],weight_decay=c['weight_decay'],epoch=c['epoch'],
            routing_gain_pp=100*float(np.mean(values)),pair_mse=float(np.mean(mse)),bce=float(np.mean(nll)),
            train_pair_mse=float(np.mean(train_mse)) if train_mse else None,train_bce=float(np.mean(train_nll)) if train_nll else None))
    chosen={}
    for family in ['bce','bce_gain','gain_only']:
        for criterion in ['routing','mse']+(['bce'] if family=='bce' else []):
            available=[i for i,c in enumerate(candidates) if c['family']==family]
            def key(i):
                score=scores[i]
                value=-score['routing_gain_pp'] if criterion=='routing' else score['pair_mse' if criterion=='mse' else 'bce']
                return value,score['epoch'],score['weight_decay'],score['alpha']
            chosen[f'{family}_{criterion}']=min(available,key=key)
    return {'rules':chosen,'scores':scores,
        'primary_comparisons':['bce_gain_routing minus bce_routing','gain_only_routing minus bce_routing'],
        'note':'Only old est and gold-free calibration used; new outcomes never read before this file is saved.'}


def evaluate(cfg,output,data,candidates,frozen):
    r=cfg['router'];costs=data['costs'];est=data['est'];caps=r['primary_budgets']
    with np.load(data['eval_root']/'eval.npz',allow_pickle=False) as f:y=f['outcomes'].mean(2)
    with np.load(data['source']/'dev.npz',allow_pickle=False) as f:np.testing.assert_array_equal(y[~data['is_new']],f['eval'].mean(2))
    selected={}
    for rule,i in frozen['rules'].items():
        c=candidates[i];members=[]
        for m in c['members']:
            folder=Path(m['folder']);desc=read_json(folder/'model.json')
            with np.load(folder/'weights.npz',allow_pickle=False) as f:w={k:f[k] for k in f.files}
            new=models.predict(w,desc,data['new_x'],r['device'])
            members.append(dict(pred=np.concatenate([m['pred'],new]),policies=m['policies']))
        selected[rule]=members
    selected['fixed_bce200']=[dict(pred=np.concatenate([m['pred'],models.predict(m['weights'],m['description'],data['new_x'],r['device'])]),
                                   policies=m['policies']) for m in data['baseline']]
    atomic_npz(output/'selected_predictions.npz',ids=data['ids'],is_new=data['is_new'],
               **{rule:np.asarray([m['pred'] for m in members]) for rule,members in selected.items()})
    atomic_json(output/'selected_policies.json',{rule:[m['policies'] for m in members] for rule,members in selected.items()})
    # Evaluate new labels only for configurations selected on the old set.
    all_records=[];stored={};cache={}
    for cohort,mask in [('legacy',~data['is_new']),('new',data['is_new']),('combined',np.ones(len(y),bool))]:
        vectors={};frontiers={};seed_spread={}
        for rule,members in selected.items():
            gains=[];accuracies=[];cost_vectors=[]
            for m in members:
                for policy in m['policies']:
                    q=probabilities(policy,m['pred'][mask],costs);total=q@costs+data['overhead'];budget=float(total.mean());key=round(budget,10)
                    if key not in cache:cache[key]=optimize(est,costs,budget,'independent').mean(0)
                    gains.append(np.sum((q-cache[key])*y[mask],axis=1));accuracies.append(np.sum(q*y[mask],axis=1));cost_vectors.append(total)
            gains=np.asarray(gains).reshape(len(members),len(caps),-1)
            seed_spread[rule]=100*float(np.std(gains.mean(axis=(1,2))))
            vectors[rule]=gains.mean(axis=(0,1));stored[f'{cohort}_{rule}']=gains.mean(0)
            frontiers[rule]=[dict(budget_cap=b,mean_nfe=float(np.asarray(cost_vectors)[j::len(caps)].mean()),
                accuracy=float(np.asarray(accuracies)[j::len(caps)].mean()),gain_pp=100*float(gains[:,j].mean())) for j,b in enumerate(caps)]
        n=int(mask.sum());rng=np.random.default_rng(r['bootstrap_seed'])
        boot=rng.multinomial(n,np.full(n,1/n),size=r['bootstrap'])/n
        primary=np.asarray([vectors[f'{f}_routing']-vectors['bce_routing'] for f in ['bce_gain','gain_only']])
        draws=boot@primary.T
        radius=float(np.quantile(np.max(np.abs(draws-primary.mean(1)),axis=1),.95))
        for rule,v in vectors.items():
            fixed=v-vectors['fixed_bce200'];tuned=v-vectors['bce_routing']
            row=dict(cohort=cohort,rule=rule,mean_gain_pp=100*float(v.mean()),seed_std_pp=seed_spread[rule],
                gain_ci_pp=(100*np.quantile(boot@v,[.025,.975])).tolist(),
                change_fixed_pp=100*float(fixed.mean()),change_fixed_ci_pp=(100*np.quantile(boot@fixed,[.025,.975])).tolist(),
                change_tuned_bce_pp=100*float(tuned.mean()),change_tuned_ci_pp=(100*np.quantile(boot@tuned,[.025,.975])).tolist(),frontier=frontiers[rule])
            if rule in ['bce_gain_routing','gain_only_routing']:
                row['simultaneous_primary_ci_pp']=(100*np.array([tuned.mean()-radius,tuned.mean()+radius])).tolist()
            all_records.append(row)
    atomic_npz(output/'confirmation_per_question.npz',ids=data['ids'],is_new=data['is_new'],**stored)
    choices={rule:{k:candidates[i][k] for k in ['family','alpha','bce_weight','weight_decay','epoch']} for rule,i in frozen['rules'].items()}
    report={'choices':choices,'results':all_records,'notes':[
        'Same sigmoid-linear head, training data, optimizer/lr/batches/seeds, calibration, compute protocol; only loss and selected regularization/epoch differ.',
        'Full old-est grid is in frozen_selections.json. New outcomes evaluated only for the old-selected configurations.',
        'Primary: mixed/gain-only versus BCE, each selected by old routing gain. Fixed epoch200 BCE is a separate practical control.',
        'Two primary contrasts have simultaneous conditional 95% intervals. Other comparisons are secondary.',
        'New1536 is confirmation cohort; combined includes old512. New cohort already informed earlier research, so this is not official test.',
        'All CIs conditional on trained seeds, frozen selection and calibration; no full model-selection bootstrap.',
        'Gain-only probabilities have no absolute calibration guarantee. No sigmoid/monotonicity constraints were changed.',
        'AdamW decay applies to weights and bias, as before; loss magnitude differs across objectives.',
        'No generation/scoring/encoder loading; base DLM is frozen. No oracle evaluated on new-only eval data.']}
    atomic_json(output/'analysis.json',report)
    _csv(output/'selection_grid.csv',frozen['scores'])
    lines=['# Controlled router loss study','',*report['notes'],'','## Old-only choices','',str(choices),'',
        '| Cohort | Rule | Gain (pp) | Change vs fixed BCE200 | Change vs selected BCE | Selected-BCE 95% CI |','|---|---|---:|---:|---:|---|']
    lines += [f"| {v['cohort']} | {v['rule']} | {v['mean_gain_pp']:.3f} | {v['change_fixed_pp']:+.3f} | {v['change_tuned_bce_pp']:+.3f} | {v.get('simultaneous_primary_ci_pp',v['change_tuned_ci_pp'])} |" for v in all_records]
    atomic_text(output/'report.md','\n'.join(lines)+'\n');plot(report,output/'plots',frozen['scores'])


def plot(report,directory,scores):
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    directory.mkdir(parents=True,exist_ok=True)
    rows=[r for r in report['results'] if r['cohort']=='new']
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    mean=np.asarray([r['change_fixed_pp'] for r in rows]);ci=np.asarray([r['change_fixed_ci_pp'] for r in rows])
    axes[0].errorbar(mean,np.arange(len(rows)),xerr=[mean-ci[:,0],ci[:,1]-mean],fmt='o',capsize=3)
    axes[0].set(yticks=np.arange(len(rows)),yticklabels=[r['rule'] for r in rows],xlabel='Gain change vs fixed BCE200 (pp)')
    axes[0].axvline(0,color='gray',linestyle='--');axes[0].invert_yaxis()
    for rule in ['bce_routing','bce_gain_routing','gain_only_routing','fixed_bce200']:
        row=next(v for v in rows if v['rule']==rule);f=row['frontier']
        axes[1].plot([v['mean_nfe'] for v in f],[100*v['accuracy'] for v in f],'.-',label=rule)
    axes[1].set(xlabel='Actual total NFE',ylabel='Accuracy (%)',title='New-question confirmation');axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(directory/'loss_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    variants=sorted({(v['family'],v['alpha'],v['weight_decay']) for v in scores})
    for family,alpha,wd in variants:
        points=sorted([v for v in scores if (v['family'],v['alpha'],v['weight_decay'])==(family,alpha,wd)],key=lambda v:v['epoch'])
        for ax,field in zip(axes.flat,['routing_gain_pp','pair_mse','train_pair_mse','bce']):
            ax.plot([v['epoch'] for v in points],[v[field] for v in points],label=f'{family}/a={alpha:g}/wd={wd:g}')
            ax.set(xscale='log',xlabel='Epoch',ylabel=field)
    axes[0,0].legend(fontsize=6)
    fig.tight_layout();fig.savefig(directory/'old_dev_curves.png',dpi=170);plt.close(fig)
