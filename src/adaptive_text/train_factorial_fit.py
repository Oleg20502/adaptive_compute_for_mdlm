"""Fixed BCE controls on the four nested tables; no new loss tuning."""
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

from .allocation import optimize
from .io import atomic_json,atomic_text,file_hash,fingerprint,read_json
from .router import models
from .router.data import atomic_npz
from .router.features import feature_identity
from .router.policy import calibrate,probabilities


def cache_new_features(cfg,source,output,plan):
    r=cfg['router'];encoder=r['encoders'][0];counts=plan['counts']
    rows=read_json(output/'questions.json')['train']
    new_rows=rows[counts['old_questions']:]
    parts={'train':[{k:q[k] for k in ['example_id','question']} for q in new_rows]}
    feature_cfg=deepcopy(cfg);feature_cfg['backend']=read_json(source/'config.resolved.json')['backend']
    cache=output/'new_train_features';request=output/'features_request.json'
    feature_id=feature_identity(feature_cfg,encoder,parts,read_json(source/'source.json'))
    marker=cache/f'features/{encoder}/metadata.json'
    if marker.exists():
        metadata=read_json(marker)
        if metadata['identity']!=feature_id or metadata['sha256']!=file_hash(cache/f'features/{encoder}/features.npz'):
            raise ValueError('New train feature cache changed/corrupt')
        return cache,metadata
    atomic_json(request,dict(cfg=feature_cfg,output=str(cache.resolve()),kind=encoder,parts=parts,identity=feature_id))
    env=dict(os.environ)
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run([sys.executable,'-u','-m','adaptive_text.router.feature_worker',str(request)],check=True,env=env)
    metadata=read_json(cache/f'features/{encoder}/metadata.json')
    if metadata['sha256']!=file_hash(cache/f'features/{encoder}/features.npz'):raise ValueError('Corrupt new-train features')
    if metadata['encoder']!=read_json(source/f'features/{encoder}/metadata.json')['encoder']:
        raise ValueError('New train encoder recipe differs')
    return cache,metadata


def run(cfg,source,eval_root,output,plan):
    r=cfg['router'];encoder=r['encoders'][0];counts=plan['counts']
    rows=read_json(output/'questions.json')['train'];new_rows=rows[counts['old_questions']:]
    cache,metadata=cache_new_features(cfg,source,output,plan)
    features,_=models.feature_arrays(cfg,source,encoder,counts['old_questions'])
    old_meta=read_json(source/f'features/{encoder}/metadata.json')
    if metadata['encoder']!=old_meta['encoder']:raise ValueError('New train encoder recipe differs')
    with np.load(cache/f'features/{encoder}/features.npz',allow_pickle=False) as f:
        if f['train_ids'].tolist()!=[q['example_id'] for q in new_rows]:raise ValueError('New train feature ID mismatch')
        train_x=np.concatenate([features['train'],f['train']],axis=0)
    with np.load(Path(cfg['train_factorial']['new_eval_features'])/'features.npz',allow_pickle=False) as f:new_x=f['train']
    with np.load(source/'dev.npz',allow_pickle=False) as f:dev_counts=f['est'].sum(2);dev_trials=f['est'].shape[2]
    prediction_x={'legacy':features['dev'],'calibration':features['calibration'],'new':new_x}
    settings=deepcopy(r);settings['patience']=r['epochs']+1
    heads=[]
    for profile in read_json(output/'datasets.json')['datasets']:
        n,s=profile['questions'],profile['rollouts'];name=f'n{n}_s{s}';dataset=output/'datasets'/name
        if file_hash(dataset/'labels.npz')!=profile['labels_sha256']:raise ValueError('Corrupt factorial dataset')
        with np.load(dataset/'labels.npz',allow_pickle=False) as f:
            if f['ids'].tolist()!=[q['example_id'] for q in rows[:n]]:raise ValueError('Factorial label/feature alignment differs')
            successes=f['outcomes'].sum(2).astype(np.float32);costs=f['costs']
        members=[]
        for seed in r['seeds']:
            folder=output/'heads'/name/f'seed_{seed}';marker=folder/'model.json'
            identity=fingerprint({'plan':plan['identity'],'labels':profile['labels_sha256'],
                'new_train_features':metadata['sha256'],'seed':seed,'settings':settings})
            if marker.exists():
                desc=read_json(marker)
                if desc['identity']!=identity:raise ValueError('Factorial head identity differs')
                for kind in ['weights','predictions','policies']:
                    ext='json' if kind=='policies' else 'npz'
                    if file_hash(folder/f'{kind}.{ext}')!=desc[kind+'_sha256']:raise ValueError('Corrupt factorial head')
            else:
                spec=dict(kind='neural',encoder=encoder,head='linear',n=n,s=s,seed=seed,alpha=0.,bce_weight=1.)
                def checkpoint(epoch,model,history):
                    if epoch!=r['epochs']:return
                    w={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
                    desc={**spec,'identity':identity,'epoch':epoch,'history':list(history),'outputs':len(costs),
                          'network':{k:r[k] for k in ['hidden_size','dropout']}}
                    p={part:models.predict(w,desc,x,r['device']) for part,x in prediction_x.items()}
                    policies=[calibrate(p['calibration'],costs,b,int(encoder=='dlm')) for b in r['primary_budgets']]
                    if any(v is None for v in policies):raise ValueError('Infeasible factorial head budget')
                    atomic_npz(folder/'weights.npz',**w);atomic_npz(folder/'predictions.npz',**p)
                    atomic_json(folder/'policies.json',policies)
                    desc.update(weights_sha256=file_hash(folder/'weights.npz'),predictions_sha256=file_hash(folder/'predictions.npz'),
                                policies_sha256=file_hash(folder/'policies.json'))
                    atomic_json(marker,desc)
                models.neural_fit(train_x[:n],successes,s,features['dev'],dev_counts,dev_trials,spec,settings,checkpoint_callback=checkpoint)
            with np.load(folder/'predictions.npz',allow_pickle=False) as f:p={k:f[k] for k in f.files}
            members.append({'seed':seed,'predictions':p,'policies':read_json(folder/'policies.json')})
            print('factorial BCE head:',name,seed,flush=True)
        heads.append({'name':name,'n':n,'s':s,'members':members})
    evaluate(cfg,source,eval_root,output,plan,heads,costs)


def evaluate(cfg,source,eval_root,output,plan,heads,costs):
    r=cfg['router'];caps=r['primary_budgets'];counts=plan['counts']
    with np.load(eval_root/'eval.npz',allow_pickle=False) as f:
        y=f['outcomes'].mean(2);ids=f['ids'];is_new=f['is_new']
        if not np.array_equal(f['costs'],costs):raise ValueError('Train/eval NFE differs')
    with np.load(source/'dev.npz',allow_pickle=False) as f:
        est=f['est'].mean(2);np.testing.assert_array_equal(y[~is_new],f['eval'].mean(2))
    old_n,new_n=counts['old_questions'],counts['total_questions'];s0,s1=counts['old_rollouts'],counts['target_rollouts']
    names=[f'n{old_n}_s{s0}',f'n{old_n}_s{s1}',f'n{new_n}_s{s0}',f'n{new_n}_s{s1}']
    pairs=[('equal_additional_budget',names[2],names[1]),('more_questions_S0',names[2],names[0]),
           ('more_rollouts_N0',names[1],names[0]),('more_questions_S1',names[3],names[1]),('more_rollouts_N1',names[3],names[2])]
    results=[];contrasts=[];stored={};cache={}
    for cohort,mask in [('legacy',~is_new),('new',is_new),('combined',np.ones(len(y),bool))]:
        vectors={}
        for head in heads:
            g=[];aa=[];cc=[]
            for member in head['members']:
                p=np.concatenate([member['predictions']['legacy'],member['predictions']['new']])[mask]
                for policy in member['policies']:
                    q=probabilities(policy,p,costs);c=q@costs+int(r['encoders'][0]=='dlm');b=float(c.mean());key=round(b,10)
                    if key not in cache:cache[key]=optimize(est,costs,b,'independent').mean(0)
                    g.append(np.sum((q-cache[key])*y[mask],axis=1));aa.append(np.sum(q*y[mask],axis=1));cc.append(c)
            g=np.asarray(g).reshape(len(head['members']),len(caps),-1);v=g.mean(axis=(0,1));vectors[head['name']]=v
            stored[f"{cohort}_{head['name']}"]=g.mean(0)
            results.append(dict(cohort=cohort,dataset=head['name'],gain_pp=100*float(v.mean()),seed_std_pp=100*float(np.std(g.mean(axis=(1,2)))),
                frontier=[dict(budget_cap=b,mean_nfe=float(np.asarray(cc)[j::len(caps)].mean()),
                    accuracy=float(np.asarray(aa)[j::len(caps)].mean()),gain_pp=100*float(g[:,j].mean())) for j,b in enumerate(caps)]))
        n=int(mask.sum());rng=np.random.default_rng(r['bootstrap_seed']);boot=rng.multinomial(n,np.full(n,1/n),size=r['bootstrap'])/n
        for row in results:
            if row['cohort']==cohort:row['gain_ci_pp']=(100*np.quantile(boot@vectors[row['dataset']],[.025,.975])).tolist()
        for label,a,b in pairs:
            d=vectors[a]-vectors[b]
            contrasts.append(dict(cohort=cohort,contrast=label,a=a,b=b,difference_pp=100*float(d.mean()),
                ci_pp=(100*np.quantile(boot@d,[.025,.975])).tolist(),primary=label=='equal_additional_budget'))
        interaction=(vectors[names[3]]-vectors[names[2]])-(vectors[names[1]]-vectors[names[0]])
        contrasts.append(dict(cohort=cohort,contrast='interaction',difference_pp=100*float(interaction.mean()),
            ci_pp=(100*np.quantile(boot@interaction,[.025,.975])).tolist(),primary=False))
    atomic_npz(output/'per_question.npz',ids=ids,is_new=is_new,**stored)
    report={'results':results,'contrasts':contrasts,'notes':[
        'Four nested train tables, same fixed sigmoid-linear BCE head, epochs/lr/decay/batch/seeds. No model selection on new dev.',
        'All seeds use final epoch weights; early stopping disabled. Larger N has more optimizer updates per epoch.',
        'Primary new-cohort contrast: N1 S0 versus N0 S1, equal extra generation cost in the default design.',
        'Independent fitted only on old est, matched to actual total NFE including DLM features. Calibration stays gold-free and separate.',
        'Paired question bootstrap conditional on trained heads/calibration; seed spread separate. Secondary contrasts unadjusted.',
        'New dev previously informed research; final official test not used. No new oracle est data.']}
    atomic_json(output/'analysis.json',report)
    lines=['# Train N x rollout factorial','',*report['notes'],'','| Cohort | Dataset | Gain (pp) | 95% CI |','|---|---|---:|---|']
    lines += [f"| {v['cohort']} | {v['dataset']} | {v['gain_pp']:.3f} | {v['gain_ci_pp']} |" for v in results]
    lines += ['', '| Cohort | Contrast | Difference (pp) | 95% CI |','|---|---|---:|---|']
    lines += [f"| {v['cohort']} | {v['contrast']} | {v['difference_pp']:+.3f} | {v['ci_pp']} |" for v in contrasts]
    atomic_text(output/'report.md','\n'.join(lines)+'\n')
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for s in [s0,s1]:
        rows=[next(v for v in results if v['cohort']=='new' and v['dataset']==f'n{n}_s{s}') for n in [old_n,new_n]]
        means=np.asarray([v['gain_pp'] for v in rows]);ci=np.asarray([v['gain_ci_pp'] for v in rows])
        ax.errorbar([old_n,new_n],means,yerr=[means-ci[:,0],ci[:,1]-means],fmt='o-',capsize=4,label=f'S={s}')
    ax.set(xlabel='Training questions',ylabel='New-cohort matched-compute gain (pp)');ax.legend();fig.tight_layout()
    fig.savefig(output/'factorial.png',dpi=170);plt.close(fig)
