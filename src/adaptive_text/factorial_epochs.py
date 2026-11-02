"""Head-only trajectories on the largest saved factorial table."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import fcntl

import numpy as np

from .allocation import optimize
from .collection import exclusive
from .io import atomic_json, atomic_text, file_hash, fingerprint, read_json
from .router import models
from .router.data import atomic_npz
from .router.policy import calibrate, probabilities
from .router.trajectory import diagnostics


def run(cfg, source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    saved = read_json(source/'config.resolved.json')
    plan = read_json(source/'preparation.json')
    original = Path(next(p for p in plan['recipe']['inputs'] if p.endswith('/source.json'))).parent
    eval_root = Path(saved['train_factorial']['eval_root']).resolve()
    if any(output == p or output in p.parents or p in output.parents for p in [source, original, eval_root]):
        raise ValueError('Epoch output must be separate from inputs')
    with exclusive(output), ExitStack() as stack:
        for p in sorted({source, original, eval_root}):
            h = stack.enter_context((p/'.writer.lock').open('r'))
            fcntl.flock(h, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return _run(cfg, source, output, saved, plan, original, eval_root)


def _run(cfg, source, output, saved, plan, original, eval_root):
    if not read_json(source/'study.json')['complete']: raise ValueError('Incomplete factorial source')
    r = cfg['router']; epochs = r['trajectory_epochs']; encoder = saved['router']['encoders'][0]
    if 200 not in epochs: raise ValueError('Epoch 200 control is required')
    if epochs[-1] > r['epochs']: raise ValueError('Checkpoints exceed configured epochs')
    for k in ['learning_rate','batch_size','weight_decay','min_delta','seeds','encoders','heads','primary_budgets']:
        if r[k] != saved['router'][k]: raise ValueError('Preserve factorial training setting: '+k)
    counts = plan['counts']; n = counts['total_questions']; s = counts['target_rollouts']
    name = f'n{n}_s{s}'; dataset = source/'datasets'/name
    profile = next(v for v in read_json(source/'datasets.json')['datasets'] if v['questions']==n and v['rollouts']==s)
    if file_hash(dataset/'labels.npz') != profile['labels_sha256']: raise ValueError('Corrupt factorial labels')
    paths = [source/'preparation.json',source/'study.json',dataset/'labels.npz',source/'questions.json',
             original/'dev.npz',original/f'features/{encoder}/features.npz',original/f'features/{encoder}/metadata.json',
             source/f'new_train_features/features/{encoder}/features.npz',source/f'new_train_features/features/{encoder}/metadata.json',
             Path(saved['train_factorial']['new_eval_features'])/'features.npz',eval_root/'eval.npz',eval_root/'eval.json']
    for seed in r['seeds']:
        control = source/'heads'/name/f'seed_{seed}'
        desc = read_json(control/'model.json')
        if file_hash(control/'weights.npz') != desc['weights_sha256']: raise ValueError('Corrupt epoch200 control')
        paths.extend([control/'model.json',control/'weights.npz'])
    hashes = {str(p):file_hash(p) for p in paths}
    for folder in [original/f'features/{encoder}',source/f'new_train_features/features/{encoder}',Path(saved['train_factorial']['new_eval_features'])]:
        if file_hash(folder/'features.npz') != read_json(folder/'metadata.json')['sha256']: raise ValueError('Corrupt features')
    if file_hash(eval_root/'eval.npz') != read_json(eval_root/'eval.json')['eval_sha256']: raise ValueError('Corrupt eval')
    code = [Path(__file__),Path(models.__file__),Path(__file__).parent/'router/policy.py',Path(__file__).parent/'allocation.py',Path(__file__).parent/'router/trajectory.py']
    identity = fingerprint({'inputs':hashes,'router':r,'code':{str(p):file_hash(p) for p in code}})
    marker = output/'identity.json'
    if marker.exists() and read_json(marker)['identity'] != identity: raise ValueError('Epoch inputs/config/code changed')
    atomic_json(marker,{'identity':identity,'inputs':hashes});atomic_json(output/'config.resolved.json',cfg)
    atomic_json(output/'study.json',{'complete':False,'phase':'training'})
    with np.load(dataset/'labels.npz',allow_pickle=False) as f:
        ytrain = f['outcomes'].mean(2); successes = f['outcomes'].sum(2).astype(np.float32); costs = f['costs']; ids = f['ids']
    rows = read_json(source/'questions.json')
    if ids.tolist() != [q['example_id'] for q in rows['train']]: raise ValueError('Label IDs differ')
    features,_ = models.feature_arrays(saved,original,encoder,counts['old_questions'])
    with np.load(source/f'new_train_features/features/{encoder}/features.npz',allow_pickle=False) as f:
        if f['train_ids'].tolist() != ids[counts['old_questions']:].tolist(): raise ValueError('New train feature IDs differ')
        x = np.concatenate([features['train'],f['train']])
    new_folder = Path(saved['train_factorial']['new_eval_features'])
    with np.load(new_folder/'features.npz',allow_pickle=False) as f:new_x=f['train']; new_ids=f['train_ids']
    with np.load(original/'dev.npz',allow_pickle=False) as f:
        est=f['est'].mean(2); old_eval=f['eval'].mean(2); dev_counts=f['est'].sum(2); trials=f['est'].shape[2]
        old_ids=f['ids']
        np.testing.assert_array_equal(f['costs'],costs)
    settings=deepcopy(r);settings.update(epochs=epochs[-1],patience=epochs[-1]+1)
    for seed in r['seeds']:
        targets=[output/'checkpoints'/f'seed_{seed}'/f'epoch_{e}' for e in epochs]
        complete=True
        for target in targets:
            if not (target/'model.json').exists():complete=False;continue
            desc=read_json(target/'model.json')
            if desc['identity']!=identity:raise ValueError('Checkpoint identity differs')
            for kind,ext in [('weights','npz'),('predictions','npz'),('policies','json')]:
                if file_hash(target/f'{kind}.{ext}')!=desc[kind+'_sha256']:raise ValueError('Corrupt checkpoint')
        if complete:continue
        spec=dict(kind='neural',encoder=encoder,head='linear',n=n,s=s,seed=seed,alpha=0.,bce_weight=1.)
        def checkpoint(epoch,model,history):
            if epoch not in epochs:return
            target=output/'checkpoints'/f'seed_{seed}'/f'epoch_{epoch}'
            w={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
            desc={**spec,'identity':identity,'epoch':epoch,'history':list(history),'outputs':len(costs),
                  'network':{k:r[k] for k in ['hidden_size','dropout']}}
            p={part:models.predict(w,desc,z,r['device']) for part,z in [('legacy',features['dev']),('new',new_x),('calibration',features['calibration'])]}
            train_p=models.predict(w,desc,x,r['device'])
            desc['train_diagnostics']=diagnostics(train_p,ytrain,ytrain,costs)
            policies=[calibrate(p['calibration'],costs,b,int(encoder=='dlm')) for b in r['primary_budgets']]
            if any(v is None for v in policies):raise ValueError('Infeasible budget')
            atomic_npz(target/'weights.npz',**w);atomic_npz(target/'predictions.npz',**p);atomic_json(target/'policies.json',policies)
            for kind,ext in [('weights','npz'),('predictions','npz'),('policies','json')]:desc[kind+'_sha256']=file_hash(target/f'{kind}.{ext}')
            atomic_json(target/'model.json',desc)
            print(f'factorial epochs: seed={seed} epoch={epoch}',flush=True)
        models.neural_fit(x,successes,s,features['dev'],dev_counts,trials,spec,settings,checkpoint_callback=checkpoint)
    # Verify the unchanged epoch-200 control for every seed.
    for seed in r['seeds']:
        target=output/'checkpoints'/f'seed_{seed}'/'epoch_200/weights.npz'
        with np.load(target,allow_pickle=False) as f,np.load(source/'heads'/name/f'seed_{seed}'/'weights.npz',allow_pickle=False) as g:
            for k in f.files:np.testing.assert_array_equal(f[k],g[k])
    # Freeze checkpoint selection using old est before loading new dev outcomes.
    candidates=[]
    for e in epochs:
        gains=[]
        for seed in r['seeds']:
            folder=output/'checkpoints'/f'seed_{seed}'/f'epoch_{e}'
            with np.load(folder/'predictions.npz',allow_pickle=False) as f:p=f['legacy']
            for policy in read_json(folder/'policies.json'):
                q=probabilities(policy,p,costs);ind=optimize(est,costs,float((q@costs).mean())+int(encoder=='dlm'),'independent').mean(0)
                gains.append(float(np.mean(np.sum((q-ind)*est,axis=1))))
        candidates.append({'epoch':e,'est_gain':float(np.mean(gains))})
    selection={'epoch':max(candidates,key=lambda v:v['est_gain'])['epoch'],'candidates':candidates,'rule':'mean old-est matched-compute gain; ties choose earlier epoch'}
    if (output/'selection.json').exists() and read_json(output/'selection.json')!=selection:raise ValueError('Frozen selection changed')
    atomic_json(output/'selection.json',selection)
    with np.load(eval_root/'eval.npz',allow_pickle=False) as f:
        y=f['outcomes'].mean(2);is_new=f['is_new'];eval_ids=f['ids']
        np.testing.assert_array_equal(f['costs'],costs);np.testing.assert_array_equal(eval_ids[is_new],new_ids)
        np.testing.assert_array_equal(eval_ids[~is_new],old_ids)
        np.testing.assert_array_equal(y[~is_new],old_eval)
    summaries=[];stored={};utility=[]
    for cohort,mask in [('legacy',~is_new),('new',is_new),('combined',np.ones(len(y),bool))]:
        vectors={};details={}
        for e in epochs:
            gg=[];front=[]
            for seed in r['seeds']:
                folder=output/'checkpoints'/f'seed_{seed}'/f'epoch_{e}'
                with np.load(folder/'predictions.npz',allow_pickle=False) as f:p=np.concatenate([f['legacy'],f['new']])[mask]
                utility.append({'cohort':cohort,'epoch':e,'seed':seed,**diagnostics(p,y[mask],y[mask],costs)})
                gains=[]
                for cap,policy in zip(r['primary_budgets'],read_json(folder/'policies.json')):
                    q=probabilities(policy,p,costs);budget=float((q@costs).mean())+int(encoder=='dlm')
                    ind=optimize(est,costs,budget,'independent').mean(0);g=np.sum((q-ind)*y[mask],axis=1)
                    gains.append(g);front.append({'seed':seed,'budget':cap,'actual_nfe':budget,'accuracy':float(np.sum(q*y[mask],axis=1).mean()),'gain_pp':float(100*g.mean())})
                gg.append(gains)
            gg=np.asarray(gg);vectors[e]=gg.mean(axis=(0,1));details[e]=front
            stored[f'{cohort}_epoch_{e}']=gg.mean(0)
        size=int(mask.sum());rng=np.random.default_rng(r['bootstrap_seed']);boot=rng.multinomial(size,np.full(size,1/size),size=r['bootstrap'])/size
        deltas=np.stack([vectors[e]-vectors[200] for e in epochs]);means=deltas.mean(1)*100
        simultaneous=float(np.quantile(np.max(np.abs(100*boot@deltas.T-means),axis=1),.95))
        for j,e in enumerate(epochs):
            summaries.append({'cohort':cohort,'epoch':e,'gain_pp':float(100*vectors[e].mean()),'change_pp':float(means[j]),
                'change_ci_pp':(100*np.quantile(boot@deltas[j],[.025,.975])).tolist(),
                'simultaneous_change_ci_pp':[float(means[j]-simultaneous),float(means[j]+simultaneous)] if e!=200 else [0.,0.],
                'frontier':details[e]})
    atomic_npz(output/'per_question.npz',ids=eval_ids,is_new=is_new,**stored)
    report={'selection':selection,'summaries':summaries,'utility':utility,'notes':[
        'Exploratory epoch curves; selected checkpoint uses old est only, new dev never selects epoch.',
        'Paired question bootstrap conditional on heads/calibration. Simultaneous intervals cover this epoch grid within each cohort.',
        'Same fixed BCE settings as factorial. Epoch200 weights reproduced exactly. Independent matches actual NFE including features.',
        'New dev already used for research; official test untouched. No generation/scoring/feature extraction.']}
    atomic_json(output/'analysis.json',report)
    lines=['# Factorial head epochs','',*report['notes'],'',f"Old-est selected epoch: {selection['epoch']}",'',
           '| Cohort | Epoch | Gain pp | Change vs200 pp | Paired95% CI |','|---|---:|---:|---:|---|']
    lines += [f"| {v['cohort']} | {v['epoch']} | {v['gain_pp']:.4f} | {v['change_pp']:+.4f} | {v['change_ci_pp']} |" for v in summaries]
    atomic_text(output/'report.md','\n'.join(lines)+'\n')
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for cohort in ['legacy','new','combined']:
        rows=[v for v in summaries if v['cohort']==cohort]
        ax.plot(epochs,[v['gain_pp'] for v in rows],'o-',label=cohort)
    ax.axvline(200,color='gray',linestyle='--');ax.set(xlabel='Epoch',ylabel='Matched-compute gain (pp)',xscale='log');ax.legend();fig.tight_layout();fig.savefig(output/'epochs.png',dpi=180);plt.close(fig)
    atomic_json(output/'study.json',{'complete':True,'identity':identity})
