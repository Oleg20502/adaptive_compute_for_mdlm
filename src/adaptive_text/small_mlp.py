"""Compact BCE MLPs on saved factorial data; no new model generations."""
from contextlib import ExitStack
from copy import deepcopy
import fcntl
from pathlib import Path
import os
import tempfile
import time

import numpy as np
import torch

from . import boosting_data
from .boosting_study import diagnostics,gains
from .collection import exclusive
from .io import atomic_json,atomic_text,environment,file_hash,fingerprint,read_json
from .router import models
from .router.data import atomic_npz
from .router.policy import calibrate


def checkpoint_dir(output,group,seed,epoch):
    return output/'runs'/group/f'seed_{seed}'/f'epoch_{epoch}'


def train(cfg,data,output,identity):
    r=cfg['router'];m=cfg['small_mlp'];epochs=m['checkpoints'];index=[]
    settings=deepcopy(r);settings.update(epochs=epochs[-1],patience=epochs[-1]+1)
    for hidden in m['hidden_sizes']:
        for wd in m['weight_decays']:
            group=f'h{hidden}_wd{wd:g}'
            for seed in r['seeds']:
                targets=[checkpoint_dir(output,group,seed,e) for e in epochs];complete=True
                for target in targets:
                    if not (target/'model.json').exists():complete=False;continue
                    desc=read_json(target/'model.json')
                    if desc['identity']!=identity:raise ValueError('MLP checkpoint identity differs')
                    for kind,ext in [('weights','npz'),('predictions','npz'),('policies','json')]:
                        if file_hash(target/f'{kind}.{ext}')!=desc[kind+'_sha256']:raise ValueError('Corrupt MLP checkpoint')
                if not complete:
                    local={**settings,'hidden_size':hidden,'weight_decay':wd}
                    spec=dict(kind='neural',encoder=data['encoder'],head='mlp',n=data['n'],s=data['s'],seed=seed,alpha=0.,bce_weight=1.)
                    started=time.perf_counter()
                    def save(epoch,model,history):
                        if epoch not in epochs:return
                        target=checkpoint_dir(output,group,seed,epoch)
                        w={k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
                        desc={**spec,'identity':identity,'epoch':epoch,'weight_decay':wd,'outputs':3,
                              'network':{'hidden_size':hidden,'dropout':r['dropout']},'history':list(history),
                              'parameter_count':sum(v.numel() for v in model.parameters()),'elapsed_seconds':time.perf_counter()-started}
                        p={part:models.predict(w,desc,x,r['device']) for part,x in data['arrays'].items()}
                        desc['train_diagnostics']=diagnostics(p['train'],data['targets'],'bce')
                        desc['old_est_diagnostics']=diagnostics(p['legacy'],data['est'],'bce')
                        policies=[calibrate(p['calibration'],data['costs'],cap,data['overhead']) for cap in r['primary_budgets']]
                        if any(v is None for v in policies):raise ValueError('Infeasible MLP policy')
                        atomic_npz(target/'weights.npz',**w);atomic_npz(target/'predictions.npz',**p);atomic_json(target/'policies.json',policies)
                        for kind,ext in [('weights','npz'),('predictions','npz'),('policies','json')]:desc[kind+'_sha256']=file_hash(target/f'{kind}.{ext}')
                        atomic_json(target/'model.json',desc)
                        print(f'small MLP: {group} seed={seed} epoch={epoch}',flush=True)
                    # Old-est BCE is diagnostic only: no best-state restoration/early stop.
                    models.neural_fit(data['arrays']['train'],(data['targets']*data['s']).astype(np.float32),data['s'],
                        data['arrays']['legacy'],data['est'],1,spec,local,checkpoint_callback=save)
                index.append({'group':group,'hidden':hidden,'weight_decay':wd,'seed':seed})
    atomic_json(output/'model_index.json',index);return index


def members(output,index,group,epoch):
    result=[]
    for row in index:
        if row['group']!=group:continue
        folder=checkpoint_dir(output,group,row['seed'],epoch)
        with np.load(folder/'predictions.npz',allow_pickle=False) as f:p={k:f[k] for k in f.files}
        result.append({'seed':row['seed'],'scores':p,'policies':read_json(folder/'policies.json')})
    return result


def select(cfg,data,index,output):
    candidates=[]
    for group in sorted({v['group'] for v in index}):
        spec=next(v for v in index if v['group']==group)
        for epoch in cfg['small_mlp']['checkpoints']:
            mm=members(output,index,group,epoch);values=[]
            for member in mm:
                g,_=gains(member['scores']['legacy'],member['policies'],data['est'],data['est'],data['costs'],data['overhead'])
                values.append(float(g.mean()))
            candidates.append({'group':group,'hidden':spec['hidden'],'weight_decay':spec['weight_decay'],'epoch':epoch,
                               'old_est_gain_pp':100*float(np.mean(values))})
    key=lambda v:(-v['old_est_gain_pp'],v['epoch'],v['hidden'],-v['weight_decay'])
    winners={f'hidden_{h}':min([v for v in candidates if v['hidden']==h],key=key) for h in cfg['small_mlp']['hidden_sizes']}
    winners['selected']=min(candidates,key=key)
    result={'primary':'selected','winners':winners,'candidates':candidates,
            'rule':'Mean old-est routing gain over seeds/budgets; ties prefer earlier epoch, smaller head, stronger decay.'}
    marker=output/'selection.json'
    if marker.exists():
        saved=read_json(marker)
        if saved['winners'].keys()!=winners.keys() or len(saved['candidates'])!=len(candidates):raise ValueError('Frozen MLP selection changed')
        for old,new in zip(saved['candidates'],candidates):
            for k in old:
                if k=='old_est_gain_pp':
                    if not np.isclose(old[k],new[k],atol=1e-12,rtol=0):raise ValueError('Frozen MLP selection criterion changed')
                elif old[k]!=new[k]:raise ValueError('Frozen MLP candidates changed')
        for family in winners:
            if any(saved['winners'][family][k]!=winners[family][k] for k in ['group','epoch']):raise ValueError('Frozen MLP winner changed')
        return saved
    atomic_json(marker,result);return result


def evaluate(cfg,data,index,selection,output,notes=None):
    y=boosting_data.load_evaluation(data);r=cfg['router'];results=[];contrasts=[];utility=[];stored={}
    groups={'linear':data['baselines']}
    groups.update({family:members(output,index,row['group'],row['epoch']) for family,row in selection['winners'].items()})
    families=list(selection['winners'])
    for cohort,mask in [('legacy',~data['is_new']),('new',data['is_new']),('combined',np.ones(len(y),bool))]:
        vectors={}
        for family,mm in groups.items():
            gg=[];front=[]
            for member in mm:
                p=np.concatenate([member['scores']['legacy'],member['scores']['new']])[mask]
                g,f=gains(p,member['policies'],y[mask],data['est'],data['costs'],data['overhead']);gg.append(g)
                front.extend([{'seed':member['seed'],**v} for v in f])
                utility.append({'cohort':cohort,'family':family,'seed':member['seed'],**diagnostics(p,y[mask],'bce')})
            gg=np.asarray(gg);vectors[family]=gg.mean(axis=(0,1));stored[f'{cohort}_{family}']=gg.mean(0)
            results.append({'cohort':cohort,'family':family,'gain_pp':100*float(gg.mean()),
                            'seed_std_pp':float(np.std(100*gg.mean(axis=(1,2)))),'frontier':front})
        n=int(mask.sum());boot=np.random.default_rng(r['bootstrap_seed']).multinomial(n,np.full(n,1/n),size=r['bootstrap'])/n
        delta=np.stack([vectors[f]-vectors['linear'] for f in families]);means=100*delta.mean(1)
        critical=float(np.quantile(np.max(np.abs(100*boot@delta.T-means),axis=1),.95))
        for row in results:
            if row['cohort']==cohort:row['gain_ci_pp']=(100*np.quantile(boot@vectors[row['family']],[.025,.975])).tolist()
        for j,family in enumerate(families):
            contrasts.append({'cohort':cohort,'family':family,'difference_pp':float(means[j]),
                'ci_pp':(100*np.quantile(boot@delta[j],[.025,.975])).tolist(),
                'simultaneous_ci_pp':[float(means[j]-critical),float(means[j]+critical)],
                'primary':cohort=='new' and family=='selected'})
    atomic_npz(output/'per_question.npz',ids=data['ids'],is_new=data['is_new'],**stored)
    report={'selection':selection,'results':results,'contrasts':contrasts,'utility':utility,'notes':[
        'Frozen embeddings, same N/S/BCE and saved fixed-epoch linear control as the factorial study.',
        'MLP architecture: LayerNorm -> Linear(hidden) -> GELU -> Dropout -> Linear(3) -> sigmoid.',
        'Global primary selection and each-width secondary selection use old est only, frozen before expanded-dev outcomes are loaded.',
        'Fixed epoch weights, no early stopping/best-state restoration. Calibration is separate and gold-free.',
        'Independent matched to actual total NFE including frozen features; raw accuracy between policies at different actual NFE is not a fixed-compute contrast.',
        'Question bootstrap conditional on heads/calibration; simultaneous intervals cover the selected-width contrasts within each cohort.',
        'New dev was already used for research; official test untouched. No generation/scoring/feature extraction.']}
    if notes is not None:report['notes']=notes
    atomic_json(output/'analysis.json',report)
    lines=['# Small MLP router study','',*report['notes'],'','| Cohort | Head | Gain pp | Change vs linear pp | Paired95% CI |','|---|---|---:|---:|---|']
    for row in results:
        c=next((v for v in contrasts if v['cohort']==row['cohort'] and v['family']==row['family']),None)
        lines.append(f"| {row['cohort']} | {row['family']} | {row['gain_pp']:.4f} | {c['difference_pp'] if c else 0} | {c['ci_pp'] if c else 'control'} |")
    atomic_text(output/'report.md','\n'.join(lines)+'\n');plot(report,output,include_selected=notes is not None)


def plot(report,output,include_selected=False):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4));families=[f for f in report['selection']['winners'] if f!='selected']
    if include_selected:families=['selected',*families]
    for family in ['linear',*families]:
        row=next(v for v in report['results'] if v['cohort']=='new' and v['family']==family)
        caps=sorted({v['budget_cap'] for v in row['frontier']})
        axes[0].plot(caps,[np.mean([v['gain_pp'] for v in row['frontier'] if v['budget_cap']==cap]) for cap in caps],'o-',label=family)
    for j,family in enumerate(families):
        row=next(v for v in report['contrasts'] if v['cohort']=='new' and v['family']==family);m=row['difference_pp'];lo,hi=row['ci_pp']
        axes[1].errorbar(m,j,xerr=[[m-lo],[hi-m]],fmt='o',capsize=4)
    axes[0].set(xlabel='Nominal cap (baseline matched to actual NFE)',ylabel='Gain (pp)');axes[0].legend()
    axes[1].set(yticks=np.arange(len(families)),yticklabels=families,xlabel='Change vs linear (pp)');axes[1].axvline(0,color='gray',linestyle='--')
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for group in sorted({v['group'] for v in report['selection']['candidates']}):
        rows=[v for v in report['selection']['candidates'] if v['group']==group]
        ax.plot([v['epoch'] for v in rows],[v['old_est_gain_pp'] for v in rows],'o-',label=group)
    ax.set(xlabel='Epoch',ylabel='Old-est matched-compute gain (pp)',xscale='log');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'selection_curves.png',dpi=180);plt.close(fig)


def run(cfg,source,output):
    source,original,eval_root,saved,_=boosting_data.locations(source);output=Path(output).resolve();roots={source,original,eval_root}
    if any(output==p or output in p.parents or p in output.parents for p in roots):raise ValueError('Separate small-MLP output from inputs')
    with exclusive(output),ExitStack() as stack:
        for p in sorted(roots):
            handle=stack.enter_context((p/'.writer.lock').open('r'));fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
        try:
            if cfg['router']['heads']!=['mlp']:raise ValueError('Small-MLP study requires MLP heads')
            for key in ['learning_rate','batch_size']:
                if cfg['router'][key]!=saved['router'][key]:raise ValueError('Preserve factorial optimizer setting: '+key)
            if cfg['small_mlp']['checkpoints'][-1]>cfg['router']['epochs']:raise ValueError('MLP checkpoints exceed epochs')
            data=boosting_data.load_inputs(cfg,source)
            files=[Path(__file__),Path(boosting_data.__file__),Path(models.__file__),Path(__file__).with_name('boosting_study.py'),
                   Path(__file__).parent/'router/features.py',Path(__file__).parent/'router/policy.py',Path(__file__).with_name('allocation.py')]
            identity=fingerprint({'inputs':data['hashes'],'config':cfg,'torch':torch.__version__,'code':{str(p):file_hash(p) for p in files}})
            marker=output/'identity.json'
            if marker.exists() and read_json(marker)['identity']!=identity:raise ValueError('Small-MLP inputs/config/code changed')
            atomic_json(marker,{'identity':identity,'inputs':data['hashes']});atomic_json(output/'config.resolved.json',cfg)
            if not (output/'environment.json').exists():atomic_json(output/'environment.json',environment())
            atomic_json(output/'study.json',{'complete':False,'phase':'training'})
            index=train(cfg,data,output,identity);selection=select(cfg,data,index,output)
            atomic_json(output/'study.json',{'complete':False,'phase':'selected-evaluation'})
            evaluate(cfg,data,index,selection,output)
            atomic_json(output/'study.json',{'complete':True,'identity':identity})
        except BaseException as exc:
            atomic_json(output/'study.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'});raise
