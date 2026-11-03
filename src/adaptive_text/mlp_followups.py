"""Blend saved heads now; train a dropout sweep only on explicit command."""
from contextlib import ExitStack
from copy import deepcopy
import fcntl
from pathlib import Path

import numpy as np
import torch

from . import boosting_data,small_mlp
from .boosting_study import gains
from .collection import exclusive
from .io import atomic_json,atomic_text,environment,file_hash,fingerprint,read_json
from .router.data import atomic_npz
from .router.policy import calibrate


def blend_scores(linear,mlp,alpha):
    if alpha==0:return np.array(linear,copy=True)
    if alpha==1:return np.array(mlp,copy=True)
    return (1-alpha)*np.asarray(linear,dtype=float)+alpha*np.asarray(mlp,dtype=float)


def verify_reference(cfg,data,reference):
    if not read_json(reference/'study.json')['complete']:raise ValueError('Incomplete MLP reference')
    ref_id=read_json(reference/'identity.json')
    if ref_id['inputs']!=data['hashes']:raise ValueError('Reference MLP uses different data/features/linear controls')
    saved=read_json(reference/'config.resolved.json')
    for k in ['seeds','learning_rate','batch_size','encoders','primary_budgets']:
        if cfg['router'][k]!=saved['router'][k]:raise ValueError('Preserve MLP reference setting: '+k)
    selection=read_json(reference/'selection.json')
    return saved,selection,ref_id['identity']


def verify_checkpoint(folder,identity):
    desc=read_json(folder/'model.json')
    if desc['identity']!=identity:raise ValueError('Reference checkpoint identity differs')
    paths=[folder/'model.json']
    for kind,ext in [('weights','npz'),('predictions','npz'),('policies','json')]:
        p=folder/f'{kind}.{ext}'
        if file_hash(p)!=desc[kind+'_sha256']:raise ValueError('Corrupt reference checkpoint')
        paths.append(p)
    return {str(p):file_hash(p) for p in paths}


def freeze_selection(output,winners,candidates,rule):
    value={'primary':'selected','winners':winners,'candidates':candidates,'rule':rule}
    p=output/'selection.json'
    if p.exists():
        old=read_json(p)
        for k in ['winners','candidates']:
            # Ignore sub-picopoint BLAS/LP rounding, preserve original decisions.
            def canonical(v):
                if isinstance(v,dict):return {a:canonical(b) for a,b in v.items()}
                if isinstance(v,list):return [canonical(b) for b in v]
                if isinstance(v,float):return round(v,10)
                return v
            if canonical(old[k])!=canonical(value[k]):raise ValueError('Frozen followup selection changed')
        return old
    atomic_json(p,value);return value


def blend(cfg,data,reference,ref_selection,output,identity):
    chosen=ref_selection['winners']['selected'];rows=[];index=[]
    ref={m['seed']:m for m in small_mlp.members(reference,read_json(reference/'model_index.json'),chosen['group'],chosen['epoch'])}
    for alpha in cfg['mlp_followup']['blend_weights']:
        group=f'alpha_{alpha:g}';values=[]
        for baseline in data['baselines']:
            seed=baseline['seed'];p={part:blend_scores(baseline['scores'][part],ref[seed]['scores'][part],alpha) for part in ['legacy','new','calibration']}
            policies=[calibrate(p['calibration'],data['costs'],b,data['overhead']) for b in cfg['router']['primary_budgets']]
            if any(v is None for v in policies):raise ValueError('Infeasible blend')
            folder=small_mlp.checkpoint_dir(output,group,seed,1)
            atomic_npz(folder/'predictions.npz',**p);atomic_json(folder/'policies.json',policies)
            atomic_json(folder/'model.json',{'identity':identity,'alpha':alpha,'reference':chosen,'seed':seed,
                'predictions_sha256':file_hash(folder/'predictions.npz'),'policies_sha256':file_hash(folder/'policies.json')})
            g,_=gains(p['legacy'],policies,data['est'],data['est'],data['costs'],data['overhead']);values.append(float(g.mean()))
            index.append({'group':group,'seed':seed,'alpha':alpha})
        rows.append({'group':group,'epoch':1,'alpha':alpha,'old_est_gain_pp':100*float(np.mean(values))})
    winner=min(rows,key=lambda v:(-v['old_est_gain_pp'],v['alpha']))
    selection=freeze_selection(output,{'selected':winner,'pure_mlp':next(v for v in rows if v['alpha']==1)},rows,
        'One alpha for all K/budgets/seeds; maximum old-est routing gain; ties choose smaller MLP contribution.')
    atomic_json(output/'model_index.json',index)
    return index,selection


def dropout(cfg,data,reference,saved,ref_identity,output,identity):
    m=cfg['small_mlp'];reference_index=read_json(reference/'model_index.json');index=[]
    for p in cfg['mlp_followup']['dropouts']:
        local=deepcopy(cfg);local['router']['dropout']=p
        if p==saved['router']['dropout']:
            root=reference;stage_index=reference_index
        else:
            root=output/'stages'/f'dropout_{p:g}'
            root.mkdir(parents=True,exist_ok=True)
            stage_index=small_mlp.train(local,data,root,fingerprint([identity,p]))
        for row in stage_index:
            if row['hidden'] not in m['hidden_sizes'] or row['weight_decay'] not in m['weight_decays']:continue
            for e in m['checkpoints']:
                folder=small_mlp.checkpoint_dir(root,row['group'],row['seed'],e)
                expected=ref_identity if root==reference else fingerprint([identity,p])
                verify_checkpoint(folder,expected)
            group=f'p{p:g}__{row["group"]}';alias=output/'runs'/group
            alias.parent.mkdir(parents=True,exist_ok=True);target=(root/'runs'/row['group']).resolve()
            if alias.is_symlink():
                if alias.resolve()!=target:raise ValueError('Dropout artifact link changed')
            elif alias.exists():raise ValueError('Unexpected dropout artifact directory')
            else:alias.symlink_to(target,target_is_directory=True)
            index.append({**row,'group':group,'dropout':p})
    candidates=[]
    for group in sorted({v['group'] for v in index}):
        spec=next(v for v in index if v['group']==group)
        for epoch in m['checkpoints']:
            mm=small_mlp.members(output,index,group,epoch);scores=[]
            for member in mm:
                g,_=gains(member['scores']['legacy'],member['policies'],data['est'],data['est'],data['costs'],data['overhead']);scores.append(float(g.mean()))
            candidates.append({'group':group,'epoch':epoch,'dropout':spec['dropout'],'hidden':spec['hidden'],
                               'weight_decay':spec['weight_decay'],'old_est_gain_pp':100*float(np.mean(scores))})
    key=lambda v:(-v['old_est_gain_pp'],v['epoch'],v['hidden'],v['dropout'])
    winners={f'dropout_{p:g}':min([v for v in candidates if v['dropout']==p],key=key) for p in cfg['mlp_followup']['dropouts']}
    winners['selected']=min(candidates,key=key)
    selection=freeze_selection(output,winners,candidates,'Old-est gain; ties prefer earlier epoch, narrower head, smaller dropout.')
    atomic_json(output/'model_index.json',index);return index,selection


def run(cfg,source,output,mode):
    source,original,eval_root,_,_=boosting_data.locations(source)
    reference=Path(cfg['mlp_followup']['reference_root']).resolve();output=Path(output).resolve();roots={source,original,eval_root,reference}
    if mode not in ['blend','dropout']:raise ValueError('Unknown MLP followup')
    if any(output==p or output in p.parents or p in output.parents for p in roots):raise ValueError('Separate followup output from inputs')
    with exclusive(output),ExitStack() as stack:
        for p in sorted(roots):
            h=stack.enter_context((p/'.writer.lock').open('r'));fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB)
        data=boosting_data.load_inputs(cfg,source);saved,ref_selection,ref_identity=verify_reference(cfg,data,reference)
        hashes={str(reference/name):file_hash(reference/name) for name in ['identity.json','selection.json','config.resolved.json','model_index.json']}
        chosen=ref_selection['winners']['selected']
        if mode=='blend':
            for seed in cfg['router']['seeds']:hashes.update(verify_checkpoint(small_mlp.checkpoint_dir(reference,chosen['group'],seed,chosen['epoch']),ref_identity))
        else:
            if cfg['small_mlp']['checkpoints'][-1]>cfg['router']['epochs']:raise ValueError('Dropout checkpoints exceed epochs')
            for key in ['hidden_sizes','weight_decays','checkpoints']:
                if not set(cfg['small_mlp'][key]).issubset(saved['small_mlp'][key]):raise ValueError('Cached dropout control does not cover '+key)
            if saved['router']['dropout'] not in cfg['mlp_followup']['dropouts']:raise ValueError('Include the previous dropout control')
            for row in read_json(reference/'model_index.json'):
                if row['hidden'] in cfg['small_mlp']['hidden_sizes'] and row['weight_decay'] in cfg['small_mlp']['weight_decays']:
                    for e in cfg['small_mlp']['checkpoints']:hashes.update(verify_checkpoint(small_mlp.checkpoint_dir(reference,row['group'],row['seed'],e),ref_identity))
        files=[Path(__file__),Path(small_mlp.__file__),Path(boosting_data.__file__),Path(__file__).parent/'router/models.py',
               Path(__file__).parent/'router/policy.py',Path(__file__).with_name('boosting_study.py'),Path(__file__).with_name('allocation.py')]
        identity=fingerprint({'mode':mode,'config':cfg,'inputs':data['hashes'],'reference':hashes,'torch':torch.__version__,
                              'code':{str(p):file_hash(p) for p in files}})
        marker=output/'identity.json'
        if marker.exists() and read_json(marker)['identity']!=identity:raise ValueError('Followup recipe changed')
        atomic_json(marker,{'identity':identity,'reference_hashes':hashes,'mode':mode});atomic_json(output/'config.resolved.json',cfg)
        if not (output/'environment.json').exists():atomic_json(output/'environment.json',environment())
        atomic_json(output/'study.json',{'complete':False,'phase':'construction' if mode=='blend' else 'training'})
        if mode=='blend':index,selection=blend(cfg,data,reference,ref_selection,output,identity)
        else:index,selection=dropout(cfg,data,reference,saved,ref_identity,output,identity)
        notes=['Exploratory development followup; frozen N4096 S128 data/features and linear control; official test untouched.',
               'All mixture/dropout/width/epoch decisions fixed on old est before expanded-dev outcomes are read.',
               'Calibration is separate, recalibrated after probability mixing. Independent matches actual NFE including one shared feature pass.',
               'Question bootstrap conditional on heads/calibration; simultaneous intervals cover displayed contrasts per cohort.',
               'Probability blend alpha=0 is exact linear, alpha=1 the previously old-est-selected MLP. No extra encoder pass.',
               'Dropout0.1 control reuses saved checkpoints; other dropout trajectories trained with fixed BCE/decay and no early stopping.']
        atomic_json(output/'study.json',{'complete':False,'phase':'selected-evaluation'})
        small_mlp.evaluate(cfg,data,index,selection,output,notes=notes)
        title='# Probability blend followup' if mode=='blend' else '# MLP dropout followup'
        atomic_text(output/'report.md',(output/'report.md').read_text().replace('# Small MLP router study',title,1))
        plot_selection(selection,output,mode)
        atomic_json(output/'study.json',{'complete':True,'identity':identity,'mode':mode})


def plot_selection(selection,output,mode):
    # Quality-vs-alpha is old-est only; no retrospective selection on new dev.
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-text-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4));rows=selection['candidates']
    if mode=='blend':ax.plot([v['alpha'] for v in rows],[v['old_est_gain_pp'] for v in rows],'o-');ax.set_xlabel('MLP probability weight alpha')
    else:
        for group in sorted({v['group'] for v in rows}):
            rr=[v for v in rows if v['group']==group];ax.plot([v['epoch'] for v in rr],[v['old_est_gain_pp'] for v in rr],'o-',label=group)
        ax.set(xlabel='Epoch',xscale='log');ax.legend(fontsize=7)
    ax.set_ylabel('Old-est matched-compute gain (pp)');fig.tight_layout();fig.savefig(output/'selection_curves.png',dpi=180);plt.close(fig)
