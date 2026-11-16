"""Three-grid DUO first-forward features and head sweep; no routed generation."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

from .collection import exclusive
from .deterministic_allocation import independent_stats
from .deterministic_analysis import atomic_npz
from .duo_router_features import feature_jobs, read_shard, assemble
from .io import atomic_json, file_hash, fingerprint, read_json
from .mdlm_data import immutable_json, validate_parts
from .multigpu import GeneratorGroup
from .pipeline import _termination_handler
from .router.policy import calibrate, probabilities
from .stochastic_router_heads import variants, fit_one, ridge_controls, folder, checked, predict_checkpoint
from .stochastic_router_study import candidates


def configuration(path):
    s=yaml.safe_load(Path(path).read_text())
    required={'dataset_root','devices','device','feature_draws','feature_batch_size','feature_seed',
        'grids','seeds','checkpoints','learning_rate','batch_size','linear_decays','mlp_hidden',
        'mlp_dropout','mlp_decays','ridge_lambdas','primary_budgets','budget_step','bootstrap','bootstrap_seed'}
    if set(s)!=required:raise ValueError('Unknown/missing DUO router settings')
    if s['grids']!={'k8_16_32':[8,16,32],'k8_16_32_64':[8,16,32,64],'k16_32_64':[16,32,64]}:
        raise ValueError('Expected the three agreed DUO grids')
    if s['device'] not in ['cuda','cpu']:raise ValueError('Invalid device')
    for key in ['devices','seeds','checkpoints','linear_decays','mlp_hidden','mlp_dropout','mlp_decays','ridge_lambdas','primary_budgets']:
        if not isinstance(s[key],list) or not s[key] or len(set(s[key]))!=len(s[key]):raise ValueError('Invalid '+key)
    if any(not isinstance(d,str) or not d.strip() for d in s['devices']):raise ValueError('Invalid CUDA devices')
    for key in ['feature_draws','feature_batch_size','feature_seed','batch_size','budget_step','bootstrap','bootstrap_seed']:
        if type(s[key]) is not int or s[key]<1:raise ValueError('Invalid '+key)
    for key in ['seeds','checkpoints','mlp_hidden']:
        if any(type(v) is not int or v<1 for v in s[key]):raise ValueError('Invalid '+key)
    if s['checkpoints']!=sorted(s['checkpoints']):raise ValueError('Checkpoints must increase')
    if not np.isfinite(s['learning_rate']) or s['learning_rate']<=0:raise ValueError('Invalid learning_rate')
    for key in ['linear_decays','mlp_decays','ridge_lambdas','mlp_dropout']:
        if any(not np.isfinite(v) or v<0 or (key=='mlp_dropout' and v>=1) for v in s[key]):raise ValueError('Invalid '+key)
    if any(type(v) is not int or v<16 or v>32 for v in s['primary_budgets']):raise ValueError('Primary caps must be common to all grids')
    for ks in s['grids'].values():
        if not set(s['primary_budgets']).issubset(range(min(ks),max(ks)+1,s['budget_step'])):
            raise ValueError('Primary cap absent from frontier')
    return s


def verified_dataset(s):
    root=Path(s['dataset_root']).resolve();state=read_json(root/'study.json')
    if not state['complete']:raise ValueError('DUO dataset incomplete')
    for name in ['train.npz','dev.npz','frozen_data.json']:
        if file_hash(root/name)!=state['artifacts'][name]:raise ValueError('Dataset hash mismatch: '+name)
    snap=read_json(root/'frozen_data.json');validate_parts(snap['parts'],snap['cohorts'])
    cfg=read_json(root/'config.resolved.json');g=cfg['generation']
    if g['sampler']!='ancestral' or g['temperature']!=.1 or g['budgets']!=[8,16,32,64]:
        raise ValueError('Expected DUO T0.1 K8/16/32/64')
    backend=read_json(root/'source_backend.json')
    if cfg['backend']['kind']!='mock' and backend.get('model_kind')!='undistilled_duo':
        raise ValueError('Expected DUO checkpoint')
    with np.load(root/'train.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();rewards=z['rewards'].copy()
        if z['costs'].tolist()!=[8,16,32,64]:raise ValueError('Train costs differ')
    if ids!=[q['example_id'] for q in snap['parts']['train']] or rewards.shape!=(len(ids),4,128):
        raise ValueError('Expected complete protected train S128')
    if not np.all((rewards==0)|(rewards==1)):raise ValueError('Nonbinary train')
    with np.load(root/'dev.npz',allow_pickle=False) as z:
        if z['ids'].tolist()!=[q['example_id'] for q in snap['parts']['dev']] or z['costs'].tolist()!=[8,16,32,64]:
            raise ValueError('Dev IDs/costs differ')
        if z['est'].shape!=(len(z['ids']),4,256) or z['eval'].shape!=(len(z['ids']),4,128):
            raise ValueError('Expected dev est256/eval128')
        if not np.array_equal(z['is_legacy'],np.isin(z['ids'],snap['cohorts']['legacy'])):raise ValueError('Cohorts differ')
        for pool in ['est','eval']:
            if not np.all((z[pool]==0)|(z[pool]==1)):raise ValueError('Nonbinary dev')
    return root,snap,cfg


def load_data(s,output,grid,evaluation=False):
    root=Path(s['dataset_root']).resolve();output=Path(output)
    ready=read_json(output/'features_ready.json')
    if file_hash(output/'features.npz')!=ready['sha256']:raise ValueError('Feature hash differs')
    snap=read_json(root/'frozen_data.json');draws=s['feature_draws']
    with np.load(output/'features.npz',allow_pickle=False) as z:
        features={k:z[k].copy() for k in ['train','calibration','dev']}
        for key in features:
            if z[key+'_ids'].tolist()!=[q['example_id'] for q in snap['parts'][key]]:raise ValueError('Feature IDs differ')
            if features[key].shape[:2]!=(len(z[key+'_ids']),draws) or not np.isfinite(features[key]).all():
                raise ValueError('Invalid feature shape/values')
    train=features['train'].reshape(-1,features['train'].shape[-1])
    mean=train.mean(0,dtype=np.float64);scale=np.maximum(train.std(0,dtype=np.float64),1e-6)
    features={k:np.asarray((v-mean)/scale,np.float32) for k,v in features.items()}
    indices=[[8,16,32,64].index(k) for k in s['grids'][grid]]
    with np.load(root/'train.npz',allow_pickle=False) as z:target=z['rewards'][:,indices].mean(2)
    with np.load(root/'dev.npz',allow_pickle=False) as z:
        legacy=z['is_legacy'].copy();ids=z['ids'].copy();est=z['est'][:,indices].mean(2)
        # Eval is intentionally loaded only after selection has been frozen.
        truth=z['eval'][:,indices].mean(2) if evaluation else None
    flat=lambda x:x.reshape(-1,x.shape[-1])
    arrays=dict(train=flat(features['train']),calibration=flat(features['calibration']),
                legacy=flat(features['dev'][legacy]),new=flat(features['dev'][~legacy]))
    return dict(arrays=arrays,train=np.repeat(target,draws,axis=0),
        legacy=np.repeat(est[legacy],draws,axis=0),est=est,test=truth,
        ids=ids,is_legacy=legacy,costs=np.asarray(s['grids'][grid],float),mean=mean,scale=scale)


def choose(s,data,target,identity):
    rows=[];costs=data['costs'];truth=data['legacy'];baseline=truth.mean(0)
    for row in candidates(s):
        gains=[]
        for seed in row['seeds']:
            path=folder(target,row['group'],seed,row['epoch']);checked(path,identity)
            with np.load(path/'predictions.npz',allow_pickle=False) as z:
                pred=z['legacy'];cal=z['calibration']
            for cap in s['primary_budgets']:
                q=probabilities(calibrate(cal,costs,cap,0),pred,costs)
                actual=float(np.mean(q@costs))
                _,_,mix=independent_stats(baseline,costs,np.array([actual]))
                gains.append(float(np.mean(np.sum(q*truth,1)-truth@mix[0,0])))
        rows.append(dict(**row,legacy_gain_pp=100*float(np.mean(gains))))
    rank=lambda r:(-r['legacy_gain_pp'],r['epoch'],r['group'])
    choices={'selected':min(rows,key=rank)}
    for head in ['linear','mlp','ridge']:
        values=[r for r in rows if r['variant']['head']==head]
        if values:choices[head]=min(values,key=rank)
    result=dict(identity=identity,choices=choices,candidates=rows,
        rule='Legacy512 est256; mean gain over declared primary caps, seeds and feature draws. No new outcomes in selection.',
        preliminary=True)
    immutable_json(Path(target)/'selection.json',result)
    return result


def evaluate(s,data,target,identity,selection):
    from .allocation import optimize
    target=Path(target);costs=data['costs'];draws=s['feature_draws']
    caps=list(range(int(costs.min()),int(costs.max())+1,s['budget_step']))
    legacy=data['is_legacy'];truth=data['test'];ind_est=data['est'][legacy].mean(0)
    full_x=np.concatenate([data['arrays']['legacy'],data['arrays']['new']])
    report=dict(protocol='DUO-T0.1-first-forward-router-tabular-proxy',K=costs.tolist(),
        primary_budgets=s['primary_budgets'],incremental_feature_nfe=0,
        note='Preliminary prompt-marginal utility-table estimate. Not real routed decoding; features depend on initial noise. Fixed heads/selection/calibration bootstrap, resampling questions only.',
        choices=selection['choices'],cohorts={})
    export={};metrics={}
    for alias,choice in selection['choices'].items():
        key=choice['group']+f"_e{choice['epoch']}"
        if key not in metrics:
            accuracy=[];compute=[];members=[]
            for seed in choice['seeds']:
                path=folder(target,choice['group'],seed,choice['epoch'])
                pred=predict_checkpoint(path,full_x,s['device'],identity)
                with np.load(path/'predictions.npz',allow_pickle=False) as z:cal=z['calibration'].copy()
                policies=[calibrate(cal,costs,cap,0) for cap in caps]
                q=np.asarray([probabilities(p,pred,costs) for p in policies])
                q=q.reshape(len(caps),len(truth),draws,len(costs)).mean(2)
                accuracy.append(np.sum(q*truth[None],2));compute.append(q@costs)
                members.append(dict(seed=seed,checkpoint=str(path.relative_to(target)),policies=policies,
                    weights_sha256=checked(path,identity)['weights_sha256']))
            metrics[key]=(np.asarray(accuracy),np.asarray(compute))
            export[key]=dict(choice=choice,members=members)
        export[alias]=key
    atomic_json(target/'selected_routers.json',dict(routers=export,K=costs.tolist(),identity=identity,
        feature_draws=draws,feature_recipe='first t=1 forward, uniform prior, question hidden mean L2',
        normalization_sha256=file_hash(target/'normalization.npz'),incremental_feature_nfe=0,
        seed_protocol='Each seed is a separately deployed router; no best-seed selection or prediction ensemble.'))
    raw={}
    for offset,(name,mask) in enumerate([('legacy',legacy),('new',~legacy),('combined',np.ones(len(legacy),bool))]):
        n=int(mask.sum())
        if not n:continue
        counts=np.random.default_rng(s['bootstrap_seed']+offset).multinomial(n,np.full(n,1/n),size=s['bootstrap'])
        atomic_npz(target/f'bootstrap_{name}.npz',ids=data['ids'][mask],counts=counts.astype(np.uint16))
        w=counts/n;t=truth[mask];bt=w@t;curves={}
        for key,(ac,co) in metrics.items():
            points=[]
            for j,cap in enumerate(caps):
                gains=[];boot=[];ind=[]
                for seed in range(len(ac)):
                    actual=co[seed,j,mask];a=ac[seed,j,mask]
                    _,_,mix=independent_stats(ind_est,costs,np.array([actual.mean()]))
                    b=t@mix[0,0];gains.append(float((a-b).mean()));ind.append(float(b.mean()))
                    bc=w@actual;ba=w@a
                    _,_,bm=independent_stats(np.broadcast_to(ind_est,(len(w),len(costs))),costs,bc[:,None])
                    boot.append(ba-np.sum(bm[:,0]*bt,1))
                bg=np.mean(boot,axis=0);raw[f'{name}_{key}_B{cap}']=bg
                points.append(dict(budget_cap=cap,mean_nfe=float(co[:,j,mask].mean()),
                    accuracy=float(ac[:,j,mask].mean()),independent_accuracy=float(np.mean(ind)),
                    gain_pp=100*float(np.mean(gains)),gain_ci_pp=(100*np.quantile(bg,[.025,.975])).tolist()))
            primary=np.mean([raw[f'{name}_{key}_B{b}'] for b in s['primary_budgets']],axis=0)
            curves[key]=dict(frontier=points,primary_gain_pp=float(np.mean([p['gain_pp'] for p in points if p['budget_cap'] in s['primary_budgets']])),
                primary_gain_ci_pp=(100*np.quantile(primary,[.025,.975])).tolist())
        oracle=[];est=data['est'][mask]
        for cap in caps:
            q=optimize(est,costs,cap);actual=float(np.mean(q@costs))
            _,_,mix=independent_stats(ind_est,costs,np.array([actual]))
            oracle.append(dict(budget_cap=cap,mean_nfe=actual,accuracy=float(np.mean(np.sum(q*t,1))),
                               independent_accuracy=float(np.mean(t@mix[0,0]))))
        report['cohorts'][name]=dict(questions=n,routers=curves,oracle=oracle,
            fixed=[dict(K=float(k),accuracy=float(t[:,j].mean())) for j,k in enumerate(costs)])
    atomic_npz(target/'bootstrap_gains.npz',**raw)
    atomic_json(target/'analysis.json',report)
    plot_report(report,target)
    return report


def plot_report(report,target):
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'adaptive-duo-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    for name,c in report['cohorts'].items():
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        for alias in ['selected','linear','mlp','ridge']:
            choice=report['choices'].get(alias)
            if choice is None:continue
            key=choice['group']+f"_e{choice['epoch']}";p=c['routers'][key]['frontier']
            ax[0].plot([v['mean_nfe'] for v in p],[100*v['accuracy'] for v in p],label=alias)
            ax[1].plot([v['mean_nfe'] for v in p],[v['gain_pp'] for v in p],label=alias)
        p=c['oracle'];ax[0].plot([v['mean_nfe'] for v in p],[100*v['accuracy'] for v in p],'--',label='Finite-est oracle')
        ax[0].plot([p['K'] for p in c['fixed']],[100*p['accuracy'] for p in c['fixed']],':',label='Fixed-K points')
        ax[0].set(xlabel='Actual mean NFE',ylabel='Accuracy (%)')
        ax[1].set(xlabel='Actual mean NFE',ylabel='Matched independent gain (pp)');ax[1].axhline(0,color='gray',lw=.5)
        for a in ax:a.legend(fontsize=7)
        fig.suptitle(f'{name}: preliminary utility-table proxy; DUO first-forward router')
        fig.tight_layout();fig.savefig(Path(target)/f'{name}_frontier.png',dpi=160);plt.close(fig)


def train_worker(request):
    s=request['settings'];output=Path(request['output']);cache={}
    for task in request['tasks']:
        grid=task['grid']
        if grid not in cache:cache[grid]=load_data(s,output,grid)
        fit_one(s,cache[grid],output/grid,request['identity'],task['variant'],task['seed'])


def launch_workers(s,output,requests,stage):
    processes=[];group=GeneratorGroup(processes)
    try:
        for rank,(device,request) in enumerate(zip(s['devices'],requests)):
            if not request['jobs' if stage=='features' else 'tasks']:continue
            directory=Path(output)/( 'feature_workers' if stage=='features' else 'head_workers')/f'rank{rank}'
            path=directory/'request.json';atomic_json(path,request)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)
            env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
            with (directory/'worker.log').open('a') as log:
                processes.append(subprocess.Popen([sys.executable,'-u','-m','adaptive_text.duo_router_study',
                    '--worker',str(path),'--worker-stage',stage],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        next_update=0
        while group.poll() is None:
            if time.monotonic()>=next_update:
                print(f'DUO router {stage}: workers running; logs in {output}',flush=True);next_update=time.monotonic()+60
            time.sleep(1)
        if group.poll()!=0:raise RuntimeError('DUO router worker failed; inspect worker logs')
    finally:group.stop()


def run(s,output,resume=False,check_only=False):
    output=Path(output).resolve();root=Path(s['dataset_root']).resolve()
    if output==root or output in root.parents or root in output.parents:raise ValueError('Separate router output required')
    with exclusive(output),ExitStack() as stack,_termination_handler():
        h=stack.enter_context((root/'.writer.lock').open('r'));fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB)
        if (output/'identity.json').exists() and not resume:raise ValueError('Use --resume')
        root,snapshot,cfg=verified_dataset(s)
        if cfg['backend']['kind']!='mock' and s['device']!='cuda':raise ValueError('Real DUO feature extraction requires CUDA')
        import torch
        code={name:file_hash(Path(__file__).with_name(name)) for name in ['duo_router_study.py','duo_router_features.py',
            'stochastic_router_heads.py','stochastic_router_study.py','mdlm_router_heads.py','backends.py','attention.py',
            'mdlm_checkpoint.py','allocation.py','deterministic_allocation.py']}
        for name in ['models.py','policy.py','direct_gain.py']:code['router/'+name]=file_hash(Path(__file__).parent/'router'/name)
        recipe=dict(settings={k:v for k,v in s.items() if k!='devices'},torch=torch.__version__,code=code,
            source_hashes={name:file_hash(root/name) for name in ['study.json','train.npz','dev.npz','frozen_data.json',
                'config.resolved.json','source_backend.json']})
        identity=fingerprint(recipe)
        immutable_json(output/'identity.json',dict(identity=identity,recipe=recipe))
        immutable_json(output/'config.resolved.json',{k:v for k,v in s.items() if k!='devices'})
        immutable_json(output/'frozen_data.json',snapshot)
        jobs=feature_jobs(snapshot,s);immutable_json(output/'feature_plan.json',dict(identity=identity,jobs=jobs))
        tasks=[dict(grid=g,variant=v,seed=seed) for g in s['grids'] for v in variants(s) for seed in s['seeds']]
        plan=dict(grids=s['grids'],feature_draws=s['feature_draws'],feature_forward_calls=sum(len(j['prompts']) for j in jobs),
            feature_batch_jobs=len(jobs),variants_per_grid=len(variants(s)),trajectories=len(tasks),
            saved_neural_checkpoints=len(tasks)*len(s['checkpoints']),primary_budgets=s['primary_budgets'],
            train_questions=len(snapshot['parts']['train']),train_S=128,dev_questions=len(snapshot['parts']['dev']),
            oracle_est=256,eval_S=128,
            devices=s['devices'],new_answer_generations=0,incremental_decode_feature_nfe=0,
            note='Features + training + preliminary table evaluation only. Actual routed eval S128 is a separate run.')
        atomic_json(output/'plan.json',plan);print(plan,flush=True)
        if check_only:return plan
        state=dict(complete=False,phase='features',identity=identity);atomic_json(output/'study.json',state)
        try:
            requests=[dict(cfg=cfg,output=str(output),identity=identity,rank=i,
                source_backend=str(root/'source_backend.json'),jobs=jobs[i::len(s['devices'])]) for i in range(len(s['devices']))]
            launch_workers(s,output,requests,'features')
            assemble(output,snapshot,s,identity,jobs)
            state['phase']='training';atomic_json(output/'study.json',state)
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
            requests=[dict(settings=s,output=str(output),identity=identity,tasks=tasks[i::len(s['devices'])]) for i in range(len(s['devices']))]
            launch_workers(s,output,requests,'heads')
            state['phase']='selection';atomic_json(output/'study.json',state)
            selections={}
            for grid in s['grids']:
                data=load_data(s,output,grid);target=output/grid
                atomic_npz(target/'normalization.npz',mean=data['mean'],scale=data['scale'])
                ridge_controls(s,data,target,identity)
                selections[grid]=choose(s,data,target,identity)
            # Freeze every grid's choice before opening new-question eval rewards.
            state['phase']='preliminary-evaluation';atomic_json(output/'study.json',state)
            for grid in s['grids']:
                evaluate(s,load_data(s,output,grid,evaluation=True),output/grid,identity,selections[grid])
            state.update(complete=True,phase='complete',preliminary=True)
            atomic_json(output/'study.json',state)
            return state
        except BaseException as exc:
            state.update(complete=False,error=f'{type(exc).__name__}: {exc}');atomic_json(output/'study.json',state);raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/text_duo_t01_router.yaml')
    p.add_argument('--output',default='outputs/text_duo_t01_router')
    p.add_argument('--resume',action='store_true');p.add_argument('--check-only',action='store_true')
    p.add_argument('--worker');p.add_argument('--worker-stage',choices=['features','heads'])
    args=p.parse_args()
    if args.worker:
        request=read_json(args.worker)
        if args.worker_stage=='features':
            from .duo_router_features import worker
            return worker(request)
        return train_worker(request)
    return run(configuration(args.config),args.output,args.resume,args.check_only)


if __name__=='__main__':main()
