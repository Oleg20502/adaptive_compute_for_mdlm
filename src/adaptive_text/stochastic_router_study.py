"""Broad head-only stochastic MDLM sweep; legacy selection precedes new eval."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

from .collection import exclusive
from .deterministic_analysis import atomic_npz
from .io import atomic_json, file_hash, fingerprint, read_json
from .mdlm_data import immutable_json
from .multigpu import GeneratorGroup
from .pipeline import _termination_handler
from .stochastic_router_data import load_data as stochastic_data
from .stochastic_router_heads import variants,fit_one,ridge_controls,folder,checked
from .router.policy import calibrate,probabilities
from .deterministic_allocation import independent_stats


def load_data(s,**kw):
    if s.get('protocol')=='greedy':
        from .greedy_router_data import load_data as greedy_data
        return greedy_data(s,**kw)
    return stochastic_data(s,**kw)


def configuration(path):
    path=Path(path)
    s=json.loads(path.read_text()) if path.suffix=='.json' else yaml.safe_load(path.read_text())
    required={'dataset_root','feature_root','devices','device','seeds','checkpoints','learning_rate',
              'batch_size','linear_decays','mlp_hidden','mlp_dropout','mlp_decays','ridge_lambdas',
              'primary_budgets','budgets','bootstrap','bootstrap_seed'}
    if set(s)-{'protocol','grid'}!=required:raise ValueError('Unknown/missing router configuration fields')
    if s.get('protocol','stochastic') not in ['greedy','stochastic']:raise ValueError('Unknown router protocol')
    if s.get('protocol')=='greedy' and s.get('grid') not in ['k128','k256']:raise ValueError('Greedy grid must be k128 or k256')
    for k in ['seeds','checkpoints','mlp_hidden','devices','linear_decays','mlp_dropout','mlp_decays','ridge_lambdas','budgets','primary_budgets']:
        if not s[k] or len(set(s[k]))!=len(s[k]):raise ValueError('Empty or duplicate '+k)
    for k in ['seeds','checkpoints','mlp_hidden']:
        if any(type(v)is not int or v<1 for v in s[k]):raise ValueError('Invalid '+k)
    if s['checkpoints']!=sorted(s['checkpoints']):raise ValueError('Checkpoints must increase')
    for k in ['linear_decays','mlp_decays','ridge_lambdas','mlp_dropout']:
        if any(not np.isfinite(v) or v<0 or (k=='mlp_dropout' and v>=1) for v in s[k]):
            raise ValueError('Invalid '+k)
    if s['device'] not in ['cpu','cuda'] or any(not isinstance(d,str) or not d for d in s['devices']):
        raise ValueError('Invalid device')
    if any(type(s[k])is not int or s[k]<1 for k in ['batch_size','bootstrap','bootstrap_seed']):
        raise ValueError('Invalid batch/bootstrap setting')
    if not np.isfinite(s['learning_rate']) or s['learning_rate']<=0:raise ValueError('Invalid learning_rate')
    if any(b<33 or b>128 for b in s['budgets']) or not set(s['primary_budgets']).issubset(s['budgets']):
        raise ValueError('Router budget must accommodate one feature NFE')
    return s


def candidates(s):
    result=[]
    for v in variants(s):
        for e in s['checkpoints']:
            result.append(dict(group=v['group'],variant=v,epoch=e,seeds=s['seeds']))
    for family in ['adjacent','all_pairs']:
        for lam in s['ridge_lambdas']:
            group=f'ridge_{family}_{lam:g}'
            result.append(dict(group=group,variant=dict(head='ridge',loss=family,weight_decay=lam),epoch=0,seeds=[0]))
    return result


def select(s,data,output,identity):
    rows=[];costs=data['costs'];truth=data['legacy']
    baseline_truth=data.get('baseline_legacy',truth);baseline_costs=data.get('baseline_costs',costs)
    for row in candidates(s):
        gains=[];diag=[]
        for seed in row['seeds']:
            path=folder(output,row['group'],seed,row['epoch']);desc=checked(path,identity)
            diag.append(desc['diagnostics']['legacy']['pair_mse'])
            with np.load(path/'predictions.npz',allow_pickle=False) as z:
                pred=z['legacy'];cal=z['calibration']
            for cap in s['primary_budgets']:
                q=probabilities(calibrate(cal,costs,cap,1),pred,costs)
                actual=float(np.mean(q@costs))+1
                _,_,mix=independent_stats(baseline_truth.mean(0),baseline_costs,np.array([actual]))
                gains.append(float(np.mean(np.sum(q*truth,1)-baseline_truth@mix[0,0])))
        rows.append(dict(**row,legacy_gain_pp=100*float(np.mean(gains)),
                         legacy_pair_mse=float(np.mean(diag)),parameter_count=desc['parameter_count']))
    def ranking(r):return (-r['legacy_gain_pp'],r['epoch'],r['parameter_count'],r['group'])
    families={}
    for row in rows:
        v=row['variant'];family=v['head']+('_direct' if v['head']=='ridge' or v['loss'].startswith('direct_') else '_utility')
        families.setdefault(family,[]).append(row)
    choices={name:min(values,key=ranking) for name,values in families.items()}
    choices['selected']=min(rows,key=ranking)
    result=dict(identity=identity,choices=choices,candidates=rows,
        rule='Mean legacy matched-total-NFE gain over primary budgets and all declared seeds; no new-question outcomes enter selection.',
        uncertainty='Hyperparameter search on legacy512; selected policies require new1536 assessment. Official test untouched.')
    immutable_json(Path(output)/'selection.json',result)
    return result


def worker(request):
    s=request['settings'];data=load_data(s)
    for task in request['tasks']:
        fit_one(s,data,request['output'],request['identity'],task['variant'],task['seed'])


def run(s,output,resume=False,check_only=False):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    output=Path(output).resolve()
    roots=[Path(s[k]).resolve() for k in ['dataset_root','feature_root']]
    if any(r==output or r in output.parents or output in r.parents for r in roots):
        raise ValueError('Use an output separate from data/features')
    with exclusive(output),ExitStack() as stack,_termination_handler():
        for root in sorted(set(roots)):
            h=stack.enter_context((root/'.writer.lock').open('r'));fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB)
        if (output/'identity.json').exists() and not resume:raise ValueError('Study exists; use --resume')
        data=load_data(s)
        code={name:file_hash(Path(__file__).with_name(name)) for name in
              ['stochastic_router_study.py','stochastic_router_data.py','stochastic_router_heads.py','stochastic_router_analysis.py',
               'mdlm_router_heads.py','allocation.py','deterministic_allocation.py']}
        for name in ['models.py','policy.py','direct_gain.py']:
            code['router/'+name]=file_hash(Path(__file__).parent/'router'/name)
        if s.get('protocol')=='greedy':code['greedy_router_data.py']=file_hash(Path(__file__).with_name('greedy_router_data.py'))
        recipe=dict(settings={k:v for k,v in s.items() if k!='devices'},sources=data['hashes'],code=code,torch=torch.__version__)
        identity=fingerprint(recipe)
        immutable_json(output/'identity.json',dict(identity=identity,recipe=recipe))
        immutable_json(output/'config.resolved.json',s if not (output/'config.resolved.json').exists() else
                       {**s,'devices':read_json(output/'config.resolved.json')['devices']})
        atomic_npz(output/'normalization.npz',mean=data['mean'],scale=data['scale'])
        tasks=[dict(variant=v,seed=seed) for v in variants(s) for seed in s['seeds']]
        plan=dict(neural_variants=len(variants(s)),trajectories=len(tasks),checkpoints=len(s['checkpoints']),
                  neural_checkpoints=len(tasks)*len(s['checkpoints']),ridge_controls=2*len(s['ridge_lambdas']),
                  train_questions=len(data['train']),train_S=1 if s.get('protocol')=='greedy' else 64,selection_questions=len(data['legacy']),
                  eval_questions=int((~data['is_legacy']).sum()),eval_S=1 if s.get('protocol')=='greedy' else 128,devices=s['devices'],K=data['costs'].tolist())
        atomic_json(output/'plan.json',plan);print(plan,flush=True)
        if check_only:return plan
        state=dict(complete=False,phase='training',identity=identity);atomic_json(output/'study.json',state)
        start=time.perf_counter();group=None
        try:
            processes=[]
            group=GeneratorGroup(processes)
            for rank,device in enumerate(s['devices']):
                assigned=tasks[rank::len(s['devices'])]
                if not assigned:continue
                target=output/'workers'/f'rank{rank}'
                atomic_json(target/'request.json',dict(settings=s,tasks=assigned,output=str(output),identity=identity))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)
                env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
                with (target/'worker.log').open('a') as log:
                    processes.append(subprocess.Popen([sys.executable,'-u','-m','adaptive_text.stochastic_router_study',
                        '--worker',str(target/'request.json')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            next_progress=0.
            endpoints=[folder(output,t['variant']['group'],t['seed'],max(s['checkpoints']))/'model.json' for t in tasks]
            while group.poll() is None:
                if time.monotonic()>=next_progress:
                    state.update(completed_trajectories=sum(p.exists() for p in endpoints),
                                 total_trajectories=len(tasks),elapsed_seconds=time.perf_counter()-start)
                    atomic_json(output/'study.json',state)
                    print(f'Router training: {state["completed_trajectories"]}/{len(tasks)} trajectories; '
                          f'elapsed {state["elapsed_seconds"]/60:.1f} min',flush=True)
                    next_progress=time.monotonic()+60
                time.sleep(1)
            if group.poll()!=0:raise RuntimeError('Router training failed; see workers/rank*/worker.log')
            ridge_controls(s,data,output,identity)
            state['phase']='selection';atomic_json(output/'study.json',state)
            selection=select(s,data,output,identity)
            state['phase']='evaluation';atomic_json(output/'study.json',state)
            from .stochastic_router_analysis import evaluate
            evaluate(s,load_data(s,evaluation=True),output,identity,selection)
            state.update(complete=True,phase='complete',seconds=time.perf_counter()-start,
                         completed_trajectories=len(tasks),total_trajectories=len(tasks))
            atomic_json(output/'study.json',state)
            return state
        except BaseException as exc:
            state.update(phase='failed',error=f'{type(exc).__name__}: {exc}')
            atomic_json(output/'study.json',state);raise
        finally:
            if group is not None:group.stop()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/text_mdlm_stochastic_router.yaml')
    p.add_argument('--output',default='outputs/text_mdlm_stochastic_router')
    p.add_argument('--resume',action='store_true');p.add_argument('--check-only',action='store_true')
    p.add_argument('--devices');p.add_argument('--worker')
    args=p.parse_args()
    if args.worker:return worker(read_json(args.worker))
    s=configuration(args.config)
    if args.devices:
        s['devices']=args.devices.split(',')
        if not all(s['devices']) or len(set(s['devices']))!=len(s['devices']):
            raise ValueError('Distinct nonempty device identifiers required')
    run(s,args.output,args.resume,args.check_only)


if __name__=='__main__':main()
