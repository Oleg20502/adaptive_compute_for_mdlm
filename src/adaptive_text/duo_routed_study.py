"""Actual three-grid DUO routed eval and cost-matched independent generation."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import yaml

from .collection import exclusive, shard_rows
from .data import generation_view, selected
from .deterministic_analysis import atomic_npz
from .io import atomic_json, file_hash, fingerprint, read_json, read_jsonl, seed_for
from .mdlm_data import immutable_json, validate_parts
from .multigpu import GeneratorGroup, partition_jobs
from .pipeline import run_collection, _termination_handler
from .scoring import validate_scores


GRIDS={'k8_16_32':[8,16,32],'k8_16_32_64':[8,16,32,64],'k16_32_64':[16,32,64]}


def configuration(path):
    s=yaml.safe_load(Path(path).read_text())
    expected={'source_root','dataset_root','devices','budgets','rollouts','neural_seed','sampling_seed',
              'assignment_seed','batch_size','scoring_workers','bootstrap','bootstrap_seed'}
    if set(s)!=expected:raise ValueError('Unknown/missing routed eval setting')
    for k in ['rollouts','neural_seed','sampling_seed','assignment_seed','batch_size','scoring_workers','bootstrap','bootstrap_seed']:
        if type(s[k]) is not int or s[k]<1:raise ValueError('Invalid '+k)
    for k in ['devices','budgets']:
        if not isinstance(s[k],list) or not s[k] or len(set(s[k]))!=len(s[k]):raise ValueError('Invalid '+k)
    if any(not isinstance(d,str) or not d.strip() for d in s['devices']):raise ValueError('Invalid devices')
    if any(type(b) is not int or b<16 or b>32 for b in s['budgets']):raise ValueError('Use common caps16..32')
    return s


def pin_file(source,target):
    source,target=Path(source),Path(target)
    if target.exists():
        if file_hash(source)!=file_hash(target):raise ValueError('Pinned artifact differs: '+str(target))
    else:
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)


def prepare(s,output):
    output=Path(output);source=Path(s['source_root']).resolve();dataset=Path(s['dataset_root']).resolve()
    state=read_json(source/'study.json');recipe=read_json(source/'identity.json')
    if not state['complete'] or state['identity']!=recipe['identity'] or fingerprint(recipe['recipe'])!=state['identity']:
        raise ValueError('Source router study incomplete or identity corrupt')
    # Feature/prediction semantics must remain those used to select the heads.
    for name,digest in recipe['recipe']['code'].items():
        if file_hash(Path(__file__).parent/name)!=digest:raise ValueError('Frozen router code differs: '+name)
    for name,digest in recipe['recipe']['source_hashes'].items():
        if file_hash(dataset/name)!=digest:raise ValueError('Router source dataset changed: '+name)
    ds=read_json(dataset/'study.json')
    for name in ['train.npz','dev.npz','frozen_data.json']:
        if file_hash(dataset/name)!=ds['artifacts'][name]:raise ValueError('Dataset hash mismatch')
    snapshot=read_json(dataset/'frozen_data.json');validate_parts(snapshot['parts'],snapshot['cohorts'])
    cfg=read_json(dataset/'config.resolved.json')
    if cfg['generation']['budgets']!=[8,16,32,64] or cfg['generation']['temperature']!=.1 or cfg['generation']['sampler']!='ancestral':
        raise ValueError('Expected DUO T0.1 K8/16/32/64')
    if s['batch_size']!=recipe['recipe']['settings']['feature_batch_size']:
        raise ValueError('Keep the selected feature batch size for the actual eval')
    paths=[source/'study.json',source/'identity.json',dataset/'study.json',dataset/'config.resolved.json',dataset/'train_collection/scoring.json',
           dataset/'dev.npz',dataset/'frozen_data.json',dataset/'source_backend.json']
    bundles={}
    for grid,costs in GRIDS.items():
        target=source/grid;selection=read_json(target/'selection.json');export=read_json(target/'selected_routers.json')
        if selection['identity']!=state['identity'] or export['identity']!=state['identity']:raise ValueError('Selected identity differs')
        chosen=export['routers'][export['routers']['selected']]
        if chosen['choice']!=selection['choices']['selected']:raise ValueError('Head selection changed')
        is_ridge=chosen['choice']['variant']['head']=='ridge'
        seed=0 if is_ridge else s['neural_seed']
        member=next((m for m in chosen['members'] if m['seed']==seed),None)
        if member is None:raise ValueError('Declared neural seed not in selected trajectory')
        p=target/member['checkpoint'];desc=read_json(p/'model.json')
        if desc['identity']!=state['identity'] or desc['weights_sha256']!=member['weights_sha256'] or file_hash(p/'weights.npz')!=member['weights_sha256']:
            raise ValueError('Selected head weights differ')
        if export['normalization_sha256']!=file_hash(target/'normalization.npz'):raise ValueError('Normalization differs')
        for name,old in [('weights',p/'weights.npz'),('normalization',target/'normalization.npz')]:
            pin_file(old,output/'heads'/grid/(name+'.npz'))
        policies={str(b):next((v for v in member['policies'] if v['budget_cap']==b),None) for b in s['budgets']}
        if any(v is None or v['extra_dlm_nfe']!=0 for v in policies.values()):raise ValueError('Budget not in frozen policies')
        bundles[grid]=dict(costs=costs,variant=desc['variant'],seed=seed,policies=policies,
            weights=str((output/'heads'/grid/'weights.npz').resolve()),weights_sha256=member['weights_sha256'],
            normalization=str((output/'heads'/grid/'normalization.npz').resolve()),normalization_sha256=export['normalization_sha256'])
        paths.extend([target/'selection.json',target/'selected_routers.json',p/'model.json',p/'weights.npz',target/'normalization.npz'])
    code={name:file_hash(Path(__file__).parent/name) for name in ['duo_routed_study.py','duo_routed_runtime.py',
        'duo_router_features.py','pipeline.py','scoring.py','collection.py','io.py','multigpu.py',
        'router/features.py','router/policy.py','router/models.py','stochastic_router_heads.py']}
    import scipy,torch
    identity_recipe=dict(settings={k:v for k,v in s.items() if k!='devices'},bundles=bundles,code=code,
        packages=dict(numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__),
        sources={str(p):file_hash(p) for p in paths},
        runtime='upstream sampler.step; cached first t1 forward; per-K transition streams; cohort-matched independent')
    identity=fingerprint(identity_recipe)
    immutable_json(output/'identity.json',dict(identity=identity,recipe=identity_recipe))
    immutable_json(output/'bundles.json',bundles);immutable_json(output/'frozen_data.json',snapshot)
    pin_file(dataset/'source_backend.json',output/'source_backend.json')
    cfg['data'].update(source='prepared',path=str((output/'frozen_data.json').resolve()),split='dev',questions=len(snapshot['parts']['dev']))
    cfg['generation']['batch_size']=s['batch_size'];cfg['scoring']['workers']=s['scoring_workers']
    cfg['pipeline']['parallel_scoring']=True
    immutable_json(output/'config.resolved.json',cfg)
    return cfg,snapshot,bundles,identity


def planner(s,output,bundles,identity,method,assignments=None):
    def plan(cfg,target):
        rows,data_manifest=selected(cfg,target);jobs=[]
        streams=[(g,b,f'{g}_B{b}') for g in GRIDS for b in s['budgets']]
        for si,(grid,budget,stream) in enumerate(streams):
            for rollout in range(s['rollouts']):
                for at in range(0,len(rows),s['batch_size']):
                    prompts=generation_view(rows[at:at+s['batch_size']])
                    job=dict(K=budget,pool=method,rollout_id=rollout,prompts=prompts,grid=grid,stream=stream)
                    if assignments is not None:job['assigned_k']=assignments[si,at:at+len(prompts),rollout].tolist()
                    job['job_id']=fingerprint(job)
                    # Common initial states across methods/grids/caps; price coins
                    # and K assignment have separate RNG streams, no gold involved.
                    job['seed']=seed_for(s['sampling_seed'],'prior',rollout,[q['example_id'] for q in prompts])
                    jobs.append(job)
        ident=dict(study=identity,method=method,backend=cfg['backend'],generation=cfg['generation'],
            data_manifest=data_manifest,assignments_sha256=file_hash(Path(output)/'independent_assignments.npz') if assignments is not None else None)
        manifest=dict(experiment_id=fingerprint(ident),identity=ident,jobs=jobs,example_ids=[q['example_id'] for q in rows],
            rollouts={method:s['rollouts']},streams=[v[2] for v in streams])
        immutable_json(Path(target)/'collection.json',manifest)
        immutable_json(Path(target)/'config.resolved.json',cfg)
        return manifest
    return plan


def finalizer(cfg,output,*,_locked=False):
    output=Path(output);manifest=read_json(output/'collection.json');scorer=read_json(output/'scoring.json')
    ids=manifest['example_ids'];streams=manifest['streams'];S=next(iter(manifest['rollouts'].values()))
    index={q:i for i,q in enumerate(ids)};stream_index={q:i for i,q in enumerate(streams)}
    reward=np.full((len(streams),len(ids),S),-1,np.int8);cost=np.zeros(reward.shape,np.int16);statuses=Counter()
    for job in manifest['jobs']:
        samples=shard_rows(output,job,manifest['experiment_id']);scores=read_jsonl(output/'scores'/f"{job['job_id']}.jsonl")
        if samples is None:raise ValueError('Missing generated shard')
        validate_scores(scores,samples,scorer['scorer_id'])
        for sample,score in zip(samples,scores):
            m=stream_index[job['stream']];i=index[sample['example_id']];r=job['rollout_id'];k=sample['actual_nfe']
            if reward[m,i,r]!=-1 or k not in GRIDS[job['grid']] or sample['selected_k']!=k or not sample['prefix_preserved'] or not sample['first_forward_reused']:
                raise ValueError('Invalid routed evaluation cell/NFE/prefix')
            reward[m,i,r]=int(score['correct']);cost[m,i,r]=k;statuses[score['status']]+=1
    if np.any(reward<0):raise ValueError('Incomplete actual eval')
    atomic_npz(output/'results.npz',ids=np.asarray(ids),streams=np.asarray(streams),reward=reward,nfe=cost)
    result=dict(complete=True,sha256=file_hash(output/'results.npz'),statuses=dict(statuses),
                experiment_id=manifest['experiment_id'],questions=len(ids),S=S)
    atomic_json(output/'results.json',result);return result


def optimal_counts(means,costs,n,total):
    """Best integer independent mixture with exactly the measured total NFE."""
    from scipy.optimize import milp,Bounds,LinearConstraint
    costs=np.asarray(costs,int);unit=np.gcd.reduce(costs)
    if total%unit:raise ValueError('Infeasible matched integer NFE')
    a=np.vstack([np.ones(len(costs)),costs/unit])
    rhs=np.asarray([n,total/unit])
    fit=milp(-np.asarray(means,float),integrality=np.ones(len(costs)),bounds=Bounds(0,n),
        constraints=LinearConstraint(a,rhs,rhs),options={'mip_rel_gap':0.})
    if not fit.success:raise RuntimeError('Independent integer mixture failed: '+fit.message)
    counts=np.rint(fit.x).astype(int)
    if np.any(counts<0) or counts.sum()!=n or counts@costs!=total:raise RuntimeError('Independent counts fail exact NFE match')
    return counts


def match_independent(s,output,snapshot,bundles):
    output=Path(output);rpath=output/'routed/results.npz'
    with np.load(rpath,allow_pickle=False) as z:cost=z['nfe'].copy();streams=z['streams'].tolist();ids=z['ids'].copy()
    with np.load(Path(s['dataset_root'])/'dev.npz',allow_pickle=False) as z:
        legacy=z['is_legacy'].copy();means=z['est'][legacy].mean(axis=(0,2));all_costs=z['costs'].tolist()
    plans=[];assigned=np.zeros(cost.shape,np.int16)
    for m,stream in enumerate(streams):
        grid=stream.rsplit('_B',1)[0];ks=np.asarray(bundles[grid]['costs'],int);u=means[[all_costs.index(k) for k in ks]]
        for name,mask in [('legacy',legacy),('new',~legacy)]:
            n=int(mask.sum())*s['rollouts'];total=int(cost[m,mask].sum())
            counts=optimal_counts(u,ks,n,total);values=np.repeat(ks,counts)
            np.random.default_rng(seed_for(s['assignment_seed'],stream,name)).shuffle(values)
            assigned[m,mask]=values.reshape(int(mask.sum()),s['rollouts'])
            plans.append(dict(stream=stream,cohort=name,counts=counts.tolist(),K=ks.tolist(),n=n,total_nfe=total,
                              estimated_accuracy=float(counts@u/n)))
    path=output/'independent_assignments.npz';marker=output/'independent_plan.json'
    if marker.exists():
        old=read_json(marker)
        if file_hash(path)!=old['sha256'] or old['routed_results_sha256']!=file_hash(rpath):raise ValueError('Independent plan changed')
        with np.load(path,allow_pickle=False) as z:np.testing.assert_array_equal(z['assigned_k'],assigned)
    else:
        atomic_npz(path,assigned_k=assigned,streams=np.asarray(streams),ids=ids)
        atomic_json(marker,dict(sha256=file_hash(path),routed_results_sha256=file_hash(rpath),plans=plans,
            rule='Integer-optimal mixture from fixed legacy est means; exact NFE match separately in legacy/new, shuffled over question-rollout cells without gold. Combined is a cohort-stratified reference.'))
    return assigned


def generator_launcher(s,output,bundles):
    def launch(cfg,target,jobs,experiment_id):
        if not jobs:return None
        processes=[];group=GeneratorGroup(processes)
        try:
            for rank,(device,part) in enumerate(zip(s['devices'],partition_jobs(jobs,len(s['devices'])))):
                if not part:continue
                directory=Path(target)/'generators'/f'rank{rank}';request=directory/'request.json'
                atomic_json(request,dict(cfg={k:cfg[k] for k in ['backend','generation']},bundles=bundles,jobs=part,
                    experiment_id=experiment_id,output=str(target),rank_output=str(directory),
                    source_backend=str(Path(output)/'source_backend.json')))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)
                env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
                with (directory/'worker.log').open('a') as log:
                    processes.append(subprocess.Popen([sys.executable,'-u','-m','adaptive_text.duo_routed_study',
                        '--worker',str(request)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            group.log_path=Path(target)/'generators/rank*/worker.log';return group
        except BaseException:group.stop();raise
    return launch


def analyze(s,output,snapshot):
    output=Path(output);values={}
    for method in ['routed','independent']:
        path=output/method/'results.npz'
        if file_hash(path)!=read_json(path.with_suffix('.json'))['sha256']:raise ValueError('Actual eval table hash mismatch')
        with np.load(path,allow_pickle=False) as z:values[method]={k:z[k].copy() for k in z.files}
    a,b=values['routed'],values['independent']
    for k in ['ids','streams']:np.testing.assert_array_equal(a[k],b[k])
    legacy=np.isin(a['ids'],snapshot['cohorts']['legacy']);report=dict(complete=True,protocol='actual-DUO-routed-T0.1',cohorts={},
        note='Shared initial uniform states; frozen head and price calibration. Paired question bootstrap conditional on generated rollouts and matched independent assignment design; bootstrap samples are not separately NFE-rematched. Combined baseline is cohort-stratified.',
        neural_seed=s['neural_seed'],S=s['rollouts'],inputs={method:read_json(output/method/'results.json')['sha256'] for method in values})
    raw={}
    for offset,(name,mask) in enumerate([('legacy',legacy),('new',~legacy),('combined',np.ones(len(legacy),bool))]):
        n=int(mask.sum());counts=np.random.default_rng(s['bootstrap_seed']+offset).multinomial(n,np.full(n,1/n),size=s['bootstrap'])
        atomic_npz(output/f'bootstrap_{name}.npz',ids=a['ids'][mask],counts=counts.astype(np.uint16))
        w=counts/n;points=[]
        for m,stream in enumerate(a['streams']):
            gain=a['reward'][m,mask].mean(1)-b['reward'][m,mask].mean(1)
            dc=a['nfe'][m,mask].mean(1)-b['nfe'][m,mask].mean(1)
            if a['nfe'][m,mask].sum()!=b['nfe'][m,mask].sum():raise ValueError('Observed costs are not exactly matched')
            bg=w@gain;bc=w@dc;raw[f'{name}_{stream}']=bg
            grid,cap=stream.rsplit('_B',1)
            points.append(dict(stream=str(stream),grid=grid,budget_cap=int(cap),
                mean_nfe=float(a['nfe'][m,mask].mean()),independent_mean_nfe=float(b['nfe'][m,mask].mean()),
                accuracy=float(a['reward'][m,mask].mean()),independent_accuracy=float(b['reward'][m,mask].mean()),
                gain_pp=100*float(gain.mean()),gain_ci_pp=(100*np.quantile(bg,[.025,.975])).tolist(),
                bootstrap_cost_difference_ci=np.quantile(bc,[.025,.975]).tolist(),
                allocation={str(k):float(np.mean(a['nfe'][m,mask]==k)) for k in GRIDS[grid]}))
        summary={}
        for grid in GRIDS:
            p=[p for p in points if p['grid']==grid];bg=np.mean([raw[f'{name}_{p["stream"]}'] for p in p],axis=0)
            summary[grid]=dict(mean_gain_pp=float(np.mean([p['gain_pp'] for p in p])),ci_pp=(100*np.quantile(bg,[.025,.975])).tolist())
        report['cohorts'][name]=dict(questions=n,points=points,summary=summary)
    atomic_npz(output/'bootstrap_gains.npz',**raw);atomic_json(output/'analysis.json',report)
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'duo-routed-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    for name,c in report['cohorts'].items():
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        for grid in GRIDS:
            p=sorted([v for v in c['points'] if v['grid']==grid],key=lambda v:v['mean_nfe'])
            ax[0].plot([v['mean_nfe'] for v in p],[100*v['accuracy'] for v in p],'.-',label=grid)
            ax[1].errorbar([v['mean_nfe'] for v in p],[v['gain_pp'] for v in p],
                yerr=np.asarray([[v['gain_pp']-v['gain_ci_pp'][0],v['gain_ci_pp'][1]-v['gain_pp']] for v in p]).T,fmt='.-',capsize=3,label=grid)
        ax[0].set(xlabel='Measured mean NFE',ylabel='Actual routed accuracy (%)')
        ax[1].set(xlabel='Measured mean NFE',ylabel='Gain vs measured matched reference (pp)');ax[1].axhline(0,color='gray',lw=.5)
        for v in ax:v.legend(fontsize=7)
        fig.suptitle(f'{name}: actual routed DUO, S{s["rollouts"]}; conditional question bootstrap')
        fig.tight_layout();fig.savefig(output/f'{name}_actual_frontier.png',dpi=160);plt.close(fig)
    return report


def run(s,output,resume=False,check_only=False,analyze_only=False):
    output=Path(output).resolve();roots=[Path(s[k]).resolve() for k in ['source_root','dataset_root']]
    if any(output==r or output in r.parents or r in output.parents for r in roots):raise ValueError('Use a separate eval output')
    with exclusive(output),ExitStack() as stack,_termination_handler():
        for r in sorted(set(roots)):
            h=stack.enter_context((r/'.writer.lock').open('r'));fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB)
        if analyze_only:return analyze(s,output,read_json(output/'frozen_data.json'))
        if (output/'identity.json').exists() and not resume:raise ValueError('Use --resume')
        cfg,snapshot,bundles,identity=prepare(s,output)
        n=len(snapshot['parts']['dev']);total=2*len(GRIDS)*len(s['budgets'])*n*s['rollouts']
        plan=dict(questions=n,S=s['rollouts'],grids=GRIDS,budgets=s['budgets'],neural_seed=s['neural_seed'],
            outputs=total,devices=s['devices'],batch_size=s['batch_size'],scoring_workers=s['scoring_workers'],
            approximate_scoring_hours_at_60_per_second=total/60/3600,hard_time_limit=False,
            note='Two phases: actual routed generation/scoring, then optimal cost-matched independent generation/scoring. No refitting.')
        atomic_json(output/'plan.json',plan);print(plan,flush=True)
        if check_only:return plan
        state=dict(complete=False,phase='routed',identity=identity);atomic_json(output/'study.json',state)
        try:
            launch=generator_launcher(s,output,bundles)
            for method in ['routed','independent']:
                state['phase']=method;atomic_json(output/'study.json',state)
                assignment=match_independent(s,output,snapshot,bundles) if method=='independent' else None
                target=output/method;target.mkdir(parents=True,exist_ok=True)
                source_scorer=read_json(Path(s['dataset_root'])/'train_collection/scoring.json')
                if not (target/'scoring.json').exists():atomic_json(target/'scoring.json',source_scorer)
                elif read_json(target/'scoring.json')['scorer_id']!=source_scorer['scorer_id']:raise ValueError('Scorer changed')
                run_collection(cfg,target,resume=resume,finalize=finalizer,generator_launcher=launch,
                    collection_planner=planner(s,output,bundles,identity,method,assignment))
            state['phase']='analysis';atomic_json(output/'study.json',state)
            analyze(s,output,snapshot)
            state.update(complete=True,phase='complete');atomic_json(output/'study.json',state)
            return state
        except BaseException as exc:
            state.update(complete=False,error=f'{type(exc).__name__}: {exc}');atomic_json(output/'study.json',state);raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/text_duo_t01_routed_eval.yaml')
    p.add_argument('--output',default='outputs/text_duo_t01_routed_eval')
    p.add_argument('--resume',action='store_true');p.add_argument('--check-only',action='store_true')
    p.add_argument('--analyze-only',action='store_true');p.add_argument('--worker')
    args=p.parse_args()
    if args.worker:
        from .duo_routed_runtime import worker
        return worker(read_json(args.worker))
    return run(configuration(args.config),args.output,args.resume,args.check_only,args.analyze_only)


if __name__=='__main__':main()
