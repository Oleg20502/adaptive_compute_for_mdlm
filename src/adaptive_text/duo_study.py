"""Pinned DUO oracle on protected dev questions, with independent rollout pools."""
import argparse
from copy import deepcopy
from functools import partial
import os
from pathlib import Path

import numpy as np
import yaml

from .analysis import utility_table
from .collection import exclusive, worker_request
from .config import validate
from .data import generation_view
from .io import atomic_json, file_hash, read_json
from .mdlm_checkpoint import ensure_checkpoint, manifest as checkpoint_manifest
from .mdlm_data import immutable_json, validate_parts
from .mdlm_stochastic_analysis import analyze
from .multigpu import launcher
from .pipeline import run_collection

DEFAULTS = {
    'source_config': 'outputs/text_mdlm_oracle_k256/oracle/config.resolved.json',
    'frozen_data': 'outputs/text_mdlm_stochastic_oracle_k128/frozen_data.json',
    'checkpoint_manifest': 'docs/assets/duo_tinygsm_checkpoint.json',
    'checkpoint': 'outputs/text_backend_validation/weights/duo-tinygsm.ckpt',
    'questions': 2048, 'est': 64, 'eval': 128, 'budgets': [32, 64, 128],
    'batch_size': 64, 'devices': ['0', '1', '2', '3'], 'scoring_workers': 32,
    'seed': 10201, 'bootstrap': 5000, 'bootstrap_seed': 6101,
    'smoke_questions': 32, 'screen_questions': 128, 'screen_rollouts': 4,
    'benchmark_batches': [32, 64, 128], 'download_checkpoint': True,
}


def settings(path):
    update = yaml.safe_load(Path(path).read_text()) or {}
    if set(update)-DEFAULTS.keys():
        raise ValueError('Unknown DUO settings: '+str(set(update)-DEFAULTS.keys()))
    spec = {**deepcopy(DEFAULTS), **update}
    for k in ['questions', 'est', 'eval', 'batch_size', 'scoring_workers', 'seed',
              'bootstrap', 'bootstrap_seed', 'smoke_questions', 'screen_questions', 'screen_rollouts']:
        if type(spec[k]) is not int or spec[k] < 1:
            raise ValueError('Invalid DUO '+k)
    for k in ['budgets', 'benchmark_batches']:
        x = spec[k]
        if not isinstance(x, list) or not x or any(type(v) is not int or v < 1 for v in x) or x != sorted(set(x)):
            raise ValueError('Expected sorted distinct positive '+k)
    if spec['budgets'] != [32, 64, 128]:
        raise ValueError('This preregistered DUO study requires K32/64/128')
    devices = spec['devices']
    if (not isinstance(devices, list) or not devices or len(set(devices)) != len(devices)
            or any(not isinstance(d, str) or not d.strip() for d in devices)):
        raise ValueError('Expected distinct nonempty CUDA device strings')
    if type(spec['download_checkpoint']) is not bool:
        raise ValueError('download_checkpoint must be boolean')
    return spec


def prepare(spec, output):
    output = Path(output).resolve()
    source = Path(spec['frozen_data']).resolve()
    if source == output or output in source.parents:
        raise ValueError('DUO output must be separate from source data')
    snapshot = read_json(source)
    validate_parts(snapshot['parts'], snapshot['cohorts'])
    if len(snapshot['parts']['dev']) != spec['questions']:
        raise ValueError('Use the complete protected dev cohort, without repartition')
    if max(spec['smoke_questions'], spec['screen_questions']) > len(snapshot['cohorts']['legacy']):
        raise ValueError('Smoke/screen must fit legacy dev')
    cfg = read_json(spec['source_config'])
    cfg['backend'].update(checkpoint=str(Path(spec['checkpoint']).resolve()),
        checkpoint_manifest=str(Path(spec['checkpoint_manifest']).resolve()), probe_determinism=False,
        overrides=[])
    if checkpoint_manifest(cfg['backend'])['model_kind'] != 'undistilled_duo':
        raise ValueError('DUO study requires a pinned undistilled DUO manifest')
    cfg['generation'].update(sampler='ancestral', budgets=spec['budgets'], batch_size=spec['batch_size'],
        temperature=1., p_nucleus=1., use_float64=True, length=512, precision='upstream')
    cfg['sampling'].update(protocol='stochastic', seed=spec['seed'], est=spec['est'], eval=spec['eval'])
    cfg['data'].update(source='prepared', path=str(output/'frozen_data.json'), split='dev', questions=spec['questions'])
    cfg['pipeline']['parallel_scoring'] = True
    cfg['scoring']['workers'] = spec['scoring_workers']
    cfg['allocation'].update(budgets=list(range(32,129,4)), bootstrap=spec['bootstrap'],
        seed=spec['bootstrap_seed'], est_sizes=[1,2,4,8,16,32,64])
    validate(cfg)
    identity = {'settings': spec, 'source_config_sha256': file_hash(spec['source_config']),
        'frozen_data_sha256': file_hash(source),
        'checkpoint_manifest_sha256': file_hash(spec['checkpoint_manifest']),
        'code': {name: file_hash(Path(__file__).with_name(name)) for name in
            ['duo_study.py', 'backends.py', 'mdlm_checkpoint.py', 'multigpu.py', 'pipeline.py',
             'collection.py', 'worker.py', 'mdlm_stochastic_analysis.py']}}
    immutable_json(output/'identity.json', identity)
    immutable_json(output/'frozen_data.json', snapshot)
    immutable_json(output/'config.resolved.json', cfg)
    return cfg, snapshot


def summarize(cfg, output, *, _locked=False):
    manifest, pools, costs, statuses, flags = utility_table(output)
    if costs.tolist() != cfg['generation']['budgets'] or flags.get('prefix_changed',0):
        raise ValueError('DUO NFE/prefix validation failed')
    # Uniform diffusion has no absorbing MASK state. Record special-token
    # counts as diagnostics rather than importing MDLM's no-MASK invariant.
    result = {'complete': True, 'questions': len(manifest['example_ids']), 'actual_nfe': costs.tolist(),
        'fixed': [{'K': k, 'accuracy': float(pools['eval'][:,j].mean())}
                  for j,k in enumerate(cfg['generation']['budgets'])],
        'rollouts': manifest['rollouts'], 'statuses': statuses, 'flags': flags}
    atomic_json(Path(output)/'summary.json', result)
    return result


def estimate_hours(spec, benchmark):
    rows = [r for r in benchmark['measurements'] if r['batch_size'] == spec['batch_size']]
    if len(rows) != len(spec['budgets']) or any(r['status'] != 'ok' or r['actual_nfe'] != r['K'] for r in rows):
        raise ValueError('Selected batch failed benchmark or actual NFE differs from K; inspect benchmark.json')
    batches = (spec['questions']+spec['batch_size']-1)//spec['batch_size']
    gpu_seconds = batches*(spec['est']+spec['eval'])*sum(r['batch_seconds'] for r in rows)
    return {'new_outputs': spec['questions']*len(rows)*(spec['est']+spec['eval']),
        'devices': spec['devices'], 'batch_size': spec['batch_size'],
        'estimated_gpu_hours': gpu_seconds/3600,
        'ideal_generation_wall_hours': gpu_seconds/3600/len(spec['devices']),
        'wall_hours_with_20_percent_reserve': 1.2*gpu_seconds/3600/len(spec['devices']),
        'note': 'Extrapolation from one GPU, not a deadline. Shared I/O, scoring and analysis may add time; batch unchanged.'}


def run(spec, output, resume=False, check_only=False, analyze_only=False):
    output = Path(output).resolve()
    with exclusive(output):
        cfg, snapshot = prepare(spec, output)
        if analyze_only:
            return analyze(cfg,output/'oracle',protocol='duo-ancestral')
        prompts = generation_view(snapshot['parts']['dev'])
        nominal = {'questions': spec['questions'], 'est': spec['est'], 'eval': spec['eval'],
            'K': spec['budgets'], 'new_outputs': spec['questions']*len(spec['budgets'])*(spec['est']+spec['eval']),
            'devices': spec['devices'], 'sampling': 'official DUO ancestral, T=1, top_p=1',
            'note': 'Actual DUO runtime will be measured before the main collection.'}
        print(nominal, flush=True)
        if check_only:
            return nominal
        if cfg['backend']['kind'] != 'mock':
            ensure_checkpoint(cfg['backend'], download=spec['download_checkpoint'])
            # Tokenizer imports remain in a separate CPU process.
            import subprocess
            request = output/'preflight_request.json'
            atomic_json(request, {'backend': cfg['backend'], 'generation': cfg['generation'],
                'groups': {'dev': prompts}, 'output': str(output/'preflight.json')})
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])+os.pathsep+os.environ.get('PYTHONPATH',''))
            subprocess.run([cfg['backend']['python'],'-m','adaptive_text.mdlm_preflight',str(request)],check=True,env=env)
        # Never change global CUDA visibility: single-GPU helpers and four-rank
        # collection use the same first device for the reference environment.
        previous = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = spec['devices'][0]
        try:
            for name,count,ks,rollouts in [
                ('smoke',spec['smoke_questions'],spec['budgets'],1),
                ('screen',spec['screen_questions'],[16,32,64,128],spec['screen_rollouts'])]:
                stage = deepcopy(cfg)
                stage['data']['questions'] = count
                stage['generation']['budgets'] = ks
                stage['sampling'].update(est=rollouts,eval=rollouts)
                run_collection(stage,output/name,resume=resume,finalize=summarize)
            benchdir = output/'benchmark'
            if not (benchdir/'benchmark.json').exists():
                worker_request(cfg,benchdir,{'operation':'benchmark','backend':cfg['backend'],
                    'generation':cfg['generation'],'benchmark':{'batch_sizes':spec['benchmark_batches'],
                    'warmup':1,'repeats':3},'prompts':prompts[:spec['batch_size']],
                    'seed':spec['seed'],'output':str(benchdir)})
            bench = read_json(benchdir/'benchmark.json')
            plan = estimate_hours(spec,bench)
            atomic_json(output/'main_plan.json',plan)
            print(plan,flush=True)
            # Reference metadata must match every rank before it emits shards.
            if cfg['backend']['kind'] != 'mock':
                immutable_json(output/'oracle/backend.json', read_json(benchdir/'backend.json'))
            finalizer = partial(analyze,protocol='duo-ancestral')
            result = run_collection(cfg,output/'oracle',resume=resume,finalize=finalizer,
                generator_launcher=launcher(spec['devices']) if cfg['backend']['kind']!='mock' else None)
            atomic_json(output/'study.json',{'complete':True,'plan':plan,'analysis':'oracle/analysis.json'})
            return result
        finally:
            if previous is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/text_duo_oracle.yaml')
    parser.add_argument('--output',default='outputs/text_duo_oracle')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check-only',action='store_true',help='CPU configuration/data checks; no download or model load')
    parser.add_argument('--analyze-only',action='store_true',help='Rebuild tables and plots without any GPU worker')
    args = parser.parse_args()
    run(settings(args.config),args.output,args.resume,args.check_only,args.analyze_only)


if __name__ == '__main__':
    main()
