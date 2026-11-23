"""One resumable precision extension of a frozen screen, including both evaluators.

This module is deliberately absent from generation identity: orchestration and
analysis changes must never invalidate already generated stochastic rollouts.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

from ..collection import exclusive
from ..io import atomic_json, read_json
from ..pipeline import _termination_handler
from .artifacts import generation_identity, valid_samples
from .config import load, validate


def configuration(output, est=128, evaluation=64, devices=None):
    output = Path(output)
    cfg = load(output/'config.resolved.json')
    cfg['sampling'].update(est=est, eval=evaluation)
    cfg['execution']['python'] = sys.executable
    if devices is not None:
        cfg['execution']['devices'] = devices
    cfg['analysis']['est_sizes'] = sorted({1, *[2**i for i in range(est.bit_length()) if 2**i<=est], est})
    validate(cfg)
    return cfg


def estimate(cfg, output):
    """Read-only preflight; observed per-K seconds, not parameter-count scaling."""
    output = Path(output)
    saved = read_json(output/'collection.json')
    data = read_json(output/'data/manifest.json')
    models = read_json(output/'models.json')
    if generation_identity(cfg, models, data) != saved['identity']:
        raise ValueError('Frozen screen generation identity differs; no files changed')
    if any(cfg['sampling'][p] < saved['rollouts'][p] for p in ['est','eval']):
        raise ValueError('Cannot shrink existing est/eval pools')
    n = len(saved['example_ids'])
    completed = {k: 0 for k in cfg['generation']['budgets']}
    seconds = {k: 0. for k in completed}
    for job in saved['jobs']:
        rows = valid_samples(output, job, saved['experiment_id'])
        if rows is not None:
            completed[job['K']] += len(rows)
            seconds[job['K']] += rows[0]['batch_seconds']
    per_k = []
    total = n*(cfg['sampling']['est']+cfg['sampling']['eval'])
    for k in completed:
        if not completed[k]:
            raise ValueError(f'No completed K={k} batches to estimate throughput')
        pending = total-completed[k]
        per_k.append({'K':k, 'completed':completed[k], 'pending':pending,
                      'gpu_hours':pending*seconds[k]/completed[k]/3600})
    gpus = len(cfg['execution']['devices'])
    generation = sum(p['gpu_hours'] for p in per_k)/gpus
    scoring = {}
    benchmark = read_json(output/'benchmark.json') if (output/'benchmark.json').exists() else {}
    for name in ['gpt2','qwen']:
        ranks = benchmark.get('scoring',{}).get(name,[])
        rates = [r['outputs_per_second'] for rank in ranks for r in rank
                 if r['status']=='ok' and r['batch_size']==cfg['scoring']['batch_size']]
        if rates:
            # Conservative full-pool estimate; GPT-2 can reuse old compatible scores.
            scoring[name] = (total*len(completed)+n)/min(rates)/gpus/3600
        else:
            scoring[name] = None
    core = generation+sum(x for x in scoring.values() if x is not None)
    return {'questions':n, 'K':cfg['generation']['budgets'], 'est':cfg['sampling']['est'],
            'eval':cfg['sampling']['eval'], 'devices':cfg['execution']['devices'],
            'completed_outputs':sum(completed.values()), 'additional_outputs':sum(p['pending'] for p in per_k),
            'final_outputs':total*len(completed), 'per_K':per_k,
            'generation_hours':generation, 'scoring_hours':scoring,
            'steady_state_hours':core,
            'note':'No hard time limit. Excludes model loading, storage I/O, plan serialization and CPU analysis; actual elapsed time can differ.'}


def run(output, est=128, evaluation=64, devices=None, check_only=False):
    output = Path(output).resolve()
    cfg = configuration(output, est, evaluation, devices)
    plan = estimate(cfg, output)
    print(json.dumps(plan, indent=2), flush=True)
    if check_only:
        return plan
    from .study import run as collect, score
    from .analysis import analyze
    with _termination_handler(), exclusive(output/'precision_runner'):
        with exclusive(output):
            # Preserve the initial report once, including its finite-S utility arrays.
            backup = output/'precision_followup'/'baseline'
            if not (backup/'complete.json').exists():
                backup.mkdir(parents=True,exist_ok=True)
                for name in ['config.resolved.json','state.json']:
                    if (output/name).exists(): shutil.copy2(output/name,backup/name)
                for evaluator in ['gpt2','qwen']:
                    source = output/'analysis'/evaluator
                    if source.exists(): shutil.copytree(source,backup/'analysis'/evaluator,dirs_exist_ok=True)
                original = read_json(output/'collection.json')
                atomic_json(backup/'complete.json',{'collection_id':original['experiment_id'],
                            'rollouts':original['rollouts']})
            atomic_json(output/'precision_followup/plan.json',plan)
            atomic_json(output/'precision_followup/state.json',{'phase':'generation_and_gpt2','targets':cfg['sampling']})
        collect(cfg,output,'oracle',resume=True)
        with exclusive(output):
            atomic_json(output/'precision_followup/state.json',{'phase':'qwen_scoring','targets':cfg['sampling']})
            score(cfg,output,'qwen')
            analyze(cfg,output,'qwen')
            atomic_json(output/'precision_followup/state.json',{'phase':'complete','targets':cfg['sampling'],
                        'evaluators':['gpt2','qwen'],'est_sizes':cfg['analysis']['est_sizes']})
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/text_owt_screen'))
    parser.add_argument('--est',type=int,default=128)
    parser.add_argument('--eval',dest='evaluation',type=int,default=64)
    parser.add_argument('--devices',default='0,1,2,3,4,5,6,7',help='Comma-separated visible GPU indices')
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args(argv)
    try:
        devices = json.loads(args.devices) if args.devices.lstrip().startswith('[') else [int(value) for value in args.devices.split(',')]
        run(args.output,args.est,args.evaluation,devices,args.check_only)
        return 0
    except (ValueError,RuntimeError,OSError) as exc:
        print(f'OWT precision followup: {exc}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
