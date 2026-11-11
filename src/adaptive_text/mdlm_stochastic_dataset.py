"""Four-GPU T1 train labels and independent dev extension, without router fitting.

Only orchestration is new: existing generation/scoring code and immutable
batch RNG protocol are reused. Old dev outputs stay untouched.
"""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from .analysis import utility_table
from .collection import exclusive
from .config import validate
from .data import generation_view
from .deterministic_analysis import atomic_npz
from .io import atomic_json, file_hash, read_json
from .mdlm_data import immutable_json, validate_parts
from .multigpu import launcher, compatible_metadata, T1_MIGRATION
from .pipeline import run_collection


DEFAULTS = dict(source_root='outputs/text_mdlm_stochastic_oracle_k128', train_questions=4096,
                rollouts=64, dev_questions=2048, dev_rollouts=128,
                devices=['0', '1', '2', '3'], scoring_workers=32, sampling_seed=9201)


def settings(path, devices=None):
    update = yaml.safe_load(Path(path).read_text()) or {}
    if set(update) - DEFAULTS.keys():
        raise ValueError('Unknown dataset settings: '+str(set(update)-DEFAULTS.keys()))
    result = {**DEFAULTS, **update}
    if devices is not None:
        result['devices'] = devices.split(',')
    for key in ['train_questions', 'rollouts', 'dev_questions', 'dev_rollouts', 'scoring_workers', 'sampling_seed']:
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError('Invalid '+key)
    gpu = result['devices']
    if not isinstance(gpu, list) or not gpu or any(not isinstance(d, str) or not d.strip() for d in gpu) or len(set(gpu)) != len(gpu):
        raise ValueError('devices must be distinct nonempty CUDA device identifiers')
    return result


def prepare(spec, output):
    source = Path(spec['source_root']).resolve()
    root = source/'oracle'
    output = Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Use a separate output from the source study')
    if not read_json(source/'study.json')['complete']:
        raise ValueError('Source stochastic oracle incomplete')
    snapshot = read_json(source/'frozen_data.json')
    validate_parts(snapshot['parts'], snapshot['cohorts'])
    manifest = read_json(root/'collection.json')
    cfg = read_json(root/'config.resolved.json')
    meta = read_json(root/'utility_table.json')
    if file_hash(root/'utility_table.npz') != meta['sha256'] or meta['experiment_id'] != manifest['experiment_id']:
        raise ValueError('Source utility snapshot hash/identity mismatch')
    if file_hash(source/'frozen_data.json') != manifest['identity']['data_manifest']['provenance']['snapshot_sha256']:
        raise ValueError('Source frozen data hash mismatch')
    g = cfg['generation']
    if (g != manifest['identity']['generation'] or g['sampler'] != 'confidence_categorical'
            or g['temperature'] != 1 or g['budgets'] != [32, 64, 128]):
        raise ValueError('Expected exact T1 confidence K32/64/128 source')
    # No generation-module edits are needed for multi-GPU scheduling.
    for name, digest in manifest['identity']['sources'].items():
        current = file_hash(Path(__file__).with_name(name))
        if current != digest and (digest, current) != T1_MIGRATION.get(name):
            raise ValueError('Generation code differs from T1 source: '+name)
    ids = [q['example_id'] for q in snapshot['parts']['dev']]
    if manifest['example_ids'] != ids or len(ids) != spec['dev_questions']:
        raise ValueError('Requested dev must equal full frozen dev, in original order')
    if spec['train_questions'] > len(snapshot['parts']['train']):
        raise ValueError('Requested train exceeds protected split')
    with np.load(root/'utility_table.npz', allow_pickle=False) as z:
        dev = {key: z[key].copy() for key in z.files}
    if (dev['ids'].tolist() != ids or dev['costs'].tolist() != g['budgets']
            or dev['est'].shape != (len(ids), 3, manifest['rollouts']['est'])
            or dev['eval'].shape != (len(ids), 3, manifest['rollouts']['eval'])
            or not np.array_equal(dev['is_legacy'], np.isin(ids, snapshot['cohorts']['legacy']))):
        raise ValueError('Source reward dimensions/IDs/cohorts differ')
    for pool in ['est', 'eval']:
        if not np.all((dev[pool] == 0) | (dev[pool] == 1)):
            raise ValueError('Source contains nonbinary rewards')
    if spec['dev_rollouts'] < dev['eval'].shape[2]:
        raise ValueError('Cannot shrink existing eval')
    paths = [source/'study.json', source/'frozen_data.json', root/'collection.json',
             root/'config.resolved.json', root/'backend.json', root/'scoring.json',
             root/'utility_table.npz', root/'utility_table.json']
    identity = {'settings': {k: v for k, v in spec.items() if k != 'devices'},
        'source_hashes': {str(p): file_hash(p) for p in paths},
        'orchestration': {name: file_hash(Path(__file__).with_name(name)) for name in
                          ['mdlm_stochastic_dataset.py', 'multigpu.py', 'pipeline.py']}}
    immutable_json(output/'identity.json', identity)
    immutable_json(output/'frozen_data.json', snapshot)
    immutable_json(output/'source_backend.json', compatible_metadata(read_json(root/'backend.json')))
    cfg['backend']['probe_determinism'] = False
    cfg['data'].update(source='prepared', path=str(output/'frozen_data.json'))
    cfg['sampling'].update(protocol='stochastic', seed=spec['sampling_seed'])
    cfg['scoring']['workers'] = spec['scoring_workers']
    cfg['pipeline']['parallel_scoring'] = True
    return cfg, snapshot, dev


def finalize(cfg, output, *, _locked=False):
    manifest, pools, costs, statuses, flags = utility_table(output)
    if costs.tolist() != cfg['generation']['budgets'] or flags.get('remaining_mask', 0) or flags.get('prefix_changed', 0):
        raise ValueError('Dataset NFE/prefix/MASK validation failed')
    atomic_npz(Path(output)/'labels.npz', ids=np.asarray(manifest['example_ids']), costs=costs, **pools)
    result = {'complete': True, 'sha256': file_hash(Path(output)/'labels.npz'),
              'experiment_id': manifest['experiment_id'], 'statuses': statuses, 'flags': flags,
              'rollouts': manifest['rollouts'], 'questions': len(manifest['example_ids'])}
    atomic_json(Path(output)/'labels.json', result)
    return result


def preflight(cfg, snapshot, spec, output):
    request = {'backend': cfg['backend'], 'generation': cfg['generation'],
        'groups': {'train': generation_view(snapshot['parts']['train'][:spec['train_questions']]),
                   'dev': generation_view(snapshot['parts']['dev'])}, 'output': str(output/'preflight.json')}
    atomic_json(output/'preflight_request.json', request)
    if cfg['backend']['kind'] == 'mock':
        from .mdlm_preflight import run
        run(request)
    else:
        env = dict(os.environ)
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH', '')
        subprocess.run([cfg['backend']['python'], '-m', 'adaptive_text.mdlm_preflight',
                        str(output/'preflight_request.json')], env=env, check=True)


def run(spec, output, resume=False, check_only=False):
    output = Path(output).resolve()
    source = Path(spec['source_root']).resolve()
    with exclusive(output), ExitStack() as stack:
        # Read-only shared locks prevent a concurrent extension of the source.
        for folder in [source, source/'oracle']:
            handle = stack.enter_context((folder/'.writer.lock').open('r'))
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if (output/'study.json').exists() and not resume:
            raise ValueError('Study exists; pass --resume')
        cfg, snapshot, dev = prepare(spec, output)
        preflight(cfg, snapshot, spec, output)
        extra = spec['dev_rollouts']-dev['eval'].shape[2]
        outputs = 3*(spec['train_questions']*spec['rollouts']+spec['dev_questions']*extra)
        plan = {'train_questions': spec['train_questions'], 'train_rollouts': spec['rollouts'],
                'dev_questions': spec['dev_questions'], 'existing_eval': dev['eval'].shape[2],
                'additional_eval': extra, 'total_eval': spec['dev_rollouts'],
                'existing_oracle_est': dev['est'].shape[2], 'K': cfg['generation']['budgets'],
                'new_outputs': outputs, 'batch_size': cfg['generation']['batch_size'],
                'devices': spec['devices'], 'scoring_workers_total': spec['scoring_workers'],
                'nominal_gpu_hours': outputs/786432*(107584.9/3600),
                'note': 'GPU time extrapolated from previous T1 run; per-rank benchmarks saved during collection.'}
        atomic_json(output/'plan.json', plan)
        print(plan, flush=True)
        if check_only:
            return plan
        launch = launcher(spec['devices'])
        state = {'complete': False, 'phase': 'train', 'new_outputs': outputs}
        atomic_json(output/'study.json', state)
        try:
            for split, count, est, evaluation, folder in [
                ('train', spec['train_questions'], spec['rollouts'], 0, 'train_collection'),
                ('dev', spec['dev_questions'], 0, extra, 'dev_extension')]:
                if not est and not evaluation:
                    continue
                state['phase'] = folder
                atomic_json(output/'study.json', state)
                active = deepcopy(cfg)
                active['data'].update(split=split, questions=count)
                active['sampling'].update(est=est, eval=evaluation)
                validate(active)
                target = output/folder
                immutable_json(target/'backend.json', read_json(output/'source_backend.json'))
                run_collection(active, target, resume=resume, finalize=finalize, generator_launcher=launch)
            with np.load(output/'train_collection/labels.npz', allow_pickle=False) as z:
                atomic_npz(output/'train.npz', ids=z['ids'], costs=z['costs'], rewards=z['est'])
                train_accuracy = z['est'].mean(axis=(0, 2)).tolist()
            if extra:
                with np.load(output/'dev_extension/labels.npz', allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['ids'], dev['ids'])
                    np.testing.assert_array_equal(z['costs'], dev['costs'])
                    dev['eval'] = np.concatenate([dev['eval'], z['eval']], axis=2)
            atomic_npz(output/'dev.npz', **dev)
            state.update(complete=True, phase='complete', train_fixed_accuracy=train_accuracy,
                dev_fixed_accuracy=dev['eval'].mean(axis=(0, 2)).tolist(),
                artifacts={name: file_hash(output/name) for name in ['train.npz', 'dev.npz', 'frozen_data.json']},
                note='Train utility labels; dev est for oracle construction only, independent eval for scoring. No router fitted.')
            atomic_json(output/'study.json', state)
            return state
        except BaseException as exc:
            state.update(error=f'{type(exc).__name__}: {exc}')
            atomic_json(output/'study.json', state)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/text_mdlm_stochastic_train.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--devices', help='Visible CUDA device identifiers, comma-separated; scheduling only')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='CPU/tokenizer preparation only; never load model')
    args = parser.parse_args()
    run(settings(args.config, args.devices), args.output, args.resume, args.check_only)


if __name__ == '__main__':
    main()
