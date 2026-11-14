"""Train-only DUO labels; reuse the completed oracle dev without generation."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import fcntl
from pathlib import Path

import numpy as np
import yaml

from .analysis import utility_table
from .collection import exclusive
from .config import validate
from .deterministic_analysis import atomic_npz
from .io import atomic_json, file_hash, read_json
from .mdlm_checkpoint import manifest as checkpoint_manifest
from .mdlm_data import immutable_json, validate_parts
from .mdlm_stochastic_dataset import preflight
from .multigpu import launcher
from .pipeline import run_collection


DEFAULTS = dict(source_root='outputs/text_duo_t01_oracle', train_questions=4096,
                rollouts=128, devices=['0', '1', '2', '3'], scoring_workers=32,
                sampling_seed=10401)


def settings(path, devices=None):
    update = yaml.safe_load(Path(path).read_text()) or {}
    if set(update)-DEFAULTS.keys():
        raise ValueError('Unknown DUO dataset settings: '+str(set(update)-DEFAULTS.keys()))
    spec = {**deepcopy(DEFAULTS), **update}
    if devices is not None:
        spec['devices'] = devices.split(',')
    for key in ['train_questions', 'rollouts', 'scoring_workers', 'sampling_seed']:
        if type(spec[key]) is not int or spec[key] < 1:
            raise ValueError('Invalid '+key)
    gpu = spec['devices']
    if (not isinstance(gpu, list) or not gpu or any(not isinstance(d, str) or not d.strip() for d in gpu)
            or len(set(gpu)) != len(gpu)):
        raise ValueError('Expected distinct nonempty CUDA devices')
    return spec


def prepare(spec, output):
    source, output = Path(spec['source_root']).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Dataset output must be separate from source study')
    root = source/'oracle'
    if not read_json(source/'study.json')['complete']:
        raise ValueError('Source DUO oracle incomplete')
    snapshot = read_json(source/'frozen_data.json')
    validate_parts(snapshot['parts'], snapshot['cohorts'])
    if spec['train_questions'] > len(snapshot['parts']['train']):
        raise ValueError('Requested train exceeds protected split')
    cfg = read_json(root/'config.resolved.json')
    collection = read_json(root/'collection.json')
    meta = read_json(root/'utility_table.json')
    if (file_hash(root/'utility_table.npz') != meta['sha256']
            or meta['experiment_id'] != collection['experiment_id']):
        raise ValueError('Source utility hash/identity mismatch')
    if file_hash(source/'frozen_data.json') != collection['identity']['data_manifest']['provenance']['snapshot_sha256']:
        raise ValueError('Source frozen data hash mismatch')
    g = cfg['generation']
    if (g != collection['identity']['generation'] or g['sampler'] != 'ancestral'
            or g['temperature'] != .1 or g['budgets'] != [8,16,32,64]):
        raise ValueError('Expected DUO ancestral T0.1 K8/16/32/64 source')
    if cfg['backend']['kind'] != 'mock' and checkpoint_manifest(cfg['backend'])['model_kind'] != 'undistilled_duo':
        raise ValueError('Expected pinned undistilled DUO checkpoint')
    for name, digest in collection['identity']['sources'].items():
        if file_hash(Path(__file__).with_name(name)) != digest:
            raise ValueError('Generation code differs from source: '+name)
    with np.load(root/'utility_table.npz', allow_pickle=False) as z:
        dev = {key: z[key].copy() for key in z.files}
    ids = [q['example_id'] for q in snapshot['parts']['dev']]
    if (collection['example_ids'] != ids or dev['ids'].tolist() != ids
            or dev['costs'].tolist() != g['budgets']
            or not np.array_equal(dev['is_legacy'], np.isin(ids, snapshot['cohorts']['legacy']))):
        raise ValueError('Source dev IDs/costs/cohorts mismatch')
    for pool in ['est', 'eval']:
        if (dev[pool].shape != (len(ids), len(g['budgets']), collection['rollouts'][pool])
                or dev[pool].shape[2] < 1 or not np.all((dev[pool] == 0) | (dev[pool] == 1))):
            raise ValueError('Source rewards incomplete or nonbinary')
    paths = [source/'study.json', source/'frozen_data.json'] + [root/name for name in
        ['collection.json','config.resolved.json','backend.json','scoring.json','utility_table.npz','utility_table.json']]
    identity = {'settings': {k:v for k,v in spec.items() if k != 'devices'},
        'source_hashes': {str(p):file_hash(p) for p in paths},
        'code': {name:file_hash(Path(__file__).with_name(name)) for name in
                 ['duo_dataset.py','multigpu.py','pipeline.py','mdlm_stochastic_dataset.py','mdlm_preflight.py']}}
    immutable_json(output/'identity.json', identity)
    immutable_json(output/'frozen_data.json', snapshot)
    immutable_json(output/'source_backend.json', read_json(root/'backend.json'))
    cfg['backend']['probe_determinism'] = False
    cfg['data'].update(source='prepared', path=str(output/'frozen_data.json'), split='train', questions=spec['train_questions'])
    cfg['sampling'].update(protocol='stochastic', seed=spec['sampling_seed'], est=spec['rollouts'], eval=0)
    cfg['scoring']['workers'] = spec['scoring_workers']
    cfg['pipeline']['parallel_scoring'] = True
    validate(cfg)
    immutable_json(output/'config.resolved.json', cfg)
    return cfg, snapshot, dev


def finalize(cfg, output, *, _locked=False):
    manifest, pools, costs, statuses, flags = utility_table(output)
    # DUO uniform diffusion can emit a special MASK token. Keep it diagnostic;
    # do not import absorbing-MDLM's no-MASK invariant.
    if costs.tolist() != cfg['generation']['budgets'] or flags.get('prefix_changed', 0):
        raise ValueError('DUO train NFE/prefix validation failed')
    atomic_npz(Path(output)/'labels.npz', ids=np.asarray(manifest['example_ids']), costs=costs, **pools)
    result = dict(complete=True, sha256=file_hash(Path(output)/'labels.npz'),
                  experiment_id=manifest['experiment_id'], statuses=statuses, flags=flags,
                  rollouts=manifest['rollouts'], questions=len(manifest['example_ids']))
    atomic_json(Path(output)/'labels.json', result)
    return result


def run(spec, output, resume=False, check_only=False):
    source, output = Path(spec['source_root']).resolve(), Path(output).resolve()
    # Reject overlap before acquiring locks (including when output == source).
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Dataset output must be separate from source study')
    with exclusive(output), ExitStack() as stack:
        for folder in [source, source/'oracle']:
            handle = stack.enter_context((folder/'.writer.lock').open('r'))
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if (output/'study.json').exists() and not resume:
            raise ValueError('Study exists; pass --resume')
        cfg, snapshot, dev = prepare(spec, output)
        preflight(cfg, snapshot, spec, output)
        count = spec['train_questions']*len(cfg['generation']['budgets'])*spec['rollouts']
        plan = dict(train_questions=spec['train_questions'], train_rollouts=spec['rollouts'],
            K=cfg['generation']['budgets'], temperature=cfg['generation']['temperature'],
            new_outputs=count, new_dev_outputs=0, reused_dev_questions=len(dev['ids']),
            reused_dev_est=dev['est'].shape[2], reused_dev_eval=dev['eval'].shape[2],
            batch_size=cfg['generation']['batch_size'], devices=spec['devices'],
            scoring_workers=spec['scoring_workers'],
            estimated_wall_hours_at_last_pipeline_rate=count/57.12340586606547/3600,
            note='Extrapolated from four-H100 est extension including scoring; no time cutoff.')
        atomic_json(output/'plan.json', plan)
        print(plan, flush=True)
        if check_only:
            return plan
        atomic_json(output/'study.json', dict(complete=False, phase='train_collection', plan=plan))
        try:
            target = output/'train_collection'
            immutable_json(target/'backend.json', read_json(output/'source_backend.json'))
            # Pin scoring semantics before the pipeline admits any generation.
            source_scorer = read_json(source/'oracle/scoring.json')
            if (target/'scoring.json').exists():
                if read_json(target/'scoring.json')['scorer_id'] != source_scorer['scorer_id']:
                    raise ValueError('Train scorer differs from oracle')
            else:
                atomic_json(target/'scoring.json', source_scorer)
            run_collection(cfg, target, resume=resume, finalize=finalize,
                           generator_launcher=launcher(spec['devices']))
            with np.load(target/'labels.npz', allow_pickle=False) as z:
                atomic_npz(output/'train.npz', ids=z['ids'], costs=z['costs'], rewards=z['est'])
            atomic_npz(output/'dev.npz', **dev)
            state = dict(complete=True, phase='complete', plan=plan,
                artifacts={name:file_hash(output/name) for name in ['train.npz','dev.npz','frozen_data.json']},
                note='Train labels only; existing dev copied unchanged. No router fitted.')
            atomic_json(output/'study.json', state)
            return state
        except BaseException as exc:
            atomic_json(output/'study.json', dict(complete=False, error=f'{type(exc).__name__}: {exc}', plan=plan))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/text_duo_t01_train.yaml')
    parser.add_argument('--output', required=True)
    parser.add_argument('--devices')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='CPU/tokenizer validation; no model load or scoring')
    args = parser.parse_args()
    run(settings(args.config, args.devices), args.output, args.resume, args.check_only)


if __name__ == '__main__':
    main()
