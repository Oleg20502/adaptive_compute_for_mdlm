"""Phase-0 MDLM stages; GPU execution is initiated only by the user's CLI."""

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import time

from .collection import exclusive
from .data import generation_view, prepare
from .io import atomic_json, file_hash, fingerprint, read_json
from .mdlm_data import import_splits


def smoke_finalize(cfg, output, *, _locked=False):
    from .analysis import utility_table as stochastic_table
    from .deterministic_analysis import utility_table as deterministic_table
    if cfg['sampling']['protocol'] == 'deterministic':
        m, rewards, costs, statuses, flags = deterministic_table(output)
        outputs = rewards.size
        reproduction = Path(output)/'reproducibility.json'
        if not reproduction.exists():
            raise RuntimeError('Confidence smoke requires a saved reproducibility probe')
        checks = read_json(reproduction)
        if not checks['same_jobs_seed_independent']:
            raise RuntimeError('Confidence smoke failed deterministic reproduction')
    else:
        m, pools, costs, statuses, flags = stochastic_table(output)
        if flags.get('remaining_mask', 0) or flags.get('prefix_changed', 0):
            raise RuntimeError('Ancestral smoke prefix/MASK checks failed')
        outputs = sum(p.size for p in pools.values())
    if costs.tolist() != m['identity']['generation']['budgets']:
        raise RuntimeError('Smoke measured NFE differs from requested K')
    result = {'complete': True, 'sampler': cfg['generation']['sampler'],
        'outputs': outputs, 'K': m['identity']['generation']['budgets'],
        'prefix_preserved': True, 'remaining_mask': 0,
        'note': 'Correctness smoke only; no scientific oracle claim.'}
    atomic_json(Path(output)/'smoke_checks.json', result)
    return result


def _data_config(cfg, snapshot, path, count):
    result = deepcopy(cfg)
    result['data'].update(source='prepared', path=str(Path(path).resolve()), test_path=None,
        split='dev', questions=count, train_size=len(snapshot['parts']['train']),
        calibration_size=len(snapshot['parts']['calibration']), dev_size=len(snapshot['parts']['dev']))
    if count > len(snapshot['parts']['dev']):
        raise ValueError('MDLM study requests more questions than frozen dev')
    return result


def run(cfg, output, stage, resume=False):
    from .pipeline import run_collection, run_oracle_study
    from .runtime import audit, benchmark
    output = Path(output).resolve()
    if stage not in {'smoke', 'screen', 'oracle'}:
        raise ValueError('run-mdlm-study requires --stage smoke, screen or oracle')
    if cfg['generation']['sampler'] != 'confidence_argmax' or cfg['sampling']['protocol'] != 'deterministic':
        raise ValueError('MDLM study requires confidence_argmax and deterministic protocol')
    with exclusive(output):
        path = output/'study.json'
        if path.exists() and not resume:
            raise ValueError('MDLM study exists; pass --resume or choose a new output')
        snapshot = import_splits(cfg, output/'frozen_data.json')
        if cfg['mdlm']['smoke_questions'] > len(snapshot['cohorts']['legacy']) or cfg['mdlm']['screen_questions'] > len(snapshot['cohorts']['legacy']):
            raise ValueError('Smoke/screen must fit entirely inside legacy dev')
        count = cfg['mdlm'][stage+'_questions']
        active = _data_config(cfg, snapshot, output/'frozen_data.json', count)
        ks = ([32, 64, 128] if stage == 'smoke' else [32, 64, 128, 256] if stage == 'screen'
              else active['generation']['budgets'])
        active['generation']['budgets'] = ks
        # Grid scales to the chosen action set; no tuning of actions by eval.
        if active['allocation']['budgets'] == list(range(32, 129, 4)):
            active['allocation']['budgets'] = sorted(set([*range(ks[0], ks[-1]+1, 4), ks[-1]]))
        sources = {p.name: file_hash(p) for p in Path(__file__).parent.glob('*.py')}
        identity = fingerprint({'stage': stage, 'config': active,
            'snapshot_sha256': file_hash(output/'frozen_data.json'), 'sources': sources})
        if path.exists() and read_json(path)['identity'] != identity:
            raise ValueError('Incompatible MDLM stage/config/data/code; use a new output')
        state = {'identity': identity, 'stage': stage, 'complete': False, 'phase': 'preparing',
                 'config': active, 'sources': sources}
        atomic_json(path, state)
        atomic_json(output/'config.resolved.json', active)
        try:
            if active['backend']['kind'] != 'mock':
                from .mdlm_checkpoint import ensure_checkpoint
                state['checkpoint'] = ensure_checkpoint(active['backend'], cfg['mdlm']['download_checkpoint'])
            ready = audit(active, output/'audit')
            if not ready['ready_generation'] or not ready['ready_scoring']:
                raise RuntimeError(f'MDLM readiness audit failed; see {output / "audit/audit.json"}')
            request = {'backend': active['backend'], 'generation': active['generation'],
                'groups': {name: generation_view(rows) for name, rows in snapshot['parts'].items()},
                'output': str(output/'preflight.json')}
            # Validate all protected splits, not just the first short batch.
            atomic_json(output/'preflight_request.json', request)
            if active['backend']['kind'] == 'mock':
                from .mdlm_preflight import run as preflight
                preflight(request)
            else:
                env = dict(os.environ)
                env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH', '')
                subprocess.run([active['backend']['python'], '-u', '-m', 'adaptive_text.mdlm_preflight',
                    str(output/'preflight_request.json')], env=env, check=True)
            started = time.monotonic()
            if stage in {'smoke', 'screen'}:
                state['phase'] = 'smoke';atomic_json(path, state)
                smoke = _data_config(active, snapshot, output/'frozen_data.json', cfg['mdlm']['smoke_questions'])
                smoke['generation']['budgets'] = [32, 64, 128]
                smoke['backend']['probe_determinism'] = True
                for sampler in ['confidence_argmax', 'ancestral']:
                    current = deepcopy(smoke)
                    current['generation']['sampler'] = sampler
                    if sampler == 'ancestral':
                        current['sampling'].update(protocol='stochastic', est=1, eval=0)
                        current['backend']['probe_determinism'] = False
                    result = run_collection(current, output/'smoke'/sampler, resume=resume, finalize=smoke_finalize)
                    state[sampler+'_smoke'] = result
            if stage == 'screen':
                state['phase'] = 'benchmark';atomic_json(path, state)
                target = output/'benchmark'
                if not (target/'benchmark.json').exists():
                    prepare(active, target)
                    atomic_json(target/'config.resolved.json', active)
                    measured = benchmark(active, target)
                else:
                    measured = read_json(target/'benchmark.json')
                if measured.get('recommended_batch_size') is None:
                    raise RuntimeError('No benchmark batch size completed all K; see benchmark.json')
                state['recommended_batch_size'] = measured['recommended_batch_size']
                state['collection_batch_size'] = active['generation']['batch_size']
                print(f"Benchmark recommends batch={state['recommended_batch_size']}; collection remains {state['collection_batch_size']}", flush=True)
            if stage != 'smoke':
                state['phase'] = stage;atomic_json(path, state)
                run_oracle_study(active, output/stage, resume=resume)
                state['collection_output'] = str(output/stage)
                state['total_outputs'] = count*len(ks)
            state.update(phase='complete', complete=True, wall_seconds=time.monotonic()-started)
            atomic_json(path, state)
            return state
        except BaseException as exc:
            state.update(phase='failed', error=f'{type(exc).__name__}: {exc}')
            atomic_json(path, state)
            raise
