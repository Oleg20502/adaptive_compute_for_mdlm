"""One model per visible GPU; scheduling never changes batch jobs or RNG seeds."""
import os
from pathlib import Path
import subprocess
from copy import deepcopy

from .io import atomic_json, read_json
from .pipeline import _stop_generator


# Reviewed d7e8bb2 migration: T=1 skips the new noise multiplication and keeps
# upstream temperature=1. Other code changes must never pass this exception.
T1_MIGRATION = {
    'backends.py': ('1e48500968399699c9e72c0aea7055b6f3e313b95f3e2f265314af1ffa74d66a',
                    '7ff6909d1329cccab1e90688c3eced5d3ce9e4106105f3d3d9e0bf3552eb67ef'),
    'stochastic_confidence.py': ('d403a4d0acf19ff05a9dd51a5e183ea421bae0087f8160df4d8fed6366e019e4',
                                'a235ca4d8ad396cc464e2856c4b262a1b2fa954896fa53c0494c4780d96c153f')}


def compatible_metadata(expected):
    expected = deepcopy(expected)
    recipe = expected.get('confidence_recipe', {})
    if recipe.get('source_sha256') == T1_MIGRATION['stochastic_confidence.py'][0]:
        if recipe.get('temperature') != 1 or recipe.get('token_proposal') != 'gumbel-max-log-p-minus-log-exponential':
            raise ValueError('Unrecognized old T1 recipe')
        recipe.update(source_sha256=T1_MIGRATION['stochastic_confidence.py'][1],
            token_proposal='gumbel-max-log-p-minus-temperature-log-exponential',
            upstream_temperature=1., confidence_probability='original-untempered-model-log-probability')
    return expected


def partition_jobs(jobs, count):
    if count < 1:
        raise ValueError('Need at least one GPU')
    groups = [[] for _ in range(count)]
    loads = [0] * count
    # Longest jobs first, stable ties. Whole batches move without changing RNG.
    for job in sorted(jobs, key=lambda j: -j['K'] * len(j['prompts'])):
        rank = min(range(count), key=lambda i: (loads[i], i))
        groups[rank].append(job)
        loads[rank] += job['K'] * len(job['prompts'])
    return groups


class GeneratorGroup:
    def __init__(self, processes):
        self.processes = processes

    def poll(self):
        codes = [p.poll() for p in self.processes]
        failed = next((code for code in codes if code not in (None, 0)), None)
        if failed is not None:
            self.stop()
            return failed
        return 0 if all(code == 0 for code in codes) else None

    def stop(self):
        for process in self.processes:
            _stop_generator(process)


def launcher(devices):
    def start(cfg, output, jobs, experiment_id):
        if not jobs:
            return None
        output = Path(output).resolve()
        groups = partition_jobs(jobs, len(devices))
        processes = []
        try:
            for rank, (device, group) in enumerate(zip(devices, groups)):
                if not group:
                    continue
                folder = output / 'generators' / f'rank{rank}'
                request = folder / 'request.json'
                atomic_json(request, {'backend': cfg['backend'], 'generation': cfg['generation'],
                    'jobs': group, 'output': str(output), 'experiment_id': experiment_id,
                    'rank_output': str(folder), 'device': device})
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
                env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
                with (folder / 'worker.log').open('a') as log:
                    processes.append(subprocess.Popen([cfg['backend']['python'], '-u', '-m',
                        'adaptive_text.multigpu', str(request)], env=env,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            atomic_json(output / 'schedule.json', {'devices': devices,
                'groups': [[j['job_id'] for j in group] for group in groups],
                'estimated_nfe_outputs': [sum(j['K']*len(j['prompts']) for j in group) for group in groups]})
            group = GeneratorGroup(processes)
            group.log_path = output / 'generators/rank*/worker.log'
            return group
        except BaseException:
            GeneratorGroup(processes).stop()
            raise
    return start


def worker(request):
    from .backends import make_backend
    from .collection import execute_jobs
    from .worker import benchmark_backend
    backend = make_backend(request['backend'], request['generation'])
    output, folder = Path(request['output']), Path(request['rank_output'])
    atomic_json(folder/'backend.json', backend.metadata)
    # Parent pins metadata from the existing eval collection. Check each GPU,
    # including numerical recipe and library versions, before producing samples.
    if backend.metadata != read_json(output/'backend.json'):
        raise RuntimeError('GPU backend differs from existing T1 eval; inspect generators/rank*/backend.json')
    bench = benchmark_backend(backend, {'generation': request['generation'],
        'benchmark': {'batch_sizes': [request['generation']['batch_size']], 'warmup': 1, 'repeats': 2},
        'prompts': request['jobs'][0]['prompts'], 'seed': 9101})
    if any(row['status'] != 'ok' or row['actual_nfe'] != row['K'] for row in bench['measurements']):
        raise RuntimeError('Multi-GPU benchmark failed')
    atomic_json(folder/'benchmark.json', bench)
    execute_jobs(backend, request['jobs'], output, request['experiment_id'], request['backend']['kind'])


if __name__ == '__main__':
    import sys
    worker(read_json(sys.argv[1]))
