"""Pinned downloads and immutable job scheduling, independent of GPU count."""
from pathlib import Path
import importlib.metadata
from ..io import atomic_json, read_json, file_hash, fingerprint, seed_for


def pin_model(repo, revision, tokenizer=False):
    from huggingface_hub import HfApi, snapshot_download
    commit = HfApi().model_info(repo, revision=revision).sha
    patterns = (['*.json', '*.txt', '*.model', '*.tiktoken'] if tokenizer else
                ['*.json', '*.py', '*.safetensors', '*.txt', '*.model', '*.tiktoken'])
    path = Path(snapshot_download(repo, revision=commit, allow_patterns=patterns))
    hashes = {str(p.relative_to(path)): file_hash(p) for p in sorted(path.rglob('*')) if p.is_file()}
    return {'repo': repo, 'revision': commit, 'files': hashes, 'path': str(path)}


def verify_pin(pin):
    for name, digest in pin['files'].items():
        if file_hash(Path(pin['path']) / name) != digest:
            raise ValueError(f'Pinned file changed: {name}')


def pins(cfg, output, evaluator=None):
    path = Path(output) / ('models.json' if evaluator is None else f'evaluator_{evaluator}.json')
    b = cfg['backend']
    versions = {}
    for name in ['torch', 'transformers', 'tokenizers']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    recipe = ({'backend': b} if evaluator is None else
              {'evaluator': cfg['scoring'][evaluator], 'precision': cfg['scoring']['precision'],
               'versions': versions, 'sdpa': 'flash_math',
               'boundary': 'encode-segments-separately-no-specials-v1',
               'score_code': file_hash(Path(__file__).with_name('scoring.py'))})
    if path.exists():
        result = read_json(path)
        if result['recipe'] == recipe:
            return result
        if evaluator is None:
            raise ValueError(f'Incompatible pinned recipe: {path}')
        # New metric code/precision gets a separate score namespace. Keep the
        # previously pinned weights unless the user explicitly changes selector.
        old_selector = result['recipe'].get('evaluator')
        if old_selector == recipe.get('evaluator'):
            result = {**result, 'recipe': recipe}
        elif b['kind'] == 'mock':
            result = {'recipe': recipe, 'mock': True}
        else:
            item = cfg['scoring'][evaluator]
            result = {'recipe': recipe, 'model': pin_model(item['model'], item['revision'])}
        atomic_json(path, result)
        atomic_json(Path(output)/'evaluators'/evaluator/(fingerprint(result)+'.json'),result)
        return result
    if b['kind'] == 'mock':
        result = {'recipe': recipe, 'mock': True}
    elif evaluator:
        item = cfg['scoring'][evaluator]
        result = {'recipe': recipe, 'model': pin_model(item['model'], item['revision'])}
    else:
        result = {'recipe': recipe, 'model': pin_model(b['model'], b['revision']),
                  'tokenizer': pin_model(b['tokenizer'], b['tokenizer_revision'], True)}
    atomic_json(path, result)
    if evaluator:
        atomic_json(Path(output)/'evaluators'/evaluator/(fingerprint(result)+'.json'),result)
    return result


def score_directory(output, evaluator, pin=None):
    pin = pin or read_json(Path(output)/f'evaluator_{evaluator}.json')
    return Path(output)/'scores'/evaluator/fingerprint(pin)


def generation_identity(cfg, model_pins, manifest):
    from ..io import environment
    versions = {}
    for name in ['torch', 'transformers', 'safetensors', 'einops', 'numpy']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'models': model_pins, 'data_hash': manifest['hash'], 'generation': cfg['generation'],
            'sampling_seed': cfg['sampling']['seed'], 'versions': versions,
            'sources': {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))
                        if p.name in {'backend.py', 'data.py', 'artifacts.py', 'worker.py'}},
            'attention_source': file_hash(Path(__file__).parents[1] / 'attention.py')}


def plan_jobs(cfg, rows, output, identity):
    path = Path(output) / 'collection.json'
    ident = fingerprint(identity)
    jobs = []
    # Pool sizes excluded from identity; growing a pool keeps old jobs/seeds.
    for k in cfg['generation']['budgets']:
        for pool in ['est', 'eval']:
            for rollout in range(cfg['sampling'][pool]):
                for start in range(0, len(rows), cfg['generation']['batch_size']):
                    prompts = [{'example_id': r['example_id'], 'prefix_ids': r['prefix_ids']}
                               for r in rows[start:start + cfg['generation']['batch_size']]]
                    job = {'K': k, 'pool': pool, 'rollout_id': rollout, 'prompts': prompts}
                    job['job_id'] = fingerprint(job)
                    job['seed'] = seed_for(cfg['sampling']['seed'], ident, job['job_id'])
                    jobs.append(job)
    if path.exists():
        old = read_json(path)
        if old['identity'] != identity:
            raise ValueError('Incompatible generation identity; use a new output')
        lookup = {j['job_id']: j for j in jobs}
        if any(lookup.get(j['job_id']) != j for j in old['jobs']):
            raise ValueError('Cannot shrink pools or alter frozen batch jobs')
    result = {'experiment_id': ident, 'identity': identity, 'jobs': jobs,
              'rollouts': cfg['sampling'], 'example_ids': [r['example_id'] for r in rows]}
    atomic_json(path, result)
    return result


def partition(jobs, count):
    groups, loads = [[] for _ in range(count)], [0] * count
    for job in sorted(jobs, key=lambda j: -(j.get('K', 0) + 1) * len(j.get('prompts', j.get('samples', [])))):
        rank = min(range(count), key=lambda i: (loads[i], i))
        groups[rank].append(job)
        loads[rank] += (job.get('K', 0) + 1) * len(job.get('prompts', job.get('samples', [])))
    return groups


def sample_path(output, job):
    return Path(output) / 'samples' / (job['job_id'] + '.jsonl')


def valid_samples(output, job, experiment_id):
    from ..io import read_jsonl
    path = sample_path(output, job)
    if not path.exists():
        return None
    rows = read_jsonl(path)
    if [r['example_id'] for r in rows] != [p['example_id'] for p in job['prompts']]:
        raise ValueError(f'Corrupt shard {path}')
    for row in rows:
        if (row['job_id'] != job['job_id'] or row['experiment_id'] != experiment_id
                or row['K'] != job['K'] or row['pool'] != job['pool']
                or row['rollout_id'] != job['rollout_id'] or row['seed'] != job['seed']
                or row['actual_nfe'] != job['K'] + 1 or not row['prefix_preserved'] or row['contains_mask']):
            raise ValueError(f'Invalid sample identity or invariants: {path}')
    return rows
