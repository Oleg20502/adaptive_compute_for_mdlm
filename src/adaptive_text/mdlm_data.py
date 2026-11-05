"""Import protected existing GSM8K partitions, without opening official test."""

from copy import deepcopy
from pathlib import Path

from .io import atomic_json, atomic_jsonl, file_hash, fingerprint, read_json, read_jsonl


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Frozen MDLM preparation changed: {path}; use a new output')
    else:
        atomic_json(path, value)


def validate_parts(parts, cohorts):
    from .data import normalize
    seen = set()
    for name in ['train', 'calibration', 'dev']:
        rows = parts[name]
        for row in rows:
            key = row['example_id']
            if (key in seen or row.get('question_hash') != key or not isinstance(row.get('gold_answer'), str)
                    or fingerprint(normalize(row['question'])) != key):
                raise ValueError('Duplicate, changed question ID/hash or invalid gold in frozen splits')
            seen.add(key)
    dev_ids = [r['example_id'] for r in parts['dev']]
    if cohorts['legacy'] + cohorts['new'] != dev_ids:
        raise ValueError('Frozen legacy/new IDs or order differ from dev')


def import_splits(cfg, target):
    sources = {}
    def verified(root, name):
        root = Path(root)
        prep_path, path = root/'preparation.json', root/name
        prep = read_json(prep_path)
        if prep.get('artifacts', {}).get(name) != file_hash(path):
            raise ValueError(f'Source artifact hash mismatch: {path}')
        for p in [prep_path, path]:
            sources[str(p.resolve())] = file_hash(p)
        return read_json(path)
    original = verified(cfg['mdlm']['source_root'], 'questions.json')
    expanded = verified(cfg['mdlm']['dev_root'], 'cohorts.json')
    # Verify the entire question record, not just membership.
    if original['dev'] != expanded['legacy']:
        raise ValueError('Source legacy dev records disagree')
    parts = {'train': original['train'], 'calibration': original['calibration'],
             'dev': expanded['legacy'] + expanded['new']}
    cohorts = {name: [r['example_id'] for r in expanded[name]] for name in ['legacy', 'new']}
    validate_parts(parts, cohorts)
    snapshot = {'parts': parts, 'cohorts': cohorts, 'sources': sources,
                'note': 'Original IDs/order; no repartition or official test access'}
    immutable_json(target, snapshot)
    return snapshot


def prepare_frozen(cfg, output):
    source = Path(cfg['data']['path'])
    snapshot = read_json(source)
    validate_parts(snapshot['parts'], snapshot['cohorts'])
    settings = {k: v for k, v in cfg['data'].items() if k not in {'questions', 'split'}}
    parts = deepcopy(snapshot['parts'])
    root = Path(output)/'data'
    # Slices retain their original records (including provenance/split fields).
    manifest = {'settings': settings, 'provenance': {'kind': 'frozen-existing-partitions',
                'snapshot_sha256': file_hash(source), 'sources': snapshot['sources']},
                'split_hashes': {name: fingerprint(rows) for name, rows in parts.items()},
                'counts': {name: len(rows) for name, rows in parts.items()},
                'cohort_ids': snapshot['cohorts']}
    if (root/'manifest.json').exists() and read_json(root/'manifest.json') != manifest:
        raise ValueError('Frozen data manifest changed; use a new output')
    for name, rows in parts.items():
        path = root/f'{name}.jsonl'
        if path.exists():
            if read_jsonl(path) != rows:
                raise ValueError(f'Corrupt frozen data split: {path}')
        else:
            atomic_jsonl(path, rows)
    immutable_json(root/'manifest.json', manifest)
    return manifest
