"""Immutable, verified Phase-0 snapshot and disjoint router-training labels."""
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import tempfile

import numpy as np

from ..analysis import utility_table
from ..collection import backend_identity
from ..io import atomic_json, file_hash, fingerprint, read_json, read_jsonl
from ..pipeline import run_collection


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(fd, 'wb') as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def source_signature(source):
    paths = [source / n for n in ['collection.json', 'scoring.json']]
    paths += sorted((source / 'data').glob('*.json*'))
    for folder in ['samples', 'scores']:
        paths += sorted((source / folder).glob('*.jsonl'))
    return fingerprint([(str(p.relative_to(source)), p.stat().st_size, p.stat().st_mtime_ns) for p in paths])


def prepare(cfg, source, output):
    source, output = Path(source).resolve(), Path(output)
    r = cfg['router']
    if source == output.resolve() or source in output.resolve().parents:
        raise ValueError('Router output must be separate from its read-only Phase-0 source')
    lock = source / '.writer.lock'
    handle = lock.open('r') if lock.exists() else None
    try:
        if handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError('Phase-0 source is being written; wait for completion') from exc
        signature = source_signature(source)
        source_backend=read_json(source/'collection.json')['identity']['backend']
        current_backend=backend_identity(cfg)
        for key in set(current_backend) - {'python','upstream_state'}:
            if source_backend.get(key)!=current_backend[key]:
                raise ValueError('Router backend differs from Phase 0: '+key)
        if current_backend.get('upstream_state',{}).get('commit')!=source_backend.get('upstream_state',{}).get('commit'):
            raise ValueError('Router upstream commit differs from Phase 0')
        settings = {k:r[k] for k in ['questions','dev_est','dev_eval']}
        settings['generation'] = cfg['generation']
        marker = output / 'source.json'
        if marker.exists():
            saved = read_json(marker)
            if (saved['source'] != str(source) or saved['source_signature'] != signature
                    or saved['settings'] != settings):
                raise ValueError('Router source/settings changed; use a new study output')
            for name, digest in saved['artifacts'].items():
                if file_hash(output/name) != digest:
                    raise ValueError('Corrupt router source snapshot: ' + name)
            return saved
        m, pools, costs, statuses, flags = utility_table(source)
        if flags.get('prefix_changed',0) or flags.get('remaining_mask',0):
            raise ValueError('Source has prefix/mask violations')
        if m['identity']['split'] != 'dev' or m['identity']['generation'] != cfg['generation']:
            raise ValueError('Expected a dev source with identical generation settings')
        if m['identity']['backend']['kind'] != cfg['backend']['kind']:
            raise ValueError('Router/source backend kinds differ')
        if pools['est'].shape[2] < r['dev_est'] or pools['eval'].shape[2] < r['dev_eval']:
            raise ValueError('Source has fewer dev est/eval rollouts than requested')
        parts = {n:read_jsonl(source/'data'/f'{n}.jsonl') for n in ['train','dev','calibration']}
        manifest = read_json(source/'data/manifest.json')
        for name, rows in parts.items():
            if fingerprint(rows) != manifest['split_hashes'][name]:
                raise ValueError('Source data hash mismatch: ' + name)
        if len(parts['train']) < r['questions'] or len(parts['calibration']) < 1:
            raise ValueError('Insufficient train/calibration questions in source')
        selected = {x['example_id']:x for x in parts['dev']}
        parts['dev'] = [selected[key] for key in m['example_ids']]
        parts['train'] = parts['train'][:r['questions']]
        seen = set()
        for rows in parts.values():
            for row in rows:
                if row['question_hash'] in seen:
                    raise ValueError('Duplicate/overlapping router questions')
                seen.add(row['question_hash'])
        atomic_json(output/'questions.json', parts)
        atomic_npz(output/'dev.npz', est=pools['est'][:,:,:r['dev_est']],
                   eval=pools['eval'][:,:,:r['dev_eval']], costs=costs,
                   ids=np.asarray(m['example_ids']))
        saved = {'source':str(source),'source_signature':signature,'settings':settings,
                 'experiment_id':m['experiment_id'],'source_backend':m['identity']['backend'],
                 'statuses':statuses,'flags':flags,'data_manifest':manifest,
                 'artifacts':{n:file_hash(output/n) for n in ['questions.json','dev.npz']}}
        atomic_json(marker, saved)
        return saved
    finally:
        if handle:
            handle.close()


def label_config(cfg):
    result = deepcopy(cfg)
    result['data'].update(split='train', questions=cfg['router']['questions'])
    result['sampling'].update(est=cfg['router']['rollouts'], eval=0)
    return result


def export_labels(cfg, output, *, _locked=False):
    manifest, pools, costs, _, flags = utility_table(output)
    if flags.get('prefix_changed',0) or flags.get('remaining_mask',0):
        raise ValueError('Training labels have prefix/mask violations')
    atomic_npz(Path(output)/'labels.npz', outcomes=pools['est'], costs=costs,
               ids=np.asarray(manifest['example_ids']))
    atomic_json(Path(output)/'labels.json',{'sha256':file_hash(Path(output)/'labels.npz'),
        'experiment_id':manifest['experiment_id'],'collection_sha256':file_hash(Path(output)/'collection.json')})
    return {'outputs':int(pools['est'].size)}


def collect_labels(cfg, source, output, resume=False):
    output, source = Path(output), Path(source)
    target = output/'labels'
    target.mkdir(parents=True, exist_ok=True)
    # Copy exactly the existing manifests, never reshuffle/re-download GSM8K.
    for name in ['manifest.json','train.jsonl']:
        dest = target/'data'/name
        content = (source/'data'/name).read_bytes()
        if dest.exists() and dest.read_bytes() != content:
            raise ValueError('Existing label manifest differs from source')
        if not dest.exists():
            from ..io import atomic_text
            atomic_text(dest, content.decode())
    return run_collection(label_config(cfg), target, resume=resume, finalize=export_labels)
