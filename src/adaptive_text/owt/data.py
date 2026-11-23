"""Document-level, reference-free generator views and pinned streaming sources."""
from collections import Counter
from pathlib import Path
import hashlib
import random
import re
import numpy as np
from ..io import atomic_json, atomic_jsonl, read_json, read_jsonl, fingerprint, seed_for, file_hash


class ByteTokenizer:
    eos_token_id = 256
    vocab_size = 257
    def encode(self, text, **kwargs):
        return list(text.encode())
    def decode(self, ids, **kwargs):
        return bytes(i for i in ids if i < 256).decode(errors='replace')


def tokenizer(pin):
    if pin.get('mock'):
        return ByteTokenizer()
    from transformers import AutoTokenizer
    from .artifacts import verify_pin
    verify_pin(pin['tokenizer'])
    return AutoTokenizer.from_pretrained(pin['tokenizer']['path'], local_files_only=True)


def minhash(shingles):
    # Stable affine permutations, no process-randomized Python hashes.
    vals = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'little')
                     for s in shingles], dtype=np.uint64)
    rng = np.random.default_rng(4101)
    a = rng.integers(1, 2**63, 128, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2**63, 128, dtype=np.uint64)
    result = np.full(128, np.iinfo(np.uint64).max, dtype=np.uint64)
    for start in range(0, len(vals), 512):
        result = np.minimum(result, (vals[start:start+512, None] * a + b).min(axis=0))
    return result


def shingle_set(text):
    words = re.findall(r'\w+', text.casefold())
    return {' '.join(words[i:i+5]) for i in range(max(0, len(words)-4))}


def window(text, tok, g, key, seed):
    ids = tok.encode(text, add_special_tokens=False)
    length = g['prefix_length'] + g['suffix_length']
    if len(ids) < length:
        return None
    rng = random.Random(seed_for(seed, key))
    for start in rng.sample(range(len(ids)-length+1), min(32, len(ids)-length+1)):
        prefix, suffix = ids[start:start+g['prefix_length']], ids[start+g['prefix_length']:start+length]
        px, sy = tok.decode(prefix, skip_special_tokens=False), tok.decode(suffix, skip_special_tokens=False)
        if tok.encode(px, add_special_tokens=False) == prefix and tok.encode(sy, add_special_tokens=False) == suffix:
            return start, prefix, suffix, px, sy
    return None


def verify(root):
    root = Path(root)
    manifest = read_json(root/'manifest.json')
    rows = read_jsonl(root/'examples.jsonl')
    if manifest['hash'] != fingerprint(rows):
        raise ValueError('Continuation data checksum mismatch')
    if len({r['example_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate continuation IDs')
    return rows, manifest


def prepare(cfg, output, pin):
    root = Path(output)/'data'
    d, g = cfg['data'], cfg['generation']
    recipe = {'settings': {k:v for k,v in d.items() if k != 'manifest_root'},
              'lengths': [g['prefix_length'], g['suffix_length']],
              'tokenizer': pin.get('tokenizer', {'mock': True}), 'code': file_hash(__file__)}
    if d['local_path']:
        recipe['local_sha256'] = file_hash(d['local_path'])
    if (root/'manifest.json').exists():
        rows, manifest = verify(root)
        if manifest['recipe'] != recipe:
            raise ValueError('Data preparation changed; use a new output')
        return rows, manifest
    if d['manifest_root']:
        rows, saved = verify(d['manifest_root'])
        if saved['recipe']['tokenizer'] != recipe['tokenizer'] or saved['recipe']['lengths'] != recipe['lengths']:
            raise ValueError('Imported tokenizer or window lengths differ')
        atomic_jsonl(root/'examples.jsonl', rows)
        result = {**saved, 'recipe': recipe, 'imported_manifest_hash': saved['hash']}
        atomic_json(root/'manifest.json', result)
        return rows, result
    tok = tokenizer(pin)
    sources = d['sources']
    local = read_jsonl(d['local_path']) if d['local_path'] else None
    rows, seen, signatures, duplicates, filters, provenance = [], set(), [], [], Counter(), []
    for source in sources:
        name = source['name']
        if local is not None:
            stream = (r for r in local if r['source'] == name)
            prov = {'name': name, 'local_sha256': recipe['local_sha256']}
        elif pin.get('mock'):
            def synthetic():
                for i in range(d['per_source'] * 4):
                    rng = random.Random(seed_for(d['seed'], name, i))
                    yield {'text': ' '.join(''.join(rng.choices('abcdefghijklmnopqrstuvwxyz', k=9)) for _ in range(1200)), 'id': i}
            stream = synthetic()
            prov = {'name': name, 'mock': True}
        else:
            from datasets import load_dataset
            from huggingface_hub import HfApi
            revision = HfApi().dataset_info(source['dataset'], revision=source['revision']).sha
            stream = load_dataset(source['dataset'], source['config'], split='train', revision=revision, streaming=True)
            stream = stream.shuffle(seed=seed_for(d['seed'], name) % (2**32), buffer_size=10000)
            prov = {**source, 'revision': revision, 'split': 'train'}
        provenance.append(prov)
        accepted = 0
        for index, raw in enumerate(stream):
            if index >= d['max_scan']:
                break
            text = raw.get('text') if local is not None or pin.get('mock') else raw.get(source['field'])
            if not isinstance(text, str):
                filters['missing_text'] += 1
                continue
            normalized = ' '.join(text.casefold().split())
            digest = fingerprint(normalized)
            if digest in seen:
                filters['exact_duplicate'] += 1
                continue
            candidate = window(text, tok, g, [name, digest], d['seed'])
            if candidate is None:
                filters['short_or_nonroundtrip'] += 1
                continue
            shingles = shingle_set(normalized)
            if not shingles:
                filters['no_shingles'] += 1
                continue
            sig = minhash(shingles)
            match = next((item for item in signatures if np.mean(item[1] == sig) >= d['minhash_threshold']), None)
            if match:
                duplicates.append({'document': digest, 'group': match[0], 'source': name})
                filters['near_duplicate'] += 1
                continue
            start, prefix, suffix, px, sy = candidate
            seen.add(digest)
            signatures.append((digest, sig))
            rows.append({'example_id': fingerprint([name, digest, start]), 'source': name,
                         'document_hash': digest, 'duplicate_group': digest,
                         'original_id': str(raw.get('id', raw.get('url', index))), 'source_row': index,
                         'window_start': start, 'window_hash': fingerprint(prefix+suffix),
                         'prefix_ids': prefix, 'reference_ids': suffix, 'prefix': px, 'reference': sy,
                         'artifacts': {'replacement_characters': text.count('\ufffd'),
                                       'markup_markers': len(re.findall(r'@(?:xmath|xcite)|<[^>]+>', text))}})
            accepted += 1
            if accepted == d['per_source']:
                break
        if accepted != d['per_source']:
            raise ValueError(f'Only {accepted}/{d["per_source"]} eligible documents in {name}; increase data.max_scan')
    # Source-interleaved order gives every whole prefix of this list a balanced mixture.
    rows = [rows[s*d['per_source']+i] for i in range(d['per_source']) for s in range(len(sources))]
    manifest = {'hash': fingerprint(rows), 'recipe': recipe, 'provenance': provenance,
                'counts': dict(Counter(r['source'] for r in rows)), 'filters': dict(filters),
                'near_duplicates': duplicates, 'overlap_certified': False,
                'dedup': '128-permutation five-word MinHash; approximate threshold, no guarantee of complete detection'}
    atomic_jsonl(root/'examples.jsonl', rows)
    atomic_json(root/'manifest.json', manifest)
    return rows, manifest
