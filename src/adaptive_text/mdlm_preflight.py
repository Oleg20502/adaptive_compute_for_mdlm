"""Gold-free CPU tokenizer/length validation before any GPU model load."""

import sys
from pathlib import Path

import numpy as np

from .io import atomic_json, fingerprint, read_json


def run(request):
    backend, generation = request['backend'], request['generation']
    if backend['kind'] == 'mock':
        def prefix_length(question):
            return len(question.split())+2
        metadata = {'kind': 'mock', 'scientific': False}
    else:
        from .mdlm_checkpoint import manifest
        spec = manifest(backend)
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(backend['tokenizer'], revision=backend['tokenizer_revision'],
            allow_patterns=['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                            'vocab.json', 'merges.txt', 'config.json'])
        sys.path.insert(0, str(Path(backend['upstream_root']).resolve()))
        import dataloader
        from omegaconf import OmegaConf
        tokenizer = dataloader.get_tokenizer(OmegaConf.create({'data': {'tokenizer_name_or_path': snapshot}}))
        digest = fingerprint(tokenizer.backend_tokenizer.to_str())
        if digest != spec['tokenizer_content_hash']:
            raise ValueError('Preflight tokenizer hash differs from pinned MDLM manifest')
        sep = tokenizer(generation['separator'], add_special_tokens=False).input_ids
        def prefix_length(question):
            return 1+len(tokenizer(question.strip(), add_special_tokens=False).input_ids)+len(sep)
        metadata = {'kind': 'sflm', 'tokenizer_revision': backend['tokenizer_revision'],
                    'tokenizer_sha256': digest, 'separator_token_ids': sep, 'separator': generation['separator']}
    result = {'tokenizer': metadata, 'K': generation['budgets'], 'length': generation['length'], 'groups': {}}
    for name, rows in request['groups'].items():
        if any(set(row) != {'example_id', 'question'} for row in rows):
            raise ValueError('Preflight accepts only gold-free prompts')
        lengths = np.array([generation['length']-prefix_length(row['question']) for row in rows])
        if not len(lengths):
            raise ValueError('Empty frozen preflight split')
        if np.any(lengths <= 0) or (generation['sampler'] in {'confidence_argmax','confidence_categorical'} and np.any(lengths < max(generation['budgets']))):
            raise ValueError(f'Confidence K exceeds masked suffix length in {name}; no truncation/empty steps allowed')
        result['groups'][name] = {'questions': len(rows), 'min_suffix': int(lengths.min()),
            'median_suffix': float(np.median(lengths)), 'max_suffix': int(lengths.max()),
            'ids': [r['example_id'] for r in rows], 'suffix_lengths': lengths.tolist()}
    atomic_json(request['output'], result)
    return result


if __name__ == '__main__':
    run(read_json(sys.argv[1]))
