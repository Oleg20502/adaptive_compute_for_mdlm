"""Configuration intentionally separated from historical GSM8K defaults."""
from copy import deepcopy
from pathlib import Path
import sys
import json
import yaml
from ..config import merge

DEFAULTS = {
    'backend': {'kind': 'hf', 'model': 'kuleshov-group/mdlm-owt',
                'revision': 'd0958fa851335ece6c15260ce0025f030673c0fb',
                'tokenizer': 'openai-community/gpt2', 'tokenizer_revision': 'main'},
    'data': {'seed': 4101, 'per_source': 512, 'max_scan': 100000,
             'local_path': None, 'manifest_root': None, 'minhash_threshold': .8,
             'sources': [
                 {'name': 'c4', 'dataset': 'allenai/c4', 'config': 'en', 'field': 'text', 'revision': 'main'},
                 {'name': 'wikipedia', 'dataset': 'wikimedia/wikipedia', 'config': '20231101.en', 'field': 'text', 'revision': 'main'},
                 {'name': 'news', 'dataset': 'abisee/cnn_dailymail', 'config': '3.0.0', 'field': 'article', 'revision': 'main'},
                 {'name': 'pubmed', 'dataset': 'ccdv/pubmed-summarization', 'config': 'document', 'field': 'article', 'revision': 'main'}]},
    'generation': {'prefix_length': 512, 'suffix_length': 512, 'budgets': [32, 64, 128, 256, 512],
                   'batch_size': 16, 'temperature': 1., 'sampling_eps': 1e-5,
                   'noise_eps': .001, 'probability_chunk': 64},
    'sampling': {'seed': 5101, 'est': 16, 'eval': 16},
    'execution': {'devices': [0], 'python': sys.executable},
    'scoring': {'batch_size': 8, 'loss_chunk': 64, 'precision': 'bfloat16',
                'gpt2': {'model': 'openai-community/gpt2-large', 'revision': 'main'},
                'qwen': {'model': 'Qwen/Qwen2.5-1.5B', 'revision': 'main'}},
    'analysis': {'bootstrap': 2000, 'seed': 6101, 'cap_step': 8,
                 'est_sizes': [1, 2, 4, 8, 16, 32, 64, 128]},
    'benchmark': {'batch_sizes': [8, 16, 32, 64], 'warmup': 1, 'repeats': 2}}


def load(path=None, overrides=()):
    if path:
        source = Path(path)
        values = json.loads(source.read_text()) if source.suffix == '.json' else yaml.safe_load(source.read_text())
        cfg = merge(DEFAULTS, values or {})
    else:
        cfg = deepcopy(DEFAULTS)
    for override in overrides:
        key, value = override.split('=', 1)
        node = cfg
        parts = key.split('.')
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise ValueError(f'Unknown OWT setting: {key}')
        node[parts[-1]] = yaml.safe_load(value)
    validate(cfg)
    return cfg


def validate(cfg):
    g, s, e = cfg['generation'], cfg['sampling'], cfg['execution']
    if cfg['backend']['kind'] not in {'hf', 'mock'}:
        raise ValueError('OWT backend must be hf or mock')
    for field in ['prefix_length', 'suffix_length', 'batch_size', 'probability_chunk']:
        if type(g[field]) is not int or g[field] < 1:
            raise ValueError(f'Invalid generation.{field}')
    if g['prefix_length'] + g['suffix_length'] > 1024 or g['temperature'] != 1:
        raise ValueError('OWT requires context <=1024 and T=1')
    if not 0 < g['sampling_eps'] < 1 or not 0 < g['noise_eps'] < 1:
        raise ValueError('Invalid ancestral epsilon')
    if not g['budgets'] or g['budgets'] != sorted(set(g['budgets'])) or any(type(k) is not int or k < 1 for k in g['budgets']):
        raise ValueError('Budgets must be sorted unique positive integers')
    devices = e['devices']
    if (not isinstance(devices, list) or len(devices) not in {1, 2, 4, 8}
            or any(type(d) is not int or d < 0 for d in devices) or len(set(devices)) != len(devices)):
        raise ValueError('execution.devices needs 1,2,4 or 8 unique nonnegative visible GPU indices')
    if any(type(s[p]) is not int or s[p] < 1 for p in ['est', 'eval']):
        raise ValueError('Independent positive est/eval pools required')
    if cfg['scoring']['precision'] not in {'float32', 'bfloat16'}:
        raise ValueError('Invalid scoring precision')
    if cfg['scoring']['batch_size'] < 1 or cfg['scoring']['loss_chunk'] < 1:
        raise ValueError('Invalid scoring batch/chunk')
    if cfg['data']['per_source'] < 1 or cfg['analysis']['bootstrap'] < 1 or cfg['analysis']['cap_step'] < 1:
        raise ValueError('Invalid dataset/analysis size')
