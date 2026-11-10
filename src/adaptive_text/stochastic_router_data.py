"""Verified stochastic labels and reusable question-only frozen MDLM features."""
from pathlib import Path
import numpy as np

from .io import file_hash, read_json
from .mdlm_data import validate_parts


def verified(root, name, hashes):
    path = root/name
    if hashes.get(name) != file_hash(path):
        raise ValueError('Corrupt source artifact: '+str(path))
    return path


def load_data(settings, *, evaluation=False):
    root, cache = [Path(settings[k]).resolve() for k in ['dataset_root','feature_root']]
    state, ready = read_json(root/'study.json'), read_json(cache/'data_ready.json')
    if not state['complete'] or ready['kind'] != 'dlm' or ready['extra_dlm_nfe'] != 1:
        raise ValueError('Need completed stochastic dataset and MDLM features')
    for name in ['train.npz','dev.npz','frozen_data.json']:
        verified(root,name,state['artifacts'])
    snap = read_json(root/'frozen_data.json')
    validate_parts(snap['parts'],snap['cohorts'])
    for name in ['frozen_data.json','features/dlm/features.npz','features/dlm/metadata.json']:
        verified(cache,name,ready['artifacts'])
    if read_json(cache/'frozen_data.json') != snap:
        raise ValueError('Feature and label question snapshots differ')
    meta=read_json(cache/'features/dlm/metadata.json')
    backend=read_json(root/'source_backend.json')
    if meta['encoder']['checkpoint'] != backend['checkpoint_sha256']:
        raise ValueError('Feature checkpoint differs from stochastic MDLM')
    if meta['encoder']['pooling'] != 'question-only-final-hidden-l2':
        raise ValueError('Unexpected frozen feature recipe')
    request=read_json(cache/'feature_request.json')['cfg']
    source=read_json(root/'identity.json')['settings']['source_root']
    saved=read_json(Path(source)/'oracle/config.resolved.json')
    for key in ['length','separator','precision']:
        if request['generation'][key] != saved['generation'][key]:
            raise ValueError('Feature prompt/numerical settings differ: '+key)
    for key in ['tokenizer','tokenizer_revision','attention','sdpa_backend']:
        if request['backend'][key] != saved['backend'][key]:
            raise ValueError('Feature backend differs: '+key)
    with np.load(root/'train.npz',allow_pickle=False) as z:
        train=z['rewards'].copy();costs=z['costs'].copy()
        if z['ids'].tolist() != [q['example_id'] for q in snap['parts']['train']]:
            raise ValueError('Train feature/label IDs differ')
    if costs.tolist() != [32,64,128] or train.ndim != 3 or train.shape[1:] != (3,64):
        raise ValueError('Expected K32/64/128 train S64')
    if not np.all((train==0)|(train==1)):
        raise ValueError('Nonbinary train rewards')
    expected={'train':[q['example_id'] for q in snap['parts']['train']],
              'legacy':snap['cohorts']['legacy'],'new':snap['cohorts']['new'],
              'calibration':[q['example_id'] for q in snap['parts']['calibration']]}
    with np.load(cache/'features/dlm/features.npz',allow_pickle=False) as z:
        arrays={}
        for key, ids in expected.items():
            if z[key+'_ids'].tolist() != ids:
                raise ValueError('Feature IDs differ: '+key)
            arrays[key]=z[key].copy()
    if any(x.ndim!=2 or x.shape[1]!=arrays['train'].shape[1] or not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError('Invalid features')
    mean=arrays['train'].mean(0,dtype=np.float64)
    scale=np.maximum(arrays['train'].std(0,dtype=np.float64),1e-6)
    arrays={k:np.asarray((v-mean)/scale,np.float32) for k,v in arrays.items()}
    with np.load(root/'dev.npz',allow_pickle=False) as z:
        ids=z['ids'].copy();legacy=z['is_legacy'].copy();est=z['est'].copy()
        if ids.tolist()!=expected['legacy']+expected['new'] or not np.array_equal(z['costs'],costs):
            raise ValueError('Dev IDs or costs differ')
        if not np.array_equal(legacy,np.isin(ids,expected['legacy'])) or est.shape!=(len(ids),3,64):
            raise ValueError('Dev cohort/est shape differs')
        # Hold evaluation outcomes out of training and hyperparameter selection.
        test=z['eval'].copy() if evaluation else None
    if test is not None and (test.shape!=(len(ids),3,128) or not np.all((test==0)|(test==1))):
        raise ValueError('Expected binary dev eval128')
    eval_variance=None if test is None else test.var(2,ddof=1)/test.shape[2]
    hashes={str(root/name):file_hash(root/name) for name in
            ['study.json','identity.json','source_backend.json','frozen_data.json','train.npz','dev.npz']}
    for name in ['data_ready.json','features/dlm/features.npz','features/dlm/metadata.json','feature_request.json']:
        hashes[str(cache/name)]=file_hash(cache/name)
    return dict(arrays=arrays,train=train.mean(2),legacy=est[legacy].mean(2),
                est=est.mean(2) if evaluation else None,test=None if test is None else test.mean(2),
                ids=ids,is_legacy=legacy,costs=costs,mean=mean,scale=scale,hashes=hashes,
                eval_variance=eval_variance)
