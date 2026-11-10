"""Read-only greedy labels/features, with new binary outcomes held until selection."""
from pathlib import Path
import numpy as np

from .io import read_json,file_hash
from .mdlm_data import validate_parts
from .stochastic_router_data import verified


def load_data(s,*,evaluation=False):
    root,cache=[Path(s[k]).resolve() for k in ['dataset_root','feature_root']]
    if not read_json(root/'study.json')['complete']:raise ValueError('Greedy source incomplete')
    ready=read_json(cache/'data_ready.json')
    if ready['kind']!='dlm' or ready['extra_dlm_nfe']!=1:raise ValueError('Need frozen MDLM feature cache')
    names=['frozen_data.json','legacy_labels.npz','train_labels/labels.npz','train_labels/labels.json',
           'features/dlm/features.npz','features/dlm/metadata.json']
    for name in names:verified(cache,name,ready['artifacts'])
    snapshot=read_json(root/'frozen_data.json');validate_parts(snapshot['parts'],snapshot['cohorts'])
    if snapshot!=read_json(cache/'frozen_data.json'):raise ValueError('Feature/label frozen splits differ')
    source=root/'oracle';meta=read_json(source/'utility_table.json')
    if meta['sha256']!=file_hash(source/'utility_table.npz'):raise ValueError('Greedy dev snapshot corrupt')
    backend=read_json(source/'backend.json');feature=read_json(cache/'features/dlm/metadata.json')
    if feature['encoder']['checkpoint']!=backend['checkpoint_sha256'] or feature['encoder']['pooling']!='question-only-final-hidden-l2':
        raise ValueError('Feature checkpoint/pooling differs')
    cfg=read_json(source/'config.resolved.json');request=read_json(cache/'feature_request.json')['cfg']
    if cfg['generation']['sampler']!='confidence_argmax':raise ValueError('Expected greedy decoder')
    for key in ['length','separator','precision']:
        if cfg['generation'][key]!=request['generation'][key]:raise ValueError('Feature prompt/numerics differ: '+key)
    for key in ['tokenizer','tokenizer_revision','attention','sdpa_backend']:
        if cfg['backend'][key]!=request['backend'][key]:raise ValueError('Feature backend differs: '+key)
    expected={'train':[r['example_id'] for r in snapshot['parts']['train']],
              'legacy':snapshot['cohorts']['legacy'],'new':snapshot['cohorts']['new'],
              'calibration':[r['example_id'] for r in snapshot['parts']['calibration']]}
    with np.load(cache/'train_labels/labels.npz',allow_pickle=False) as z:
        train=z['rewards'].copy();costs=z['costs'].copy()
        if z['ids'].tolist()!=expected['train'] or train.shape!=(len(expected['train']),4):raise ValueError('Train IDs/shape differ')
    if costs.tolist()!=[32,64,128,256]:raise ValueError('Expected frozen four-K greedy table')
    with np.load(cache/'legacy_labels.npz',allow_pickle=False) as z:
        legacy_y=z['rewards'].copy()
        if z['ids'].tolist()!=expected['legacy'] or not np.array_equal(z['costs'],costs):raise ValueError('Legacy IDs/costs differ')
    with np.load(source/'utility_table.npz',allow_pickle=False) as z:
        ids=z['ids'].copy();legacy=z['is_legacy'].copy()
        if ids.tolist()!=expected['legacy']+expected['new'] or not np.array_equal(z['costs'],costs):raise ValueError('Dev IDs/costs differ')
        if not np.array_equal(legacy,np.isin(ids,expected['legacy'])):raise ValueError('Legacy mask differs')
        test=z['rewards'].copy() if evaluation else None
    if test is not None and not np.array_equal(test[legacy],legacy_y):raise ValueError('Legacy source labels changed')
    for value in [train,legacy_y,*([test] if test is not None else [])]:
        if not np.all((value==0)|(value==1)):raise ValueError('Nonbinary greedy outcomes')
    with np.load(cache/'features/dlm/features.npz',allow_pickle=False) as z:
        arrays={}
        for name,ids_part in expected.items():
            if z[name+'_ids'].tolist()!=ids_part:raise ValueError('Feature IDs differ: '+name)
            arrays[name]=z[name].copy()
    if any(x.ndim!=2 or x.shape[1]!=arrays['train'].shape[1] or not np.isfinite(x).all() for x in arrays.values()):raise ValueError('Invalid features')
    mean=arrays['train'].mean(0,dtype=np.float64);scale=np.maximum(arrays['train'].std(0,dtype=np.float64),1e-6)
    arrays={name:np.asarray((x-mean)/scale,np.float32) for name,x in arrays.items()}
    columns=np.flatnonzero(costs<=int(s['grid'][1:]))
    hashes={str(cache/name):file_hash(cache/name) for name in [*names,'data_ready.json','feature_request.json']}
    for name in ['study.json','frozen_data.json','oracle/utility_table.npz','oracle/utility_table.json','oracle/backend.json','oracle/config.resolved.json']:
        hashes[str(root/name)]=file_hash(root/name)
    return dict(arrays=arrays,train=train[:,columns].astype(float),legacy=legacy_y[:,columns].astype(float),
        est=None if test is None else test[:,columns].astype(float),test=None if test is None else test[:,columns].astype(float),
        baseline_legacy=legacy_y.astype(float),baseline_test=None if test is None else test.astype(float),baseline_costs=costs,
        costs=costs[columns],ids=ids,is_legacy=legacy,mean=mean,scale=scale,hashes=hashes,
        eval_variance=None if test is None else np.zeros((len(ids),len(columns))))
