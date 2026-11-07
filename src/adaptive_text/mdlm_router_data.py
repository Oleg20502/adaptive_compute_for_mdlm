"""Shared greedy labels/features for both MDLM router action sets."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess

import numpy as np

from .data import generation_view
from .deterministic_analysis import utility_table, atomic_npz
from .io import atomic_json, file_hash, fingerprint, read_json
from .mdlm_data import immutable_json, validate_parts
from .router import features


def source_inputs(source, *, check_generation=True):
    source=Path(source).resolve();root=source/'oracle'
    if not read_json(source/'study.json')['complete']:
        raise ValueError('MDLM router requires a completed oracle study')
    manifest,y,costs,statuses,counts=utility_table(root)
    if costs.tolist()!=[32,64,128,256] or manifest['identity']['generation']['sampler']!='confidence_argmax':
        raise ValueError('Expected completed greedy MDLM K32/64/128/256 table')
    profile=read_json(root/'utility_table.json')
    if profile['sha256']!=file_hash(root/'utility_table.npz'):
        raise ValueError('Corrupt source utility snapshot')
    snapshot=read_json(source/'frozen_data.json')
    validate_parts(snapshot['parts'],snapshot['cohorts'])
    if file_hash(source/'frozen_data.json')!=manifest['identity']['data_manifest']['provenance']['snapshot_sha256']:
        raise ValueError('Source question snapshot hash mismatch')
    ids=[q['example_id'] for q in snapshot['parts']['dev']]
    if ids!=manifest['example_ids']:
        raise ValueError('Source oracle must cover the full frozen dev in original order')
    backend=read_json(root/'backend.json')
    saved=read_json(root/'config.resolved.json')
    if backend['kind']!='mock':
        spec=read_json(saved['backend']['checkpoint_manifest'])
        if backend['checkpoint_sha256']!=spec['sha256'] or backend['tokenizer_sha256']!=spec['tokenizer_content_hash']:
            raise ValueError('Oracle checkpoint/tokenizer differs from pinned MDLM')
    # New train labels must use exactly the decoder that produced old dev labels.
    for name,digest in manifest['identity']['sources'].items():
        if check_generation and file_hash(Path(__file__).with_name(name))!=digest:
            raise ValueError('Generation code differs from source oracle: '+name)
    paths=[source/'frozen_data.json',root/'collection.json',root/'utility_table.npz',root/'utility_table.json',
           root/'scoring.json',root/'backend.json',root/'config.resolved.json']
    hashes={str(p):file_hash(p) for p in paths}
    legacy=np.isin(ids,snapshot['cohorts']['legacy'])
    return {'source':source,'root':root,'manifest':manifest,'snapshot':snapshot,'saved':saved,
            'legacy':y[legacy].copy(),'legacy_ids':np.asarray(ids)[legacy], 'costs':costs,
            'hashes':hashes,'kind':'mock' if backend['kind']=='mock' else 'dlm'}


def finalize_labels(cfg, output, *, _locked=False):
    manifest,y,costs,statuses,counts=utility_table(output)
    atomic_npz(Path(output)/'labels.npz',rewards=y,costs=costs,ids=np.asarray(manifest['example_ids']),statuses=statuses)
    meta={'shape':list(y.shape),'sha256':file_hash(Path(output)/'labels.npz'),
          'experiment_id':manifest['experiment_id'],'statuses':counts,'protocol':'deterministic'}
    atomic_json(Path(output)/'labels.json',meta)
    return meta


def effective_config(cfg, source, cache):
    effective=deepcopy(source['saved'])
    effective['router']=deepcopy(cfg['router'])
    effective['mdlm_router']=deepcopy(cfg['mdlm_router'])
    effective['data'].update(source='prepared',path=str(cache/'frozen_data.json'),split='train',
                             questions=cfg['mdlm_router']['train_questions'],
                             train_size=cfg['mdlm_router']['train_questions'])
    effective['backend']['probe_determinism']=False
    return effective


def prepare_cache(cfg, source, output, resume):
    settings=cfg['mdlm_router'];cache=Path(settings['cache_root']).resolve() if settings['cache_root'] else output
    n=settings['train_questions'];snapshot=deepcopy(source['snapshot'])
    if n>len(snapshot['parts']['train']):
        raise ValueError('Requested MDLM router train exceeds protected source train')
    snapshot['parts']['train']=snapshot['parts']['train'][:n]
    validate_parts(snapshot['parts'],snapshot['cohorts'])
    kind=source['kind']
    feature_code=file_hash(Path(features.__file__))
    key=fingerprint({'inputs':source['hashes'],'n':n,'kind':kind,'feature_code':feature_code,
                     'feature_batch_size':cfg['router']['feature_batch_size']})
    marker=cache/'data_ready.json'
    if marker.exists():
        meta=read_json(marker)
        if meta['identity']!=key:
            raise ValueError('Cached MDLM labels/features differ from source, N or encoder recipe')
        for name,digest in meta['artifacts'].items():
            if file_hash(cache/name)!=digest:raise ValueError('Corrupt MDLM router cache: '+name)
        return load_cache(cache,meta,source)
    if settings['cache_root']:
        raise ValueError('Requested cache_root has no completed data_ready.json')
    immutable_json(cache/'frozen_data.json',snapshot)
    effective=effective_config(cfg,source,cache)
    feature_cfg=deepcopy(effective)
    feature_cfg['router']['device']='cpu' if kind=='mock' else 'cuda'
    groups={'train':snapshot['parts']['train'],
            'legacy':[q for q in snapshot['parts']['dev'] if q['example_id'] in set(snapshot['cohorts']['legacy'])],
            'new':[q for q in snapshot['parts']['dev'] if q['example_id'] in set(snapshot['cohorts']['new'])],
            'calibration':snapshot['parts']['calibration']}
    request={'cfg':feature_cfg,'output':str(cache),'kind':kind,
             'parts':{name:generation_view(rows) for name,rows in groups.items()},'identity':key}
    atomic_json(cache/'feature_request.json',request)
    # Fast encoder sanity check happens before the ~50-minute train collection.
    if kind=='mock':
        features.cache_one(feature_cfg,cache,kind,request['parts'],key)
    else:
        env=dict(os.environ)
        env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
        python=cfg['router']['python'] or effective['backend']['python']
        subprocess.run([python,'-u','-m','adaptive_text.router.feature_worker',str(cache/'feature_request.json')],
                       check=True,env=env)
    atomic_npz(cache/'legacy_labels.npz',rewards=source['legacy'],ids=source['legacy_ids'],costs=source['costs'])
    from .pipeline import run_collection
    run_collection(effective,cache/'train_labels',resume=resume,finalize=finalize_labels)
    paths=['frozen_data.json','legacy_labels.npz','train_labels/labels.npz','train_labels/labels.json',
           f'features/{kind}/features.npz',f'features/{kind}/metadata.json']
    meta={'identity':key,'kind':kind,'train_questions':n,'extra_dlm_nfe':int(kind=='dlm'),
          'artifacts':{name:file_hash(cache/name) for name in paths},'source_hashes':source['hashes']}
    atomic_json(marker,meta)
    return load_cache(cache,meta,source)


def load_cache(cache,meta,source):
    cache=Path(cache);kind=meta['kind']
    fm=read_json(cache/f'features/{kind}/metadata.json')
    if (kind!=source['kind'] or meta['extra_dlm_nfe']!=int(kind=='dlm')
            or fm['encoder']['extra_dlm_nfe']!=int(kind=='dlm')):
        raise ValueError('Cached encoder kind/overhead differs from MDLM protocol')
    if kind=='dlm' and fm['encoder']['checkpoint']!=source['manifest']['identity']['backend']['checkpoint_sha256']:
        raise ValueError('Cached features belong to another checkpoint')
    snapshot=read_json(cache/'frozen_data.json')
    with np.load(cache/'train_labels/labels.npz',allow_pickle=False) as f:
        train=f['rewards'];ids=f['ids'];costs=f['costs']
    if (ids.tolist()!=[q['example_id'] for q in snapshot['parts']['train']] or train.shape!=(len(ids),4)
            or len(ids)!=meta['train_questions'] or not np.all((train==0)|(train==1))):
        raise ValueError('Training label IDs/shape differ')
    np.testing.assert_array_equal(costs,source['costs'])
    with np.load(cache/'legacy_labels.npz',allow_pickle=False) as f:
        legacy=f['rewards'];np.testing.assert_array_equal(f['ids'],source['legacy_ids'])
    np.testing.assert_array_equal(legacy,source['legacy'])
    arrays={}
    with np.load(cache/f'features/{kind}/features.npz',allow_pickle=False) as f:
        expected={'train':ids.tolist(),'legacy':source['snapshot']['cohorts']['legacy'],
                  'new':source['snapshot']['cohorts']['new'],
                  'calibration':[q['example_id'] for q in snapshot['parts']['calibration']]}
        for name,values in expected.items():
            if f[name+'_ids'].tolist()!=values:raise ValueError('Feature IDs differ: '+name)
            arrays[name]=f[name].copy()
    if any(a.ndim!=2 or a.shape[1]!=arrays['train'].shape[1] or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Invalid MDLM feature arrays')
    return {'cache':cache,'identity':meta['identity'],'metadata':meta,'arrays':arrays,'targets':train,
            'legacy':legacy,'costs':costs,'overhead':meta['extra_dlm_nfe'],'kind':kind,
            'source':source,'feature_sha256':meta['artifacts'][f'features/{kind}/features.npz']}


def load_evaluation(data):
    source=data['source']
    path=source['root']/'utility_table.npz'
    if file_hash(path)!=source['hashes'][str(path)]:raise ValueError('Evaluation source changed after selection')
    with np.load(path,allow_pickle=False) as f:
        y=f['rewards'];ids=f['ids'];legacy=f['is_legacy']
    np.testing.assert_array_equal(y[legacy],data['legacy'])
    return y,ids,legacy
