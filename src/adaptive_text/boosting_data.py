"""Verified read-only inputs from a completed train factorial."""
from pathlib import Path
import numpy as np

from .io import read_json,file_hash
from .router.models import feature_arrays


def locations(source):
    source=Path(source).resolve();saved=read_json(source/'config.resolved.json');plan=read_json(source/'preparation.json')
    original=Path(next(p for p in plan['recipe']['inputs'] if p.endswith('/source.json'))).parent.resolve()
    return source,original,Path(saved['train_factorial']['eval_root']).resolve(),saved,plan


def load_inputs(cfg,source):
    source,original,eval_root,saved,plan=locations(source)
    for root in [source,original,eval_root]:
        if not read_json(root/'study.json')['complete']:raise ValueError('Incomplete boosting input')
    r=cfg['router'];old_r=saved['router'];encoder=old_r['encoders'][0]
    for key in ['seeds','encoders','primary_budgets']:
        if r[key]!=old_r[key]:raise ValueError('Preserve factorial control: '+key)
    if old_r['heads']!=['linear']:raise ValueError('Expected linear factorial control')
    counts=plan['counts'];n=counts['total_questions'];s=counts['target_rollouts'];name=f'n{n}_s{s}'
    if (r['questions'],r['rollouts'])!=(n,s):raise ValueError('Boosting N/S differs from largest factorial table')
    dataset=source/'datasets'/name
    profile=next(v for v in read_json(source/'datasets.json')['datasets'] if (v['questions'],v['rollouts'])==(n,s))
    if file_hash(dataset/'labels.npz')!=profile['labels_sha256']:raise ValueError('Corrupt factorial labels')
    if file_hash(dataset/'questions.json')!=profile['questions_sha256']:raise ValueError('Corrupt factorial questions')
    with np.load(dataset/'labels.npz',allow_pickle=False) as f:y=f['outcomes'].mean(2);ids=f['ids'];costs=f['costs']
    if y.shape!=(n,3) or len(costs)!=3:raise ValueError('Boosting expects three K values')
    rows=read_json(source/'questions.json')
    if ids.tolist()!=[q['example_id'] for q in rows['train']]:raise ValueError('Train ID mismatch')
    reservation=read_json(source/'reservation.json')
    if set(ids)&set(reservation['dev_ids']+reservation['calibration_ids']):raise ValueError('Train overlaps protected questions')
    features,_=feature_arrays(saved,original,encoder,counts['old_questions'])
    caches=[original/f'features/{encoder}',source/f'new_train_features/features/{encoder}',Path(saved['train_factorial']['new_eval_features'])]
    metas=[read_json(p/'metadata.json') for p in caches]
    if any(m['encoder']!=metas[0]['encoder'] for m in metas):raise ValueError('Encoder recipes differ')
    for folder,meta in zip(caches,metas):
        if file_hash(folder/'features.npz')!=meta['sha256']:raise ValueError('Corrupt features')
    with np.load(caches[1]/'features.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['train_ids'],ids[counts['old_questions']:])
        x=np.concatenate([features['train'],f['train']])
    with np.load(caches[2]/'features.npz',allow_pickle=False) as f:new_x=f['train'];new_ids=f['train_ids']
    with np.load(original/'dev.npz',allow_pickle=False) as f:est=f['est'].mean(2);old_ids=f['ids'];np.testing.assert_array_equal(f['costs'],costs)
    with np.load(eval_root/'eval.npz',allow_pickle=False) as f:
        mask=f['is_new'];eval_ids=f['ids'];np.testing.assert_array_equal(f['costs'],costs)
        np.testing.assert_array_equal(eval_ids[~mask],old_ids);np.testing.assert_array_equal(eval_ids[mask],new_ids)
        if mask.tolist()!=([False]*len(old_ids)+[True]*len(new_ids)):raise ValueError('Unexpected eval ordering')
    if file_hash(eval_root/'eval.npz')!=read_json(eval_root/'eval.json')['eval_sha256']:raise ValueError('Corrupt eval')
    if set(eval_ids)!=set(reservation['dev_ids']):raise ValueError('Expanded dev reservation differs')
    arrays={'train':x,'legacy':features['dev'],'new':new_x,'calibration':features['calibration']}
    if any(a.ndim!=2 or a.shape[1]!=x.shape[1] or not np.isfinite(a).all() for a in arrays.values()):raise ValueError('Invalid feature arrays')
    baselines=[];paths=[source/p for p in ['config.resolved.json','preparation.json','questions.json','reservation.json','datasets.json']]
    paths += [dataset/'labels.npz',dataset/'questions.json',original/'dev.npz',eval_root/'eval.npz',eval_root/'eval.json']
    for cache in caches:paths.extend([cache/'metadata.json',cache/'features.npz'])
    for seed in r['seeds']:
        folder=source/'heads'/name/f'seed_{seed}';desc=read_json(folder/'model.json')
        if desc['head']!='linear' or desc['alpha']!=0 or desc.get('bce_weight',1)!=1:raise ValueError('Wrong baseline head')
        for kind,ext in [('weights','npz'),('predictions','npz'),('policies','json')]:
            p=folder/f'{kind}.{ext}'
            if file_hash(p)!=desc[kind+'_sha256']:raise ValueError('Corrupt baseline')
            paths.append(p)
        paths.append(folder/'model.json')
        with np.load(folder/'predictions.npz',allow_pickle=False) as f:p={k:f[k] for k in f.files}
        baselines.append({'seed':seed,'scores':p,'policies':read_json(folder/'policies.json'),'epoch':desc['epoch'],'folder':str(folder)})
    return {'arrays':arrays,'targets':y,'est':est,'costs':costs,'ids':eval_ids,'is_new':mask,
            'eval_root':eval_root,'original':original,'overhead':int(encoder=='dlm'),'baselines':baselines,
            'hashes':{str(p):file_hash(p) for p in paths},'n':n,'s':s,'encoder':encoder}


def load_evaluation(data):
    with np.load(data['eval_root']/'eval.npz',allow_pickle=False) as f:y=f['outcomes'].mean(2)
    with np.load(data['original']/'dev.npz',allow_pickle=False) as f:np.testing.assert_array_equal(y[~data['is_new']],f['eval'].mean(2))
    return y
