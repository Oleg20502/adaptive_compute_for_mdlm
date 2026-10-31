"""Nested N x rollout training tables, reusing the original train samples."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import fcntl

import numpy as np

from .analysis import utility_table
from .collection import backend_identity,exclusive
from .dev_extension import _immutable_json
from .io import atomic_json,atomic_jsonl,file_hash,fingerprint,read_json,read_jsonl
from .pipeline import run_collection
from .router.data import atomic_npz


def run(cfg,source,output,*,prepare_only=False,resume=False):
    source,output=Path(source).resolve(),Path(output).resolve()
    if not cfg['train_factorial']['eval_root']:raise ValueError('Specify train_factorial.eval_root')
    eval_root=Path(cfg['train_factorial']['eval_root']).resolve()
    phase0=Path(read_json(source/'source.json')['source']).resolve()
    with exclusive(output),ExitStack() as stack:
        for root in sorted({source,source/'labels',eval_root,phase0}):
            if root==output or root in output.parents or output in root.parents:
                raise ValueError('Factorial output must be separate from inputs')
            h=stack.enter_context((root/'.writer.lock').open('r'))
            try:fcntl.flock(h,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise ValueError('Factorial input is being written') from exc
        try:
            plan=prepare(cfg,source,eval_root,phase0,output)
            if prepare_only:return plan['counts']
            if not resume and any((output/name/'collection.json').exists() for name in plan['stages']):
                raise ValueError('Factorial collections exist; pass --resume')
            if cfg['train_factorial']['fit']:
                atomic_json(output/'study.json',{'complete':False,'phase':'new-train-features'})
                from .train_factorial_fit import cache_new_features
                cache_new_features(cfg,source,output,plan)
            for name,stage_cfg in plan['stages'].items():
                atomic_json(output/'study.json',{'complete':False,'phase':name})
                target=output/name
                if (target/'stage_result.json').exists():
                    verified_stage(target,plan)
                    print('cached verified factorial stage:',name,flush=True)
                else:
                    print('collecting factorial stage:',name,flush=True)
                    def finish(c,path,*,_locked=False):return export_stage(c,path,plan)
                    run_collection(stage_cfg,target,resume=resume,finalize=finish)
                export_datasets(output,plan)
            if cfg['train_factorial']['fit']:
                atomic_json(output/'study.json',{'complete':False,'phase':'fixed-bce-training'})
                from .train_factorial_fit import run as fit
                fit(cfg,source,eval_root,output,plan)
            atomic_json(output/'study.json',{'complete':True,'phase':'complete','identity':plan['identity']})
            return plan['counts']
        except BaseException as exc:
            atomic_json(output/'study.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'})
            raise


def prepare(cfg,source,eval_root,phase0,output):
    if cfg['sampling']['eval']!=0:raise ValueError('Factorial generates train est only, eval=0')
    for root in [source,eval_root]:
        if not read_json(root/'study.json')['complete']:raise ValueError('Factorial input is incomplete')
    snapshot=read_json(source/'source.json')
    if cfg['generation']!=snapshot['settings']['generation']:raise ValueError('Generation differs from frozen source')
    backend=backend_identity(cfg);saved=snapshot['source_backend']
    for key in set(backend)-{'python','upstream_state'}:
        if backend[key]!=saved.get(key):raise ValueError('Frozen backend differs: '+key)
    if backend.get('upstream_state',{}).get('commit')!=saved.get('upstream_state',{}).get('commit'):
        raise ValueError('Upstream commit differs')
    for name,digest in snapshot['artifacts'].items():
        if file_hash(source/name)!=digest:raise ValueError('Corrupt source snapshot')
    labels_meta=read_json(source/'labels/labels.json')
    if file_hash(source/'labels/labels.npz')!=labels_meta['sha256']:raise ValueError('Corrupt original train labels')
    if file_hash(source/'labels/collection.json')!=labels_meta['collection_sha256']:raise ValueError('Original label collection changed')
    with np.load(source/'labels/labels.npz',allow_pickle=False) as f:
        old=f['outcomes'];old_ids=f['ids'];costs=f['costs']
    questions=read_json(source/'questions.json');old_rows=questions['train'];old_n=len(old_rows);old_s=old.shape[2]
    if old_ids.tolist()!=[q['example_id'] for q in old_rows] or old.shape[:2]!=(old_n,len(costs)):
        raise ValueError('Original label IDs/shape differ')
    total=cfg['train_factorial']['questions'];target_s=cfg['sampling']['est'];new_n=total-old_n
    if new_n<1 or target_s<=old_s:raise ValueError('Factorial requires larger N and S than source')
    parent=read_json(phase0/'data/manifest.json');parts={}
    if parent!=snapshot['data_manifest']:raise ValueError('Parent manifest changed')
    for name in ['train','dev','calibration','unused']:
        parts[name]=read_jsonl(phase0/'data'/f'{name}.jsonl')
        if fingerprint(parts[name])!=parent['split_hashes'][name]:raise ValueError('Parent partition corrupt: '+name)
    eval_meta=read_json(eval_root/'eval.json');reservation=read_json(eval_root/'reservation.json')
    if file_hash(eval_root/'eval.npz')!=eval_meta['eval_sha256']:raise ValueError('Corrupt expanded eval')
    prep=read_json(eval_root/'preparation.json')
    if file_hash(eval_root/'preparation.json')!=eval_meta['preparation_sha256']:raise ValueError('Corrupt eval preparation')
    for name in ['reservation.json','cohorts.json']:
        if file_hash(eval_root/name)!=prep['artifacts'][name]:raise ValueError('Corrupt dev reservation')
    cohorts=read_json(eval_root/'cohorts.json');dev=cohorts['legacy']+cohorts['new']
    if set(reservation['reserved_train_ids'])!={q['example_id'] for q in parts['train']}:
        raise ValueError('Reserved train differs from parent')
    if set(reservation['calibration_ids'])!={q['example_id'] for q in parts['calibration']}:
        raise ValueError('Calibration reservation differs')
    forbidden={q['example_id'] for q in dev+parts['calibration']}
    if len(forbidden)!=len(dev)+len(parts['calibration']) or forbidden.intersection(old_ids):
        raise ValueError('Existing train/dev/calibration overlap')
    remaining=set(reservation['remaining_unused_ids'])
    old_set=set(old_ids.tolist())
    if not old_set.issubset(reservation['reserved_train_ids']):raise ValueError('Old train is outside reserved train')
    available=[q for q in parts['train'] if q['example_id'] not in old_set]
    reserved_available=len(available)
    available += [q for q in parts['unused'] if q['example_id'] in remaining and q['example_id'] not in old_set]
    ids=[q['example_id'] for q in available]
    if len(set(ids))!=len(ids) or set(ids).intersection(forbidden):raise ValueError('Candidate train pool overlaps protected data')
    if new_n>len(available):raise ValueError(f'Need {new_n} new train questions; only {len(available)} available')
    new_rows=[{**q,'split':'train'} for q in available[:new_n]];all_rows=old_rows+new_rows
    # Preserve the complete table provenance and check optional head inputs BEFORE the long job.
    input_hashes={str(p):file_hash(p) for p in [source/'labels/labels.npz',source/'labels/labels.json',source/'source.json',
        source/'questions.json',source/'dev.npz',eval_root/'preparation.json',eval_root/'eval.npz',eval_root/'reservation.json']}
    if cfg['train_factorial']['fit']:
        if len(cfg['router']['encoders'])!=1 or cfg['router']['heads']!=['linear'] or not cfg['train_factorial']['new_eval_features']:
            raise ValueError('Fixed BCE evaluation requires one encoder, linear heads, and new_eval_features')
        enc=cfg['router']['encoders'][0];cache=source/f'features/{enc}';new_cache=Path(cfg['train_factorial']['new_eval_features'])
        old_meta,new_meta=read_json(cache/'metadata.json'),read_json(new_cache/'metadata.json')
        for folder,meta in [(cache,old_meta),(new_cache,new_meta)]:
            if file_hash(folder/'features.npz')!=meta['sha256']:raise ValueError('Corrupt feature cache')
            for name in ['metadata.json','features.npz']:input_hashes[str(folder/name)]=file_hash(folder/name)
        if old_meta['encoder']!=new_meta['encoder']:raise ValueError('Old/new eval encoder recipes differ')
        with np.load(new_cache/'features.npz',allow_pickle=False) as f:
            if f['train_ids'].tolist()!=[q['example_id'] for q in cohorts['new']]:raise ValueError('New eval feature IDs differ')
    stages={};collection_parts={}
    for name,rows,s,seed in [('old_extra',old_rows,target_s-old_s,cfg['sampling']['seed']),
                             ('new_questions',new_rows,target_s,cfg['sampling']['seed']+1)]:
        stage=deepcopy(cfg);stage['sampling'].update(est=s,eval=0,seed=seed)
        stage['data']={**parent['settings'],'train_size':len(rows),'dev_size':len(dev),
            'split':'train','questions':len(rows)}
        other=new_rows if name=='old_extra' else old_rows
        views={'train':rows,'dev':dev,'calibration':parts['calibration'],'other_train':other,
               'remaining':available[new_n:]}
        manifest={'settings':{k:v for k,v in stage['data'].items() if k not in {'questions','split'}},
            'provenance':{'kind':'nested train-factorial from frozen partitions',
                'source_manifest_sha256':file_hash(phase0/'data/manifest.json'),
                'dev_reservation_sha256':file_hash(eval_root/'reservation.json'),
                'selection':'reserved unused train first, then remaining unused in existing order',
                'official_test':'not opened/copied'},
            'counts':{k:len(v) for k,v in views.items()},'split_hashes':{k:fingerprint(v) for k,v in views.items()}}
        stages[name]=stage;collection_parts[name]=(views,manifest)
    recipe={'config':cfg,'inputs':input_hashes,'old_ids':old_ids.tolist(),'new_ids':[q['example_id'] for q in new_rows],
        'code':{p.name:file_hash(p) for p in Path(__file__).parent.glob('*.py')},
        'fit_codes':{str(p):file_hash(p) for p in [Path(__file__).with_name('train_factorial_fit.py'),
            Path(__file__).parent/'router/models.py',Path(__file__).parent/'router/features.py',Path(__file__).parent/'router/policy.py']}}
    identity=fingerprint(recipe);marker=output/'preparation.json'
    if marker.exists():
        prepared=read_json(marker)
        if prepared['identity']!=identity:raise ValueError('Factorial recipe changed; use a new output')
        for name,digest in prepared['artifacts'].items():
            if file_hash(output/name)!=digest:raise ValueError('Corrupt prepared factorial artifact: '+name)
        return prepared
    _immutable_json(output/'questions.json',{'train':all_rows,'dev':questions['dev'],'calibration':questions['calibration']})
    _immutable_json(output/'reservation.json',{'old_train_ids':old_ids.tolist(),'new_train_ids':[q['example_id'] for q in new_rows],
        'dev_ids':[q['example_id'] for q in dev],'calibration_ids':[q['example_id'] for q in parts['calibration']],
        'remaining_train_ids':[q['example_id'] for q in available[new_n:]]})
    base=output/'base.npz'
    if not base.exists():atomic_npz(base,outcomes=old,ids=old_ids,costs=costs)
    paths=['questions.json','reservation.json','base.npz']
    for name,(views,manifest) in collection_parts.items():
        for split,rows in views.items():
            relative=f'{name}/data/{split}.jsonl';path=output/relative
            if path.exists() and read_jsonl(path)!=rows:raise ValueError('Prepared factorial partition differs')
            if not path.exists():atomic_jsonl(path,rows)
            paths.append(relative)
        relative=f'{name}/data/manifest.json';_immutable_json(output/relative,manifest);paths.append(relative)
    counts={'old_questions':old_n,'new_questions':new_n,'total_questions':total,'old_rollouts':old_s,'target_rollouts':target_s,
        'new_from_reserved_train':min(new_n,reserved_available),'new_from_unused':max(0,new_n-reserved_available),
        'old_extra_generations':old_n*len(costs)*(target_s-old_s),'new_question_generations':new_n*len(costs)*target_s}
    counts['new_generations']=counts['old_extra_generations']+counts['new_question_generations']
    prepared={'identity':identity,'recipe':recipe,'counts':counts,'stages':stages,
              'artifacts':{name:file_hash(output/name) for name in paths}}
    atomic_json(marker,prepared);atomic_json(output/'config.resolved.json',cfg)
    export_datasets(output,prepared)
    atomic_json(output/'study.json',{'complete':False,'phase':'prepared','counts':counts})
    return prepared


def export_stage(cfg,target,plan):
    manifest,pools,costs,statuses,flags=utility_table(target)
    if flags.get('prefix_changed',0) or flags.get('remaining_mask',0):raise ValueError('Factorial prefix/mask violations')
    rows=read_jsonl(target/'data/train.jsonl')
    if manifest['example_ids']!=[q['example_id'] for q in rows]:raise ValueError('Stage label ID mismatch')
    atomic_npz(target/'table.npz',outcomes=pools['est'],costs=costs,ids=np.asarray(manifest['example_ids']))
    result={'complete':True,'identity':plan['identity'],'table_sha256':file_hash(target/'table.npz'),
            'collection_sha256':file_hash(target/'collection.json'),'scoring_sha256':file_hash(target/'scoring.json'),
            'statuses':statuses,'flags':flags,'outputs':int(pools['est'].size)}
    atomic_json(target/'stage_result.json',result);return result


def verified_stage(target,plan):
    meta=read_json(target/'stage_result.json')
    if meta['identity']!=plan['identity'] or not meta['complete']:raise ValueError('Cached stage identity differs')
    for name,digest in [('table.npz',meta['table_sha256']),('collection.json',meta['collection_sha256']),('scoring.json',meta['scoring_sha256'])]:
        if file_hash(target/name)!=digest:raise ValueError('Corrupt completed stage: '+name)
    with np.load(target/'table.npz',allow_pickle=False) as f:return {k:f[k] for k in f.files}


def export_datasets(output,plan):
    with np.load(output/'base.npz',allow_pickle=False) as f:base={k:f[k] for k in f.files}
    c=plan['counts'];old_s=c['old_rollouts'];target_s=c['target_rollouts'];tables={(c['old_questions'],old_s):base['outcomes']}
    old=base['outcomes'];new=None
    if (output/'old_extra/stage_result.json').exists():
        extra=verified_stage(output/'old_extra',plan)
        if not np.array_equal(extra['ids'],base['ids']) or not np.array_equal(extra['costs'],base['costs']):raise ValueError('Extra-old labels misaligned')
        old=np.concatenate([old,extra['outcomes']],axis=2)
        if old.shape[2]!=target_s:raise ValueError('Wrong extended rollout count')
        tables[c['old_questions'],target_s]=old
    if (output/'new_questions/stage_result.json').exists():
        new=verified_stage(output/'new_questions',plan)
        if not np.array_equal(new['costs'],base['costs']) or new['outcomes'].shape!=(c['new_questions'],len(base['costs']),target_s):
            raise ValueError('New training table shape/cost mismatch')
        tables[c['total_questions'],old_s]=np.concatenate([base['outcomes'],new['outcomes'][:,:,:old_s]],axis=0)
        if old.shape[2]==target_s:tables[c['total_questions'],target_s]=np.concatenate([old,new['outcomes']],axis=0)
    rows=read_json(output/'questions.json')['train'];ids=np.asarray([q['example_id'] for q in rows]);profiles=[]
    if new is not None and not np.array_equal(new['ids'],ids[c['old_questions']:]):raise ValueError('New ID order changed')
    for (n,s),values in tables.items():
        folder=output/'datasets'/f'n{n}_s{s}'
        atomic_npz(folder/'labels.npz',outcomes=values,costs=base['costs'],ids=ids[:n])
        _immutable_json(folder/'questions.json',rows[:n])
        meta={'complete':True,'identity':plan['identity'],'questions':n,'rollouts':s,'labels_sha256':file_hash(folder/'labels.npz'),
              'questions_sha256':file_hash(folder/'questions.json'),'nested':True,
              'note':'Original old rollouts first, independent extra-old rollouts appended; new S64 is prefix of new S128.'}
        atomic_json(folder/'dataset.json',meta);profiles.append(meta)
    atomic_json(output/'datasets.json',{'complete':len(tables)==4,'datasets':profiles,'new_generations':c['new_generations']})
