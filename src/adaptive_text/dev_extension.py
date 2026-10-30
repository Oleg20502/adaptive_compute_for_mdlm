"""Append untouched unused questions to dev without changing old collections."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import fcntl

import numpy as np

from .analysis import utility_table
from .collection import backend_identity,exclusive
from .io import atomic_json,atomic_jsonl,atomic_text,file_hash,fingerprint,read_json,read_jsonl
from .pipeline import run_collection
from .router.data import atomic_npz


def run(cfg,source,output,*,prepare_only=False,resume=False):
    source,output=Path(source).resolve(),Path(output).resolve()
    phase0=Path(read_json(source/'source.json')['source']).resolve()
    for root in [source,phase0]:
        if root==output or root in output.parents or output in root.parents:
            raise ValueError('Extended dev output must be separate from inputs')
    with exclusive(output),ExitStack() as stack:
        for root in sorted({source,phase0}):
            handle=stack.enter_context((root/'.writer.lock').open('r'))
            try:fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise ValueError('Dev extension input is being written') from exc
        try:
            prepared,collect_cfg=prepare(cfg,source,phase0,output)
            if prepare_only:return prepared['counts']
            atomic_json(output/'study.json',{'complete':False,'phase':'collecting-and-scoring'})
            def finish(c,collection,*,_locked=False):
                return export(c,collection,output,prepared)
            result=run_collection(collect_cfg,output/'new_eval',resume=resume,finalize=finish)
            atomic_json(output/'study.json',{'complete':True,'phase':'complete'})
            return result
        except BaseException as exc:
            atomic_json(output/'study.json',{'complete':False,'error':f'{type(exc).__name__}: {exc}'})
            raise


def _immutable_json(path,value):
    if path.exists():
        if read_json(path)!=value:raise ValueError('Prepared artifact differs: '+str(path))
    else:atomic_json(path,value)


def prepare(cfg,source,phase0,output):
    if cfg['sampling']['est']!=0 or cfg['sampling']['eval']<1:
        raise ValueError('Dev extension generates eval only: est=0, eval>0')
    if not read_json(source/'study.json')['complete']:raise ValueError('Source router study is incomplete')
    snapshot=read_json(source/'source.json')
    for name,digest in snapshot['artifacts'].items():
        if file_hash(source/name)!=digest:raise ValueError('Corrupt router snapshot: '+name)
    if cfg['generation']!=snapshot['settings']['generation']:raise ValueError('Generation settings differ from source')
    backend=backend_identity(cfg);saved=snapshot['source_backend']
    for key in set(backend)-{'python','upstream_state'}:
        if backend[key]!=saved.get(key):raise ValueError('Frozen backend differs: '+key)
    if backend.get('upstream_state',{}).get('commit')!=saved.get('upstream_state',{}).get('commit'):
        raise ValueError('Frozen upstream commit differs')
    parent=read_json(phase0/'data/manifest.json');parts={}
    for name in ['dev','calibration','train','unused']:
        rows=read_jsonl(phase0/'data'/f'{name}.jsonl')
        if fingerprint(rows)!=parent['split_hashes'][name]:raise ValueError('Parent data hash differs: '+name)
        parts[name]=rows
    # Official test is neither opened nor copied. Only its existing manifest digest is inherited.
    if parent!=snapshot['data_manifest']:raise ValueError('Parent manifest changed since router snapshot')
    questions=read_json(source/'questions.json');old_ids=[q['example_id'] for q in questions['dev']]
    if not set(old_ids).issubset({q['example_id'] for q in parts['dev']}):raise ValueError('Old dev is not in parent dev')
    if not {q['example_id'] for q in questions['train']}.issubset({q['example_id'] for q in parts['train']}):
        raise ValueError('Router train differs from reserved train pool')
    if {q['example_id'] for q in questions['calibration']}!={q['example_id'] for q in parts['calibration']}:
        raise ValueError('Router calibration differs from reserved calibration pool')
    seen=set()
    for rows in parts.values():
        hashes=[q['question_hash'] for q in rows]
        if len(set(hashes))!=len(hashes) or seen.intersection(hashes):raise ValueError('Overlapping parent partitions')
        seen.update(hashes)
    new_count=cfg['dev_extension']['questions']-len(old_ids)
    if not 0<new_count<=len(parts['unused']):raise ValueError('Insufficient unused questions or no dev expansion')
    new_rows=[{**q,'split':'dev'} for q in parts['unused'][:new_count]]
    cohorts={'legacy':questions['dev'],'new':new_rows}
    with np.load(source/'dev.npz',allow_pickle=False) as f:
        if f['ids'].tolist()!=old_ids:raise ValueError('Old eval ID mismatch')
        if f['eval'].shape[2]<cfg['sampling']['eval']:raise ValueError('Old dev has insufficient eval rollouts')
    collect_cfg=deepcopy(cfg)
    collect_cfg['data']={**parent['settings'],'dev_size':new_count,'split':'dev','questions':new_count}
    settings={k:v for k,v in collect_cfg['data'].items() if k not in {'questions','split'}}
    # Preserve every original reserved train/calibration question. New dev comes ONLY from unused.
    collection_parts={'dev':new_rows,'calibration':parts['calibration'],'train':parts['train'],
        'previous_dev':parts['dev'],'unused':parts['unused'][new_count:]}
    manifest={'settings':settings,'provenance':{'kind':'derived immutable unused-pool extension',
        'parent_manifest_sha256':file_hash(phase0/'data/manifest.json'),'parent':parent['provenance'],
        'selection':'first unused rows in the pre-existing seeded order; no dataset reload',
        'official_test':'not read or copied'},
        'split_hashes':{k:fingerprint(v) for k,v in collection_parts.items()},
        'counts':{k:len(v) for k,v in collection_parts.items()}}
    recipe={'source':str(source),'phase0':str(phase0),'config':cfg,
        'source_snapshot_sha256':file_hash(source/'source.json'),
        'old_eval_sha256':file_hash(source/'dev.npz'),'parent_manifest_sha256':file_hash(phase0/'data/manifest.json'),
        'cohorts':{k:fingerprint(v) for k,v in cohorts.items()},'code':file_hash(__file__)}
    prepared={'identity':fingerprint(recipe),'recipe':recipe,'counts':{'legacy_questions':len(old_ids),
        'new_questions':new_count,'total_questions':len(old_ids)+new_count,
        'eval_per_question_k':cfg['sampling']['eval'],
        'new_generations':new_count*len(cfg['generation']['budgets'])*cfg['sampling']['eval']},
        'collection_config':collect_cfg,'artifacts':{}}
    marker=output/'preparation.json'
    if marker.exists():
        existing=read_json(marker)
        if existing['identity']!=prepared['identity']:raise ValueError('Dev extension recipe changed; use a new output')
        for name,digest in existing['artifacts'].items():
            if file_hash(output/name)!=digest:raise ValueError('Corrupt prepared artifact: '+name)
        return existing,collect_cfg
    _immutable_json(output/'cohorts.json',cohorts)
    _immutable_json(output/'reservation.json',{'new_dev_ids':[q['example_id'] for q in new_rows],
        'legacy_dev_ids':old_ids,'reserved_train_ids':[q['example_id'] for q in parts['train']],
        'calibration_ids':[q['example_id'] for q in parts['calibration']],
        'remaining_unused_ids':[q['example_id'] for q in parts['unused'][new_count:]],
        'note':'Future train expansion must exclude both dev cohorts and calibration.'})
    old_path=output/'legacy_dev.npz'
    if old_path.exists() and file_hash(old_path)!=file_hash(source/'dev.npz'):raise ValueError('Old dev copy differs')
    if not old_path.exists():
        # Keep a byte-identical, atomically installed snapshot of the old table.
        import os,tempfile
        fd,tmp=tempfile.mkstemp(dir=output,prefix='legacy_dev.')
        try:
            with os.fdopen(fd,'wb') as f:f.write((source/'dev.npz').read_bytes())
            os.replace(tmp,old_path)
        finally:
            if Path(tmp).exists():Path(tmp).unlink()
    paths=['cohorts.json','reservation.json','legacy_dev.npz']
    for name,rows in collection_parts.items():
        relative=f'new_eval/data/{name}.jsonl';path=output/relative
        if path.exists() and read_jsonl(path)!=rows:raise ValueError('Prepared partition differs: '+name)
        if not path.exists():atomic_jsonl(path,rows)
        paths.append(relative)
    _immutable_json(output/'new_eval/data/manifest.json',manifest);paths.append('new_eval/data/manifest.json')
    prepared['artifacts']={name:file_hash(output/name) for name in paths}
    atomic_json(marker,prepared);atomic_json(output/'config.resolved.json',cfg)
    atomic_json(output/'study.json',{'complete':False,'phase':'prepared','counts':prepared['counts']})
    return prepared,collect_cfg


def export(cfg,collection,output,prepared):
    manifest,pools,costs,statuses,flags=utility_table(collection)
    if flags.get('prefix_changed',0) or flags.get('remaining_mask',0):raise ValueError('New eval prefix/mask violations')
    cohorts=read_json(output/'cohorts.json');new_ids=[q['example_id'] for q in cohorts['new']]
    if manifest['example_ids']!=new_ids:raise ValueError('New eval ID mismatch')
    with np.load(output/'legacy_dev.npz',allow_pickle=False) as f:
        old=f['eval'][:,:,:cfg['sampling']['eval']];old_ids=f['ids'];old_costs=f['costs']
    if not np.array_equal(costs,old_costs):raise ValueError('New eval NFE differs from old')
    outcomes=np.concatenate([old,pools['eval']],axis=0)
    ids=np.concatenate([old_ids,np.asarray(new_ids)]);is_new=np.arange(len(ids))>=len(old_ids)
    atomic_npz(output/'eval.npz',outcomes=outcomes,costs=costs,ids=ids,is_new=is_new)
    summary={'counts':prepared['counts'],'new_statuses':statuses,'new_flags':flags,
        'new_collection_id':manifest['experiment_id'],'eval_sha256':file_hash(output/'eval.npz'),
        'preparation_sha256':file_hash(output/'preparation.json'),'fixed_k':{},
        'note':f'Eval-only dataset. Legacy {len(old_ids)} informed model selection; new questions are a separate confirmation cohort. No new est/oracle table.'}
    for name,mask in [('legacy',~is_new),('new',is_new),('combined',np.ones(len(ids),dtype=bool))]:
        summary['fixed_k'][name]=[{'K':int(k),'accuracy':float(outcomes[mask,j].mean())} for j,k in enumerate(costs)]
    atomic_json(output/'eval.json',summary)
    lines=['# Expanded dev evaluation data','',summary['note'],'',str(summary['counts']),'',
        '| Cohort | K | Fixed-K accuracy |','|---|---:|---:|']
    lines += [f"| {name} | {v['K']} | {100*v['accuracy']:.3f}% |" for name,values in summary['fixed_k'].items() for v in values]
    atomic_text(output/'report.md','\n'.join(lines)+'\n')
    return prepared['counts']
