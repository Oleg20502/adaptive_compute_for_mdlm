from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

from adaptive_text.config import load
from adaptive_text.data import canonical
from adaptive_text.duo_study import DEFAULTS, estimate_hours, run, settings
from adaptive_text.io import atomic_json, file_hash, read_json
from adaptive_text.mdlm_checkpoint import manifest


def test_duo_manifest_and_wrong_tokenizer():
    m = read_json('docs/assets/duo_tinygsm_checkpoint.json')
    backend = {'checkpoint_manifest': 'docs/assets/duo_tinygsm_checkpoint.json',
        'tokenizer': m['tokenizer'], 'tokenizer_revision': m['tokenizer_revision'],
        'upstream_commit': m['backend_commit']}
    assert manifest(backend)['model_kind'] == 'undistilled_duo'
    backend['tokenizer_revision'] = 'bad'
    with pytest.raises(ValueError,match='tokenizer/revision'):
        manifest(backend)


def test_fixed_asymmetric_plan():
    bench = {'measurements': [{'batch_size':64,'K':k,'actual_nfe':k,'status':'ok','batch_seconds':k/2}
                             for k in [32,64,128]]}
    result = estimate_hours(DEFAULTS,bench)
    assert result['new_outputs'] == 1179648
    assert result['estimated_gpu_hours'] == pytest.approx(32*192*112/3600)
    assert result['ideal_generation_wall_hours'] == pytest.approx(result['estimated_gpu_hours']/4)
    bench['measurements'][0]['actual_nfe'] += 1
    with pytest.raises(ValueError,match='actual NFE'):
        estimate_hours(DEFAULTS,bench)


def test_duo_end_to_end_resume_and_reanalysis(tmp_path):
    rows = canonical([{'question':f'What is {i+1} + 2?', 'answer':str(i+3)} for i in range(12)],'fixture')
    snapshot = {'parts':{'train':rows[:2], 'calibration':rows[2:4], 'dev':rows[4:]},
        'cohorts':{'legacy':[r['example_id'] for r in rows[4:8]],
                   'new':[r['example_id'] for r in rows[8:]]},'sources':{}}
    source = tmp_path/'source.json';atomic_json(source,snapshot)
    cfg = load()
    pinned = read_json('docs/assets/duo_tinygsm_checkpoint.json')
    cfg['backend'].update(tokenizer=pinned['tokenizer'],tokenizer_revision=pinned['tokenizer_revision'],
        upstream_commit=pinned['backend_commit'],python=sys.executable)
    cfg['pipeline'].update(poll_seconds=.01,progress_seconds=10)
    src_cfg = tmp_path/'config.json';atomic_json(src_cfg,cfg)
    spec = {**deepcopy(DEFAULTS),'source_config':str(src_cfg),'frozen_data':str(source),
        'questions':8,'smoke_questions':2,'screen_questions':4,'screen_rollouts':1,
        'est':2,'eval':3,'bootstrap':12,'batch_size':2,'benchmark_batches':[2],
        'devices':['0','1'],'checkpoint':str(tmp_path/'missing.ckpt')}
    before = file_hash(source)
    output=tmp_path/'duo'
    assert run(spec,output,check_only=True)['new_outputs']==8*3*5
    assert not (output/'oracle').exists()
    result = run(spec,output,resume=True)
    assert result['protocol'] == 'duo-ancestral'
    with np.load(output/'oracle/utility_table.npz') as z:
        assert z['est'].shape == (8,3,2)
        assert z['eval'].shape == (8,3,3)
        assert z['ids'].tolist() == snapshot['cohorts']['legacy']+snapshot['cohorts']['new']
    root = output/'oracle'
    samples = sorted((root/'samples').glob('*.jsonl'))
    hashes = {p:file_hash(p) for p in samples}
    jobs = read_json(root/'collection.json')['jobs']
    assert len(set(j['seed'] for j in jobs)) == len(jobs)
    assert all(set(q)=={'question','example_id'} for j in jobs for q in j['prompts'])
    # Independently interrupted scoring and generation, preserving all other shards.
    (root/'scores'/samples[0].name).unlink()
    samples[-1].unlink()
    run(spec,output,resume=True)
    assert all(file_hash(p)==digest for p,digest in hashes.items())
    analysis = read_json(root/'analysis.json')
    (root/'analysis.json').unlink()
    run(spec,output,analyze_only=True)
    assert read_json(root/'analysis.json') == analysis
    assert file_hash(source)==before
    with pytest.raises(ValueError,match='Frozen MDLM preparation changed'):
        run({**spec,'est':3},output,resume=True)


def test_settings_rejects_unknown_and_invalid(tmp_path):
    path=tmp_path/'spec.yaml'
    for text in ['eval: 0','devices: [0, 1]','budgets: [16, 32, 64]','est: true','oops: 1']:
        path.write_text(text)
        with pytest.raises(ValueError):settings(path)


def test_duo_rejects_confidence_before_upstream_import(monkeypatch):
    from adaptive_text import mdlm_checkpoint as module
    from adaptive_text.backends import SFLMBackend
    monkeypatch.setattr(module,'verify_checkpoint',lambda _: {'sha256':'a'*64})
    monkeypatch.setattr(module,'manifest',lambda _: {'model_kind':'undistilled_duo'})
    with pytest.raises(ValueError,match='DUO requires'):
        SFLMBackend({'checkpoint_manifest':'fixture'}, {'sampler':'confidence_categorical'})


def test_low_temperature_config_and_scoring_estimate():
    spec=settings('configs/text_duo_t01_oracle.yaml')
    assert spec['temperature']==.1 and spec['budgets']==[8,16,32,64]
    assert (spec['est'],spec['eval'],spec['questions'])==(128,128,2048)
    bench={'measurements':[dict(batch_size=64,K=k,actual_nfe=k,status='ok',batch_seconds=.1025*k)
                           for k in spec['budgets']]}
    plan=estimate_hours(spec,bench,75)
    assert plan['new_outputs']==2097152
    assert plan['ideal_generation_wall_hours']==pytest.approx(10.496*2/3)
    assert plan['estimated_scoring_wall_hours']==pytest.approx(2097152/60/3600)
    assert plan['estimated_pipeline_hours_with_reserve']<20
    assert not plan['hard_time_limit'] and not plan['rollouts_changed_automatically']
    assert spec['est']==128


def test_low_temperature_cpu_pipeline_and_benchmark(tmp_path):
    rows=canonical([dict(question=f'Compute {i+1}+2.',answer=str(i+3)) for i in range(12)],'fixture')
    snapshot={'parts':{'train':rows[:2],'calibration':rows[2:4],'dev':rows[4:]},
        'cohorts':{'legacy':[r['example_id'] for r in rows[4:8]],
                   'new':[r['example_id'] for r in rows[8:]]},'sources':{}}
    source=tmp_path/'source.json';atomic_json(source,snapshot)
    cfg=load()
    pinned=read_json('docs/assets/duo_tinygsm_checkpoint.json')
    cfg['backend'].update(tokenizer=pinned['tokenizer'],tokenizer_revision=pinned['tokenizer_revision'],
        upstream_commit=pinned['backend_commit'],python=sys.executable)
    cfg['pipeline'].update(poll_seconds=.01,progress_seconds=10)
    src_cfg=tmp_path/'source_config.json';atomic_json(src_cfg,cfg)
    spec=settings('configs/text_duo_t01_oracle.yaml')
    spec.update(source_config=str(src_cfg),frozen_data=str(source),questions=8,smoke_questions=2,
        screen_questions=4,screen_rollouts=1,est=2,eval=3,bootstrap=12,batch_size=2,
        benchmark_batches=[2],scoring_workers=2,scoring_benchmark_samples=16,
        checkpoint=str(tmp_path/'missing.ckpt'))
    output=tmp_path/'lowt'
    result=run(spec,output,resume=True)
    assert result['primary_budgets']==[16,24,32,48]
    assert result['generation']['temperature']==.1
    assert set(result['cohorts']['combined']['grids'])=={'k64'}
    grid=result['cohorts']['combined']['grids']['k64']
    assert grid['K']==[8,16,32,64]
    assert {p['budget_cap'] for p in grid['sensitivity']}=={16,24,32,48}
    for folder in ['smoke','screen','oracle']:
        manifest=read_json(output/folder/'collection.json')
        assert manifest['identity']['generation']['temperature']==.1
        assert {job['K'] for job in manifest['jobs']}=={8,16,32,64}
        assert all(set(p)=={'example_id','question'} for j in manifest['jobs'] for p in j['prompts'])
    bench=read_json(output/'scoring_benchmark/benchmark.json')
    assert bench['checks']=='all score shards byte-identical' and bench['outputs']==16
    cfg_main=read_json(output/'oracle/config.resolved.json')
    assert cfg_main['allocation']['budgets']==list(range(8,65,2))
    plan=read_json(output/'main_plan.json')
    hashes={p:file_hash(p) for p in (output/'oracle/samples').glob('*.jsonl')}
    scores=list((output/'oracle/scores').glob('*.jsonl'))
    scores[-1].unlink()
    run(spec,output,resume=True)
    assert read_json(output/'main_plan.json')==plan
    assert all(file_hash(p)==digest for p,digest in hashes.items())
    analysis=read_json(output/'oracle/analysis.json')
    (output/'oracle/analysis.json').unlink()
    run(spec,output,analyze_only=True)
    assert read_json(output/'oracle/analysis.json')==analysis
    with pytest.raises(ValueError,match='Frozen MDLM preparation changed'):
        run({**spec,'temperature':.2},output,resume=True)
    # Explicit rollout extension keeps every old generation, score and eval draw.
    with np.load(output/'oracle/utility_table.npz') as z:
        old_est=z['est'].copy();old_eval=z['eval'].copy()
    old_samples={p:file_hash(p) for p in (output/'oracle/samples').glob('*.jsonl')}
    old_scores={p:file_hash(p) for p in (output/'oracle/scores').glob('*.jsonl')}
    run(spec,output,resume=True,extend_est_to=4)
    with np.load(output/'oracle/utility_table.npz') as z:
        assert z['est'].shape==(8,4,4)
        np.testing.assert_array_equal(z['est'][:,:,:2],old_est)
        np.testing.assert_array_equal(z['eval'],old_eval)
    assert all(file_hash(p)==v for p,v in old_samples.items())
    assert all(file_hash(p)==v for p,v in old_scores.items())
    run(spec,output,resume=True)  # bare resume remembers the requested extension
    assert read_json(output/'oracle/collection.json')['rollouts']=={'est':4,'eval':3}
    assert read_json(output/'main_plan.json')==plan
    with pytest.raises(ValueError,match='cannot shrink'):
        run(spec,output,resume=True,extend_est_to=3)
    # Interrupted timing benchmark resumes its own copies and never changes
    # completed source samples/scores; throughput counts only genuinely new work.
    from adaptive_text.scoring_shard_benchmark import run as shard_benchmark
    benchdir=output/'scoring_benchmark'
    screen_cfg=read_json(output/'screen/config.resolved.json')
    source_hashes={p:file_hash(p) for folder in ['samples','scores'] for p in (output/'screen'/folder).glob('*.jsonl')}
    (benchdir/'benchmark.json').unlink()
    next((benchdir/'scores').glob('*.jsonl')).unlink()
    measured=shard_benchmark(screen_cfg,output/'screen',benchdir,samples=16)
    assert measured['newly_scored_outputs']==2 and measured['outputs']==16
    assert all(file_hash(p)==digest for p,digest in source_hashes.items())
