from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from adaptive_text.config import load, validate
from adaptive_text.data import canonical
from adaptive_text.io import atomic_json, file_hash, read_json
from adaptive_text.mdlm_stochastic_dataset import DEFAULTS, run, finalize
from adaptive_text.multigpu import partition_jobs, compatible_metadata, T1_MIGRATION, GeneratorGroup
from adaptive_text.pipeline import run_collection


@pytest.fixture
def source(tmp_path):
    rows = canonical([{'question':f'Compute {i+1} + 2.', 'answer':str(i+3)} for i in range(14)], 'fixture')
    snap = {'parts':{'train':rows[:8], 'calibration':rows[8:10], 'dev':rows[10:]},
            'cohorts':{'legacy':[r['example_id'] for r in rows[10:12]],
                       'new':[r['example_id'] for r in rows[12:]]}, 'sources':{}}
    source = tmp_path/'source'
    atomic_json(source/'frozen_data.json',snap)
    cfg = load(overrides=['generation.sampler=confidence_categorical','generation.batch_size=2',
        'sampling.est=2','sampling.eval=2','pipeline.poll_seconds=0.01','pipeline.progress_seconds=1'])
    cfg['data'].update(source='prepared',path=str(source/'frozen_data.json'),split='dev',questions=4)
    # Real T1 oracle inherited its config before mdlm_router was introduced.
    cfg.pop('mdlm_router')
    run_collection(cfg,source/'oracle',finalize=finalize)
    with np.load(source/'oracle/labels.npz') as z:
        from adaptive_text.deterministic_analysis import atomic_npz
        atomic_npz(source/'oracle/utility_table.npz',**{k:z[k] for k in z.files},is_legacy=np.array([1,1,0,0],bool))
    atomic_json(source/'oracle/utility_table.json',{'sha256':file_hash(source/'oracle/utility_table.npz'),
        'experiment_id':read_json(source/'oracle/collection.json')['experiment_id']})
    atomic_json(source/'study.json',{'complete':True})
    (source/'.writer.lock').touch()
    return source


def spec(source):
    return {**deepcopy(DEFAULTS),'source_root':str(source),'train_questions':8,'dev_questions':4,
            'rollouts':3,'dev_rollouts':4,'devices':['0','1'],'scoring_workers':2}


def test_balanced_whole_jobs_and_rng_unchanged():
    jobs = [{'job_id':str(i),'K':k,'seed':i,'prompts':[{'question':'q','example_id':str(i)}]*2}
            for i,k in enumerate([32,64,128]*8)]
    before = deepcopy(jobs)
    groups = partition_jobs(jobs,4)
    assert jobs == before
    assert sorted(j['job_id'] for group in groups for j in group) == sorted(j['job_id'] for j in jobs)
    loads = [sum(j['K']*len(j['prompts']) for j in g) for g in groups]
    assert max(loads)-min(loads) <= 256


def test_historical_config_validation_is_read_only():
    cfg = load()
    cfg.pop('mdlm_router')
    before = deepcopy(cfg)
    validate(cfg)
    assert cfg == before
    cfg['generation']['batch_size'] = 0
    with pytest.raises(ValueError):
        validate(cfg)


def test_end_to_end_resume_reuse_and_gold_free(source,tmp_path):
    before = {p:file_hash(p) for p in source.rglob('*') if p.is_file()}
    output=tmp_path/'dataset';s=spec(source)
    result = run(s,output)
    assert result['complete']
    with np.load(output/'train.npz') as z:
        assert z['rewards'].shape == (8,3,3)
        assert len(set(z['ids'])) == 8
    with np.load(output/'dev.npz') as z, np.load(source/'oracle/utility_table.npz') as old:
        assert z['eval'].shape == (4,3,4)
        np.testing.assert_array_equal(z['eval'][:,:,:2], old['eval'])
        np.testing.assert_array_equal(z['est'], old['est'])
    for request in output.glob('*/generators/rank*/request.json'):
        for job in read_json(request)['jobs']:
            assert all(set(p)=={'question','example_id'} for p in job['prompts'])
    for folder in ['train_collection','dev_extension']:
        samples=list((output/folder/'samples').glob('*.jsonl'))
        hashes={p:file_hash(p) for p in samples}
        # Simulate interrupted generation and interrupted scoring independently.
        (output/folder/'scores'/samples[0].name).unlink()
        samples[-1].unlink()
        result=run({**s,'devices':['0']},output,resume=True)
        assert result['complete']
        assert all(file_hash(p)==h for p,h in hashes.items())
    assert all(file_hash(p)==h for p,h in before.items())
    with pytest.raises(ValueError,match='Frozen MDLM preparation changed'):
        run({**s,'rollouts':4},output,resume=True)


def test_backend_migration_is_narrow():
    old={'kind':'sflm','confidence_recipe':{'temperature':1.,'token_proposal':'gumbel-max-log-p-minus-log-exponential',
        'source_sha256':T1_MIGRATION['stochastic_confidence.py'][0]}}
    new=compatible_metadata(old)
    assert new['confidence_recipe']['upstream_temperature']==1
    assert 'upstream_temperature' not in old['confidence_recipe']
    old['confidence_recipe']['temperature']=.5
    with pytest.raises(ValueError):compatible_metadata(old)


def test_group_failure_stops_other_workers(monkeypatch):
    stopped=[]
    monkeypatch.setattr('adaptive_text.multigpu._stop_generator',lambda p:stopped.append(p))
    class Process:
        def __init__(self,code):self.code=code
        def poll(self):return self.code
    processes=[Process(None),Process(2)]
    assert GeneratorGroup(processes).poll()==2
    assert stopped==processes
