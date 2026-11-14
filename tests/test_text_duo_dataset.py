from copy import deepcopy

import numpy as np
import pytest

from adaptive_text.analysis import utility_table
from adaptive_text.config import load
from adaptive_text.data import canonical
from adaptive_text.deterministic_analysis import atomic_npz
from adaptive_text.duo_dataset import DEFAULTS, finalize, run, settings
from adaptive_text.io import atomic_json, file_hash, read_json
from adaptive_text.pipeline import run_collection


@pytest.fixture
def source(tmp_path):
    rows = canonical([{'question':f'Compute {i+1} + 2.', 'answer':str(i+3)} for i in range(12)], 'duo-fixture')
    snap = {'parts':{'train':rows[:6], 'calibration':rows[6:8], 'dev':rows[8:]},
            'cohorts':{'legacy':[r['example_id'] for r in rows[8:10]],
                       'new':[r['example_id'] for r in rows[10:]]}, 'sources':{}}
    source = tmp_path/'source'
    atomic_json(source/'frozen_data.json', snap)
    cfg = load(overrides=['generation.budgets=[8,16,32,64]', 'generation.temperature=0.1',
        'generation.batch_size=2', 'sampling.est=3', 'sampling.eval=2',
        'pipeline.poll_seconds=0.01', 'pipeline.progress_seconds=10'])
    cfg['data'].update(source='prepared', path=str(source/'frozen_data.json'), split='dev', questions=4)
    run_collection(cfg, source/'oracle', finalize=finalize)
    m,pools,costs,_,_ = utility_table(source/'oracle')
    atomic_npz(source/'oracle/utility_table.npz', ids=np.asarray(m['example_ids']), costs=costs,
               is_legacy=np.array([1,1,0,0],bool), **pools)
    atomic_json(source/'oracle/utility_table.json', dict(sha256=file_hash(source/'oracle/utility_table.npz'),
                experiment_id=m['experiment_id']))
    atomic_json(source/'study.json', {'complete':True})
    (source/'.writer.lock').touch()
    return source


def spec(source):
    return {**deepcopy(DEFAULTS), 'source_root':str(source), 'train_questions':6,
            'rollouts':3, 'devices':['0','1'], 'scoring_workers':2}


def test_train_only_resume_and_dev_preservation(source, tmp_path):
    before = {p:file_hash(p) for p in source.rglob('*') if p.is_file()}
    output = tmp_path/'dataset'; s = spec(source)
    plan = run(s, output, check_only=True)
    assert plan['new_outputs'] == 6*4*3 and plan['new_dev_outputs'] == 0
    assert not (output/'train_collection').exists()
    assert run(s, output, resume=True)['complete']
    with np.load(output/'train.npz') as z:
        assert z['rewards'].shape == (6,4,3)
        assert len(set(z['ids'])) == 6
    with np.load(output/'dev.npz') as z, np.load(source/'oracle/utility_table.npz') as old:
        for key in old.files:
            np.testing.assert_array_equal(z[key], old[key])
    for request in output.glob('train_collection/generators/rank*/request.json'):
        for job in read_json(request)['jobs']:
            assert all(set(q) == {'question','example_id'} for q in job['prompts'])
    target = output/'train_collection'
    samples = sorted((target/'samples').glob('*.jsonl'))
    hashes = {p:file_hash(p) for p in samples}
    (target/'scores'/samples[0].name).unlink()
    samples[-1].unlink()
    assert run({**s, 'devices':['0']}, output, resume=True)['complete']
    assert all(file_hash(p) == h for p,h in hashes.items())
    assert all(file_hash(p) == h for p,h in before.items())
    assert not (output/'dev_extension').exists()
    with pytest.raises(ValueError, match='Frozen MDLM preparation changed'):
        run({**s,'rollouts':4}, output, resume=True)


def test_reject_changed_source_and_overlapping_output(source,tmp_path):
    with pytest.raises(ValueError, match='separate'):
        run(spec(source),source,resume=True)
    table = source/'oracle/utility_table.npz'
    table.write_bytes(table.read_bytes()+b'changed')
    with pytest.raises(ValueError, match='hash/identity'):
        run(spec(source),tmp_path/'dataset')


def test_settings_validation(tmp_path):
    path = tmp_path/'config.yaml'
    for text in ['rollouts: 0', 'devices: [0]', 'devices: ["0", "0"]', 'rollouts: true', 'unknown: 1']:
        path.write_text(text)
        with pytest.raises(ValueError):
            settings(path)
