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
