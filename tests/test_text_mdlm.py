from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from adaptive_text import config
from adaptive_text.backends import MockBackend
from adaptive_text.cli import main
from adaptive_text.collection import collect
from adaptive_text.data import canonical, prepare, selected
from adaptive_text.deterministic_analysis import analyze, utility_table
from adaptive_text.io import atomic_json, file_hash, read_json, read_jsonl
from adaptive_text.mdlm_data import import_splits
from adaptive_text.scoring import score


@pytest.fixture
def cfg(tmp_path):
    rows = canonical([{'question': f'Compute {i+1} + 2.', 'answer': str(i+3)} for i in range(14)], 'fixture-train')
    parts = {'train': rows[:4], 'calibration': rows[4:6], 'dev': rows[6:10]}
    expanded = {'legacy': parts['dev'], 'new': rows[10:14]}
    for root, name, value in [(tmp_path/'factorial', 'questions.json', parts),
                              (tmp_path/'expanded', 'cohorts.json', expanded)]:
        atomic_json(root/name, value)
        atomic_json(root/'preparation.json', {'artifacts': {name: file_hash(root/name)}})
        # Opening this sentinel as official test must never occur.
        (root/'test.jsonl').write_text('DO NOT OPEN OFFICIAL TEST')
    result = config.load(overrides=['generation.sampler=confidence_argmax', 'sampling.protocol=deterministic',
        'sampling.est=0', 'sampling.eval=0', 'generation.budgets=[2,4,8]', 'generation.batch_size=2',
        'data.questions=8', 'allocation.budgets=[2,3,4,6,8]', 'allocation.bootstrap=30',
        'benchmark.batch_sizes=[1,2]', 'benchmark.warmup=0', 'benchmark.repeats=1',
        'pipeline.parallel_scoring=false', 'pipeline.poll_seconds=0.01', 'pipeline.progress_seconds=0.05'])
    result['mdlm'].update(source_root=str(tmp_path/'factorial'), dev_root=str(tmp_path/'expanded'),
        smoke_questions=2, screen_questions=4, oracle_questions=8)
    import_splits(result, tmp_path/'snapshot.json')
    result['data'].update(source='prepared', path=str(tmp_path/'snapshot.json'), dev_size=8, train_size=4, calibration_size=2)
    return result


def test_prepared_ids_and_protected_splits_are_imported_without_repartition(cfg, tmp_path, monkeypatch):
    root = tmp_path/'run'
    prepare(cfg, root)
    source = read_json(cfg['data']['path'])
    for name in ['train', 'calibration', 'dev']:
        assert read_jsonl(root/'data'/f'{name}.jsonl') == source['parts'][name]
    assert not (root/'data/test.jsonl').exists()
    changed = deepcopy(cfg);changed['mdlm']['dev_root'] = str(tmp_path/'expanded')
    original = tmp_path/'expanded/cohorts.json'
    original.write_text(original.read_text()+' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        import_splits(changed, tmp_path/'other.json')


def test_seed_independence_named_pool_gold_free_and_rescoring(cfg, tmp_path, monkeypatch):
    original = MockBackend.generate
    def checked(self, prompts, k, seed):
        assert all(set(p) == {'example_id', 'question'} for p in prompts)
        first = original(self, prompts, k, seed)
        assert first == original(self, prompts, k, seed+999)
        return first
    monkeypatch.setattr(MockBackend, 'generate', checked)
    root = tmp_path/'run'
    m = collect(cfg, root)
    assert m['rollouts'] == {'deterministic': 1}
    assert all(j['pool'] == 'deterministic' and j['rollout_id'] == 0 for j in m['jobs'])
    assert sum(len(j['prompts']) for j in m['jobs']) == 8*3
    score(cfg, root)
    _, rewards, costs, statuses, counts = utility_table(root)
    assert rewards.shape == (8, 3) and set(np.unique(rewards)) <= {0, 1}
    assert costs.tolist() == [2, 4, 8]
    before = {p:p.read_bytes() for p in (root/'samples').glob('*.jsonl')}
    monkeypatch.setattr(MockBackend, 'generate', lambda *a: pytest.fail('unexpected generation'))
    score(cfg, root)
    assert all(p.read_bytes() == b for p,b in before.items())


def test_resume_after_generation_failure_and_incompatible_identity(cfg, tmp_path, monkeypatch):
    original, calls = MockBackend.generate, []
    def fail(self, *args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError('interrupted')
        return original(self, *args)
    root = tmp_path/'run'
    monkeypatch.setattr(MockBackend, 'generate', fail)
    with pytest.raises(RuntimeError, match='interrupted'):
        collect(cfg, root)
    old = {p:p.read_bytes() for p in (root/'samples').glob('*.jsonl')}
    monkeypatch.setattr(MockBackend, 'generate', original)
    collect(cfg, root, resume=True);score(cfg, root)
    assert all(p.read_bytes() == b for p,b in old.items())
    changed = deepcopy(cfg);changed['generation']['batch_size'] = 3
    with pytest.raises(ValueError, match='Incompatible'):
        collect(changed, root, resume=True)


def test_saved_table_cohorts_graphs_and_cpu_only_reanalysis(cfg, tmp_path, monkeypatch):
    root = tmp_path/'run'
    collect(cfg, root);score(cfg, root)
    report = analyze(cfg, root)
    assert report['oracle_kind'] == 'retrospective_perfect_information'
    assert {name: value['questions'] for name,value in report['cohorts'].items()} == {'combined': 8, 'legacy': 4, 'new': 4}
    assert len(list((root/'plots').rglob('*.png'))) == 18
    with np.load(root/'utility_table.npz') as saved:
        assert saved['rewards'].shape == (8, 3) and saved['statuses'].shape == (8, 3)
    policies = read_json(root/'policies.json')
    monkeypatch.setattr(MockBackend, '__init__', lambda *a: pytest.fail('model loaded in analysis'))
    import adaptive_text.deterministic_plots as plots
    monkeypatch.setattr(plots, 'plot_report', lambda *a: None)
    again = analyze(cfg, root)
    assert again['cohorts'] == report['cohorts'] and read_json(root/'policies.json') == policies


def test_cli_all_stages_benchmark_no_auto_batch_change_and_complete_resume(cfg, tmp_path, monkeypatch):
    import adaptive_text.deterministic_plots as plots
    monkeypatch.setattr(plots, 'plot_report', lambda *a: None)
    cfg['generation']['budgets'] = [32, 64, 128]
    cfg['allocation']['budgets'] = list(range(32, 129, 4))
    config_path = tmp_path/'config.json';atomic_json(config_path, cfg)
    for stage in ['smoke', 'screen', 'oracle']:
        root = tmp_path/stage
        args = ['run-mdlm-study', '--config', str(config_path), '--stage', stage, '--output', str(root)]
        assert main(args) == 0
        state = read_json(root/'study.json')
        assert state['complete']
        if stage == 'screen':
            assert state['total_outputs'] == 16 and state['collection_batch_size'] == 2
            assert read_json(root/'benchmark/benchmark.json')['batch_size_changed_automatically'] is False
            assert read_json(root/'smoke/confidence_argmax/reproducibility.json')['same_jobs_seed_independent']
        if stage == 'oracle':
            assert state['total_outputs'] == 24
        monkeypatch.setattr(MockBackend, 'generate', lambda *a: pytest.fail('generation on completed resume'))
        assert main([*args, '--resume']) == 0
        monkeypatch.undo()
        monkeypatch.setattr(plots, 'plot_report', lambda *a: None)
        assert main(args) == 1
    assert main(['run-mdlm-study', '--config', str(config_path), '--output', str(tmp_path/'missing-stage')]) == 1


def test_protocol_validation_and_scoring_failure_resume(cfg, tmp_path, monkeypatch):
    for args in [
        ['generation.sampler=confidence_argmax'],
        ['generation.sampler=confidence_argmax','sampling.protocol=deterministic'],
        ['sampling.protocol=deterministic','sampling.est=0','sampling.eval=0'],
    ]:
        with pytest.raises(ValueError):
            config.load(overrides=args)
    from adaptive_text import pipeline
    from adaptive_text.scoring import ScoringSession
    import adaptive_text.deterministic_plots as plots
    monkeypatch.setattr(plots, 'plot_report', lambda *a: None)
    root = tmp_path/'run'
    original = ScoringSession.process
    monkeypatch.setattr(ScoringSession, 'process', lambda *a: (_ for _ in ()).throw(RuntimeError('scoring failed')))
    with pytest.raises(RuntimeError, match='scoring failed'):
        pipeline.run_oracle_study(cfg, root)
    before = {p:p.read_bytes() for p in (root/'samples').glob('*.jsonl')}
    monkeypatch.setattr(ScoringSession, 'process', original)
    monkeypatch.setattr(MockBackend, 'generate', lambda *a: pytest.fail('unexpected re-generation'))
    pipeline.run_oracle_study(cfg, root, resume=True)
    assert all(p.read_bytes() == b for p,b in before.items())


def test_real_worker_streams_deterministic_shards_and_completed_resume(cfg, tmp_path, monkeypatch):
    from adaptive_text.pipeline import run_oracle_study
    import adaptive_text.deterministic_plots as plots
    monkeypatch.setattr(plots, 'plot_report', lambda *a: None)
    cfg['pipeline']['parallel_scoring'] = True
    root = tmp_path/'streaming'
    run_oracle_study(cfg, root)
    state = read_json(root/'pipeline.json')
    assert state['phase'] == 'complete' and state['scored_outputs'] == state['generated_outputs'] == 24
    assert state['backlog_shards'] == 0
    import adaptive_text.pipeline as pipeline
    def no_generator(cfg, output, jobs, experiment_id):
        assert not jobs
        return None
    monkeypatch.setattr(pipeline, '_start_generator', no_generator)
    run_oracle_study(cfg, root, resume=True)


def test_preflight_fails_before_generation_on_overlong_protected_question(cfg, tmp_path):
    from adaptive_text.mdlm_preflight import run
    request = {'backend': cfg['backend'], 'generation': cfg['generation'],
        'groups': {'dev': [{'example_id': 'a', 'question': 'x '*510}]}, 'output': str(tmp_path/'preflight.json')}
    with pytest.raises(ValueError, match='exceeds masked suffix'):
        run(request)
    request['groups']['dev'] = [{'example_id': 'a', 'question': 'Compute 1 + 2.', 'gold_answer': '3'}]
    with pytest.raises(ValueError, match='gold-free'):
        run(request)
