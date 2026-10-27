"""Streaming overlap, failure recovery, locking and legacy compatibility on CPU."""

import json
import os
import signal
import subprocess
import sys
from threading import Event, Thread

import pytest

from adaptive_text import config, pipeline
from adaptive_text.analysis import utility_table
from adaptive_text.backends import MockBackend
from adaptive_text.collection import collect, exclusive, execute_jobs
from adaptive_text.io import atomic_json, read_json, read_jsonl
from adaptive_text.scoring import ScoringSession, score


@pytest.fixture
def cfg():
    return config.load(overrides=[
        "data.dev_size=8", "data.train_size=0", "data.calibration_size=0", "data.questions=4",
        "generation.batch_size=2", "generation.budgets=[2,4]", "sampling.est=2", "sampling.eval=2",
        "allocation.budgets=[2,3,4]", "allocation.bootstrap=10", "allocation.est_sizes=[1,2]",
        "pipeline.poll_seconds=0.005", "pipeline.progress_seconds=0.02"])


class Producer:
    """Controllable producer protocol; actual atomic generation implementation."""
    def __init__(self, cfg, output, jobs, experiment_id, backend):
        self.code = None
        def run():
            try:
                atomic_json(output / "backend.json", backend.metadata)
                execute_jobs(backend, jobs, output, experiment_id, cfg['backend']['kind'])
                self.code = 0
            except Exception:
                self.code = 1
        self.thread = Thread(target=run)
        self.thread.start()

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise subprocess.TimeoutExpired('test-producer', timeout)
        return self.code


def install_producer(monkeypatch, backend_type=MockBackend):
    def start(cfg, output, jobs, experiment_id):
        if not jobs:
            return None
        return Producer(cfg, output, jobs, experiment_id,
                        backend_type(cfg['backend'], cfg['generation']))
    monkeypatch.setattr(pipeline, '_start_generator', start)


def no_plot_analysis(cfg, output, *, _locked):
    assert _locked
    return utility_table(output)


def artifacts(root):
    return {f'{folder}/{p.name}': p.read_bytes() for folder in ['samples', 'scores']
            for p in (root / folder).glob('*.jsonl')}


def test_scoring_overlaps_generation_and_lock_covers_analysis(cfg, tmp_path, monkeypatch):
    scored = Event()
    calls = []
    original = ScoringSession.process
    class GatedBackend(MockBackend):
        def generate(self, *args):
            calls.append(1)
            if len(calls) == 2:
                assert scored.wait(5), 'Scoring waited for all generation'
            return super().generate(*args)
    def process(self, job, stop=None):
        result = original(self, job, stop)
        scored.set()
        return result
    install_producer(monkeypatch, GatedBackend)
    monkeypatch.setattr(ScoringSession, 'process', process)
    def analysis(cfg, output, *, _locked):
        with pytest.raises(RuntimeError, match='Another text writer'):
            with exclusive(output):
                pass
        return no_plot_analysis(cfg, output, _locked=_locked)
    monkeypatch.setattr(pipeline, 'analyze', analysis)
    pipeline.run_oracle_study(cfg, tmp_path)
    state = read_json(tmp_path/'pipeline.json')
    assert scored.is_set() and state['phase'] == 'complete'
    assert state['scored_outputs'] == state['generated_outputs'] == 4*2*4
    assert state['backlog_shards'] == 0


def test_real_worker_mock_matches_sequential_and_extends_legacy(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'analyze', no_plot_analysis)
    legacy, reference = tmp_path/'legacy', tmp_path/'reference'
    collect(cfg, legacy)
    score(cfg, legacy)
    before = artifacts(legacy)
    experiment_id = read_json(legacy/'collection.json')['experiment_id']
    cfg['data']['questions'] = 6
    cfg['sampling']['est'] = 3
    pipeline.run_oracle_study(cfg, legacy, resume=True)
    collect(cfg, reference)
    score(cfg, reference)
    assert read_json(legacy/'collection.json')['experiment_id'] == experiment_id
    assert all(artifacts(legacy)[key] == value for key, value in before.items())
    assert artifacts(legacy) == artifacts(reference)
    # Completed resume never starts a generator.
    monkeypatch.setattr(pipeline, '_start_generator', lambda *args: None)
    pipeline.run_oracle_study(cfg, legacy, resume=True)
    with pytest.raises(ValueError, match='--resume'):
        pipeline.run_oracle_study(cfg, legacy)


def test_generator_failure_drains_ready_shards_and_resume(cfg, tmp_path, monkeypatch):
    class FailingBackend(MockBackend):
        count = 0
        def generate(self, *args):
            self.count += 1
            if self.count == 3:
                raise RuntimeError('interrupted generation')
            return super().generate(*args)
    install_producer(monkeypatch, FailingBackend)
    monkeypatch.setattr(pipeline, 'analyze', no_plot_analysis)
    with pytest.raises(RuntimeError, match='Backend worker failed'):
        pipeline.run_oracle_study(cfg, tmp_path)
    assert read_json(tmp_path/'pipeline.json')['generation'] == 'failed'
    assert len(list((tmp_path/'samples').glob('*.jsonl'))) == 2
    assert len(list((tmp_path/'scores').glob('*.jsonl'))) == 2
    before = artifacts(tmp_path)
    install_producer(monkeypatch)
    pipeline.run_oracle_study(cfg, tmp_path, resume=True)
    assert all(artifacts(tmp_path)[key] == value for key,value in before.items())


def test_scoring_failure_retains_generation_and_resumes(cfg, tmp_path, monkeypatch):
    install_producer(monkeypatch)
    analyzed = []
    monkeypatch.setattr(pipeline, 'analyze', lambda *a, **kw: analyzed.append(True))
    original = ScoringSession.process
    def broken(*args):
        raise RuntimeError('scorer unavailable')
    monkeypatch.setattr(ScoringSession, 'process', broken)
    with pytest.raises(RuntimeError, match='scorer unavailable'):
        pipeline.run_oracle_study(cfg, tmp_path)
    state=read_json(tmp_path/'pipeline.json')
    assert state['generation']=='complete' and state['scoring']=='failed'
    assert state['generated_shards']==state['total_shards']
    assert not analyzed
    before={p:p.read_bytes() for p in (tmp_path/'samples').glob('*.jsonl')}
    monkeypatch.setattr(ScoringSession, 'process', original)
    monkeypatch.setattr(pipeline, 'analyze', no_plot_analysis)
    pipeline.run_oracle_study(cfg, tmp_path, resume=True)
    assert all(p.read_bytes()==data for p,data in before.items())


def test_corrupt_cached_scores_rejected_and_setup_failure_never_generates(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'analyze', no_plot_analysis)
    collect(cfg, tmp_path)
    score(cfg, tmp_path)
    path=next((tmp_path/'scores').glob('*.jsonl'))
    rows=read_jsonl(path)
    rows[0]['sample_hash']='bad'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(RuntimeError, match='identity or status mismatch'):
        pipeline.run_oracle_study(cfg, tmp_path, resume=True)
    monkeypatch.setattr(pipeline, '_start_generator', lambda *a: pytest.fail('generation admitted'))
    cfg['scoring']['timeout']=6  # Changes real identities; mock session fixture fails explicitly.
    def setup_error(*a):
        raise RuntimeError('sandbox probe failed')
    monkeypatch.setattr(pipeline, 'ScoringSession', setup_error)
    with pytest.raises(RuntimeError, match='sandbox probe failed'):
        pipeline.run_oracle_study(cfg, tmp_path, resume=True)


def test_sequential_fallback_and_configuration(cfg, tmp_path, monkeypatch):
    cfg['pipeline']['parallel_scoring']=False
    monkeypatch.setattr(pipeline, 'analyze', lambda cfg, output: utility_table(output))
    pipeline.run_oracle_study(cfg, tmp_path)
    for override in ['pipeline.parallel_scoring=1', 'pipeline.poll_seconds=0',
                     'pipeline.progress_seconds=.nan']:
        with pytest.raises(ValueError, match='pipeline'):
            config.load(overrides=[override])


def test_interrupt_stops_owned_producer_without_analyzing(cfg, tmp_path, monkeypatch):
    processes=[]
    def start(cfg, output, jobs, experiment_id):
        execute_jobs(MockBackend(cfg['backend'], cfg['generation']),jobs[:1],output,
                     experiment_id,'mock')
        p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)
        processes.append(p)
        return p
    def interrupted(*args):
        raise KeyboardInterrupt()
    monkeypatch.setattr(pipeline,'_start_generator',start)
    monkeypatch.setattr(ScoringSession,'process',interrupted)
    monkeypatch.setattr(pipeline,'analyze',lambda *a,**kw:pytest.fail('analysis admitted'))
    with pytest.raises(KeyboardInterrupt):
        pipeline.run_oracle_study(cfg,tmp_path)
    assert processes[0].poll() is not None
    state=read_json(tmp_path/'pipeline.json')
    assert state['phase']=='interrupted' and state['generation']=='stopped'
    assert state['scoring']=='stopped'


def test_legacy_real_scorer_identity_not_changed_by_scheduling(cfg, tmp_path, monkeypatch):
    from adaptive_text.io import fingerprint
    from adaptive_text import scoring
    collect(cfg,tmp_path)
    cfg['scoring']['executor']='landlock'
    identity={'kind':'landlock','protection':{'fixture':True},
              'scorer_sha256':'upstream-fixture','sources':{'sandbox.py':'fixture'},
              'settings':cfg['scoring']}
    # Same identity schema as the deployed sequential scorer.
    atomic_json(tmp_path/'scoring.json',{'scorer_id':fingerprint(identity),**identity,'gold_hash':'old'})
    monkeypatch.setattr(scoring,'landlock_identity',lambda cfg:{k:v for k,v in identity.items() if k!='kind'})
    session=ScoringSession(cfg,tmp_path,read_json(tmp_path/'collection.json'))
    assert session.scorer_id==fingerprint(identity)


def test_sigterm_restores_handler_and_interrupts_cleanly():
    previous=signal.getsignal(signal.SIGTERM)
    with pytest.raises(InterruptedError,match='SIGTERM'):
        with pipeline._termination_handler():
            os.kill(os.getpid(),signal.SIGTERM)
    assert signal.getsignal(signal.SIGTERM)==previous
