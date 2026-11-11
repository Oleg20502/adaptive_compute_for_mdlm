from copy import deepcopy
import threading
import time

import pytest

from adaptive_text import scoring
from adaptive_text.collection import collect
from adaptive_text.config import load
from adaptive_text.io import atomic_json,read_json,fingerprint,file_hash
from adaptive_text.scoring import ScoringSession,semantic_identity,worker_count
from adaptive_text.scoring_benchmark import measure


def test_legacy_real_scores_survive_worker_change_and_keep_identity(tmp_path,monkeypatch):
    cfg=load(overrides=['data.questions=2','generation.budgets=[2]','sampling.est=1','sampling.eval=0'])
    collect(cfg,tmp_path);manifest=read_json(tmp_path/'collection.json')
    cfg['scoring']['executor']='landlock'
    original=dict(kind='landlock',protection={'fixture':True},scorer_sha256='fixed',
                  sources={'sandbox.py':'fixed'},settings=deepcopy(cfg['scoring']))
    old_id=fingerprint(original)
    atomic_json(tmp_path/'scoring.json',dict(scorer_id=old_id,**original,gold_hash='old'))
    monkeypatch.setattr(scoring,'landlock_identity',lambda cfg:dict(protection={'fixture':True},scorer_sha256='fixed',
                         sources={'sandbox.py':'fixed'},settings=deepcopy(cfg['scoring'])))
    monkeypatch.setattr(scoring,'landlock_score',lambda cfg,samples,*a:[dict(status='correct',correct=True,parsed_answer=42) for _ in samples])
    session=ScoringSession(cfg,tmp_path,manifest);session.process(manifest['jobs'][0])
    path=next((tmp_path/'scores').glob('*.jsonl'));before=file_hash(path)
    cfg['scoring']['workers']=32
    resumed=ScoringSession(cfg,tmp_path,manifest)
    assert resumed.scorer_id==old_id and resumed.process(manifest['jobs'][0])==0
    assert file_hash(path)==before
    saved=read_json(tmp_path/'scoring.json')
    assert saved['settings']['workers']==original['settings']['workers']
    assert read_json(tmp_path/'scoring_runtime.json')['workers']==32
    assert fingerprint({k:v for k,v in saved.items() if k not in {'scorer_id','gold_hash'}})==old_id
    cfg['scoring']['timeout']+=1
    with pytest.raises(ValueError,match='Scorer changed'):ScoringSession(cfg,tmp_path,manifest)


def test_semantic_identity_only_ignores_scheduling():
    before=dict(scorer_id='id',gold_hash='hash',settings=dict(workers=8,timeout=5,memory_mb=512),protection={'seccomp':'allow'})
    after=deepcopy(before);after['settings']['workers']=32
    assert semantic_identity(before)==semantic_identity(after)
    assert before['settings']['workers']==8
    after['protection']['seccomp']='none'
    assert semantic_identity(before)!=semantic_identity(after)


def test_worker_override_is_explicit(monkeypatch):
    cfg=load();monkeypatch.setenv('MDLM_SCORING_WORKERS','32')
    assert worker_count(cfg)==32
    assert cfg['scoring']['workers']==2
    for value in ['0','-1','1.5','many']:
        monkeypatch.setenv('MDLM_SCORING_WORKERS',value)
        with pytest.raises(ValueError):worker_count(cfg)


def test_benchmark_dispatches_simultaneously_and_preserves_order(monkeypatch):
    lock=threading.Lock();active=0;peak=0
    def isolated(cfg,samples,*a):
        nonlocal active,peak
        with lock:active+=1;peak=max(peak,active)
        time.sleep(.02)
        with lock:active-=1
        return [dict(status='correct',correct=True,parsed_answer=samples[0]['value'])]
    monkeypatch.setattr('adaptive_text.scoring_benchmark.landlock_score',isolated)
    expected=[dict(status='correct',correct=True)]*8
    row=measure({},[dict(value=i) for i in range(8)],{}, {},4,expected)
    assert peak>=3 and row['peak_active_slots']>=3 and row['mismatch_indices']==[]
