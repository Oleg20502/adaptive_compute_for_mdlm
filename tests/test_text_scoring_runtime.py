from pathlib import Path
import os
import sys

import pytest

from adaptive_text import scoring_runtime as runtime
from adaptive_text.io import atomic_json, file_hash


def test_opt_in_is_explicit_and_invalid_value_is_not_a_fallback(monkeypatch):
    monkeypatch.delenv('MDLM_SCORING_LOCAL_RUNTIME',raising=False)
    assert runtime.get({},None) is None
    monkeypatch.setenv('MDLM_SCORING_LOCAL_RUNTIME','true')
    with pytest.raises(ValueError,match='0 or 1'):runtime.enabled()


def test_private_cache_rejects_shared_permissions_and_symlinks(tmp_path):
    path=tmp_path/'cache'
    assert runtime._private_directory(path)==path
    path.chmod(0o755)
    with pytest.raises(ValueError,match='private'):runtime._private_directory(path)
    path.chmod(0o700)
    link=tmp_path/'link';link.symlink_to(path,target_is_directory=True)
    with pytest.raises(ValueError,match='private'):runtime._private_directory(link)


def test_checked_copy_never_accepts_changed_source(tmp_path):
    source=tmp_path/'source';source.write_text('original')
    digest=file_hash(source);source.write_text('changed')
    with pytest.raises(RuntimeError,match='changed while copying'):
        runtime._copy_checked(source,tmp_path/'destination',digest)


def test_cache_verifies_code_and_launcher(tmp_path):
    path=tmp_path/'cache';path.mkdir()
    source=path/'src/runner.py';source.parent.mkdir();source.write_text('trusted')
    identity={'files':{'src/runner.py':file_hash(source)},'info':{'version':[3,12]}}
    atomic_json(path/'manifest.json',identity)
    (path/'python').write_text(runtime._wrapper(path,[3,12]))
    runtime._verify(path,identity)
    source.write_text('changed')
    with pytest.raises(RuntimeError,match='checksum mismatch'):runtime._verify(path,identity)
    source.write_text('trusted');(path/'python').write_text('# unsafe replacement')
    with pytest.raises(RuntimeError,match='launcher mismatch'):runtime._verify(path,identity)
    (path/'python').write_text(runtime._wrapper(path,[3,12]))
    source.unlink();source.symlink_to(tmp_path/'other')
    with pytest.raises(RuntimeError,match='checksum mismatch'):runtime._verify(path,identity)


def test_local_transport_reuses_original_watchdog_and_preserves_request(tmp_path,monkeypatch):
    atomic_json(tmp_path/'manifest.json',{})
    from adaptive_text import sandbox_client
    import shutil
    local_client=tmp_path/'src/adaptive_text/sandbox_client.py'
    local_client.parent.mkdir(parents=True)
    shutil.copyfile(sandbox_client.__file__,local_client)
    obj=runtime.LocalRuntime(tmp_path,{'info':{'python_version':'fixture','numpy_version':'fixture'},
        'files':{},'builder_sha256':'fixed'})
    seen={}
    def original(scoring,request,scorer=None,probe=False):
        seen.update(scoring=scoring,request=request,scorer=scorer,probe=probe)
        return {'correct':True},{'filesystem':'deny-all'}
    assert file_hash(obj._client.__file__)==file_hash(sandbox_client.__file__)
    assert Path(obj._client.__file__)==local_client
    monkeypatch.setattr(obj._client,'run',original)
    scoring={'python':'original','timeout':3,'memory_mb':512}
    request={'output':'fixture','gold_answer':'42'}
    result,protection=obj.run(scoring,request,probe=True)
    assert scoring['python']=='original'
    assert seen['scoring']['python']==str(tmp_path/'python')
    assert seen['scoring']['timeout']==3 and seen['request'] is request and seen['probe']
    assert protection=={'filesystem':'deny-all'}


@pytest.mark.skipif(sys.platform!='linux',reason='Linux relocation + Landlock integration')
def test_real_local_runtime_confinement_and_scorer(tmp_path,monkeypatch):
    scorer=os.environ.get('ADAPTIVE_TEXT_TEST_SCORER')
    if not scorer:pytest.skip('Set ADAPTIVE_TEXT_TEST_SCORER to pinned official scorer')
    from adaptive_text.config import load
    monkeypatch.setenv('MDLM_SCORING_LOCAL_RUNTIME','1')
    monkeypatch.setenv('MDLM_SCORING_RUNTIME_DIR',str(tmp_path/'runtime'))
    scoring=load()['scoring'];scoring['timeout']=.3
    obj=runtime.get(scoring,scorer)
    assert runtime.get(scoring,scorer) is obj
    sentinel=tmp_path/'sentinel';sentinel.write_text('untouched')
    result,protection=obj.run(scoring,{'selftest_sentinel':str(sentinel)},probe=True)
    assert result['correct'] and all(result['checks'].values())
    assert sentinel.read_text()=='untouched'
    fixtures=[('def simple_math_problem():\n return 42','correct'),
              ('def simple_math_problem():\n return 41','wrong_answer'),
              ('def broken(','invalid_code'),
              ('def other():\n return 42','missing_function'),
              ('def simple_math_problem():\n return 1/0','execution_error'),
              ('def simple_math_problem():\n while True: pass','timeout'),
              ('import math\ndef simple_math_problem():\n return math.sqrt(1764)','correct')]
    for code,status in fixtures:
        result,actual=obj.run(scoring,{'output':code,'gold_answer':'#### 42'})
        assert result['status']==status and actual==protection
    # Resume a pre-fix scorer identity and completed shard. All files below
    # belong to this fixture; no production collection is opened for writing.
    from adaptive_text import scoring as module
    from adaptive_text.io import atomic_jsonl, fingerprint
    cfg=load();cfg['backend']['kind']='sflm'
    cfg['scoring'].update(scoring,executor='landlock',upstream_scorer=scorer)
    monkeypatch.setenv('MDLM_SCORING_LOCAL_RUNTIME','0')
    legacy={'kind':'landlock',**module.landlock_identity(cfg)}
    old_id=fingerprint(legacy)
    original,_=__import__('adaptive_text.sandbox_client',fromlist=['run']).run(
        cfg['scoring'],{'output':fixtures[0][0],'gold_answer':'#### 42'},scorer=scorer)
    monkeypatch.setenv('MDLM_SCORING_LOCAL_RUNTIME','1')
    output=tmp_path/'resume'
    atomic_json(output/'scoring.json',dict(scorer_id=old_id,**legacy,gold_hash='old'))
    sample=dict(example_id='a',job_id='job',K=32,pool='eval',rollout_id=0,seed=42,
        experiment_id='experiment',output=fixtures[0][0],actual_nfe=32)
    job=dict(job_id='job',K=32,pool='eval',rollout_id=0,seed=42,prompts=[{'example_id':'a'}])
    atomic_jsonl(output/'samples/job.jsonl',[sample])
    score=dict(**original,example_id='a',K=32,pool='eval',rollout_id=0,
        sample_hash=fingerprint(sample),scorer_id=old_id)
    path=output/'scores/job.jsonl';atomic_jsonl(path,[score]);before=file_hash(path)
    monkeypatch.setattr(module,'selected',lambda *args:([{'example_id':'a','gold_answer':'#### 42'}],{}))
    session=module.ScoringSession(cfg,output,{'example_ids':['a'],
        'identity':{'backend':{'kind':'sflm'}},'experiment_id':'experiment'})
    assert session.scorer_id==old_id and session.process(job)==0
    assert file_hash(path)==before
    path.unlink();assert session.process(job)==1
    assert file_hash(path)==before
    assert __import__('json').loads((output/'scoring_runtime.json').read_text())['local_runtime']['mode']=='verified-node-local'
