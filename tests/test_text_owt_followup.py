"""Precision followup never changes the frozen sampler or old pool jobs."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from adaptive_text.io import atomic_json, read_json, fingerprint
from adaptive_text.owt.config import load
from adaptive_text.owt.artifacts import pins, generation_identity, plan_jobs, sample_path
from adaptive_text.owt.data import prepare
from adaptive_text.owt.followup import configuration, estimate


def fixture(tmp_path):
    cfg=load(overrides=['backend.kind=mock','data.per_source=2','generation.prefix_length=8',
        'generation.suffix_length=8','generation.batch_size=2','generation.budgets=[2,4]',
        'sampling.est=1','sampling.eval=1','analysis.bootstrap=10'])
    pin=pins(cfg,tmp_path);rows,data=prepare(cfg,tmp_path,pin)
    manifest=plan_jobs(cfg,rows,tmp_path,generation_identity(cfg,pin,data))
    atomic_json(tmp_path/'config.resolved.json',cfg)
    from adaptive_text.io import atomic_jsonl
    for job in manifest['jobs']:
        atomic_jsonl(sample_path(tmp_path,job),[{'example_id':p['example_id'],'job_id':job['job_id'],
            'experiment_id':manifest['experiment_id'],'K':job['K'],'pool':job['pool'],
            'rollout_id':job['rollout_id'],'seed':job['seed'],'actual_nfe':job['K']+1,
            'prefix_preserved':True,'contains_mask':False,'batch_seconds':2.}
            for p in job['prompts']])
    return cfg,manifest


def test_followup_estimate_is_read_only_and_keeps_identity(tmp_path):
    cfg,manifest=fixture(tmp_path)
    before=(tmp_path/'collection.json').read_bytes()
    updated=configuration(tmp_path,128,64,list(range(8)))
    plan=estimate(updated,tmp_path)
    assert plan['additional_outputs']==8*2*(128+64-2)
    assert plan['completed_outputs']==8*2*2
    assert plan['generation_hours']==pytest.approx(plan['additional_outputs']/8/3600)
    assert (tmp_path/'collection.json').read_bytes()==before
    assert updated['generation']==cfg['generation']
    assert updated['data']==cfg['data']
    assert updated['analysis']['est_sizes']==[1,2,4,8,16,32,64,128]
    with pytest.raises(ValueError,match='identity'):
        changed=deepcopy(updated);changed['generation']['batch_size']=4;estimate(changed,tmp_path)
    with pytest.raises(ValueError):configuration(tmp_path,0,64)


def test_followup_recovers_missing_shards_in_forecast(tmp_path):
    _,manifest=fixture(tmp_path)
    job=manifest['jobs'][0];sample_path(tmp_path,job).unlink()
    plan=estimate(configuration(tmp_path,2,2,[0,1]),tmp_path)
    assert plan['additional_outputs']==8*2*(4-2)+2
    assert plan['generation_hours']==pytest.approx(plan['additional_outputs']/2/3600)


def test_full_precision_chain_preserves_raw_samples_and_freezes_qwen_policies(tmp_path):
    from adaptive_text.owt.study import run
    from adaptive_text.owt.followup import run as followup
    cfg=load(overrides=['backend.kind=mock','data.per_source=1','generation.prefix_length=8',
        'generation.suffix_length=8','generation.batch_size=2','generation.budgets=[2,4]',
        'sampling.est=1','sampling.eval=1','analysis.bootstrap=10'])
    run(cfg,tmp_path,'oracle')
    before={p.name:p.read_bytes() for p in (tmp_path/'samples').glob('*.jsonl')}
    followup(tmp_path,est=4,evaluation=2,devices=[0,1])
    state=read_json(tmp_path/'precision_followup/state.json')
    assert state['phase']=='complete' and state['targets']['est']==4
    assert all((tmp_path/'samples'/name).read_bytes()==value for name,value in before.items())
    old=read_json(tmp_path/'precision_followup/baseline/analysis/gpt2/report.json')
    assert old['rollouts']=={'est':1,'eval':1}
    a=read_json(tmp_path/'analysis/gpt2/report.json')
    b=read_json(tmp_path/'analysis/qwen/report.json')
    assert a['rollouts']==b['rollouts']=={'est':4,'eval':2}
    assert {p['est'] for p in a['sensitivity']}=={1,2,4}
    assert [(p['est'],p['budget_cap'],p['gain']) for p in a['sensitivity']]==pytest.approx(
        [(p['est'],p['budget_cap'],p['gain']) for p in b['sensitivity']])
    assert (tmp_path/'analysis/qwen/oracle_gain_vs_est.png').exists()
    assert len(a['marginal_gain_stability'])==3
