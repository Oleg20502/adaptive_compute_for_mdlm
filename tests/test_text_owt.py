"""OWT scientific invariants and resumability, with no model downloads."""
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from adaptive_text.owt.config import load, validate
from adaptive_text.owt.backend import ancestral
from adaptive_text.owt.scoring import suffix_loss, diagnostics, validate_scores
from adaptive_text.owt.artifacts import plan_jobs, partition, pins, generation_identity
from adaptive_text.owt.data import prepare, verify, minhash, shingle_set
from adaptive_text.owt.analysis import domain_policy, bootstrap_weights
from adaptive_text.allocation import optimize
from adaptive_text.io import fingerprint, read_json, read_jsonl


def small():
    cfg=load(overrides=['backend.kind=mock','data.per_source=2','generation.prefix_length=16',
                        'generation.suffix_length=16','generation.batch_size=2',
                        'generation.budgets=[2,4]','sampling.est=2','sampling.eval=2',
                        'analysis.bootstrap=20'])
    return cfg


@pytest.mark.parametrize('count',[1,2,4,8])
def test_gpu_count_only_changes_job_ownership(tmp_path,count):
    cfg=small();pin=pins(cfg,tmp_path);rows,manifest=prepare(cfg,tmp_path,pin)
    identity=generation_identity(cfg,pin,manifest)
    before=plan_jobs(cfg,rows,tmp_path,identity)
    cfg['execution']['devices']=list(range(count))
    assert generation_identity(cfg,pin,manifest)==identity
    after=plan_jobs(cfg,rows,tmp_path,identity)
    assert before==after
    groups=partition(after['jobs'],count)
    assert sorted(j['job_id'] for group in groups for j in group)==sorted(j['job_id'] for j in after['jobs'])
    assert all(set(prompt)=={'example_id','prefix_ids'} for j in after['jobs'] for prompt in j['prompts'])
    assert not set(j['seed'] for j in after['jobs'] if j['pool']=='est') & set(j['seed'] for j in after['jobs'] if j['pool']=='eval')


def test_extend_pools_and_reject_incompatible_resume(tmp_path):
    cfg=small();pin=pins(cfg,tmp_path);rows,manifest=prepare(cfg,tmp_path,pin)
    identity=generation_identity(cfg,pin,manifest)
    old=plan_jobs(cfg,rows,tmp_path,identity)
    cfg['sampling']['est']=4
    new=plan_jobs(cfg,rows,tmp_path,generation_identity(cfg,pin,manifest))
    lookup={j['job_id']:j for j in new['jobs']}
    assert all(lookup[j['job_id']]==j for j in old['jobs'])
    cfg['generation']['batch_size']=1
    with pytest.raises(ValueError,match='identity'): plan_jobs(cfg,rows,tmp_path,generation_identity(cfg,pin,manifest))
    cfg['generation']['batch_size']=2;cfg['sampling']['est']=1
    with pytest.raises(ValueError,match='shrink'): plan_jobs(cfg,rows,tmp_path,identity)


@pytest.mark.parametrize('k',[1,2,8])
def test_ancestral_clamping_nfe_and_final_denoiser(k):
    prefix=torch.tensor([[1,2],[2,1]])
    observed=[]
    def forward(x,t):
        assert torch.equal(x[:,:2],prefix)
        observed.append(x.clone())
        logits=torch.zeros(*x.shape,5)
        logits[...,3]=2
        logits[...,4]=1000  # MASK must be excluded even when largest logit.
        return logits
    torch.manual_seed(55)
    a,nfe=ancestral(forward,prefix,8,k,4,chunk=3)
    assert nfe==len(observed)==k+1
    assert not (a==4).any()
    for old,new in zip(observed,observed[1:]): assert torch.equal(old[old!=4],new[old!=4])
    torch.manual_seed(55)
    b,_=ancestral(forward,prefix,8,k,4,chunk=3)
    assert torch.equal(a,b)


def test_suffix_only_loss_boundary_and_padding():
    torch.manual_seed(5)
    ids=torch.tensor([[1,2,3,4,0],[2,3,1,0,0]])
    logits=torch.randn(2,5,5)
    sums,counts=suffix_loss(logits,ids,torch.tensor([2,1]),torch.tensor([5,3]),chunk=1)
    ce=torch.nn.functional.cross_entropy(logits[:,:-1].transpose(1,2),ids[:,1:],reduction='none')
    assert counts.tolist()==[3,2]
    torch.testing.assert_close(sums,torch.stack([ce[0,1:].double().sum(),ce[1,:2].double().sum()]))
    changed=logits.clone();changed[0,0]=10000;changed[1,2:]=-10000
    sums2,_=suffix_loss(changed,ids,torch.tensor([2,1]),torch.tensor([5,3]),chunk=3)
    torch.testing.assert_close(sums,sums2)


def test_domain_lp_matches_full_oracle_on_domain_constant_utilities():
    u=np.array([[-4,-2,-3],[-4,-2,-3],[-1,-3,-.5],[-1,-3,-.5]])
    costs=np.array([3.,5.,9.]);sources=['a','a','b','b']
    for cap in [3,4,5,7,9]:
        p=domain_policy(u,costs,cap,sources);q=optimize(u,costs,cap)
        assert (p@costs).mean()<=cap+1e-6
        assert np.mean((p*u).sum(1))==pytest.approx(np.mean((q*u).sum(1)),abs=1e-8)
        np.testing.assert_allclose(p[0],p[1]);np.testing.assert_allclose(p[2],p[3])


def test_bootstrap_strata_and_reproducibility():
    w=bootstrap_weights(['a','b','a','b'],20,6101)
    np.testing.assert_array_equal(w,bootstrap_weights(['a','b','a','b'],20,6101))
    np.testing.assert_allclose(w.sum(1),1)
    np.testing.assert_allclose(w[:,[0,2]].sum(1),.5)


def test_data_manifest_corruption_and_minhash(tmp_path):
    cfg=small();pin=pins(cfg,tmp_path);rows,manifest=prepare(cfg,tmp_path,pin)
    assert rows==prepare(cfg,tmp_path,pin)[0]
    assert len(set(r['document_hash'] for r in rows))==len(rows)
    np.testing.assert_array_equal(minhash(shingle_set('one two three four five six seven')),
                                  minhash(shingle_set('one two three four five six seven')))
    path=tmp_path/'data/examples.jsonl';path.write_text(path.read_text().replace('prefix_ids','oops',1))
    with pytest.raises(ValueError,match='checksum'):verify(tmp_path/'data')


def test_invalid_devices_and_config():
    for devices in [[],[0,0],[0,1,2],[-1]]:
        cfg=small();cfg['execution']['devices']=devices
        with pytest.raises(ValueError):validate(cfg)


def test_diagnostics():
    assert diagnostics([1,2,1,2,1,2])['longest_repeated_span']==4
    assert diagnostics([1,2,3,4])['repeated_3gram_fraction']==0


def test_full_mock_resume_scoring_and_analysis(tmp_path):
    from adaptive_text.owt.study import run, score
    from adaptive_text.owt.analysis import analyze
    cfg=small()
    result=run(cfg,tmp_path,'oracle')
    before={p.name:p.read_bytes() for p in (tmp_path/'samples').glob('*.jsonl')}
    # Missing score shard is recovered without generating any output again.
    next((tmp_path/'scores/gpt2').glob('*/*.jsonl')).unlink()
    cfg['execution']['devices']=[0,1]
    result2=run(cfg,tmp_path,'oracle',resume=True)
    assert before=={p.name:p.read_bytes() for p in (tmp_path/'samples').glob('*.jsonl')}
    assert result['frontiers']==result2['frontiers']
    score(cfg,tmp_path,'qwen');qwen=analyze(cfg,tmp_path,'qwen')
    assert qwen['questions']==8
    assert (tmp_path/'analysis/qwen/compute_for_quality.png').exists()
    assert all(p['mean_nfe']<=p['budget_cap']+1e-6 for curve in result['frontiers'].values() for p in curve)
    # Mutated sample must never be accepted with an old score.
    p=next((tmp_path/'samples').glob('*.jsonl'));samples=read_jsonl(p)
    from adaptive_text.owt.artifacts import score_directory
    sp=score_directory(tmp_path,'gpt2')/p.name;scores=read_jsonl(sp)
    samples[0]['output']='changed'
    with pytest.raises(ValueError):validate_scores(scores,samples,scores[0]['scorer_id'])
    # Simulate interruption before the last generation shard was committed.
    expected = read_jsonl(p)
    p.unlink();sp.unlink()
    cfg['execution']['devices']=[0,1,2,3]
    run(cfg,tmp_path,'oracle',resume=True)
    recovered=read_jsonl(p)
    assert [r['suffix_ids'] for r in recovered]==[r['suffix_ids'] for r in expected]


def test_metric_versions_preserve_previous_scores(tmp_path):
    from adaptive_text.owt.artifacts import score_directory
    cfg=small()
    old=pins(cfg,tmp_path,'gpt2')
    old_dir=score_directory(tmp_path,'gpt2',old)
    old_dir.mkdir(parents=True);(old_dir/'retained.json').write_text('{}')
    cfg['scoring']['precision']='float32'
    new=pins(cfg,tmp_path,'gpt2')
    assert score_directory(tmp_path,'gpt2',new)!=old_dir
    assert (old_dir/'retained.json').exists()
    assert old['recipe']['precision']=='bfloat16'
    assert new['recipe']['precision']=='float32'
