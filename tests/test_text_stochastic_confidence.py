from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adaptive_text.config import load
from adaptive_text.io import read_json,file_hash
from adaptive_text.stochastic_confidence import sample,proposals,probe
from adaptive_text.stochastic_mdlm_study import run,plan_time
from test_text_confidence import uniform_model,FixedDenoiser
from test_text_mdlm_router import setup


def test_categorical_frequencies_mask_exclusion_seed_and_input_immutable():
    log=torch.tensor([.2,.3,.5,.8]).log().expand(30000,1,4).clone()
    before=log.clone();mask=torch.ones((30000,1),dtype=torch.bool)
    def draw(seed):
        return proposals(log,mask,3,chunk_size=511,generator=torch.Generator().manual_seed(seed))
    a,score=draw(31);b,_=draw(31);c,_=draw(32)
    assert torch.equal(a,b) and not torch.equal(a,c) and torch.equal(log,before)
    freq=torch.bincount(a.flatten(),minlength=4)/30000
    assert torch.allclose(freq,torch.tensor([.2,.3,.5,0]),atol=.012)
    assert torch.equal(score,log.gather(2,a[:,:,None]).squeeze(2))


def test_sampled_token_confidence_not_max_probability_and_tie_break(monkeypatch):
    # Position1: propose token2 with p=.1 although max p=.9; position2
    # proposes token1 with p=.6. Position2 must be committed first.
    p=torch.zeros((4,6));p[:,0]=1
    p[1]=torch.tensor([0.,.9,.1,0.,0.,0.]);p[2]=torch.tensor([0.,.6,.4,0.,0.,0.])
    p[3]=torch.tensor([0.,.6,.4,0.,0.,0.]);model=FixedDenoiser(p)
    import adaptive_text.stochastic_confidence as mod
    def proposal(log_probs,masked,*args,**kwargs):
        tokens=torch.tensor([[0,2,1,1]])
        confidence=log_probs.gather(2,tokens[:,:,None]).squeeze(2).masked_fill(~masked,-torch.inf)
        return tokens,confidence
    monkeypatch.setattr(mod,'proposals',proposal)
    out,_=sample(model,torch.tensor([[0]]),torch.tensor([1]),4,3)
    assert model.states[1].tolist()==[[0,5,1,5]] # Equal p=.6: lower position2 wins.
    assert model.states[2].tolist()==[[0,5,1,1]]
    assert out.tolist()==[[0,2,1,1]]


def test_quotas_committed_tokens_K_equals_L_and_seed_reproducible():
    def run_one(seed,steps):
        model=uniform_model(8)
        out,meta=sample(model,torch.tensor([[0,1,2],[0,1,0]]),torch.tensor([3,2]),8,steps,
            generator=torch.Generator().manual_seed(seed),chunk_size=3)
        assert len(model.states)==steps and meta=={'nfe':steps} and not torch.any(out==5)
        for i,state in enumerate(model.states):
            if i:
                old=model.states[i-1];assert torch.equal(state[old!=5],old[old!=5])
        return out,model
    a,m=run_one(1,3);b,_=run_one(1,3);assert torch.equal(a,b)
    assert [(s==5).sum(1).tolist() for s in m.states]==[[5,6],[3,4],[1,2]]
    run_one(2,5)
    with pytest.raises(ValueError,match='exceeds masked suffix'):
        run_one(1,6)
    model=uniform_model(6);model.train()
    with pytest.raises(ValueError,match='eval mode'):sample(model,torch.tensor([[0]]),torch.tensor([1]),6,2)


def test_backend_actual_NFE_on_CPU():
    from adaptive_text.backends import SFLMBackend
    from test_text_backend import CPUTorch
    denoiser=uniform_model(32)
    class Model:
        mask_index=5;training=False
        backbone=denoiser
        def forward(self,xt,sigma):return self.backbone(xt=xt,sigma=sigma)
    backend=SFLMBackend.__new__(SFLMBackend);backend.torch=CPUTorch();backend.model=Model()
    class Tokenizer:
        bos_token_id=0
        def __call__(self,text,**kw):return SimpleNamespace(input_ids=[2]*len(text))
        def decode(self,ids,**kw):return str(ids)
    backend.tokenizer=Tokenizer();backend.cfg=SimpleNamespace(sampler=SimpleNamespace(steps=0))
    backend.settings={'sampler':'confidence_categorical','separator':'\\n','length':32,'precision':'upstream'}
    check=probe(backend,[{'example_id':'a','question':'1+2'}],4,123)
    assert check['same_seed_reproduces'] and check['different_seed_changes_output']
    assert not denoiser._forward_pre_hooks


def tiny_config(cfg):
    result=deepcopy(cfg)
    result['generation']['sampler']='confidence_categorical'
    result['sampling'].update(protocol='stochastic',est=2,eval=2)
    result['stochastic_mdlm'].update(questions=8,smoke_questions=4,min_rollouts=1,rollout_multiple=1)
    result['allocation'].update(budgets=[32,48,64,80,128,256],bootstrap=20,est_sizes=[1,2])
    result['benchmark'].update(warmup=0,repeats=1)
    return result


def test_time_plan_fits_is_balanced_and_batch_is_fixed():
    cfg=load('configs/text_mdlm_stochastic.yaml')
    benchmark={'measurements':[{'K':k,'batch_size':64,'actual_nfe':k,'status':'ok','batch_seconds':k/4}
                                for k in cfg['generation']['budgets']]}
    plan=plan_time(cfg,benchmark)
    assert plan['est']==plan['eval'] and plan['est']%8==0 and plan['est']<=64
    assert plan['conservative_total_hours']<=52 and plan['batch_size']==64
    assert plan['est']<64
    benchmark['measurements'][0]['status']='oom'
    with pytest.raises(ValueError,match='fixed batch'):plan_time(cfg,benchmark)


def test_end_to_end_resume_reanalysis_and_raw_table(setup,monkeypatch):
    cfg,source,unused=setup;cfg=tiny_config(cfg);output=unused.parent/'stochastic'
    import adaptive_text.mdlm_stochastic_analysis as analysis
    monkeypatch.setattr(analysis,'render',lambda *a:None)
    state=run(cfg,source,output)
    assert state['complete'] and state['plan']['est']==2
    m=read_json(output/'oracle/collection.json')
    assert m['identity']['generation']['sampler']=='confidence_categorical'
    assert 'stochastic_confidence.py' in m['identity']['sources']
    assert len({j['seed'] for j in m['jobs']})==len(m['jobs'])
    assert all(set(p)=={'question','example_id'} for j in m['jobs'] for p in j['prompts'])
    with np.load(output/'oracle/utility_table.npz') as z:
        assert z['est'].shape==z['eval'].shape==(8,4,2)
        np.testing.assert_array_equal(z['ids'],m['example_ids'])
    r=read_json(output/'oracle/analysis.json')
    assert set(r['cohorts'])=={'legacy','new','combined'}
    for cohort in r['cohorts'].values():
        for grid in cohort['grids'].values():
            for row in grid['frontier']:
                assert row['mean_nfe']<=row['budget_cap']+1e-6
                assert row['independent']['mean_nfe']<=row['mean_nfe']+1e-6
    original=file_hash(output/'main_plan.json')
    from adaptive_text.backends import MockBackend
    monkeypatch.setattr(MockBackend,'generate',lambda *a:pytest.fail('resume loaded generator'))
    run(cfg,source,output,resume=True)
    assert file_hash(output/'main_plan.json')==original
    # Reanalysis dispatch works from saved shards, with no model.
    from adaptive_text.analysis import analyze
    analyze(cfg,output/'oracle')
    bad=deepcopy(cfg);bad['sampling']['seed']+=1
    with pytest.raises(ValueError,match='changed'):run(bad,source,output,resume=True)


def test_scoring_resume_and_incompatible_collection(setup,monkeypatch):
    cfg,source,unused=setup;cfg=tiny_config(cfg);output=unused.parent/'stochastic_partial'
    import adaptive_text.mdlm_stochastic_analysis as analysis
    monkeypatch.setattr(analysis,'render',lambda *a:None)
    run(cfg,source,output,stage='smoke')
    from adaptive_text.backends import MockBackend
    original=MockBackend.generate;calls=[0]
    def interrupted(self,*a):
        calls[0]+=1
        if calls[0]>2:raise RuntimeError('injected interruption')
        return original(self,*a)
    monkeypatch.setattr(MockBackend,'generate',interrupted)
    with pytest.raises(RuntimeError,match='interruption'):run(cfg,source,output,resume=True)
    shards=list((output/'oracle/samples').glob('*.jsonl'));assert shards
    old={f:file_hash(f) for f in shards}
    monkeypatch.setattr(MockBackend,'generate',original)
    run(cfg,source,output,resume=True)
    assert all(file_hash(f)==digest for f,digest in old.items())
    next((output/'oracle/scores').glob('*.jsonl')).unlink()
    monkeypatch.setattr(MockBackend,'generate',lambda *a:pytest.fail('scoring resume generated'))
    run(cfg,source,output,resume=True)


def test_config_and_pinned_preflight():
    assert load('configs/text_mdlm_stochastic.yaml',['generation.temperature=0.5'])['generation']['temperature']==.5
    with pytest.raises(ValueError,match='temperature'):
        load('configs/text_mdlm_stochastic.yaml',['generation.temperature=0'])
    with pytest.raises(ValueError,match='protocol'):
        load('configs/text_mdlm_stochastic.yaml',['sampling.protocol=deterministic'])


def test_general_oracle_nonmonotone_rewards_matched_comparator():
    from adaptive_text.mdlm_stochastic_analysis import compare
    from adaptive_text.allocation import optimize,evaluate
    y=np.array([[.9,.2,.3,.1],[.1,.8,.4,.2],[.2,.3,.9,.1],[.1,.2,.3,.8]])
    c=np.array([32.,64.,128.,256.]);w=np.full((20,4),.25)
    for cap in [32,48,64,80,128,256]:
        point,q,p,draws=compare(y,y,c,cap,w)
        ref,_=evaluate(optimize(y,c,cap),y,c)
        assert point['accuracy']==pytest.approx(ref['accuracy'])
        assert point['mean_nfe']<=cap+1e-6
        assert point['independent']['mean_nfe']<=point['mean_nfe']+1e-6
        assert point['accuracy_gain']>=-1e-7
        assert point['accuracy_gain']==pytest.approx(np.sum((q-p)*y,axis=1).mean())
        np.testing.assert_allclose(draws,point['accuracy_gain'],atol=1e-12)


def test_stochastic_source_does_not_require_current_greedy_decoder_hash(setup,monkeypatch):
    cfg,source,unused=setup
    from adaptive_text import mdlm_router_data
    original=mdlm_router_data.file_hash
    def changed(path):return 'changed-code' if Path(path).name=='backends.py' else original(path)
    monkeypatch.setattr(mdlm_router_data,'file_hash',changed)
    with pytest.raises(ValueError,match='Generation code differs'):mdlm_router_data.source_inputs(source)
    # Read-only cached-head mode can still validate saved IDs/labels/provenance.
    inputs=mdlm_router_data.source_inputs(source,check_generation=False)
    assert inputs['legacy'].shape==(4,4)


def test_three_action_oracle_has_no_K256_jobs_or_duplicate_grid(setup,monkeypatch):
    cfg,source,unused=setup;cfg=tiny_config(cfg)
    cfg['generation']['budgets']=[32,64,128]
    cfg['allocation']['budgets']=[32,48,64,80,128]
    output=unused.parent/'stochastic_k128'
    import adaptive_text.mdlm_stochastic_analysis as analysis
    monkeypatch.setattr(analysis,'render',lambda *a:None)
    run(cfg,source,output)
    for stage in ['smoke','oracle']:
        manifest=read_json(output/stage/'collection.json')
        assert {j['K'] for j in manifest['jobs']}=={32,64,128}
    assert {r['K'] for r in read_json(output/'benchmark/benchmark.json')['measurements']}=={32,64,128}
    with np.load(output/'oracle/utility_table.npz') as z:
        assert z['est'].shape==z['eval'].shape==(8,3,2)
    report=read_json(output/'oracle/analysis.json')
    assert '3-action independent' in report['comparison']
    for cohort in report['cohorts'].values():assert set(cohort['grids'])=={'k128'}
    assert read_json(output/'main_plan.json')['outputs']==8*3*2*2
