from copy import deepcopy
import itertools
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_text.duo_router_features import first_forward
from adaptive_text.duo_routed_runtime import continue_group,decode,smoke
from adaptive_text.duo_routed_study import configuration,optimal_counts,run
from adaptive_text.io import atomic_json,file_hash,fingerprint,read_json


@pytest.fixture
def backend(monkeypatch):
    import torch
    from torch import nn
    monkeypatch.setitem(sys.modules,'samplers',SimpleNamespace(AncestralContext=lambda **kw:SimpleNamespace(**kw)))
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__();self.embedding=nn.Embedding(32,8)
            self.output_layer=nn.Module();self.output_layer.linear=nn.Linear(8,32)
        def forward(self,xt,sigma):return self.output_layer.linear(self.embedding(xt)+sigma[:,None,:]).log_softmax(-1)
    class Sampler:
        def init_state(self,model,n,num_steps,prefix_tokens,prefix_lengths):
            xt=torch.randint(0,32,(n,16))
            for i,l in enumerate(prefix_lengths):xt[i,:l]=prefix_tokens[i,:l]
            return SimpleNamespace(xt=xt,timesteps=torch.linspace(1,1e-5,num_steps+1),ones=torch.ones(n,1),
                prefix_tokens=prefix_tokens,prefix_lengths=prefix_lengths,start_idx=int(prefix_lengths.min()),nfe=0,step_idx=0,done=False)
        def step(self,model,state):
            t=state.timesteps[state.step_idx]*state.ones
            _,alpha=model.noise(t)
            p=model.forward(xt=state.xt,sigma=model._sigma_from_alphat(alpha),context=SimpleNamespace(temperature=.1))
            # Stochastic update deliberately consumes RNG only after the forward.
            tokens=torch.multinomial(p.exp().reshape(-1,32),1).reshape(state.xt.shape)
            state.xt[:]=tokens
            for i,l in enumerate(state.prefix_lengths):state.xt[i,:l]=state.prefix_tokens[i,:l]
            state.nfe+=1;state.step_idx+=1;state.done=state.step_idx==len(state.timesteps)-1
            return state
    class Model(nn.Module):
        def __init__(self):super().__init__();self.backbone=Backbone();self.sampler=Sampler()
        def noise(self,t):return None,1-.999*t
        def _sigma_from_alphat(self,a):return -torch.log(a)
        def forward(self,xt,sigma,context):return self.backbone(xt,sigma)
    class Tokenizer:
        bos_token_id=1;mask_token_id=None
        def __call__(self,q,add_special_tokens=False):return SimpleNamespace(input_ids=[3,4] if q else [])
        def decode(self,ids,skip_special_tokens=True):return ' '.join(map(str,ids))
    return SimpleNamespace(model=Model().eval(),tokenizer=Tokenizer(),settings=dict(separator='\n',length=16,precision='upstream',temperature=.1),sdpa_backend='auto')


def test_cached_continuation_matches_uncached(backend,tmp_path):
    import torch
    prompts=[dict(question='question',example_id=str(i)) for i in range(4)]
    x,cache=first_forward(backend,prompts,123)
    original=cache['state'].xt.clone()
    for k in [8,16,32,64]:
        a,n=continue_group(backend,cache,[0,2],k,456,True)
        b,m=continue_group(backend,cache,[0,2],k,456,False)
        assert n==k-1 and m==k
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    torch.testing.assert_close(cache['state'].xt,original,rtol=0,atol=0)
    smoke(backend,prompts,tmp_path/'smoke.json')
    assert read_json(tmp_path/'smoke.json')['complete']


def test_mixed_budgets_count_every_forward_and_independent(backend):
    prompts=[dict(question='question',example_id=str(i)) for i in range(4)]
    class Head:
        bundle=dict(costs=[8,16,32,64],policies={'24':dict(low_price=0.,high_price=0.,expensive_fraction=1.)})
        def predict(self,x):return np.eye(4)
    job=dict(seed=123,pool='routed',K=24,stream='g_B24')
    rows,timing=decode(backend,Head(),prompts,job)
    assert [r['actual_nfe'] for r in rows]==[8,16,32,64]
    assert timing['weighted_backbone_nfe']==120
    repeated,_=decode(backend,Head(),prompts,job)
    assert rows==repeated
    independent,_=decode(backend,Head(),prompts,dict(**{**job,'pool':'independent'},assigned_k=[8,16,32,64]))
    assert rows==independent


def test_integer_optimum_against_exhaustive():
    costs=np.array([8,16,32,64]);means=np.array([.4,.1,.5,.6]);n=4
    choices=[np.asarray(c) for c in itertools.product(range(n+1),repeat=4) if sum(c)==n]
    for total in sorted(set(int(c@costs) for c in choices))[::3]:
        c=optimal_counts(means,costs,n,total)
        expected=max(v@means for v in choices if v@costs==total)
        assert c.sum()==n and c@costs==total
        assert c@means==pytest.approx(expected)


def test_actual_pipeline_resume_and_gold_free_requests(tmp_path):
    # Reuse the tiny protected synthetic dataset/sweep fixture, not real outputs.
    from test_text_duo_router import fixture as base_fixture
    from adaptive_text.duo_router_study import run as train
    from adaptive_text import scoring
    dataset,s=base_fixture.__wrapped__(tmp_path)
    source=tmp_path/'source_router';train(s,source)
    base=dict(kind='mock',source=file_hash(scoring.__file__))
    atomic_json(dataset/'train_collection/scoring.json',dict(**base,scorer_id=fingerprint(base),gold_hash='source'))
    cfg=configuration('configs/text_duo_t01_routed_eval.yaml')
    cfg.update(source_root=str(source),dataset_root=str(dataset),devices=['0','1'],budgets=[20,24],rollouts=3,
               neural_seed=1,batch_size=3,scoring_workers=2,bootstrap=12)
    before={p:file_hash(p) for p in dataset.rglob('*') if p.is_file()}
    output=tmp_path/'eval'
    assert run(cfg,output,check_only=True)['outputs']==144
    assert not (output/'routed').exists()
    assert run(cfg,output,resume=True)['complete']
    for method in ['routed','independent']:
        d=output/method;samples=sorted((d/'samples').glob('*.jsonl'));hashes={p:file_hash(p) for p in samples}
        samples[-1].unlink();(d/'scores'/samples[0].name).unlink()
        assert run(cfg,output,resume=True)['complete']
        assert all(file_hash(p)==v for p,v in hashes.items())
    assert all(file_hash(p)==v for p,v in before.items())
    with np.load(output/'routed/results.npz') as a,np.load(output/'independent/results.npz') as b:
        # Exact matching is checked separately on legacy/new and on combined.
        for mask in [np.array([1,1,0,0],bool),np.array([0,0,1,1],bool),np.ones(4,bool)]:
            np.testing.assert_array_equal(a['nfe'][:,mask].sum((1,2)),b['nfe'][:,mask].sum((1,2)))
    for p in output.glob('*/generators/rank*/request.json'):
        request=read_json(p)
        assert set(request['cfg'])=={'backend','generation'}
        assert all(set(q)=={'question','example_id'} for j in request['jobs'] for q in j['prompts'])
    original=read_json(output/'analysis.json');(output/'analysis.json').unlink()
    assert run(cfg,output,analyze_only=True)==original
    with pytest.raises(ValueError,match='Frozen MDLM preparation changed'):
        run({**cfg,'rollouts':4},output,resume=True)


def test_invalid_configuration(tmp_path):
    import yaml
    s=configuration('configs/text_duo_t01_routed_eval.yaml')
    for key,value in [('rollouts',0),('devices',['0','0']),('budgets',[48]),('neural_seed',True),('unknown',1)]:
        c=deepcopy(s);c[key]=value;p=tmp_path/'cfg.yaml';p.write_text(yaml.safe_dump(c))
        with pytest.raises(ValueError):configuration(p)
