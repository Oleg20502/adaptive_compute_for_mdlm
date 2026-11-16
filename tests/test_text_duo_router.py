from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_text.config import load
from adaptive_text.data import canonical
from adaptive_text.deterministic_analysis import atomic_npz
from adaptive_text.duo_router_features import first_forward
from adaptive_text.duo_router_study import configuration, run
from adaptive_text.io import atomic_json, file_hash, read_json


def test_first_forward_time_prefix_noise_and_single_call(monkeypatch):
    import torch
    from torch import nn
    monkeypatch.setitem(sys.modules,'samplers',SimpleNamespace(AncestralContext=lambda **kw:SimpleNamespace(**kw)))
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__();self.embedding=nn.Embedding(32,8)
            self.output_layer=nn.Module();self.output_layer.linear=nn.Linear(8,32)
        def forward(self,xt,sigma):
            h=self.embedding(xt)+sigma[:,None,:]
            return self.output_layer.linear(h).log_softmax(-1)
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.backbone=Backbone();self.sampler=SimpleNamespace(init_state=self.init)
        def init(self,model,n,num_steps,prefix_tokens,prefix_lengths):
            xt=torch.randint(0,32,(n,16))
            for i,l in enumerate(prefix_lengths):xt[i,:l]=prefix_tokens[i,:l]
            return SimpleNamespace(xt=xt,timesteps=torch.linspace(1,1e-5,num_steps+1),ones=torch.ones(n,1),nfe=0)
        def noise(self,t):return None,1-.999*t
        def _sigma_from_alphat(self,a):return -torch.log(a)
        def forward(self,xt,sigma,context):
            assert context.temperature==.1
            return self.backbone(xt,sigma)
    tokenizer=lambda q,add_special_tokens:SimpleNamespace(input_ids=[3,4] if q else [])
    class Tokenizer:
        bos_token_id=1
        def __call__(self,q,add_special_tokens=False):return tokenizer(q,add_special_tokens)
    b=SimpleNamespace(model=Model().eval(),tokenizer=Tokenizer(),settings=dict(separator='\n',length=16,precision='upstream',temperature=.1),sdpa_backend='auto')
    prompts=[dict(question='question',example_id='q')]
    x,c=first_forward(b,prompts,123)
    y,d=first_forward(b,prompts,123)
    np.testing.assert_array_equal(x,y)
    assert c['forwards']==1 and c['t']==1 and c['state'].nfe==0
    assert c['state'].xt[0,:5].tolist()==[1,3,4,3,4]
    torch.testing.assert_close(c['sigma'],torch.tensor([[-np.log(.001)]],dtype=torch.float32),rtol=1e-4,atol=1e-4)
    _,e=first_forward(b,prompts,456)
    assert not torch.equal(c['state'].xt[:,5:],e['state'].xt[:,5:])
    with pytest.raises(ValueError,match='gold-free'):
        first_forward(b,[dict(**prompts[0],gold_answer='x')],123)


@pytest.fixture
def fixture(tmp_path):
    root=tmp_path/'dataset'
    rows=canonical([dict(question=f'Compute {i} + 7.',answer=str(i+7)) for i in range(14)],'fixture')
    snap=dict(parts=dict(train=rows[:8],calibration=rows[8:10],dev=rows[10:]),
        cohorts=dict(legacy=[q['example_id'] for q in rows[10:12]],new=[q['example_id'] for q in rows[12:]]),sources={})
    cfg=load(overrides=['generation.budgets=[8,16,32,64]','generation.temperature=0.1'])
    atomic_json(root/'frozen_data.json',snap);atomic_json(root/'config.resolved.json',cfg)
    atomic_json(root/'source_backend.json',dict(kind='mock'))
    rng=np.random.default_rng(42)
    atomic_npz(root/'train.npz',ids=np.asarray([q['example_id'] for q in rows[:8]]),costs=np.array([8,16,32,64]),
        rewards=(rng.random((8,4,128))<np.array([.1,.2,.3,.4])[None,:,None]).astype(np.int8))
    atomic_npz(root/'dev.npz',ids=np.asarray([q['example_id'] for q in rows[10:]]),costs=np.array([8,16,32,64]),
        is_legacy=np.array([1,1,0,0],bool),est=(rng.random((4,4,256))<.3).astype(np.int8),eval=(rng.random((4,4,128))<.3).astype(np.int8))
    atomic_json(root/'study.json',dict(complete=True,artifacts={n:file_hash(root/n) for n in ['train.npz','dev.npz','frozen_data.json']}))
    (root/'.writer.lock').touch()
    s=configuration('configs/text_duo_t01_router.yaml')
    s.update(dataset_root=str(root),device='cpu',devices=['0','1'],feature_draws=2,feature_batch_size=3,
        seeds=[1],checkpoints=[1,2],linear_decays=[.1],mlp_hidden=[4],mlp_dropout=[.1],mlp_decays=[.1],
        ridge_lambdas=[.01],bootstrap=12,budget_step=4)
    return root,s


def test_three_grids_end_to_end_and_resume(fixture,tmp_path):
    root,s=fixture;output=tmp_path/'router';before={p:file_hash(p) for p in root.iterdir() if p.is_file()}
    plan=run(s,output,check_only=True)
    assert plan['new_answer_generations']==0 and plan['incremental_decode_feature_nfe']==0
    assert not (output/'features.npz').exists()
    assert run(s,output,resume=True)['complete']
    hashes={p:file_hash(p) for p in (output/'feature_shards').glob('*.npz')}
    # An interrupted atomic feature write and a missing head checkpoint.
    shard=next(iter(hashes));shard.with_suffix('.json').unlink();shard.unlink()
    checkpoint=next((output/'k8_16_32'/'heads').glob('*/seed_1/epoch_2/model.json'));checkpoint.unlink()
    assert run(s,output,resume=True)['complete']
    assert all(file_hash(p)==h for p,h in hashes.items())
    assert all(file_hash(p)==h for p,h in before.items())
    for grid,ks in s['grids'].items():
        selection=read_json(output/grid/'selection.json');r=read_json(output/grid/'analysis.json')
        assert r['K']==ks and r['incremental_feature_nfe']==0
        assert selection['choices']['selected']['legacy_gain_pp']==max(v['legacy_gain_pp'] for v in selection['candidates'])
        export=read_json(output/grid/'selected_routers.json')
        assert export['incremental_feature_nfe']==0
        for cohort in r['cohorts'].values():
            for row in cohort['routers'].values():
                for p in row['frontier']:
                    assert min(ks)-1e-6<=p['mean_nfe']<=max(ks)+1e-6
    for req in (output/'feature_workers').glob('*/request.json'):
        assert all(set(q)=={'question','example_id'} for j in read_json(req)['jobs'] for q in j['prompts'])
    with pytest.raises(ValueError,match='Frozen MDLM preparation changed'):
        run({**s,'feature_seed':99},output,resume=True)


def test_reject_invalid_configuration(tmp_path):
    import yaml
    s=configuration('configs/text_duo_t01_router.yaml')
    for key,value in [('feature_draws',0),('devices',['0','0']),('primary_budgets',[48]),('mlp_dropout',[1.]),('oops',1)]:
        changed=deepcopy(s);changed[key]=value;p=tmp_path/'s.yaml';p.write_text(yaml.safe_dump(changed))
        with pytest.raises(ValueError):configuration(p)
