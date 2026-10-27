"""Real encoder recipes exercised with tiny CPU models and no downloads."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from adaptive_text.config import load
from adaptive_text.router.features import Encoder


def test_e5_prefix_masked_pooling_and_no_truncation(monkeypatch):
    observed=[]
    class Batch(dict):
        def to(self,device):return self
    class Tokenizer:
        def __call__(self,text,**kwargs):
            observed.append((text,kwargs))
            if isinstance(text,str):return SimpleNamespace(input_ids=list(range(513 if 'long' in text else 4)))
            return Batch(input_ids=torch.tensor([[1,2,9],[3,4,5]]),attention_mask=torch.tensor([[1,1,0],[1,1,1]]))
    class Model(torch.nn.Module):
        def forward(self,input_ids,attention_mask):
            return SimpleNamespace(last_hidden_state=torch.stack([input_ids.float(),torch.ones_like(input_ids).float()],-1))
    tok=Tokenizer()
    tokenizer=SimpleNamespace(from_pretrained=lambda *a,**kw:tok)
    model=SimpleNamespace(from_pretrained=lambda *a,**kw:Model())
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoTokenizer=tokenizer,AutoModel=model))
    cfg=load(overrides=['router.device=cpu'])
    encoder=Encoder(cfg,'e5')
    result=encoder.encode([{'example_id':'a','question':'first'},{'example_id':'b','question':'second'}])
    expected=np.array([[1.5,1],[4.,1]])
    expected/=np.linalg.norm(expected,axis=1,keepdims=True)
    assert np.allclose(result,expected)
    assert observed[0][0]=='query: first'
    assert observed[-1][1]['truncation'] is False
    with pytest.raises(ValueError,match='no silent truncation'):
        encoder.encode([{'example_id':'c','question':'long'}])


def test_dlm_uses_one_forward_masked_solution_and_question_pool(monkeypatch):
    from adaptive_text import backends
    seen=[]
    class Tokenizer:
        bos_token_id=1
        def __call__(self,text,**kwargs):
            return SimpleNamespace(input_ids=[2,3] if text=='hello' else [4])
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__();self.output_layer=SimpleNamespace(linear=torch.nn.Linear(2,5,bias=False))
        def forward(self,xt):
            seen.append(xt.clone())
            hidden=torch.stack([xt.float(),torch.ones_like(xt).float()],-1)
            return self.output_layer.linear(hidden)
    class Model:
        mask_index=9
        def __init__(self):self.backbone=Backbone()
        def forward(self,xt,sigma):
            assert not sigma.any()
            return self.backbone(xt)
    class Backend:
        def __init__(self,*args):
            self.cfg=SimpleNamespace(algo=SimpleNamespace(time_conditioning=False))
            self.metadata={'checkpoint_sha256':'fixture','upstream':{'commit':'fixture'}}
            self.tokenizer=Tokenizer();self.model=Model()
    monkeypatch.setattr(backends,'SFLMBackend',Backend)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    for name in ['full','tensor','zeros']:
        original=getattr(torch,name)
        def cpu(*args,_original=original,**kwargs):
            kwargs.pop('device',None);return _original(*args,**kwargs)
        monkeypatch.setattr(torch,name,cpu)
    cfg=load(overrides=['generation.length=8','backend.sdpa_backend=math'])
    encoder=Encoder(cfg,'dlm')
    result=encoder.encode([{'example_id':'q','question':'hello'}])
    assert len(seen)==1 and seen[0].tolist()==[[1,2,3,4,9,9,9,9]]
    expected=np.array([[2.5,1.]])
    expected/=np.linalg.norm(expected,axis=1,keepdims=True)
    assert np.allclose(result,expected)
    assert not encoder.backend.model.backbone._forward_pre_hooks
    assert not encoder.backend.model.backbone.output_layer.linear._forward_pre_hooks
