from copy import deepcopy

import numpy as np
import pytest
import torch

from adaptive_text.config import load
from adaptive_text.io import file_hash,read_json
from adaptive_text.stochastic_confidence import proposals
from adaptive_text.stochastic_mdlm_study import preparation,run
from adaptive_text.mdlm_temperature_analysis import analyze
from test_text_mdlm_router import setup
from test_text_stochastic_confidence import tiny_config


@pytest.mark.parametrize('temperature',[.3,.5,1.])
def test_temperature_distribution_and_original_confidence(temperature):
    p=torch.tensor([.2,.3,.5,.9])
    log=p.log().expand(30000,1,4).clone();original=log.clone()
    tokens,confidence=proposals(log,torch.ones((30000,1),dtype=torch.bool),3,
        temperature=temperature,chunk_size=511,generator=torch.Generator().manual_seed(611))
    expected=p[:3].double().pow(1/temperature);expected/=expected.sum()
    frequency=torch.bincount(tokens.flatten(),minlength=4).double()/len(tokens)
    torch.testing.assert_close(frequency[:3],expected,atol=.012,rtol=0)
    assert frequency[3]==0 and torch.equal(log,original)
    assert torch.equal(confidence,original.gather(2,tokens[:,:,None]).squeeze(2))


def test_positive_finite_temperature_and_T1_default():
    for invalid in [0,-.1,float('inf'),float('nan')]:
        with pytest.raises(ValueError,match='temperature'):load('configs/text_mdlm_temperature.yaml',[f'generation.temperature={invalid}'])
        with pytest.raises(ValueError,match='temperature'):
            proposals(torch.zeros((1,1,3)),torch.ones((1,1),dtype=torch.bool),2,temperature=invalid)
    log=torch.tensor([.4,.6,0.]).log().expand(100,1,3)
    kwargs={'masked':torch.ones((100,1),dtype=torch.bool),'mask_id':2}
    a,_=proposals(log,**kwargs,generator=torch.Generator().manual_seed(1))
    b,_=proposals(log,**kwargs,temperature=1.,generator=torch.Generator().manual_seed(1))
    assert torch.equal(a,b)


def test_requested_temperature_survives_source_preparation(setup):
    cfg,source,output=setup;cfg=tiny_config(cfg);cfg['generation']['temperature']=.3
    before=file_hash(source/'oracle/config.resolved.json')
    active,_,_=preparation(cfg,source,output)
    assert active['generation']['temperature']==.3
    assert active['generation']['separator']==read_json(source/'oracle/config.resolved.json')['generation']['separator']
    assert file_hash(source/'oracle/config.resolved.json')==before


def test_backend_forwards_proposal_temperature_with_exact_NFE(monkeypatch):
    from types import SimpleNamespace
    from adaptive_text.backends import SFLMBackend
    from test_text_backend import CPUTorch
    from test_text_confidence import uniform_model
    import adaptive_text.stochastic_confidence as sampler
    denoiser=uniform_model(32)
    class Model:
        mask_index=5;training=False;backbone=denoiser
        def forward(self,xt,sigma):return self.backbone(xt=xt,sigma=sigma)
    class Tokenizer:
        bos_token_id=0
        def __call__(self,text,**kw):return SimpleNamespace(input_ids=[2]*len(text))
        def decode(self,ids,**kw):return str(ids)
    b=SFLMBackend.__new__(SFLMBackend);b.torch=CPUTorch();b.model=Model();b.tokenizer=Tokenizer()
    b.cfg=SimpleNamespace(sampler=SimpleNamespace(steps=0))
    b.settings={'sampler':'confidence_categorical','separator':'\\n','length':32,'precision':'upstream','temperature':.3}
    original=sampler.sample;seen=[]
    def wrapped(*args,**kw):seen.append(kw['temperature']);return original(*args,**kw)
    monkeypatch.setattr(sampler,'sample',wrapped)
    records,timing=b.generate([{'question':'1+2','example_id':'a'}],4,8101)
    assert seen==[.3] and records[0]['actual_nfe']==timing['sampler_nfe']==4


def test_cpu_temperature_scan_controls_resume_and_comparison(setup,monkeypatch):
    cfg,source,unused=setup;cfg=tiny_config(cfg)
    cfg['generation']['budgets']=[32,64,128]
    cfg['allocation']['budgets']=[32,48,64,80,128]
    import adaptive_text.mdlm_stochastic_analysis as analysis
    monkeypatch.setattr(analysis,'render',lambda *a:None)
    control=unused.parent/'control';run(cfg,source,control)
    pilot=deepcopy(cfg);pilot['stochastic_mdlm'].update(questions=4,smoke_questions=2)
    output=unused.parent/'temperature';before=file_hash(control/'oracle/utility_table.npz')
    ready=analyze(pilot,output,source,control,check_only=True)
    assert ready['questions']==4 and ready['est']==2
    for temperature in [.3,.5]:
        c=deepcopy(pilot);c['generation']['temperature']=temperature
        run(c,source,output/f'T{temperature}')
        assert read_json(output/f'T{temperature}/oracle/config.resolved.json')['generation']['temperature']==temperature
    report=analyze(pilot,output,source,control)
    assert report['cohort']=='legacy-only' and set(report['methods'])=={'greedy','T1','T0.3','T0.5'}
    assert set(report['common_independent_actions'].values()).issubset(report['methods'])
    assert len(list((output/'plots').glob('*.png')))==2
    assert file_hash(control/'oracle/utility_table.npz')==before
    with np.load(output/'mean_utilities.npz') as z:
        with np.load(control/'oracle/utility_table.npz') as old:
            np.testing.assert_array_equal(z['T1_est'],old['est'][:4,:,:2].mean(2))
    for label in ['T1','T0.3','T0.5']:
        for point in report['methods'][label]['frontier']:
            assert point['independent']['mean_nfe']<=point['mean_nfe']+1e-6
    again=analyze(pilot,output,source,control)
    assert again['methods']==report['methods']
    bad=deepcopy(pilot);bad['generation']['batch_size']*=2
    with pytest.raises(ValueError,match='recipe differs'):analyze(bad,output.parent/'wrong_recipe',source,control,True)
    bad=deepcopy(pilot);bad['stochastic_mdlm']['questions']=5
    with pytest.raises(ValueError,match='legacy'):analyze(bad,output.parent/'wrong_cohort',source,control,True)
    with pytest.raises(ValueError,match='separate'):analyze(pilot,control,source,control,True)
