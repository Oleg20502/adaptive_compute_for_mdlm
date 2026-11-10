from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from adaptive_text.config import load
from adaptive_text.data import canonical
from adaptive_text.deterministic_analysis import atomic_npz
from adaptive_text.io import atomic_json,file_hash,read_json
from adaptive_text.stochastic_router_study import configuration,run
from adaptive_text.stochastic_router_data import load_data
from adaptive_text.stochastic_router_heads import variants,objective,scores


@pytest.fixture
def setup(tmp_path):
    rows=canonical([dict(question=f'Compute {i}+2.',answer=str(i+2)) for i in range(14)],'fixture')
    snapshot=dict(parts=dict(train=rows[:8],calibration=rows[8:10],dev=rows[10:]),
        cohorts=dict(legacy=[r['example_id'] for r in rows[10:12]],new=[r['example_id'] for r in rows[12:]]),sources={})
    dataset=tmp_path/'data';cache=tmp_path/'features';source=tmp_path/'source'
    cfg=load();cfg['generation'].update(sampler='confidence_categorical',temperature=1.)
    atomic_json(source/'oracle/config.resolved.json',cfg)
    atomic_json(dataset/'frozen_data.json',snapshot);atomic_json(cache/'frozen_data.json',snapshot)
    atomic_json(dataset/'source_backend.json',{'checkpoint_sha256':'fake'})
    atomic_json(dataset/'identity.json',{'settings':{'source_root':str(source)}})
    rng=np.random.default_rng(43)
    train=rng.integers(0,2,(8,3,64),dtype=np.int8)
    atomic_npz(dataset/'train.npz',rewards=train,ids=np.array([r['example_id'] for r in rows[:8]]),costs=np.array([32,64,128]))
    atomic_npz(dataset/'dev.npz',est=rng.integers(0,2,(4,3,64)),eval=rng.integers(0,2,(4,3,128)),
        ids=np.array([r['example_id'] for r in rows[10:]]),costs=np.array([32,64,128]),is_legacy=np.array([1,1,0,0],bool))
    atomic_json(dataset/'study.json',dict(complete=True,artifacts={n:file_hash(dataset/n) for n in ['train.npz','dev.npz','frozen_data.json']}))
    groups=dict(train=rows[:8],calibration=rows[8:10],legacy=rows[10:12],new=rows[12:])
    arrays={}
    for key,qs in groups.items():
        arrays[key]=rng.normal(size=(len(qs),5)).astype(np.float32)
        arrays[key+'_ids']=np.array([q['example_id'] for q in qs])
    atomic_npz(cache/'features/dlm/features.npz',**arrays)
    atomic_json(cache/'features/dlm/metadata.json',{'encoder':{'checkpoint':'fake','pooling':'question-only-final-hidden-l2'}})
    atomic_json(cache/'feature_request.json',{'cfg':cfg})
    atomic_json(cache/'data_ready.json',dict(kind='dlm',extra_dlm_nfe=1,artifacts={n:file_hash(cache/n) for n in
        ['frozen_data.json','features/dlm/features.npz','features/dlm/metadata.json']}))
    (dataset/'.writer.lock').touch();(cache/'.writer.lock').touch()
    s=configuration('configs/text_mdlm_stochastic_router.yaml')
    s.update(dataset_root=str(dataset),feature_root=str(cache),device='cpu',devices=['0'],seeds=[7101],
        checkpoints=[1,2],linear_decays=[.01],mlp_hidden=[16],mlp_dropout=[.2],mlp_decays=[.01],
        ridge_lambdas=[.01],budgets=[48,64,80],bootstrap=20)
    return s,tmp_path/'study'


def test_default_sweep_and_direct_loss():
    s=configuration('configs/text_mdlm_stochastic_router.yaml')
    vv=variants(s)
    assert len(vv)==120 and len({v['group'] for v in vv})==120
    y=torch.tensor([[.2,.4,.8],[.5,.1,.7]])
    logits=torch.tensor([[.1,-.3],[.2,.5]],requires_grad=True)
    error=logits-torch.diff(y,dim=1)
    assert torch.allclose(objective(logits,y,dict(loss='direct_adjacent')),(error**2).mean())
    expected=torch.cat([error,error.sum(1,keepdim=True)],1).square().mean()
    assert torch.allclose(objective(logits,y,dict(loss='direct_all_pairs')),expected)
    p=scores(logits,dict(loss='direct_adjacent'))
    assert torch.equal(p[:,2]-p[:,0],logits.sum(1))
    expected.backward();assert torch.isfinite(logits.grad).all()
    z=torch.zeros((2,3),requires_grad=True)
    assert torch.equal(objective(z,y,dict(loss='bce',alpha=0)),F.binary_cross_entropy_with_logits(z,y))


def test_features_standardization_no_eval_and_hash_guard(setup):
    s,out=setup;data=load_data(s)
    assert data['test'] is None and data['est'] is None
    assert np.max(np.abs(data['arrays']['train'].mean(0)))<1e-6
    assert np.allclose(data['arrays']['train'].std(0),1,atol=1e-6)
    with (Path(s['dataset_root'])/'train.npz').open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='Corrupt source'):load_data(s)


def test_sweep_freezes_selection_before_eval_and_resumes(setup,monkeypatch):
    import adaptive_text.stochastic_router_study as module
    import adaptive_text.stochastic_router_analysis as analysis
    monkeypatch.setattr(analysis,'render',lambda *a:None)
    s,out=setup;original=module.load_data
    def guarded(settings,**kw):
        if kw.get('evaluation'):assert (out/'selection.json').exists()
        return original(settings,**kw)
    monkeypatch.setattr(module,'load_data',guarded)
    before={p:file_hash(p) for root in [Path(s['dataset_root']),Path(s['feature_root'])] for p in root.rglob('*') if p.is_file()}
    assert run(s,out)['complete']
    report=read_json(out/'analysis.json')
    assert report['cohorts']['new']['questions']==2
    assert set(report['aliases'])=={'linear_utility','linear_direct','mlp_utility','mlp_direct','ridge_direct','selected'}
    for row in report['cohorts']['new']['models'].values():
        for p in row['frontier']:
            assert 33<=p['mean_nfe']<=129
            assert np.isfinite(p['gain_pp'])
    saved=file_hash(out/'selection.json')
    assert run(s,out,resume=True)['complete']
    assert file_hash(out/'selection.json')==saved
    assert all(file_hash(p)==h for p,h in before.items())
    with pytest.raises(ValueError,match='Frozen MDLM preparation changed'):
        run({**s,'learning_rate':.01},out,resume=True)
