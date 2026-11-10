from pathlib import Path
import numpy as np
import pytest
import torch

from adaptive_text.io import atomic_json,file_hash,read_json
from adaptive_text.deterministic_analysis import atomic_npz
from adaptive_text.greedy_router_data import load_data
from adaptive_text.stochastic_router_study import run,configuration
from adaptive_text.stochastic_router_heads import objective,scores,ridge_path_general
from test_text_stochastic_router import setup as stochastic_setup


def test_materialized_json_keeps_scientific_notation_numeric(tmp_path):
    s=configuration('configs/text_mdlm_greedy_router.yaml')
    path=tmp_path/'k128.json';atomic_json(path,s)
    result=configuration(path)
    assert result==s
    assert type(result['ridge_lambdas'][1]) is float


@pytest.fixture
def setup(tmp_path):
    s,out=stochastic_setup.__wrapped__(tmp_path)
    cache=Path(s['feature_root']);root=tmp_path/'greedy'
    snap=read_json(cache/'frozen_data.json');atomic_json(root/'frozen_data.json',snap)
    cfg=read_json(cache/'feature_request.json')['cfg'];cfg['generation']['sampler']='confidence_argmax'
    atomic_json(cache/'feature_request.json',{'cfg':cfg});atomic_json(root/'oracle/config.resolved.json',cfg)
    atomic_json(root/'oracle/backend.json',{'checkpoint_sha256':'fake'})
    costs=np.array([32,64,128,256]);rng=np.random.default_rng(91)
    train=rng.integers(0,2,(8,4),dtype=np.int8);dev=rng.integers(0,2,(4,4),dtype=np.int8)
    atomic_npz(cache/'train_labels/labels.npz',rewards=train,ids=np.array([r['example_id'] for r in snap['parts']['train']]),costs=costs)
    atomic_json(cache/'train_labels/labels.json',{'protocol':'deterministic','sha256':file_hash(cache/'train_labels/labels.npz')})
    atomic_npz(cache/'legacy_labels.npz',rewards=dev[:2],ids=np.array(snap['cohorts']['legacy']),costs=costs)
    atomic_npz(root/'oracle/utility_table.npz',rewards=dev,ids=np.array(snap['cohorts']['legacy']+snap['cohorts']['new']),
        costs=costs,is_legacy=np.array([True,True,False,False]))
    atomic_json(root/'oracle/utility_table.json',{'sha256':file_hash(root/'oracle/utility_table.npz')})
    atomic_json(root/'study.json',{'complete':True})
    ready=read_json(cache/'data_ready.json')
    for name in ['legacy_labels.npz','train_labels/labels.npz','train_labels/labels.json']:
        ready['artifacts'][name]=file_hash(cache/name)
    atomic_json(cache/'data_ready.json',ready);(root/'.writer.lock').touch()
    s.update(protocol='greedy',grid='k128',dataset_root=str(root))
    return s,out


def test_four_action_losses_and_ridge_objective():
    y=torch.tensor([[0.,1.,0.,1.],[1.,0.,1.,0.]])
    logits=torch.tensor([[.2,-.1,.3],[.4,.1,-.2]],requires_grad=True)
    pred=scores(logits,dict(loss='direct_all_pairs'))
    ij=torch.triu_indices(4,4,offset=1)
    expected=((pred[:,ij[1]]-pred[:,ij[0]])-(y[:,ij[1]]-y[:,ij[0]])).square().mean()
    assert torch.allclose(objective(logits,y,dict(loss='direct_all_pairs')),expected)
    expected.backward();assert torch.isfinite(logits.grad).all()
    rng=np.random.default_rng(4);x=rng.normal(size=(24,5));target=rng.normal(size=(24,3));lam=.2
    for r in ridge_path_general(x,target,[lam]):
        a=np.eye(3) if r['family']=='adjacent' else np.array([[float(lo<=j<hi) for j in range(3)] for lo in range(4) for hi in range(lo+1,4)])
        residual=(x@r['coef']+r['intercept']-target)
        grad=2*x.T@residual@(a.T@a/len(a))/len(x)+2*lam*r['coef']
        assert np.max(np.abs(grad))<1e-10
        assert np.max(np.abs(residual.mean(0)))<1e-10


@pytest.mark.parametrize('grid',['k128','k256'])
def test_greedy_full_sweep_no_new_selection_leak_and_resume(setup,monkeypatch,grid):
    import adaptive_text.stochastic_router_study as study
    import adaptive_text.stochastic_router_analysis as analysis
    s,out=setup;s['grid']=grid
    monkeypatch.setattr(analysis,'render',lambda *a:None)
    original=study.load_data
    def guarded(settings,**kw):
        if kw.get('evaluation'):assert (out/'selection.json').exists()
        return original(settings,**kw)
    monkeypatch.setattr(study,'load_data',guarded)
    before={p:file_hash(p) for root in [Path(s['dataset_root']),Path(s['feature_root'])] for p in root.rglob('*') if p.is_file()}
    data=load_data(s);assert data['test'] is None and data['est'] is None
    assert data['train'].shape==(8,3 if grid=='k128' else 4)
    assert data['baseline_legacy'].shape==(2,4)
    assert run(s,out)['complete']
    report=read_json(out/'analysis.json');assert report['protocol']=='greedy-confidence-expanded-router'
    assert report['K']==([32,64,128] if grid=='k128' else [32,64,128,256])
    assert all(pair['eval_noise_mse']==0 for di in report['cohorts']['new']['diagnostics'].values() for member in di for pair in member['pairs'])
    saved=file_hash(out/'selection.json');assert run(s,out,resume=True)['complete']
    assert file_hash(out/'selection.json')==saved
    assert all(file_hash(p)==h for p,h in before.items())
