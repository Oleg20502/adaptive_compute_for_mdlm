from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from adaptive_text.config import load
from adaptive_text.data import canonical
from adaptive_text.io import atomic_json, file_hash, read_json
from adaptive_text.mdlm_study import run as oracle_run
from adaptive_text.mdlm_router_study import run
from adaptive_text.mdlm_router_heads import variants, select
from adaptive_text.router.models import training_loss, gain_loss


@pytest.fixture
def setup(tmp_path,monkeypatch):
    import adaptive_text.deterministic_plots as oracle_plots
    monkeypatch.setattr(oracle_plots,'plot_report',lambda *a:None)
    rows=canonical([{'question':f'Compute {i+1} + 2.','answer':str(i+3)} for i in range(14)],'fixture')
    parts={'train':rows[:4],'calibration':rows[4:6],'dev':rows[6:10]}
    for root,name,value in [(tmp_path/'factorial','questions.json',parts),
                            (tmp_path/'expanded','cohorts.json',{'legacy':rows[6:10],'new':rows[10:]})]:
        atomic_json(root/name,value)
        atomic_json(root/'preparation.json',{'artifacts':{name:file_hash(root/name)}})
        (root/'test.jsonl').write_text('OFFICIAL TEST MUST NOT BE READ')
    cfg=load(overrides=['generation.sampler=confidence_argmax','generation.budgets=[32,64,128,256]',
        'generation.batch_size=2','sampling.protocol=deterministic','sampling.est=0','sampling.eval=0',
        'allocation.bootstrap=20','pipeline.parallel_scoring=false','router.device=cpu',
        'router.seeds=[7101]','router.questions=4','router.rollouts=1','router.train_sizes=[4]',
        'router.sample_sizes=[1]','router.bootstrap=20','router.budgets=[48,64,80]',
        'mdlm_router.train_questions=4','mdlm_router.checkpoints=[1,2]',
        'mdlm_router.linear_bce_decays=[0.01]','mdlm_router.mlp_hidden_sizes=[4]',
        'mdlm_router.mlp_dropouts=[0.1]'])
    cfg['mdlm'].update(source_root=str(tmp_path/'factorial'),dev_root=str(tmp_path/'expanded'),
                       smoke_questions=2,screen_questions=4,oracle_questions=8)
    source=tmp_path/'oracle_source';oracle_run(cfg,source,'oracle')
    return cfg,source,tmp_path/'router'


def test_losses_and_default_sweep_size():
    defaults=load('configs/text_mdlm_router.yaml')
    assert len(variants(defaults['mdlm_router']))==13
    assert 2*len(variants(defaults['mdlm_router']))*len(defaults['router']['seeds'])==78
    z=torch.tensor([[.2,-.4,.7],[.1,.3,-.2]],requires_grad=True)
    y=torch.tensor([[0.,1.,1.],[1.,0.,1.]])
    bce=F.binary_cross_entropy_with_logits(z,y)
    assert torch.equal(training_loss(z,y,1,{'alpha':0.}),bce)
    mse=((torch.sigmoid(z)-y)**2).mean()
    actual=training_loss(z,y,1,{'alpha':0.,'bce_weight':0.,'utility_mse_weight':1.})
    assert torch.equal(actual,mse)
    mixed=training_loss(z,y,1,{'alpha':1.,'bce_weight':1.})
    assert torch.allclose(mixed,bce+gain_loss(torch.sigmoid(z),y))
    actual.backward();assert torch.isfinite(z.grad).all()


def test_complete_two_grid_study_source_immutable_selection_and_graphs(setup,monkeypatch):
    cfg,source,output=setup
    before={p:file_hash(p) for p in source.rglob('*') if p.is_file()}
    from adaptive_text import mdlm_router_eval
    original=mdlm_router_eval.load_evaluation
    def guarded(data):
        assert (output/'selection.json').exists()
        return original(data)
    monkeypatch.setattr(mdlm_router_eval,'load_evaluation',guarded)
    run(cfg,source,output)
    state=read_json(output/'study.json');assert state['complete'] and state['train_questions']==4
    assert all(file_hash(p)==digest for p,digest in before.items())
    with np.load(output/'train_labels/labels.npz') as labels:
        assert labels['rewards'].shape==(4,4)
    index=read_json(output/'model_index.json');assert len(index)==16
    for row in index:
        target=output/'heads'/row['grid']/row['variant']['group']/f"seed_{row['seed']}"/'epoch_2'
        desc=read_json(target/'model.json')
        assert desc['outputs']==(3 if row['grid']=='k128' else 4)
        with np.load(target/'predictions.npz') as p:assert set(p.files)=={'train','legacy','calibration'}
    assert len(list((output/'plots').glob('*.png')))==8
    report=read_json(output/'analysis.json')
    assert set(report['cohorts'])=={'legacy','new','combined'}
    assert len(report['cohorts']['new']['contrasts'])==3
    package=read_json(output/'selected_routers.json')
    assert package['grids']['k128']['K']==[32,64,128]
    assert package['grids']['k256']['K']==[32,64,128,256]
    assert package['grids']['k256']['default_seed']==7101
    bootstrap=np.load(output/'bootstrap_new.npz')
    assert bootstrap['counts'].shape==(20,4) and np.all(bootstrap['counts'].sum(1)==4)


def test_completed_resume_and_new_sweep_reuse_no_generation_or_encoder(setup,monkeypatch):
    cfg,source,output=setup
    cfg['mdlm_router']['other_losses']=[]
    import adaptive_text.mdlm_router_plots as plots
    monkeypatch.setattr(plots,'plot',lambda *a:None)
    run(cfg,source,output)
    from adaptive_text.backends import MockBackend
    from adaptive_text.router import features
    monkeypatch.setattr(MockBackend,'generate',lambda *a:pytest.fail('unexpected generation'))
    monkeypatch.setattr(features,'cache_one',lambda *a:pytest.fail('unexpected encoder'))
    run(cfg,source,output,resume=True)
    partial=next((output/'heads').glob('k128/*/seed_7101/epoch_2/model.json'))
    partial.unlink()
    run(cfg,source,output,resume=True)
    other=deepcopy(cfg)
    other['mdlm_router'].update(cache_root=str(output),other_losses=['mse'],checkpoints=[1])
    new=output.parent/'new_sweep';run(other,source,new)
    assert read_json(new/'data_reference.json')['cache_root']==str(output.resolve())
    assert not (new/'train_labels').exists()
    assert read_json(new/'study.json')['complete']
    with pytest.raises(ValueError,match='--resume'):run(cfg,source,output)


def test_cli_router_command(setup,monkeypatch):
    cfg,source,output=setup;cfg['mdlm_router']['other_losses']=[]
    import adaptive_text.mdlm_router_plots as plots
    monkeypatch.setattr(plots,'plot',lambda *a:None)
    from adaptive_text.cli import main
    config=output.parent/'heads_config.json';atomic_json(config,cfg)
    assert main(['run-mdlm-router-study','--config',str(config),'--source-root',str(source),
                 '--output',str(output),'--resume'])==0
    assert read_json(output/'study.json')['complete']


def test_new_rewards_cannot_change_selection(setup,monkeypatch):
    cfg,source,output=setup
    cfg['mdlm_router']['other_losses']=[]
    import adaptive_text.mdlm_router_plots as plots
    monkeypatch.setattr(plots,'plot',lambda *a:None)
    run(cfg,source,output)
    from adaptive_text import mdlm_router_eval
    from adaptive_text.mdlm_router_data import source_inputs,load_cache
    inputs=source_inputs(source);data=load_cache(output,read_json(output/'data_ready.json'),inputs)
    frozen=read_json(output/'selection.json');digest=file_hash(output/'selection.json')
    before=read_json(output/'analysis.json')
    actual=mdlm_router_eval.load_evaluation(data)
    y,ids,legacy=actual;y=y.copy();y[~legacy]=1-y[~legacy]
    monkeypatch.setattr(mdlm_router_eval,'load_evaluation',lambda data:(y,ids,legacy))
    md=mdlm_router_eval.evaluate(cfg,data,output,frozen)
    assert file_hash(output/'selection.json')==digest
    assert select(cfg,data,output)==frozen
    for uid,row in before['cohorts']['new']['models'].items():
        new=md['cohorts']['new']['models'][uid]
        assert new['mean_gain_pp']==pytest.approx(-row['mean_gain_pp'],abs=1e-8)


def test_corrupt_cache_and_configuration_rejected(setup,monkeypatch):
    cfg,source,output=setup;cfg['mdlm_router']['other_losses']=[]
    import adaptive_text.mdlm_router_plots as plots
    monkeypatch.setattr(plots,'plot',lambda *a:None)
    run(cfg,source,output)
    path=output/'legacy_labels.npz';path.write_bytes(b'bad')
    with pytest.raises(ValueError,match='Corrupt MDLM router cache'):run(cfg,source,output,resume=True)
    for override in ['mdlm_router.checkpoints=[2,1]','mdlm_router.mlp_dropouts=[1.]',
                     'mdlm_router.other_losses=[unknown]','mdlm_router.gain_alpha=0']:
        with pytest.raises(ValueError):load(overrides=[override])
