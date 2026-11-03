"""Scientific contracts and end-to-end Phase-1 smoke, without CUDA/network."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from adaptive_text.config import load
from adaptive_text.collection import collect, exclusive
from adaptive_text.scoring import score
from adaptive_text.pipeline import run_oracle_study
from adaptive_text.io import atomic_json, file_hash, read_json
from adaptive_text.router import models, policy, study
from adaptive_text.router.data import atomic_npz, prepare
from adaptive_text.router.features import Encoder
from adaptive_text.router.runtime import Runtime, execute


@pytest.fixture(scope='module')
def completed(tmp_path_factory):
    root=tmp_path_factory.mktemp('text_router')
    cfg=load(overrides=[
        'data.dev_size=8','data.calibration_size=8','data.train_size=32','data.questions=8',
        'generation.budgets=[2,4,8]','generation.batch_size=8','sampling.est=4','sampling.eval=4',
        'pipeline.poll_seconds=.005','pipeline.progress_seconds=1',
        'router.questions=16','router.rollouts=4','router.train_sizes=[8,16]','router.sample_sizes=[2,4]',
        'router.dev_est=4','router.dev_eval=4','router.encoders=[mock]','router.device=cpu',
        'router.seeds=[7101]','router.epochs=5','router.patience=2','router.hidden_size=8',
        'router.gain_alphas=[1]','router.difficulty_folds=2','router.bootstrap=50',
        'router.budgets=[2,3,4,6,8]','router.primary_budgets=[3,4,6]','router.benchmark=false',
        'router.tfidf_min_df=1','router.benchmark_repeats=1','router.benchmark_warmup=0'])
    source=root/'source';output=root/'study'
    collect(cfg,source);score(cfg,source)
    study.run('run-router-study',cfg,output,source,resume=True)
    return cfg,source,output


def test_complete_study_is_dev_only_and_raw_labels_have_no_eval(completed):
    cfg,source,out=completed
    assert read_json(out/'study.json')['complete']
    assert read_json(out/'labels/collection.json')['rollouts']=={'est':4,'eval':0}
    report=read_json(out/'analysis.json')
    assert report['mock'] and report['questions']==8
    assert {m['spec']['s'] for m in report['models']}=={2,4}
    assert {'numeric','tfidf','neural','difficulty'}=={m['spec']['kind'] for m in report['models']}
    assert (out/'plots/frontier.png').exists() and (out/'frontiers.csv').exists()
    inputs=read_json(out/'features_mock_request.json')['parts']
    assert set(inputs)=={'train','dev','calibration'}
    assert all(set(row)=={'example_id','question'} for rows in inputs.values() for row in rows)
    assert 'test' not in read_json(out/'questions.json')


def test_resume_reuses_completed_heads_features_and_samples(completed,monkeypatch):
    cfg,source,out=completed
    paths=list((out/'models').glob('*/weights.npz'))+list((out/'features').glob('*/features.npz'))+list((out/'labels/samples').glob('*.jsonl'))
    before={p:(file_hash(p),p.stat().st_mtime_ns) for p in paths}
    monkeypatch.setattr(models,'neural_fit',lambda *a:pytest.fail('trained a completed head'))
    study.run('run-router-study',cfg,out,source,resume=True)
    assert before=={p:(file_hash(p),p.stat().st_mtime_ns) for p in paths}


def test_training_does_not_depend_on_dev_eval(completed,tmp_path,monkeypatch):
    cfg,source,out=completed
    copy=tmp_path/'copy';shutil.copytree(out,copy)
    before=read_json(copy/'train_index.json')
    with np.load(copy/'dev.npz') as f:arrays={k:f[k] for k in f.files}
    arrays['eval']=1-arrays['eval'];atomic_npz(copy/'dev.npz',**arrays)
    monkeypatch.setattr(models,'neural_fit',lambda *a:pytest.fail('dev eval affected training identity'))
    models.train(cfg,copy)
    assert before==read_json(copy/'train_index.json')


def test_sampling_extension_reuses_old_labels_and_heads(completed,tmp_path,monkeypatch):
    cfg,source,out=completed
    copy=tmp_path/'extended';shutil.copytree(out,copy)
    updated=deepcopy(cfg);updated['router']['rollouts']=6;updated['router']['sample_sizes']=[2,4,6]
    before={p.relative_to(copy):file_hash(p) for p in (copy/'labels/samples').glob('*.jsonl')}
    old_runs={x['run_id'] for x in read_json(copy/'train_index.json') if x['spec']['kind']=='neural' and x['spec']['alpha']==0}
    original=models.neural_fit
    def fit(x,counts,trials,*args):
        assert trials==6,'retrained an existing S'
        return original(x,counts,trials,*args)
    monkeypatch.setattr(models,'neural_fit',fit)
    study.run('run-router-study',updated,copy,source,resume=True)
    assert before=={p:file_hash(copy/p) for p in before}
    assert old_runs.issubset({x['run_id'] for x in read_json(copy/'train_index.json')})


def test_source_and_artifact_protection(completed,tmp_path):
    cfg,source,out=completed
    with exclusive(source):
        with pytest.raises(ValueError,match='being written'):prepare(cfg,source,out)
    copy=tmp_path/'corrupt';shutil.copytree(out,copy)
    (copy/'questions.json').write_text('{}')
    with pytest.raises(ValueError,match='Corrupt'):prepare(cfg,source,copy)
    with pytest.raises(ValueError,match='separate'):prepare(cfg,source,source/'child')


def test_oracle_rejects_single_pool_before_generation(tmp_path):
    cfg=load(overrides=['sampling.eval=0'])
    with pytest.raises(ValueError,match='positive est and eval'):run_oracle_study(cfg,tmp_path/'not_started')
    assert not (tmp_path/'not_started/collection.json').exists()


def test_count_loss_and_gain_loss_match_definitions():
    logits=torch.tensor([[.2,-.8],[1.,.3]],requires_grad=True)
    successes=torch.tensor([[1.,3.],[4.,0.]])
    target=successes/4
    expected=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
    assert torch.allclose(models.binomial_loss(logits,successes,4),expected)
    p=logits.sigmoid()
    manual=((p[:,1]-p[:,0])-(target[:,1]-target[:,0])).square().mean()
    assert torch.allclose(models.gain_loss(p,target),manual)
    (expected+manual).backward();assert torch.isfinite(logits.grad).all()


def test_trajectory_checkpoint_does_not_change_training_rng():
    cfg=load(overrides=['router.device=cpu','router.epochs=4','router.patience=10'])
    rng=np.random.default_rng(25)
    x=rng.normal(size=(12,5)).astype(np.float32)
    counts=rng.integers(0,5,size=(12,3)).astype(np.float32)
    spec=dict(head='linear',seed=71,alpha=0.)
    a,ha=models.neural_fit(x,counts,4,x,counts,4,spec,cfg['router'])
    saved={}
    def checkpoint(epoch,model,history):
        torch.rand(17)  # A diagnostic must not perturb subsequent minibatch order.
        saved[epoch]={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
    b,hb=models.neural_fit(x,counts,4,x,counts,4,spec,cfg['router'],checkpoint_callback=checkpoint)
    assert ha==hb
    for k in a:np.testing.assert_array_equal(a[k],b[k])
    assert set(saved)=={1,2,3,4}


def test_monotone_policy_coupling_explains_switches():
    from adaptive_text.router.trajectory import coupling
    a=np.array([[.5,.5,0],[0,1,0]])
    b=np.array([[0,.5,.5],[.2,.8,0]])
    joint=coupling(a,b)
    np.testing.assert_allclose(joint.sum(2),a)
    np.testing.assert_allclose(joint.sum(1),b)
    same=coupling(a,a)
    np.testing.assert_allclose(np.trace(same,axis1=1,axis2=2),1)
    u=np.array([[.1,.4,.5],[.2,.8,.9]])
    predicted=np.sum(joint*(u[:,None,:]-u[:,:,None]),axis=(1,2))
    np.testing.assert_allclose(predicted,np.sum((b-a)*u,axis=1))


def test_fixed_epoch_trajectory_resume_and_eval_isolation(completed,tmp_path,monkeypatch):
    from adaptive_text.router import trajectory
    cfg,_,source=completed
    cfg=deepcopy(cfg);cfg['router'].update(heads=['linear'],trajectory_epochs=[1,2,3],epochs=3)
    output=tmp_path/'trajectory'
    study.run('run-router-trajectory',cfg,output,source)
    assert read_json(output/'study.json')['complete']
    assert len(read_json(output/'analysis.json')['summaries'])==3
    assert (output/'plots/trajectory.png').exists()
    assert (output/'transitions.csv').exists()
    checkpoints=list((output/'checkpoints').glob('*/epoch_*/predictions.npz'))
    assert len(checkpoints)==3
    before={p.relative_to(output):file_hash(p) for p in checkpoints}
    original=models.neural_fit
    monkeypatch.setattr(models,'neural_fit',lambda *a,**kw:pytest.fail('retrained finished trajectory'))
    study.run('run-router-trajectory',cfg,output,source)
    assert before=={p.relative_to(output):file_hash(p) for p in checkpoints}
    monkeypatch.setattr(models,'neural_fit',original)
    # Eval can affect diagnostics but cannot affect checkpoint weights or predictions.
    changed=tmp_path/'changed_source';shutil.copytree(source,changed)
    with np.load(changed/'dev.npz') as f:arrays={k:f[k] for k in f.files}
    arrays['eval']=1-arrays['eval'];atomic_npz(changed/'dev.npz',**arrays)
    manifest=read_json(changed/'source.json');manifest['artifacts']['dev.npz']=file_hash(changed/'dev.npz')
    atomic_json(changed/'source.json',manifest)
    other=tmp_path/'other_trajectory'
    study.run('run-router-trajectory',cfg,other,changed)
    for p in checkpoints:
        with np.load(p) as old,np.load(other/p.relative_to(output)) as new:
            for k in old.files:np.testing.assert_array_equal(old[k],new[k])
    # A corrupt saved head must fail rather than silently resume it.
    checkpoints[0].write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Corrupt checkpoint'):
        study.run('run-router-trajectory',cfg,output,source)


def test_regularization_grid_and_selection_ignore_eval(completed,tmp_path,monkeypatch):
    from adaptive_text.router.regularization import held_out_selection,question_folds
    cfg,_,source=completed
    cfg=deepcopy(cfg)
    cfg['router'].update(heads=['linear'],trajectory_epochs=[1,200],epochs=200,
        regularization_weight_decays=[.001,.1],regularization_folds=2)
    output=tmp_path/'regularization'
    study.run('run-router-regularization',cfg,output,source)
    assert read_json(output/'study.json')['complete']
    report=read_json(output/'analysis.json')
    assert len(report['rows'])==4
    assert {c['criterion'] for c in report['crossfit']['choices']}=={'baseline','bce','routing'}
    for choice in report['crossfit']['choices']:
        assert not set(choice['selection_ids']).intersection(choice['assessment_ids'])
    assert (output/'plots/regularization.png').exists()
    monkeypatch.setattr(models,'neural_fit',lambda *a,**kw:pytest.fail('retrained a finished regularization variant'))
    study.run('run-router-regularization',cfg,output,source)
    with np.load(source/'dev.npz') as f:est,test,costs=f['est'].mean(2),f['eval'].mean(2),f['costs']
    candidates=[]
    for i in [0,1]:
        p=np.clip(est*.5+.1+i*.1,.01,.99)
        q=np.zeros_like(est);q[:,i]=1
        candidates.append(dict(weight_decay=.001+i,epoch=200,predictions=p[None],allocations=q[None],overhead=0))
    folds=question_folds(len(est),2,19)
    a,_=held_out_selection(candidates,est,test,costs,folds,0,20,19)
    b,_=held_out_selection(candidates,est,1-test,costs,folds,0,20,19)
    assert a['choices']==b['choices'],'eval must not affect checkpoint or regularization choice'
    changed=deepcopy(cfg);changed['router']['weight_decay']=.1
    with pytest.raises(ValueError,match='preserve source training setting: weight_decay'):
        study.run('run-router-trajectory',changed,tmp_path/'strict_trajectory',source)


def test_direct_gain_ridge_objectives_and_exact_consistency():
    from adaptive_text.router.direct_gain import ridge_path,relative_scores,pair_mse
    rng=np.random.default_rng(81);x=rng.normal(size=(30,6));y=rng.normal(size=(30,2))
    fitted=ridge_path(x,y,[0.,.03])
    xc=x-x.mean(0);yc=y-y.mean(0)
    for model in fitted:
        w,b=model['coef'],model['intercept'];lam=model['ridge_lambda']
        a=np.eye(2) if model['family']=='adjacent' else np.array([[1.,0],[0,1],[1,1]])
        q=a.T@a/len(a)
        gradient=xc.T@(xc@w-yc)@q/len(x)+lam*w
        np.testing.assert_allclose(gradient,0,atol=1e-12)
        np.testing.assert_allclose((x@w+b-y).mean(0),0,atol=1e-12)
    np.testing.assert_allclose(fitted[0]['coef'],fitted[2]['coef'],atol=1e-12)
    d=np.array([[-.2,.1],[.3,-.5]])
    scores=relative_scores(d)
    np.testing.assert_allclose(scores[:,2]-scores[:,1],d[:,1])
    np.testing.assert_allclose(scores[:,1]-scores[:,0],d[:,0])
    assert scores[0,1]<0
    truth=rng.normal(size=(2,3));offset=np.array([[5.],[-2.]])
    np.testing.assert_allclose(pair_mse(scores+offset,truth),pair_mse(scores,truth))


def test_direct_gain_pipeline_and_selection_isolation(completed,tmp_path,monkeypatch):
    from adaptive_text.router import direct_gain
    cfg,_,source=completed;cfg=deepcopy(cfg)
    cfg['router'].update(heads=['linear'],trajectory_epochs=[200],epochs=200,regularization_folds=2)
    reference=tmp_path/'bce_reference'
    study.run('run-router-trajectory',cfg,reference,source)
    cfg['router'].update(gain_reference=str(reference),gain_ridge_lambdas=[0.,.001])
    output=tmp_path/'gain'
    study.run('run-router-gain-study',cfg,output,source)
    report=read_json(output/'analysis.json')
    assert read_json(output/'study.json')['complete']
    assert len(report['rows'])==5
    assert report['crossfit']['primary_rule']=='joint_routing'
    assert len(report['crossfit']['summaries'])==7
    assert (output/'plots/direct_gain.png').exists()
    for c in report['crossfit']['choices']:
        assert not set(c['selection_ids']).intersection(c['assessment_ids'])
    monkeypatch.setattr(direct_gain,'ridge_path',lambda *a,**kw:pytest.fail('refitted cached ridge'))
    study.run('run-router-gain-study',cfg,output,source)
    with np.load(source/'dev.npz') as f:est,test,costs=f['est'].mean(2),f['eval'].mean(2),f['costs']
    candidates=[]
    for folder in (output/'models').iterdir():
        desc=read_json(folder/'model.json')
        with np.load(folder/'predictions.npz') as f:scores=f['dev'][None]
        with np.load(folder/'per_question.npz') as f:alloc=f['allocations']
        candidates.append(dict(family=desc['family'],ridge_lambda=desc['ridge_lambda'],scores=scores,allocations=alloc,overhead=0))
    with np.load(reference/'checkpoints/seed_7101/epoch_200/predictions.npz') as f:scores=f['dev'][None]
    with np.load(output/'baseline/per_question.npz') as f:alloc=f['allocations']
    baseline=dict(family='bce_baseline',ridge_lambda=None,scores=scores,allocations=alloc,overhead=0)
    folds=[np.asarray([0,2,4,6]),np.asarray([1,3,5,7])]
    a,_=direct_gain.selection(candidates,baseline,est,test,costs,folds,20,9143)
    b,_=direct_gain.selection(candidates,baseline,est,1-test,costs,folds,20,9143)
    assert a['choices']==b['choices']
    weights=next((output/'models').glob('*/weights.npz'));weights.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Corrupt gain checkpoint'):
        study.run('run-router-gain-study',cfg,output,source)


def test_dev_extension_reuses_old_eval_and_only_generates_unused(completed,tmp_path,monkeypatch):
    from adaptive_text import dev_extension
    cfg,phase0,source=completed;cfg=deepcopy(cfg)
    cfg['sampling'].update(est=0,eval=4);cfg['dev_extension']['questions']=12
    original_reader=dev_extension.read_jsonl
    def read_no_official_test(path):
        assert Path(path).name!='test.jsonl','official test must not be read'
        return original_reader(path)
    monkeypatch.setattr(dev_extension,'read_jsonl',read_no_official_test)
    original_hashes={p:file_hash(p) for p in list((phase0/'data').glob('*'))+[source/'dev.npz',source/'questions.json']}
    output=tmp_path/'expanded'
    prepared=dev_extension.run(cfg,source,output,prepare_only=True)
    assert prepared==dict(legacy_questions=8,new_questions=4,total_questions=12,eval_per_question_k=4,new_generations=48)
    assert not (output/'new_eval/collection.json').exists()
    reserved=read_json(output/'reservation.json')
    assert not set(reserved['new_dev_ids']).intersection(reserved['reserved_train_ids']+reserved['calibration_ids']+reserved['legacy_dev_ids'])
    assert not (output/'new_eval/data/test.jsonl').exists()
    dev_extension.run(cfg,source,output,resume=True)
    assert read_json(output/'study.json')['complete']
    assert read_json(output/'new_eval/collection.json')['rollouts']=={'est':0,'eval':4}
    assert read_json(output/'new_eval/pipeline.json')['total_outputs']==48
    with np.load(output/'eval.npz') as f,np.load(source/'dev.npz') as old:
        assert f['outcomes'].shape==(12,3,4)
        np.testing.assert_array_equal(f['outcomes'][:8],old['eval'])
        assert f['is_new'].tolist()==[False]*8+[True]*4
        assert f['ids'].tolist()[8:]==reserved['new_dev_ids']
        assert set(f.files)=={'outcomes','costs','ids','is_new'}
    request=read_json(output/'new_eval/worker_request.json')
    assert all(set(prompt)=={'example_id','question'} for job in request['jobs'] for prompt in job['prompts'])
    before={p:(file_hash(p),p.stat().st_mtime_ns) for p in (output/'new_eval/samples').glob('*.jsonl')}
    import adaptive_text.pipeline as pipeline
    original_start=pipeline._start_generator
    def no_regeneration(c,out,jobs,eid):
        assert not jobs,'resume regenerated completed data'
        return original_start(c,out,jobs,eid)
    monkeypatch.setattr(pipeline,'_start_generator',no_regeneration)
    dev_extension.run(cfg,source,output,resume=True)
    assert before=={p:(file_hash(p),p.stat().st_mtime_ns) for p in before}
    assert original_hashes=={p:file_hash(p) for p in original_hashes}


def test_dev_extension_rejects_changed_or_corrupt_preparation(completed,tmp_path):
    from adaptive_text import dev_extension
    cfg,_,source=completed;cfg=deepcopy(cfg)
    cfg['sampling'].update(est=0,eval=4);cfg['dev_extension']['questions']=12
    output=tmp_path/'extension'
    dev_extension.run(cfg,source,output,prepare_only=True)
    changed=deepcopy(cfg);changed['dev_extension']['questions']=13
    with pytest.raises(ValueError,match='recipe changed'):
        dev_extension.run(changed,source,output,prepare_only=True)
    path=output/'new_eval/data/dev.jsonl';path.write_text('{}\n')
    with pytest.raises(ValueError,match='Corrupt prepared artifact'):
        dev_extension.run(cfg,source,output,prepare_only=True)
    changed=deepcopy(cfg);changed['sampling']['est']=1
    with pytest.raises(ValueError,match='eval only'):
        dev_extension.run(changed,source,tmp_path/'est_rejected',prepare_only=True)


def test_controlled_loss_objectives_and_gradients():
    logits=torch.tensor([[.1,-.4,.7],[-.6,.2,.8]],requires_grad=True)
    counts=torch.tensor([[1.,3.,2.],[2.,1.,4.]])
    bce=models.binomial_loss(logits,counts,4)
    gain=models.gain_loss(logits.sigmoid(),counts/4)
    for weight,alpha,expected in [(1.,0.,bce),(1.,10.,bce+10*gain),(0.,1.,gain)]:
        actual=models.training_loss(logits,counts,4,dict(bce_weight=weight,alpha=alpha))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        ga=torch.autograd.grad(actual,logits,retain_graph=True)[0]
        ge=torch.autograd.grad(expected,logits,retain_graph=True)[0]
        torch.testing.assert_close(ga,ge,rtol=0,atol=0)
    torch.testing.assert_close(models.training_loss(logits,counts,4,dict(alpha=1.)),bce+gain)
    with pytest.raises(ValueError,match='nonzero'):
        models.training_loss(logits,counts,4,dict(bce_weight=0.,alpha=0.))


def test_loss_study_holds_new_labels_until_selection_and_resumes(completed,tmp_path,monkeypatch):
    from adaptive_text import dev_extension
    from adaptive_text.router import loss_study
    from adaptive_text.router.features import cache_one
    cfg,_,source=completed;cfg=deepcopy(cfg)
    cfg['router'].update(heads=['linear'],trajectory_epochs=[200],epochs=200)
    reference=tmp_path/'reference'
    study.run('run-router-trajectory',cfg,reference,source)
    extended=tmp_path/'extended';collect_cfg=deepcopy(cfg)
    collect_cfg['sampling'].update(est=0,eval=4);collect_cfg['dev_extension']['questions']=12
    dev_extension.run(collect_cfg,source,extended,resume=True)
    new=read_json(extended/'cohorts.json')['new']
    parts={'train':[{k:q[k] for k in ['example_id','question']} for q in new]}
    cache_one(cfg,tmp_path/'features','mock',parts,'loss-test-features')
    cfg['router'].update(gain_reference=str(reference),loss_eval_root=str(extended),
        loss_new_features=str(tmp_path/'features/features/mock'),trajectory_epochs=[1,2],epochs=2,
        regularization_weight_decays=[.001],loss_mixed_alphas=[1.])
    output=tmp_path/'loss'
    original_load=np.load
    opened=[]
    class Guard:
        def __init__(self,inner):self.inner=inner
        def __enter__(self):return self
        def __exit__(self,*args):self.inner.close()
        def __getitem__(self,key):
            if key=='outcomes':
                assert (output/'frozen_selections.json').exists(),'new eval read before selection'
                opened.append(key)
            return self.inner[key]
    def guarded_load(path,*args,**kwargs):
        value=original_load(path,*args,**kwargs)
        return Guard(value) if Path(path)==extended/'eval.npz' else value
    monkeypatch.setattr(np,'load',guarded_load)
    study.run('prepare-router-loss-study',cfg,output,source)
    assert read_json(output/'plan.json')['trajectories']==3
    assert not (output/'variants').exists() and not opened
    study.run('run-router-loss-study',cfg,output,source)
    assert read_json(output/'study.json')['complete'] and opened
    report=read_json(output/'analysis.json')
    assert set(report['choices'])=={'bce_routing','bce_mse','bce_bce','bce_gain_routing','bce_gain_mse','gain_only_routing','gain_only_mse'}
    assert (output/'plots/loss_comparison.png').exists()
    assert (output/'plots/old_dev_curves.png').exists()
    for row in report['results']:
        if row['rule'] in ['gain_only_routing','bce_gain_routing']:
            assert 'simultaneous_primary_ci_pp' in row
    paths=list((output/'variants').glob('*/seed_*/epoch_*/weights.npz'))
    assert len(paths)==6
    before={p:(file_hash(p),p.stat().st_mtime_ns) for p in paths}
    monkeypatch.setattr(models,'neural_fit',lambda *a,**kw:pytest.fail('retrained finished loss trajectory'))
    study.run('run-router-loss-study',cfg,output,source)
    assert before=={p:(file_hash(p),p.stat().st_mtime_ns) for p in paths}
    paths[0].write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Corrupt loss checkpoint'):
        study.run('run-router-loss-study',cfg,output,source)


def test_train_factorial_nested_tables_and_fixed_head_evaluation(completed,tmp_path,monkeypatch):
    from adaptive_text import dev_extension,train_factorial
    from adaptive_text.router.features import cache_one
    cfg,phase0,source=completed;cfg=deepcopy(cfg)
    expanded=tmp_path/'expanded';c=deepcopy(cfg)
    c['sampling'].update(est=0,eval=4);c['dev_extension']['questions']=12
    dev_extension.run(c,source,expanded,resume=True)
    new_eval=read_json(expanded/'cohorts.json')['new']
    cache_one(cfg,tmp_path/'eval_features','mock',{'train':[{k:q[k] for k in ['example_id','question']} for q in new_eval]},'factorial-test-eval')
    cfg['sampling'].update(est=8,eval=0)
    cfg['router'].update(heads=['linear'],epochs=3)
    cfg['train_factorial'].update(questions=52,eval_root=str(expanded),
        new_eval_features=str(tmp_path/'eval_features/features/mock'),fit=True)
    original_reader=train_factorial.read_jsonl
    def no_test(path):
        assert Path(path).name!='test.jsonl'
        return original_reader(path)
    monkeypatch.setattr(train_factorial,'read_jsonl',no_test)
    originals={p:file_hash(p) for p in [source/'labels/labels.npz',source/'questions.json',expanded/'eval.npz',expanded/'reservation.json']}
    output=tmp_path/'factorial'
    plan=train_factorial.run(cfg,source,output,prepare_only=True)
    assert plan['old_questions']==16 and plan['new_questions']==36
    assert plan['new_from_reserved_train']==16 and plan['new_from_unused']==20
    assert plan['new_generations']==16*3*4+36*3*8
    assert not (output/'old_extra/collection.json').exists()
    train_factorial.run(cfg,source,output,resume=True)
    assert read_json(output/'study.json')['complete']
    assert read_json(output/'datasets.json')['complete']
    assert (output/'factorial.png').exists() and (output/'analysis.json').exists()
    with np.load(source/'labels/labels.npz') as f:original=f['outcomes']
    tables={}
    for n,s in [(16,4),(16,8),(52,4),(52,8)]:
        root=output/'datasets'/f'n{n}_s{s}';meta=read_json(root/'dataset.json')
        assert meta['labels_sha256']==file_hash(root/'labels.npz')
        with np.load(root/'labels.npz') as f:tables[n,s]=f['outcomes'];assert f['outcomes'].shape==(n,3,s)
    np.testing.assert_array_equal(tables[16,4],original)
    np.testing.assert_array_equal(tables[16,8][:,:,:4],original)
    np.testing.assert_array_equal(tables[52,4],tables[52,8][:,:,:4])
    np.testing.assert_array_equal(tables[52,8][:16],tables[16,8])
    reservation=read_json(output/'reservation.json')
    assert not set(reservation['new_train_ids']).intersection(reservation['old_train_ids']+reservation['dev_ids']+reservation['calibration_ids'])
    for stage in ['old_extra','new_questions']:
        m=read_json(output/stage/'collection.json')
        assert m['rollouts']['eval']==0
        assert all(set(p)=={'example_id','question'} for j in m['jobs'] for p in j['prompts'])
        assert not (output/stage/'data/test.jsonl').exists()
    import adaptive_text.pipeline as pipeline
    monkeypatch.setattr(pipeline,'_start_generator',lambda *a,**kw:pytest.fail('restarted completed generation stage'))
    monkeypatch.setattr(models,'neural_fit',lambda *a,**kw:pytest.fail('retrained cached factorial head'))
    train_factorial.run(cfg,source,output,resume=True)
    assert originals=={p:file_hash(p) for p in originals}
    assert len(list((output/'heads').glob('*/seed_*/model.json')))==4


def test_train_factorial_protects_prepared_identity_and_capacity(completed,tmp_path):
    from adaptive_text import dev_extension,train_factorial
    cfg,_,source=completed;cfg=deepcopy(cfg)
    expanded=tmp_path/'expanded';c=deepcopy(cfg)
    c['sampling'].update(est=0,eval=4);c['dev_extension']['questions']=12
    dev_extension.run(c,source,expanded,prepare_only=True)
    # Use a completed tiny eval collection so source completeness is checked normally.
    dev_extension.run(c,source,expanded,resume=True)
    cfg['sampling'].update(est=8,eval=0)
    cfg['train_factorial'].update(questions=52,eval_root=str(expanded),fit=False)
    output=tmp_path/'factorial'
    train_factorial.run(cfg,source,output,prepare_only=True)
    changed=deepcopy(cfg);changed['sampling']['seed']+=1
    with pytest.raises(ValueError,match='recipe changed'):
        train_factorial.run(changed,source,output,prepare_only=True)
    changed=deepcopy(cfg);changed['train_factorial']['questions']=1000
    with pytest.raises(ValueError,match='only .* available'):
        train_factorial.run(changed,source,tmp_path/'oversized',prepare_only=True)
    (output/'base.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Corrupt prepared'):
        train_factorial.run(cfg,source,output,prepare_only=True)


def test_calibration_mixture_respects_cap_and_generalizes_without_labels():
    predictions=np.array([[.1,.2,.9],[.8,.4,.3],[.1,.7,.8]])
    costs=np.array([2.,4.,8.])
    for overhead in [0,1]:
        for cap in [3.,4.,5.,6.]:
            p=policy.calibrate(predictions,costs,cap,overhead)
            q=policy.probabilities(p,predictions,costs)
            assert np.allclose(q.sum(1),1)
            assert np.mean(q@costs)+overhead<=cap+1e-6
            assert np.mean(q@costs)+overhead==pytest.approx(cap,abs=1e-6)
            from adaptive_text.allocation import optimize
            optimum=optimize(predictions,costs,cap-overhead,'oracle')
            assert np.mean(np.sum(q*predictions,axis=1))==pytest.approx(
                np.mean(np.sum(optimum*predictions,axis=1)),abs=1e-7)
    assert policy.calibrate(predictions,costs,2,1) is None
    assert policy.actions(np.array([[.8,.1,.2]]),costs,0).tolist()==[0]  # no monotonicity


def test_frozen_runtime_and_sample_interface(completed,tmp_path):
    cfg,source,out=completed
    bundle=read_json(out/'selected_policy.json')
    runtime=Runtime(bundle)
    from adaptive_text.backends import make_backend
    prompts=[{'example_id':'new','question':'Compute 3 + 4.'}]
    samples,metrics=execute(runtime,make_backend(cfg['backend'],cfg['generation']),prompts,4.0,17)
    assert samples[0]['example_id']=='new' and metrics['mean_nfe'] in [2,4,8]
    with pytest.raises(ValueError,match='only questions'):runtime.values([dict(prompts[0],gold_answer='7')])
    inputs=tmp_path/'questions.jsonl';inputs.write_text(json.dumps(prompts[0])+'\n')
    study.run('sample-routed',cfg,tmp_path/'sample',policy=out/'selected_policy.json',inputs=inputs,budget=4.0)
    assert read_json(tmp_path/'sample/metrics.json')['mock']


def test_runtime_benchmark_executes_fresh_encoding(completed,monkeypatch):
    cfg,source,out=completed
    from adaptive_text.router.runtime import benchmark_worker
    seen=[];original=Runtime.values
    def values(self,prompts):seen.append(len(prompts));return original(self,prompts)
    monkeypatch.setattr(Runtime,'values',values)
    result=benchmark_worker({'output':str(out)})
    assert seen and len(result['measurements'])==6
    assert all(x['total_seconds']>0 for x in result['measurements'])
    from adaptive_text import backends
    monkeypatch.setattr(backends,'make_backend',lambda *a:pytest.fail('completed benchmark loaded a model'))
    assert benchmark_worker({'output':str(out)})==result


def test_corrupt_training_artifact_is_rejected(completed,tmp_path):
    cfg,source,out=completed
    copy=tmp_path/'badlabels';shutil.copytree(out,copy)
    (copy/'labels/labels.npz').write_bytes(b'broken')
    with pytest.raises(ValueError,match='Corrupt verified'):models.train(cfg,copy)


def test_mock_encoder_cannot_be_used_for_real_study():
    cfg=load();cfg['backend']['kind']='sflm'
    with pytest.raises(ValueError,match='only for mock'):Encoder(cfg,'mock')


def test_factorial_epochs_reproduces_control_and_freezes_selection(completed,tmp_path,monkeypatch):
    from adaptive_text import dev_extension,train_factorial,factorial_epochs
    from adaptive_text.router.features import cache_one
    cfg,_,source=completed;cfg=deepcopy(cfg)
    expanded=tmp_path/'expanded';c=deepcopy(cfg)
    c['sampling'].update(est=0,eval=4);c['dev_extension']['questions']=12
    dev_extension.run(c,source,expanded,resume=True)
    new_eval=read_json(expanded/'cohorts.json')['new']
    cache_one(cfg,tmp_path/'eval_features','mock',{'train':[{k:q[k] for k in ['example_id','question']} for q in new_eval]},'epoch-test-eval')
    cfg['sampling'].update(est=8,eval=0);cfg['router'].update(heads=['linear'],epochs=200)
    cfg['train_factorial'].update(questions=32,eval_root=str(expanded),new_eval_features=str(tmp_path/'eval_features/features/mock'))
    factorial=tmp_path/'factorial';train_factorial.run(cfg,source,factorial,resume=True)
    cfg['router'].update(epochs=201,trajectory_epochs=[100,200,201])
    output=tmp_path/'epochs';original_load=np.load
    def guard(path,*args,**kwargs):
        if Path(path)==expanded/'eval.npz':assert (output/'selection.json').exists()
        return original_load(path,*args,**kwargs)
    monkeypatch.setattr(factorial_epochs.np,'load',guard)
    factorial_epochs.run(cfg,factorial,output)
    assert read_json(output/'study.json')['complete']
    assert len(read_json(output/'analysis.json')['summaries'])==9
    assert (output/'epochs.png').exists()
    # Epoch200 reproducibility is checked by the command itself; a changed trajectory
    # must not perturb the control through checkpoint evaluation RNG.
    monkeypatch.setattr(models,'neural_fit',lambda *a,**kw:pytest.fail('retrained completed epochs'))
    factorial_epochs.run(cfg,factorial,output)
    changed=deepcopy(cfg);changed['router']['weight_decay']=.1
    with pytest.raises(ValueError,match='Preserve factorial training setting'):
        factorial_epochs.run(changed,factorial,tmp_path/'changed')


def test_boosting_on_saved_factorial_selects_before_eval_and_resumes(completed,tmp_path,monkeypatch):
    pytest.importorskip('catboost')
    from adaptive_text import dev_extension,train_factorial,boosting_study,boosting_data
    from adaptive_text.router.features import cache_one
    from catboost import CatBoostClassifier,CatBoostRegressor
    cfg,_,source=completed;cfg=deepcopy(cfg)
    expanded=tmp_path/'expanded';c=deepcopy(cfg)
    c['sampling'].update(est=0,eval=4);c['dev_extension']['questions']=12
    dev_extension.run(c,source,expanded,resume=True)
    new_eval=read_json(expanded/'cohorts.json')['new']
    cache_one(cfg,tmp_path/'eval_features','mock',{'train':[{k:q[k] for k in ['example_id','question']} for q in new_eval]},'boost-test-eval')
    cfg['sampling'].update(est=8,eval=0);cfg['router'].update(heads=['linear'],epochs=3)
    cfg['train_factorial'].update(questions=32,eval_root=str(expanded),new_eval_features=str(tmp_path/'eval_features/features/mock'))
    factorial=tmp_path/'factorial';train_factorial.run(cfg,source,factorial,resume=True)
    cfg['router'].update(questions=32,rollouts=8,train_sizes=[32],sample_sizes=[8])
    cfg['boosting'].update(depths=[2],l2_leaf_regs=[10.],checkpoints=[2,4],threads=1,border_count=8)
    output=tmp_path/'boost';original=boosting_data.load_evaluation
    snapshots={p:file_hash(p) for p in [factorial/'datasets/n32_s8/labels.npz',expanded/'eval.npz',source/'dev.npz']}
    def guard(data):
        assert (output/'selection.json').exists()
        assert set(read_json(output/'selection.json')['winners'])=={'bce','gain'}
        return original(data)
    monkeypatch.setattr(boosting_data,'load_evaluation',guard)
    boosting_study.run(cfg,factorial,output)
    assert read_json(output/'study.json')['complete']
    a=read_json(output/'analysis.json')
    assert len(a['results'])==9 and len(a['contrasts'])==6
    assert sum(v['primary'] for v in a['contrasts'])==1
    assert (output/'comparison.png').exists()
    index=read_json(output/'model_index.json');assert len(index)==2
    for spec in index:
        with np.load(Path(spec['folder'])/'predictions_4.npz') as f:
            if spec['family']=='bce':assert np.all((f['legacy']>=0)&(f['legacy']<=1))
            else:np.testing.assert_array_equal(f['legacy'][:,0],0.)
    monkeypatch.setattr(CatBoostClassifier,'fit',lambda *a,**k:pytest.fail('retrained completed boosting'))
    monkeypatch.setattr(CatBoostRegressor,'fit',lambda *a,**k:pytest.fail('retrained completed boosting'))
    boosting_study.run(cfg,factorial,output)
    assert snapshots=={p:file_hash(p) for p in snapshots}
    target=factorial/'datasets/n32_s8/labels.npz'
    with target.open('ab') as f:f.write(b'corruption')
    with pytest.raises(ValueError,match='Corrupt factorial labels'):boosting_study.run(cfg,factorial,output)


def test_boosting_gain_identity_and_config_validation():
    from adaptive_text.boosting_study import relative_scores,pair_error
    d=np.array([[-.3,.1],[.2,-.4]])
    p=relative_scores(d)
    np.testing.assert_allclose(p[:,2]-p[:,0],d.sum(1))
    assert p.min()<0 # no sigmoid/clipping or positivity assumption
    assert pair_error(p,p)==0
    with pytest.raises(ValueError,match='boosting checkpoints'):load(overrides=['boosting.checkpoints=[100,10]'])


def test_small_mlp_frozen_selection_resume_and_controls(completed,tmp_path,monkeypatch):
    from adaptive_text import dev_extension,train_factorial,small_mlp,boosting_data
    from adaptive_text.router.features import cache_one
    cfg,_,source=completed;cfg=deepcopy(cfg)
    expanded=tmp_path/'expanded';c=deepcopy(cfg)
    c['sampling'].update(est=0,eval=4);c['dev_extension']['questions']=12
    dev_extension.run(c,source,expanded,resume=True)
    new_eval=read_json(expanded/'cohorts.json')['new']
    cache_one(cfg,tmp_path/'eval_features','mock',{'train':[{k:q[k] for k in ['example_id','question']} for q in new_eval]},'small-mlp-test')
    cfg['sampling'].update(est=8,eval=0);cfg['router'].update(heads=['linear'],epochs=3)
    cfg['train_factorial'].update(questions=32,eval_root=str(expanded),new_eval_features=str(tmp_path/'eval_features/features/mock'))
    factorial=tmp_path/'factorial';train_factorial.run(cfg,source,factorial,resume=True)
    cfg['router'].update(questions=32,rollouts=8,train_sizes=[32],sample_sizes=[8],heads=['mlp'],epochs=4)
    cfg['small_mlp'].update(hidden_sizes=[2,4],weight_decays=[.01],checkpoints=[2,4])
    output=tmp_path/'small';original=boosting_data.load_evaluation
    protected={p:file_hash(p) for p in [source/'dev.npz',expanded/'eval.npz',factorial/'datasets/n32_s8/labels.npz']}
    def guard(data):
        assert (output/'selection.json').exists()
        return original(data)
    monkeypatch.setattr(boosting_data,'load_evaluation',guard)
    small_mlp.run(cfg,factorial,output)
    a=read_json(output/'analysis.json')
    assert read_json(output/'study.json')['complete']
    assert len(a['results'])==12 and len(a['contrasts'])==9
    assert sum(v['primary'] for v in a['contrasts'])==1
    assert (output/'comparison.png').exists() and (output/'selection_curves.png').exists()
    selected=a['selection']['winners']['selected']
    width=a['selection']['winners'][f"hidden_{selected['hidden']}"]
    assert selected==width
    for marker in (output/'runs').glob('*/seed_*/epoch_*/model.json'):
        desc=read_json(marker)
        assert desc['head']=='mlp' and desc['alpha']==0 and desc['bce_weight']==1
        assert len(desc['history'])==desc['epoch']
        with np.load(marker.parent/'weights.npz') as f:
            assert desc['parameter_count']==sum(f[k].size for k in f.files)
            assert f['1.weight'].shape[0]==desc['network']['hidden_size']
    monkeypatch.setattr(models,'neural_fit',lambda *a,**k:pytest.fail('retrained completed small MLP'))
    small_mlp.run(cfg,factorial,output)
    assert protected=={p:file_hash(p) for p in protected}
    changed=deepcopy(cfg);changed['router']['learning_rate']*=2
    with pytest.raises(ValueError,match='Preserve factorial optimizer'):small_mlp.run(changed,factorial,tmp_path/'changed')


def test_small_mlp_config_rejects_duplicate_widths():
    with pytest.raises(ValueError,match='small MLP hidden_sizes'):load(overrides=['small_mlp.hidden_sizes=[16,16]'])


def test_mlp_blend_endpoints_and_followup_protocol(completed,tmp_path,monkeypatch):
    from adaptive_text import dev_extension,train_factorial,small_mlp,mlp_followups,boosting_data
    from adaptive_text.router.features import cache_one
    cfg,_,source=completed;cfg=deepcopy(cfg)
    expanded=tmp_path/'expanded';c=deepcopy(cfg)
    c['sampling'].update(est=0,eval=4);c['dev_extension']['questions']=12
    dev_extension.run(c,source,expanded,resume=True)
    new_eval=read_json(expanded/'cohorts.json')['new']
    cache_one(cfg,tmp_path/'eval_features','mock',{'train':[{k:q[k] for k in ['example_id','question']} for q in new_eval]},'followup-test')
    cfg['sampling'].update(est=8,eval=0);cfg['router'].update(heads=['linear'],epochs=3)
    cfg['train_factorial'].update(questions=32,eval_root=str(expanded),new_eval_features=str(tmp_path/'eval_features/features/mock'))
    factorial=tmp_path/'factorial';train_factorial.run(cfg,source,factorial,resume=True)
    cfg['router'].update(questions=32,rollouts=8,train_sizes=[32],sample_sizes=[8],heads=['mlp'],epochs=4)
    cfg['small_mlp'].update(hidden_sizes=[2,4],weight_decays=[.01],checkpoints=[2,4])
    reference=tmp_path/'reference';small_mlp.run(cfg,factorial,reference)
    cfg['mlp_followup'].update(reference_root=str(reference),dropouts=[0,.1,.3],blend_weights=[0,.25,1])
    original=boosting_data.load_evaluation;active=[None]
    def guard(data):
        assert (active[0]/'selection.json').exists()
        return original(data)
    monkeypatch.setattr(boosting_data,'load_evaluation',guard)
    output=tmp_path/'blend';active[0]=output
    original_fit=models.neural_fit
    monkeypatch.setattr(models,'neural_fit',lambda *a,**k:pytest.fail('blend trained a head'))
    mlp_followups.run(cfg,factorial,output,'blend')
    for baseline in boosting_data.load_inputs(cfg,factorial)['baselines']:
        with np.load(output/'runs/alpha_0'/f"seed_{baseline['seed']}"/'epoch_1/predictions.npz') as f:
            for part in ['legacy','new','calibration']:np.testing.assert_array_equal(f[part],baseline['scores'][part])
    assert read_json(output/'study.json')['complete']
    mlp_followups.run(cfg,factorial,output,'blend')
    monkeypatch.setattr(models,'neural_fit',original_fit)
    output=tmp_path/'dropout';active[0]=output
    before={p:file_hash(p) for p in reference.glob('runs/*/*/*/model.json')}
    mlp_followups.run(cfg,factorial,output,'dropout')
    assert read_json(output/'study.json')['complete']
    assert not (output/'stages/dropout_0.1').exists()
    assert before=={p:file_hash(p) for p in before}
    assert len(read_json(output/'selection.json')['candidates'])==12
    assert (output/'runs/p0.1__h2_wd0.01').is_symlink()
    monkeypatch.setattr(models,'neural_fit',lambda *a,**k:pytest.fail('retrained completed dropout'))
    mlp_followups.run(cfg,factorial,output,'dropout')
    np.testing.assert_array_equal(mlp_followups.blend_scores(np.array([1.]),np.array([0.]),0),[1.])
    with pytest.raises(ValueError,match='both endpoints'):load(overrides=['mlp_followup.blend_weights=[0,.5]'])
