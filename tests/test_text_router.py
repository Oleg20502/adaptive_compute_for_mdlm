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
