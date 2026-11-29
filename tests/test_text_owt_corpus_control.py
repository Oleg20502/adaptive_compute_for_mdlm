"""Single-corpus control: no accidental held-out claim or recipe drift."""
from copy import deepcopy
import numpy as np
import pytest
from adaptive_text.io import read_json,atomic_json
from adaptive_text.owt.config import load
from adaptive_text.owt.corpus_control import protocol,run,prepare
from adaptive_text.owt.analysis import domain_policy
from adaptive_text.allocation import optimize


def small():
    cfg=load('configs/text_owt_only.yaml',[
        'backend.kind=mock','data.per_source=4','generation.prefix_length=8',
        'generation.suffix_length=8','generation.batch_size=2','generation.budgets=[2,4]',
        'sampling.est=2','sampling.eval=2','analysis.bootstrap=10','execution.devices=[0]'])
    return cfg


def test_protocol_rejects_mixed_data_and_recipe_drift(tmp_path):
    cfg=small();note=protocol(cfg,None)
    assert 'not certified held-out' in note['role']
    assert note['base_training_overlap'].startswith('unknown')
    reference=tmp_path/'reference';reference.mkdir()
    atomic_json(reference/'config.resolved.json',cfg)
    atomic_json(reference/'collection.json',{'experiment_id':'reference'})
    assert protocol(cfg,reference)['reference']['collection_id']=='reference'
    changed=deepcopy(cfg);changed['generation']['temperature']=.5
    with pytest.raises(ValueError):protocol(changed,reference)
    changed=deepcopy(cfg);changed['sampling']['est']=4
    assert protocol(changed,reference)['reference']['matched_est_for_comparison']==2
    changed=deepcopy(cfg);changed['sampling']['est']=1
    with pytest.raises(ValueError,match='sampling'):protocol(changed,reference)
    changed=deepcopy(cfg);changed['sampling']['seed']+=1
    with pytest.raises(ValueError,match='sampling seed'):protocol(changed,reference)
    changed=deepcopy(cfg);changed['data']['sources']*=2
    with pytest.raises(ValueError,match='one genuine OWT'):protocol(changed,None)


def test_single_domain_is_independent_for_negative_nonmonotone_utilities():
    u=np.array([[-4,-1,-2],[-1,-3,0],[-3,-2,-1],[-2,-2,-2.]])
    costs=np.array([33.,65.,129.])
    for budget in [33,49,65,97,129]:
        a=domain_policy(u,costs,budget,['owt']*4)
        b=optimize(u,costs,budget,'independent')
        np.testing.assert_allclose(a,b,atol=1e-8)


def test_prepare_only_and_full_single_domain_resume(tmp_path):
    cfg=small()
    note=run(cfg,tmp_path,prepare_only=True)
    assert note['documents']==4
    assert not (tmp_path/'collection.json').exists()
    run(cfg,tmp_path)
    assert read_json(tmp_path/'corpus_control_state.json')['phase']=='complete'
    manifest=read_json(tmp_path/'data/manifest.json')
    assert manifest['counts']=={'owt':4}
    r=read_json(tmp_path/'analysis/gpt2/report.json')
    for a,b in zip(r['frontiers']['domain_only'],r['frontiers']['independent']):
        assert a['log_score']==pytest.approx(b['log_score'],abs=1e-8)
        assert a['mean_nfe']==pytest.approx(b['mean_nfe'],abs=1e-6)
    saved={p.name:p.read_bytes() for p in (tmp_path/'samples').glob('*.jsonl')}
    run(cfg,tmp_path)
    assert saved=={p.name:p.read_bytes() for p in (tmp_path/'samples').glob('*.jsonl')}


def test_prepare_reuses_exact_reference_file_manifests(tmp_path):
    from adaptive_text.owt.artifacts import pins
    cfg=small();reference=tmp_path/'reference';target=tmp_path/'control'
    reference.mkdir()
    atomic_json(reference/'config.resolved.json',cfg)
    atomic_json(reference/'collection.json',{'experiment_id':'frozen-mixed-corpus'})
    atomic_json(reference/'state.json',{'collection_id':'frozen-mixed-corpus'})
    # Production reference manifests are multi-GB; preparation needs only the
    # completed state's identity, not the full list of all rollout batches.
    (reference/'collection.json').write_text('not parsed when completed state exists')
    for evaluator in [None,'gpt2','qwen']:pins(cfg,reference,evaluator)
    note=prepare(cfg,target,reference)
    assert note['reference']['collection_id']=='frozen-mixed-corpus'
    for name in ['models.json','evaluator_gpt2.json','evaluator_qwen.json']:
        assert read_json(target/name)==read_json(reference/name)
    assert not (target/'collection.json').exists()
