from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from adaptive_mdlm import config, experiment
from adaptive_mdlm.allocation import expected, optimize
from adaptive_mdlm.io import digest, rng, torch_rng
from adaptive_mdlm.router import CurveRouter, PricePolicy, calibrate, interpolate, recovered_gap, sample_routed
from adaptive_mdlm.router_study import (minimum_compute, report_router_study, route_from_run,
                                      run_router_study, selection_data, train_router, validate_router, generate_routed, evaluate_policies)
from test_lifecycle import small_cfg


def test_price_policy_matches_lp_and_expected_cost_even_with_ties():
    generator = np.random.default_rng(14)
    costs = np.array([1,2,4,8])
    weights = np.array([.1,.2,.3,.4])
    for predictions in [generator.random((4,4)), np.zeros((4,4)),
                        np.array([[.1,.2,.3,.4]]*4)]:
        for b in [1,1.5,3,6,8]:
            deployed = calibrate(predictions,costs,b,weights)
            policy = deployed.probabilities(predictions)
            lp = optimize(predictions,costs,b,weights=weights)
            assert weights @ policy @ costs == pytest.approx(b,abs=1e-7)
            assert expected(predictions,policy,weights) == pytest.approx(expected(predictions,lp,weights),abs=1e-7)
            assert np.allclose(policy,PricePolicy.from_dict(deployed.as_dict()).probabilities(predictions))
    # Exact-cost high-B comparisons may require a negative dual price.
    assert calibrate(np.array([[0.,1.,2.,3.]]*4),costs,6,weights).price < 0


def test_interpolation_and_compute_inverse_have_no_extrapolation():
    xs = [0.,.5,1.]
    values = np.array([[.1,.2],[.2,.4],[.3,.6]])
    assert interpolate(xs,values,[.25])[0] == pytest.approx([.15,.3])
    with pytest.raises(ValueError,match="outside"):
        interpolate(xs,values,[-.1])
    result = minimum_compute([1,3,5],[.3,.1,.15],[.2,.1,.05])
    assert result[:2] == pytest.approx([2,3])
    assert np.isnan(result[-1])
    assert recovered_gap(.15,.1,.2) == pytest.approx(.5)
    assert recovered_gap(.05,.1,.2) == pytest.approx(1.5)
    assert recovered_gap(.2,.1,.1) is None


def test_routed_sampler_chooses_budget_before_generation_and_preserves_order():
    cfg = small_cfg("chain")
    model = experiment.make_model(cfg).eval()
    predictions = np.zeros((200,2))
    policy = calibrate(predictions,[1,4],2.5,np.ones(200)/200)
    result = sample_routed(model,torch.linspace(0,1,200),predictions,policy,
                           torch_rng("cpu",7,"diffusion"),rng(8,"routing"))
    assert result["samples"].shape == (200,5)
    assert torch.all(result["samples"] < 3)
    assert set(result["budgets"]) == {1,4}
    assert result["mean_cost"] == pytest.approx(result["budgets"].mean())
    assert result["expected_mean_cost"] == pytest.approx(2.5)
    again = sample_routed(model,torch.linspace(0,1,200),predictions,policy,
                          torch_rng("cpu",7,"diffusion"),rng(8,"routing"))
    assert torch.equal(result["samples"],again["samples"])
    assert np.array_equal(result["budgets"],again["budgets"])


def router_cfg():
    cfg = small_cfg("chain")
    cfg["evaluation"].update(seed=12001,budgets=[1,2,3,4],samplers=["standard"],samples=32,
                             replicates=2,batch_size=32,fresh_x_count=0,mean_budgets=[2,3,4],frontier_points=4,bootstrap_samples=10)
    cfg["router"].update(seeds=[301],hidden=[8],steps=12,validate_every=4,patience=3,
                         train_replicates=[0],validation_replicates=[1],validation_budgets=[2,3],test_midpoints=True)
    cfg["budget_study"].update(permutation_seeds=[11],training_seeds=[101],backends=["learned"],
                               grids=[{"name":"sparse","budgets":[1,4]},{"name":"dense","budgets":[1,2,3,4]}])
    validate_router(cfg)
    return cfg


def test_router_split_validation():
    cfg = router_cfg()
    cfg["router"]["validation_replicates"] = [0]
    with pytest.raises(ValueError,match="disjoint"):
        validate_router(cfg)
    for name in ["router.yaml","router_pilot.yaml","router_smoke.yaml","router_h100.yaml"]:
        validate_router(config.load(f"configs/{name}"))
    regular,h100 = config.load("configs/router.yaml"),config.load("configs/router_h100.yaml")
    assert h100["evaluation"]["batch_size"] == 20000
    h100["evaluation"]["batch_size"] = regular["evaluation"]["batch_size"]
    assert h100 == regular


def test_router_output_cannot_mutate_source_tree(tmp_path):
    with pytest.raises(ValueError,match="disjoint"):
        run_router_study(router_cfg(),tmp_path/"source",tmp_path/"source",stage="prepare")
    assert not (tmp_path/"source").exists()


def test_router_lifecycle_source_read_only_final_isolation_and_shared_evaluation(tmp_path, monkeypatch):
    cfg = router_cfg()
    source_cfg = deepcopy(cfg)
    source_cfg["evaluation"]["seed"] = 9001
    source = tmp_path/"source/learned/p11_t101"
    experiment.train(source_cfg,source)
    experiment.evaluate(source_cfg,source)
    before = {str(p.relative_to(source)):digest(p) for p in source.rglob("*") if p.is_file()}
    output = tmp_path/"router"
    original_load = np.load
    def refuse_final(path,*args,**kwargs):
        if "/final/" in str(path):
            pytest.fail("Router training must not open final evaluation")
        return original_load(path,*args,**kwargs)
    monkeypatch.setattr(np,"load",refuse_final)
    run_router_study(cfg,output,tmp_path/"source",stage="train")
    run = output/"learned/p11_t101"
    best = digest(run/"routers/r301/best.pt")
    # Training uses only the source selection split, never source final.
    monkeypatch.setattr(np,"load",original_load)
    monkeypatch.setattr(experiment,"train",lambda *args:pytest.fail("Must not retrain MDLM"))
    run_router_study(cfg,output,tmp_path/"source",stage="evaluate")
    result = json.loads((run/"router_results.json").read_text())
    assert set(result["populations"]) == {"grid","unseen"}
    assert result["populations"]["unseen"]["x"] == [.25,.75]
    assert digest(run/"routers/r301/best.pt") == best
    for pop in result["populations"].values():
        for grid in pop["grids"].values():
            for entry in grid["frontier"]:
                for method in entry["methods"].values():
                    assert method["actual_cost"] == pytest.approx(entry["B"],abs=1e-7)
                    assert len(method["replicates"]) == 2
                    assert "window_tv_mean" in method["auxiliary"]
    # Expected D is evaluated on the saved final per-x/per-K table.
    pop = result["populations"]["unseen"]
    entry = next(e for e in pop["grids"]["dense"]["frontier"] if e["B"] == 2)
    method = entry["methods"]["mlp_r301"]
    assert np.einsum("x,xk,rxk->r",pop["weights"],method["policy"],pop["final_D_replicates"]) == pytest.approx(method["replicates"])
    # Perturb final outcomes only: no baseline or learned policy may change.
    import adaptive_mdlm.router_study as study
    run_cfg = config.load(run/"config.yaml")
    eval_cfg = config.load(run/"frozen_evaluation/config.yaml")
    _,table = selection_data(source,cfg)
    original_table = study.score_table
    def altered_final(c,directory,phase,identity):
        values,names = original_table(c,directory,phase,identity)
        return (values*.8 if phase == "final" else values),names
    with monkeypatch.context() as patch:
        patch.setattr(study,"score_table",altered_final)
        evaluate_policies(run_cfg,run,table,source_cfg,eval_cfg,run/"frozen_evaluation")
    changed = json.loads((run/"router_results.json").read_text())
    for population,population_data in result["populations"].items():
        for grid,grid_data in population_data["grids"].items():
            for left,right in zip(grid_data["frontier"],changed["populations"][population]["grids"][grid]["frontier"]):
                for kind in left["methods"]:
                    assert left["methods"][kind]["policy"] == right["methods"][kind]["policy"]
    evaluate_policies(run_cfg,run,table,source_cfg,eval_cfg,run/"frozen_evaluation")
    routed = route_from_run(run,[.12,.7],2,301)
    assert np.allclose(np.sum(routed["probabilities"],axis=1),1)
    for b in [2,2.35]:
        calibrated = route_from_run(run,result["populations"]["grid"]["x"],b,301)
        assert np.asarray(result["populations"]["grid"]["weights"]) @ np.asarray(calibrated["expected_K"]) == pytest.approx(b,abs=1e-7)
    generated = generate_routed(run,tmp_path/"samples",[.12,.7],2,count=16,device="cpu")
    assert generated["expected_mean_cost"] > 0
    with np.load(tmp_path/"samples/samples.npz") as sampled:
        assert sampled["samples"].shape == (32,5)
        assert set(sampled["budgets"]) <= {1,2,3,4}
    assert "mixture" in json.loads((tmp_path/"samples/sampling.json").read_text())["metric_convention"]
    # Resume and offline reports do not regenerate samples.
    cell = run/"frozen_evaluation/evaluation/final/standard/r0_x0_k1.npz"
    cell_hash = digest(cell)
    run_router_study(cfg,output,tmp_path/"source")
    assert digest(cell) == cell_hash
    report_router_study(output)
    assert (output/"standard_unseen_compute_gain.png").exists()
    assert before == {str(p.relative_to(source)):digest(p) for p in source.rglob("*") if p.is_file()}
    # Predeclared loss ablation reuses the same completed evaluation read-only.
    ablation = deepcopy(cfg)
    ablation["router"]["loss"] = "marginal"
    shared_before = {str(p.relative_to(output)):digest(p) for p in output.rglob("*") if p.is_file()}
    run_router_study(ablation,tmp_path/"marginal",tmp_path/"source",evaluation_root=output)
    assert not (tmp_path/"marginal/learned/p11_t101/frozen_evaluation").exists()
    assert shared_before == {str(p.relative_to(output)):digest(p) for p in output.rglob("*") if p.is_file()}
    # Scientific config changes cannot reuse an output directory.
    with pytest.raises(ValueError,match="config differs"):
        run_router_study(ablation,output,tmp_path/"source",stage="train")


def test_router_training_resume_matches_uninterrupted(tmp_path,monkeypatch):
    cfg = router_cfg()
    table = {"costs":np.array([1,2,3,4]),"xs":np.array([0.,.5,1.]),"weights":np.ones(3)/3,
             "train":np.array([[.1,.09,.08,.07],[.3,.2,.15,.1],[.8,.5,.3,.1]]),"selection_scores_sha256":"test"}
    table["validation"] = table["train"].copy()
    train_router(cfg,tmp_path/"full",table,301)
    import adaptive_mdlm.router_study as study
    original = study.atomic_torch
    calls = []
    def interrupted(path,value):
        if str(path).endswith("last.pt"):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("interrupt")
        original(path,value)
    monkeypatch.setattr(study,"atomic_torch",interrupted)
    with pytest.raises(RuntimeError,match="interrupt"):
        train_router(cfg,tmp_path/"resumed",table,301)
    monkeypatch.setattr(study,"atomic_torch",original)
    train_router(cfg,tmp_path/"resumed",table,301)
    a,b = [torch.load(tmp_path/name/"routers/r301/best.pt",weights_only=False) for name in ["full","resumed"]]
    assert all(torch.equal(a["model"][k],b["model"][k]) for k in a["model"])
    assert json.loads((tmp_path/"full/routers/r301/history.json").read_text()) == json.loads((tmp_path/"resumed/routers/r301/history.json").read_text())


def test_offline_router_report_averages_router_seeds_within_models_and_uses_ratio_of_means(tmp_path,monkeypatch):
    cfg = router_cfg()
    config.save(cfg,tmp_path/"config.yaml")
    for p,independent,oracle,learned in [(11,.3,.1,[.15,.19]),(23,.6,.2,[.5,.5])]:
        methods = {"oracle":{"D":oracle},"independent":{"D":independent},"monotone":{"D":oracle},
                   "interpolation":{"D":independent},"mlp_r301":{"D":learned[0]},"mlp_r302":{"D":learned[1]}}
        for method in methods.values():
            method["auxiliary"] = {"window_tv_mean":[method["D"],method["D"]]}
        data = {"sampler":"standard","target":{**cfg["target"],"permutation_seed":p},"router_seeds":[301,302],
                "populations":{"grid":{"grids":{"dense":{"frontier":[{"B":2,"methods":methods}]}}}}}
        run = tmp_path/"learned"/f"p{p}_t101"
        run.mkdir(parents=True)
        (run/"router_results.json").write_text(json.dumps(data))
    monkeypatch.setattr("adaptive_mdlm.router_study.plot_router_study",lambda *args:None)
    report_router_study(tmp_path)
    summary = json.loads((tmp_path/"router_summary.json").read_text())
    learned = next(r for r in summary["frontiers"] if r["family"] == "learned")
    assert learned["models"] == 2
    assert learned["D"] == pytest.approx(.335)
    assert learned["error_gain"] == pytest.approx(1-.335/.45)
    assert learned["recovered_oracle_gap"] == pytest.approx((.45-.335)/(.45-.15))
    assert learned["gap_seed_ci95"] is not None
