from copy import deepcopy
import json

import numpy as np
import pytest

from adaptive_mdlm import config, experiment
from adaptive_mdlm.budget_study import relative_gain, report_study, run_study, solve_grids, validate_study
from adaptive_mdlm.io import digest
from test_lifecycle import small_cfg


def tiny_cfg():
    cfg = small_cfg("chain")
    cfg["evaluation"].update(seed=9001, budgets=[1, 2, 3, 4], samplers=["standard"],
                             samples=32, replicates=2, fresh_x_count=0, batch_size=32,
                             mean_budgets=[2, 3, 4], frontier_points=4, bootstrap_samples=30)
    cfg["budget_study"].update(permutation_seeds=[11], training_seeds=[101], grids=[
        {"name": "sparse", "budgets": [1, 4]}, {"name": "dense", "budgets": [1, 2, 3, 4]}])
    config.validate(cfg)
    return cfg


def test_new_k_can_help_baseline_more_and_reduce_relative_gain():
    cfg = tiny_cfg()
    cfg["evaluation"].update(x_grid=[0., 1.], x_weights=[.5, .5])
    # Monotonic errors. K=2 already solves both conditions nearly equally well.
    # Sparse oracle helps high-x cases; dense uniform K=2 removes that advantage.
    errors = np.array([[.2, .05, .04, 0.], [.8, .05, .04, 0.]])
    result = solve_grids(errors, np.stack([errors, errors]), [1, 2, 3, 4], cfg)
    sparse = next(e for e in result["grids"]["sparse"]["frontier"] if e["B"] == 2)
    dense = next(e for e in result["grids"]["dense"]["frontier"] if e["B"] == 2)
    assert sparse["policies"]["independent"]["final_D"] == pytest.approx(1/3)
    assert sparse["relative_gain"] == pytest.approx(.3)
    assert dense["policies"]["independent"]["final_D"] == pytest.approx(.05)
    assert dense["relative_gain"] == pytest.approx(0)
    change = next(e for e in result["comparisons"] if e["B"] == 2)
    assert change["delta_relative_gain_pp"] == pytest.approx(-30)
    assert change["delta_independent"] > change["delta_oracle"] > 0


def test_selection_policies_unchanged_by_final_and_costs_matched():
    cfg = tiny_cfg()
    selection = np.array([[.1,.08,.07,.06], [.5,.3,.2,.1], [.8,.6,.3,.1]])
    final = np.stack([selection, selection * 1.01])
    first = solve_grids(selection, final, [1,2,3,4], cfg)
    second = solve_grids(selection, final[:, ::-1] * .5, [1,2,3,4], cfg)
    for name, grid in first["grids"].items():
        for e, changed in zip(grid["frontier"], second["grids"][name]["frontier"]):
            for family, policy in e["policies"].items():
                assert policy["policy"] == changed["policies"][family]["policy"]
                assert policy["actual_cost"] == pytest.approx(e["B"])
    assert relative_gain([0,0], [0,0]) is None


def test_grid_validation_and_no_extrapolation():
    cfg = tiny_cfg()
    validate_study(cfg)
    bad = deepcopy(cfg)
    bad["budget_study"]["grids"][1]["budgets"] = [1,2,3]
    with pytest.raises(ValueError, match="nested"):
        validate_study(bad)
    cfg["budget_study"]["grids"] = [
        {"name": "small", "budgets": [1,2]}, {"name": "all", "budgets": [1,2,3,4]}]
    validate_study(cfg)
    errors = np.array([[.4,.3,.2,.1]]*3)
    result = solve_grids(errors, np.stack([errors]*2), [1,2,3,4], cfg)
    assert all(e["B"] <= 2 for e in result["grids"]["small"]["frontier"])
    assert all(e["B"] <= 2 for e in result["comparisons"])


def test_budget_study_cpu_full_lifecycle_without_training_or_source_mutations(tmp_path, monkeypatch):
    source_cfg = small_cfg("chain")
    config.validate(source_cfg)
    source = tmp_path / "source/convergence/best_final/p11_t101"
    experiment.train(source_cfg, source)
    before = {p.name: digest(p) for p in source.iterdir() if p.is_file()}
    cfg = tiny_cfg()
    output = tmp_path / "study"
    monkeypatch.setattr(experiment, "train", lambda *args: pytest.fail("Dense study must not train"))
    run_study(cfg, output, tmp_path / "source")
    assert before == {p.name: digest(p) for p in source.iterdir() if p.is_file()}
    learned = output / "learned/p11_t101"
    result = json.loads((learned / "budget_study.json").read_text())
    assert not (learned / "last.pt").exists()
    for e in result["samplers"]["standard"]["grids"]["dense"]["frontier"]:
        for family in e["policies"].values():
            assert "mixture_D" in family
    # Vectorized mixture diagnostic agrees with the established histogram metric.
    from adaptive_mdlm.metrics import mixture_score
    from adaptive_mdlm.targets import Target
    target = Target.create(cfg["target"])
    entry = next(e for e in result["samplers"]["standard"]["grids"]["dense"]["frontier"] if e["B"] == 2)
    policy = entry["policies"]["oracle"]
    expected_mixture = 0.0
    for i, x in enumerate(cfg["evaluation"]["x_grid"]):
        counts = []
        for k in cfg["evaluation"]["budgets"]:
            with np.load(learned / f"evaluation/final/standard/r0_x{i}_k{k}.npz") as cell:
                counts.append({key: cell[key] for key in cell.files if key in {"marginal", "window"} or key.startswith("pair_")})
        expected_mixture += cfg["evaluation"]["x_weights"][i] * mixture_score(
            target, x, counts, policy["policy"][i], cfg["evaluation"]["lags"], cfg["evaluation"]["lag_weights"])["D"]
    assert policy["mixture_replicates"][0] == pytest.approx(expected_mixture)
    assert not (output / "exact/p11/best.pt").exists()
    assert (output / "summary.json").exists() and (output / "standard_grids.png").exists()
    cell = learned / "evaluation/final/standard/r0_x0_k4.npz"
    cell_hash = digest(cell)
    run_study(cfg, output, tmp_path / "source", backend="learned")
    assert digest(cell) == cell_hash
    report_study(output)
    # Check all real K up to 16 are accepted by the production preset.
    dense = config.load("configs/dense16.yaml")
    validate_study(dense)
    assert dense["evaluation"]["budgets"] == list(range(1,17))


def test_offline_report_uses_ratio_of_mean_errors_and_paired_model_intervals(tmp_path):
    cfg = tiny_cfg()
    cfg["evaluation"].update(x_grid=[0.,1.], x_weights=[.5,.5])
    matrices = [np.array([[.2,.05,.04,0.],[.8,.05,.04,0.]]),
                np.array([[.4,.2,.1,.05],[.4,.2,.1,.05]])]
    expected = []
    for seed, errors in zip([101,202], matrices):
        c = deepcopy(cfg)
        c["training"]["seed"] = seed
        final = np.stack([errors,errors])
        analysis = solve_grids(errors, final, [1,2,3,4], c)
        entry = next(e for e in analysis["grids"]["sparse"]["frontier"] if e["B"] == 2)
        expected.append([entry["policies"]["oracle"]["final_D"], entry["policies"]["independent"]["final_D"]])
        analysis.update(final_D_replicates=final.tolist(), fixed=[{"K": k} for k in [1,2,3,4]])
        run = tmp_path / "learned" / f"p11_t{seed}"
        run.mkdir(parents=True)
        config.save(c, run / "config.yaml")
        (run / "budget_study.json").write_text(json.dumps({"target": c["target"], "samplers": {"standard": analysis},
            "target_sampling_floor": {"D": [[.01,.01],[.01,.01]]}}))
    report_study(tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())
    sparse = next(r for r in result["frontiers"] if r["grid"] == "sparse" and r["B"] == 2)
    expected = np.array(expected)
    ratio = 1 - expected[:,0].mean()/expected[:,1].mean()
    assert sparse["relative_gain"] == pytest.approx(ratio)
    assert sparse["relative_gain"] != pytest.approx(np.mean(1-expected[:,0]/expected[:,1]))
    assert sparse["relative_gain_seed_ci95"] is not None
    change = next(r for r in result["grid_changes"] if r["B"] == 2)
    assert change["delta_relative_gain_pp_seed_ci95"] is not None
    assert change["delta_relative_gain_pp"] < 0
