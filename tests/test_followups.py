from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from adaptive_mdlm import config, experiment
from adaptive_mdlm.checkpoints import initialize
from adaptive_mdlm.diagnostics import diagnose
from adaptive_mdlm.exact import ExactDenoiser, posterior
from adaptive_mdlm.followups import run_followups
from adaptive_mdlm.io import atomic_json, atomic_torch, digest
from adaptive_mdlm.metrics import measure
from adaptive_mdlm.sampling import sample
from adaptive_mdlm.targets import Target
from test_lifecycle import small_cfg


@pytest.mark.parametrize("mode,length,rho", [("chain", 4, 0.9), ("board", 2, 0.9)])
@pytest.mark.parametrize("x", [0.0, 0.7, 1.0])
def test_forward_backward_matches_exhaustive_conditionals(mode, length, rho, x):
    target = Target.create(dict(mode=mode, n=3, length=length, rho_max=rho,
                                permutation_seed=13, permutation_kind="random"))
    states, pmf = target.enumerate_joint(x)
    observed = states[pmf > 0][:4].copy()
    observed[:, ::2] = target.n
    exact = posterior(target, torch.full((len(observed),), x, dtype=torch.float64), torch.tensor(observed)).numpy()
    for i, row in enumerate(observed):
        selected = np.all((row == target.n) | (states == row), axis=1)
        probs = pmf * selected
        probs /= probs.sum()
        for j in range(length):
            marginal = np.bincount(states[:, j], weights=probs, minlength=target.n)
            assert np.allclose(exact[i, j], marginal)


def test_impossible_board_state_and_carry_through():
    target = Target("board", 2, 2, 0.9, np.array([[0, 1]]))
    with pytest.raises(ValueError, match="zero target"):
        posterior(target, torch.ones(1), torch.tensor([[0, 1]]))
    result = ExactDenoiser(target)(torch.tensor([[0, 1]]), torch.zeros(1), torch.ones(1)).exp()
    assert torch.equal(result, torch.tensor([[[1., 0.], [0., 1.]]]))


def test_ideal_balanced_sampler_matches_target():
    target = Target.create(dict(mode="chain", n=3, length=7, rho_max=0.9,
                                permutation_seed=13, permutation_kind="random"))
    result = sample(ExactDenoiser(target), torch.full((30000,), 1.0), 3, "controlled",
                    torch.Generator().manual_seed(73))
    scores, _ = measure(target, 1.0, result.samples.numpy(), [1, 2, 4], [1/3]*3)
    assert scores["D"] < 0.02
    assert scores["window_tv_mean"] < 0.025
    assert result.nfe == 3


def test_continuation_matches_uninterrupted_and_does_not_write_source(tmp_path):
    source_cfg = small_cfg("chain")
    config.validate(source_cfg)
    source = tmp_path / "source"
    experiment.train(source_cfg, source)
    before = {p.name: digest(p) for p in source.iterdir() if p.is_file()}
    extended = deepcopy(source_cfg)
    extended["training"].update(updates=12, checkpoint_steps=[6, 9, 12])
    destination = tmp_path / "continued"
    initialize(extended, destination, source, continuation=True)
    experiment.train(extended, destination)
    initialize(extended, destination, source, continuation=True)
    assert {p.name: digest(p) for p in source.iterdir() if p.is_file()} == before
    experiment.train(extended, tmp_path / "full")
    continued = torch.load(destination / "last.pt", weights_only=False)
    full = torch.load(tmp_path / "full" / "last.pt", weights_only=False)
    assert continued["history"] == full["history"]
    assert all(torch.equal(continued["model"][key], full["model"][key]) for key in full["model"])
    for step in [6, 9, 12]:
        assert torch.load(destination / "checkpoints" / f"step_{step}.pt", weights_only=False)["step"] == step
    changed = deepcopy(extended)
    changed["training"]["lr"] *= 2
    with pytest.raises(ValueError, match="preserve"):
        initialize(changed, tmp_path / "bad", source, continuation=True)
    view = tmp_path / "view"
    initialize(extended, view, destination, "checkpoints/step_6.pt")
    with pytest.raises(ValueError, match="Frozen"):
        experiment.train(extended, view)


def test_exact_denoising_probe_has_zero_excess(tmp_path, monkeypatch):
    cfg = small_cfg("chain")
    cfg["diagnostics"].update(samples=64, replicates=2, batch_size=32, trajectory_samples=16)
    config.validate(cfg)
    run, target = experiment.prepare(cfg, tmp_path)
    atomic_torch(run / "best.pt", {"model": {}, "step": 6})
    atomic_json(run / "training_complete.json", {"best_sha256": digest(run / "best.pt")})
    monkeypatch.setattr("adaptive_mdlm.diagnostics.make_model", lambda cfg: ExactDenoiser(target))
    diagnose(cfg, run)
    output = json.loads((run / "diagnostics.json").read_text())
    for row in output["random_mask_probes"]:
        assert abs(row["weighted_KL"]) < 1e-6
        assert row["masked_TV"] < 1e-6


def test_cpu_followup_lifecycle_all_stages(tmp_path):
    cfg = small_cfg("chain")
    cfg["evaluation"].update(samples=48, replicates=2, fresh_x_count=0, budgets=[1, 2, 4, 5, 8],
                             frontier_points=3)
    cfg["diagnostics"].update(samples=32, replicates=2, batch_size=16, trajectory_samples=16)
    cfg["followup"].update(source_updates=6, permutation_seeds=[11], training_seeds=[101],
                           milestones=[6, 12], variants=["rho_0.5"])
    config.validate(cfg)
    root = tmp_path / "original"
    experiment.train(cfg, root / "chain" / "p11_t101")
    extended = deepcopy(cfg)
    extended["training"].update(updates=12, checkpoint_steps=[6, 9, 12])
    output = tmp_path / "followup"
    run_followups(extended, output, root, "all")
    assert (output / "comparison.json").exists()
    paired = json.loads((output / "paired_convergence.json").read_text())
    assert paired and all(row["from"] == "step_6" and row["to"] == "step_12" for row in paired)
    aggregate = json.loads((output / "paired_convergence_summary.json").read_text())
    assert aggregate and all(row["ci95"] is None for row in aggregate)
    ideal = output / "sampler" / "exact_target" / "p11"
    assert not (ideal / "best.pt").exists()
    assert not (ideal / "training.json").exists()
    with np.load(ideal / "evaluation" / "final" / "ideal_controlled" / "r0_x0_k5.npz") as cell:
        assert cell["neural_nfe"] == 0
        assert cell["exact_conditioning_calls"] == 5
    # Stage resume doesn't reinitialize the progressed continuation checkpoint.
    resumed_before = digest(output / "training" / "continuation" / "p11_t101" / "last.pt")
    run_followups(extended, output, root, "convergence")
    assert digest(output / "training" / "continuation" / "p11_t101" / "last.pt") == resumed_before
