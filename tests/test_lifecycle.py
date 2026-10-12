from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from adaptive_mdlm import config, experiment
from adaptive_mdlm.analysis import allocate, report
from adaptive_mdlm.cli import suite_configs
from adaptive_mdlm.io import digest, seed_for


def small_cfg(mode="board"):
    return next(cfg for name, cfg in suite_configs(deepcopy(config.DEFAULTS), "smoke") if name == mode)


def test_named_stream_separation():
    assert seed_for(7, "selection", 1) == seed_for(7, "selection", 1)
    assert seed_for(7, "selection", 1) != seed_for(7, "final", 1)


def test_training_resume_matches_uninterrupted(tmp_path, monkeypatch):
    cfg = small_cfg()
    config.validate(cfg)
    experiment.train(cfg, tmp_path / "full")
    original = experiment.validation_loss
    calls = []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")
        return original(*args)

    monkeypatch.setattr(experiment, "validation_loss", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        experiment.train(cfg, tmp_path / "resumed")
    monkeypatch.setattr(experiment, "validation_loss", original)
    experiment.train(cfg, tmp_path / "resumed")
    full = torch.load(tmp_path / "full" / "last.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resumed" / "last.pt", weights_only=False)
    for key in full["model"]:
        assert torch.equal(full["model"][key], resumed["model"][key])
    assert full["history"] == resumed["history"]
    # Completion-marker recovery must not force a new training run.
    marker = tmp_path / "resumed" / "training_complete.json"
    marker.unlink()
    experiment.train(cfg, tmp_path / "resumed")
    assert marker.exists()


@pytest.mark.parametrize("mode", ["board", "chain"])
def test_complete_cpu_lifecycle_and_resume(tmp_path, mode):
    cfg = small_cfg(mode)
    cfg["evaluation"].update(samples=64, fresh_x_count=1, frontier_points=3)
    config.validate(cfg)
    experiment.validate_target(cfg, tmp_path)
    experiment.train(cfg, tmp_path)
    before = digest(tmp_path / "best.pt")
    experiment.evaluate(cfg, tmp_path)
    assert digest(tmp_path / "best.pt") == before
    selection = experiment.cell_path(tmp_path, "selection", "controlled", 0, 1, 1)
    final = experiment.cell_path(tmp_path, "final", "controlled", 0, 1, 1)
    assert not np.array_equal(np.load(selection)["samples"], np.load(final)["samples"])
    with np.load(final) as data:
        original_cell = {key: data[key] for key in data.files if key != "latency_seconds"}
    # Remove one generated cell to exercise partial evaluation recovery.
    final.unlink()
    experiment.evaluate(cfg, tmp_path)
    with np.load(final) as data:
        for key, value in original_cell.items():
            assert np.array_equal(value, data[key])
    cell_hash = digest(final)
    experiment.evaluate(cfg, tmp_path)
    assert digest(final) == cell_hash
    allocate(cfg, tmp_path)
    data = json.loads((tmp_path / "allocation.json").read_text())
    for sampler in data["samplers"].values():
        for curves in sampler["frontiers"].values():
            for entry in curves:
                assert entry["actual_nfe"] == pytest.approx(entry["budget"])
                assert len(entry["final_replicates"]) == 2
    report(cfg, tmp_path)
    assert (tmp_path / "report" / "README.md").exists()
    assert len(list((tmp_path / "report").glob("*.png"))) >= 20
    # Config changes cannot silently reuse cached generated samples.
    changed = deepcopy(cfg)
    changed["evaluation"]["samples"] += 1
    with pytest.raises(ValueError, match="config differs"):
        experiment.evaluate(changed, tmp_path)


def test_invalid_config_rejected():
    cfg = small_cfg("chain")
    cfg["evaluation"]["lag_weights"] = [1, 1, 1]
    with pytest.raises(ValueError, match="lag weights"):
        config.validate(cfg)


def test_suite_contains_required_ablations():
    runs = list(suite_configs(deepcopy(config.DEFAULTS), "ablations"))
    assert len(runs) == 70
    for _, cfg in runs:
        config.validate(cfg)
    names = [name for name, _ in runs]
    assert any("chain_capacity" in n for n in names)
    assert any("chain_length_32" in n for n in names)
    assert any("board_permutation_kind_identity" in n for n in names)
    assert len([name for name in names if "chain_permutation_kind_identity" in name]) == 2
