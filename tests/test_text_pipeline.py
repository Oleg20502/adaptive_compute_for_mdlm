"""Scientific invariants and recovery, exercised without CUDA or toy imports."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from adaptive_text import config
from adaptive_text.allocation import evaluate, minimum_compute, optimize
from adaptive_text.analysis import analyze, utility_table
from adaptive_text.backends import MockBackend
from adaptive_text.cli import main
from adaptive_text.collection import collect
from adaptive_text.data import generation_view, prepare, selected
from adaptive_text.io import atomic_jsonl, fingerprint, read_json, read_jsonl
from adaptive_text.scoring import mock_score, score


@pytest.fixture
def cfg():
    result = config.load(overrides=["data.dev_size=8", "data.calibration_size=3", "data.train_size=4",
                                    "data.questions=4", "generation.batch_size=2",
                                    "generation.budgets=[2,4,8]", "sampling.est=2", "sampling.eval=2",
                                    "allocation.budgets=[2,3,4,6,8]", "allocation.bootstrap=40",
                                    "allocation.est_sizes=[1,2]"])
    return result


def test_analytic_oracle_and_cap():
    u = np.array([[0, 1], [1, 1.]])
    oracle = optimize(u, [1, 3], 2, "oracle")
    independent = optimize(u, [1, 3], 2, "independent")
    assert evaluate(oracle, u, [1, 3])[0]["accuracy"] == pytest.approx(1)
    assert evaluate(independent, u, [1, 3])[0]["accuracy"] == pytest.approx(.75)
    assert np.mean(oracle @ [1, 3]) == pytest.approx(2)
    assert np.mean(independent @ [1, 3]) == pytest.approx(2)
    assert np.allclose(independent[0], independent[1])


def test_independent_can_mix_nonadjacent_budgets():
    policy = optimize([[.1, .1, .9], [.1, .1, .9]], [1, 2, 4], 2, "independent")
    assert np.allclose(policy, [[2/3, 0, 1/3]] * 2)


def test_no_forced_spending_and_no_monotonicity():
    for kind in ["independent", "oracle"]:
        policy = optimize([[.8, .1], [.9, .2]], [1, 8], 8, kind)
        assert np.allclose(policy[:, 0], 1)
        assert np.mean(policy @ [1, 8]) == 1
        tied = optimize([[0, 0], [.5, .5]], [1, 8], 8, kind)
        assert np.mean(tied @ [1, 8]) == pytest.approx(1)


def test_inverse_frontier_mixtures_and_no_extrapolation():
    points = [{"mean_nfe": 1, "accuracy": .2}, {"mean_nfe": 4, "accuracy": .8}]
    assert minimum_compute(points, .5) == pytest.approx(2.5)
    assert minimum_compute(points, .1) == 1
    assert minimum_compute(points, .9) is None


def test_question_partitions_and_gold_free_backend(cfg, tmp_path, monkeypatch):
    prepare(cfg, tmp_path)
    parts = [read_jsonl(tmp_path / "data" / f"{name}.jsonl") for name in ["train", "dev", "calibration"]]
    ids = [r["example_id"] for rows in parts for r in rows]
    assert len(ids) == len(set(ids))
    original = MockBackend.generate
    seen = []

    def checked(self, prompts, k, seed):
        assert all(set(p) == {"example_id", "question"} for p in prompts)
        seen.extend(prompts)
        return original(self, prompts, k, seed)

    monkeypatch.setattr(MockBackend, "generate", checked)
    collect(cfg, tmp_path)
    assert seen
    rows, _ = selected(cfg, tmp_path)
    assert generation_view(rows) == [{"example_id": r["example_id"], "question": r["question"]} for r in rows]


def test_duplicate_detection_including_official_test(cfg, tmp_path):
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    atomic_jsonl(train, [{"question": "Compute 1 + 2", "answer": "3"}])
    atomic_jsonl(test, [{"question": "  COMPUTE  1 + 2 ", "answer": "3"}])
    cfg["data"].update(source="local", path=str(train), test_path=str(test))
    with pytest.raises(ValueError, match="Duplicate"):
        prepare(cfg, tmp_path / "run")
    assert (tmp_path / "run" / "duplicate_report.json").exists()


def test_split_tampering_detected(cfg, tmp_path):
    prepare(cfg, tmp_path)
    rows = read_jsonl(tmp_path / "data" / "dev.jsonl")
    rows[0]["gold_answer"] = "999"
    atomic_jsonl(tmp_path / "data" / "dev.jsonl", rows)
    with pytest.raises(ValueError, match="hash mismatch"):
        selected(cfg, tmp_path)


def test_interrupt_resume_identical_to_uninterrupted(cfg, tmp_path, monkeypatch):
    original = MockBackend.generate
    calls = [0]

    def interrupted(self, prompts, k, seed):
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("simulated interruption")
        return original(self, prompts, k, seed)

    run = tmp_path / "interrupted"
    monkeypatch.setattr(MockBackend, "generate", interrupted)
    with pytest.raises(RuntimeError, match="interruption"):
        collect(cfg, run)
    assert len(list((run / "samples").glob("*.jsonl"))) == 2
    monkeypatch.setattr(MockBackend, "generate", original)
    collect(cfg, run, resume=True)
    reference = tmp_path / "reference"
    collect(cfg, reference)
    actual = {p.name: p.read_bytes() for p in (run / "samples").glob("*.jsonl")}
    expected = {p.name: p.read_bytes() for p in (reference / "samples").glob("*.jsonl")}
    assert actual == expected
    with pytest.raises(ValueError, match="--resume"):
        collect(cfg, run)


def test_extend_questions_and_rollouts_keeps_old_results(cfg, tmp_path):
    collect(cfg, tmp_path)
    score(cfg, tmp_path)
    old = {p: p.read_bytes() for folder in ["samples", "scores"]
           for p in (tmp_path / folder).glob("*.jsonl")}
    cfg["data"]["questions"] = 6
    cfg["sampling"]["est"] = 3
    cfg["sampling"]["eval"] = 3
    manifest = collect(cfg, tmp_path, resume=True)
    score(cfg, tmp_path)
    assert all(p.read_bytes() == contents for p, contents in old.items())
    cells = [(p["example_id"], j["K"], j["pool"], j["rollout_id"])
             for j in manifest["jobs"] for p in j["prompts"]]
    assert len(cells) == len(set(cells)) == 6 * 3 * 6
    assert len(set(j["seed"] for j in manifest["jobs"])) == len(manifest["jobs"])
    _, rolls, _, _, _ = utility_table(tmp_path)
    assert rolls["est"].shape == (6, 3, 3)


def test_incompatible_resume_and_corrupt_shard_rejected(cfg, tmp_path):
    collect(cfg, tmp_path)
    changed = deepcopy(cfg)
    changed["generation"]["batch_size"] = 3
    with pytest.raises(ValueError, match="Incompatible"):
        collect(changed, tmp_path, resume=True)
    shard = next((tmp_path / "samples").glob("*.jsonl"))
    shard.write_text('{"broken": true}\n')
    with pytest.raises(ValueError, match="Corrupt"):
        collect(cfg, tmp_path, resume=True)


def test_complete_analysis_and_eval_never_selects_policy(cfg, tmp_path):
    collect(cfg, tmp_path)
    score(cfg, tmp_path)
    report = analyze(cfg, tmp_path)
    before = read_json(tmp_path / "policies.json")
    manifest = read_json(tmp_path / "collection.json")
    for job in manifest["jobs"]:
        if job["pool"] == "eval":
            path = tmp_path / "scores" / f"{job['job_id']}.jsonl"
            rows = read_jsonl(path)
            for row in rows:
                row["correct"] = not row["correct"]
                row["status"] = "correct" if row["correct"] else "wrong_answer"
            atomic_jsonl(path, rows)
    after_report = analyze(cfg, tmp_path)
    assert read_json(tmp_path / "policies.json") == before
    assert report["fixed"][0]["accuracy"] == 1 - after_report["fixed"][0]["accuracy"]
    for kind, points in report["frontiers"].items():
        assert all(p["mean_nfe"] <= p["budget_cap"] + 1e-6 for p in points)
    assert len(list((tmp_path / "plots").glob("*.png"))) == 5


def test_incomplete_or_variable_cost_table_rejected(cfg, tmp_path):
    collect(cfg, tmp_path)
    score(cfg, tmp_path)
    path = next((tmp_path / "scores").glob("*.jsonl"))
    original = path.read_text()
    path.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        utility_table(tmp_path)
    path.write_text(original)
    shard = next((tmp_path / "samples").glob("*.jsonl"))
    rows = read_jsonl(shard)
    rows[0]["actual_nfe"] += 1
    atomic_jsonl(shard, rows)
    score_path = tmp_path / "scores" / shard.name
    scored = read_jsonl(score_path)
    scored[0]["sample_hash"] = fingerprint(rows[0])
    atomic_jsonl(score_path, scored)
    with pytest.raises(ValueError, match="Variable"):
        utility_table(tmp_path)


def test_mock_scorer_does_not_execute_code(tmp_path):
    target = tmp_path / "must_not_exist"
    malicious = f"def simple_math_problem():\n    return __import__('pathlib').Path({str(target)!r}).touch()"
    assert mock_score(malicious, "1")["status"] == "invalid_code"
    assert not target.exists()
    assert mock_score("def simple_math_problem():\n    return -3", "#### -3")["correct"]


def test_real_backend_cannot_use_mock_scoring():
    with pytest.raises(ValueError, match="Mock scoring"):
        config.load(overrides=["backend.kind=sflm"])


def test_cli_and_mock_benchmark(tmp_path):
    args = ["--output", str(tmp_path), "--set", "data.questions=3",
            "--set", "data.dev_size=4", "--set", "data.train_size=0",
            "--set", "data.calibration_size=0", "--set", "allocation.bootstrap=20",
            "--set", "allocation.budgets=[32,64,128]"]
    assert main(["audit", *args]) == 0
    assert main(["benchmark", *args]) == 0
    assert main(["run-oracle-study", *args]) == 0
    assert main(["run-oracle-study", *args, "--resume"]) == 0
    assert read_json(tmp_path / "benchmark.json")["measurements"]
    assert "MOCK DATA" in (tmp_path / "report.md").read_text()
    assert main(["benchmark", *args]) == 1  # Never overwrite a collection's backend metadata.


def test_no_toy_imports():
    for path in (Path(__file__).parents[1] / "src" / "adaptive_text").glob("*.py"):
        assert "adaptive_mdlm" not in path.read_text()
