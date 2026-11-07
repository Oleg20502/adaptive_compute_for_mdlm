"""Reconstruct policies and independent evaluation from complete raw shards."""

from collections import Counter
from contextlib import nullcontext
import csv
import io
from pathlib import Path

import numpy as np

from .allocation import evaluate, minimum_compute, optimize
from .collection import exclusive, shard_rows
from .io import atomic_json, atomic_text, environment, read_json, read_jsonl
from .scoring import validate_scores


def utility_table(output):
    output = Path(output)
    manifest = read_json(output / "collection.json")
    scorer = read_json(output / "scoring.json")
    ids = manifest["example_ids"]
    ks = manifest["identity"]["generation"]["budgets"]
    index = {key: i for i, key in enumerate(ids)}
    shape = (len(ids), len(ks))
    rollouts = {pool: np.full((*shape, manifest["rollouts"][pool]), -1, dtype=np.int8)
                for pool in ["est", "eval"]}
    cost_sets = {k: set() for k in ks}
    statuses = Counter()
    flags = Counter()
    for job in manifest["jobs"]:
        samples = shard_rows(output, job, manifest["experiment_id"])
        path = output / "scores" / f"{job['job_id']}.jsonl"
        if samples is None or not path.exists():
            raise ValueError("Incomplete collection/scoring: every question/K/pool/rollout is required")
        scores = read_jsonl(path)
        validate_scores(scores, samples, scorer["scorer_id"])
        for sample, score in zip(samples, scores):
            i, j, r = index[sample["example_id"]], ks.index(sample["K"]), sample["rollout_id"]
            cell = rollouts[sample["pool"]]
            if cell[i, j, r] != -1:
                raise ValueError("Duplicate scoring cell")
            cell[i, j, r] = int(score["correct"])
            cost_sets[sample["K"]].add(sample["actual_nfe"])
            statuses[score["status"]] += 1
            flags["remaining_mask"] += int(sample.get("contains_mask") is True)
            flags["prefix_changed"] += int(sample.get("prefix_preserved") is False)
    if any(np.any(value < 0) for value in rollouts.values()):
        raise ValueError("Utility table has missing cells")
    if any(len(values) != 1 for values in cost_sets.values()):
        raise ValueError("Variable per-question/output NFE: scalar per-K allocation cost is unsupported")
    costs = np.array([next(iter(cost_sets[k])) for k in ks], dtype=float)
    return manifest, rollouts, costs, dict(statuses), dict(flags)


def ci(values, weights):
    return np.quantile(weights @ values, [0.025, 0.975]).tolist()


def analyze(cfg, output, *, _locked=False):
    output = Path(output)
    if read_json(output/'collection.json').get('identity', {}).get('generation', {}).get('sampler')=='confidence_categorical':
        from .mdlm_stochastic_analysis import analyze as stochastic_confidence_analyze
        return stochastic_confidence_analyze(cfg,output,_locked=_locked)
    if read_json(output/'collection.json').get('identity', {}).get('protocol') == 'deterministic':
        from .deterministic_analysis import analyze as deterministic_analyze
        return deterministic_analyze(cfg, output, _locked=_locked)
    # The streaming orchestrator holds the same writer lock across all stages.
    with nullcontext() if _locked else exclusive(output):
        if min(read_json(output / "collection.json")["rollouts"].values()) < 1:
            raise ValueError("Oracle analysis requires positive est and eval pools")
        manifest, rollouts, costs, statuses, flags = utility_table(output)
        ks = manifest["identity"]["generation"]["budgets"]
        est, test = rollouts["est"].mean(axis=2), rollouts["eval"].mean(axis=2)
        n, m = est.shape
        rng = np.random.default_rng(cfg["allocation"]["seed"])
        # Shared bootstrap weights keep all comparisons paired by question.
        weights = rng.multinomial(n, np.full(n, 1 / n), size=cfg["allocation"]["bootstrap"]) / n
        report = {"experiment_id": manifest["experiment_id"], "backend": manifest["identity"]["backend"]["kind"],
                  "questions": n, "K": ks, "actual_costs": costs.tolist(),
                  "rollouts": manifest["rollouts"], "statuses": statuses, "flags": flags,
                  "fixed": [], "frontiers": {"independent": [], "oracle": []},
                  "sensitivity": [], "skipped_cost_caps": [],
                  "uncertainty": "Question bootstrap conditional on est-selected policies; not a CI for true oracle headroom.",
                  "inverse_frontier": "Descriptive convex envelope of eval outcomes; never use to tune deployment on test."}
        policies = {"example_ids": manifest["example_ids"], "K": ks, "frontiers": {}}
        count_rows = []
        for i, example_id in enumerate(manifest["example_ids"]):
            for j, k in enumerate(ks):
                count_rows.append({"example_id": example_id, "K": k, "actual_nfe": costs[j],
                                   **{f"{pool}_{name}": int((rollouts[pool][i, j].sum() if name == "successes"
                                              else rollouts[pool].shape[2]))
                                      for pool in ["est", "eval"] for name in ["successes", "count"]}})
        atomic_json(output / "utility_counts.json", count_rows)
        for j, k in enumerate(ks):
            report["fixed"].append({"K": k, "accuracy": float(test[:, j].mean()),
                                    "selection_accuracy": float(est[:, j].mean()),
                                    "accuracy_ci": ci(test[:, j], weights), "mean_nfe": float(costs[j])})
        for cap in cfg["allocation"]["budgets"]:
            if cap < min(costs) - 1e-9:
                report["skipped_cost_caps"].append(cap)
                continue
            selected = {}
            policies["frontiers"][str(cap)] = {}
            for kind in ["independent", "oracle"]:
                policy = optimize(est, costs, cap, kind)
                point, per_question = evaluate(policy, test, costs)
                point.update({"budget_cap": cap, "accuracy_ci": ci(per_question, weights),
                              "selection_accuracy": float(np.mean(np.sum(policy * est, axis=1)))})
                report["frontiers"][kind].append(point)
                policies["frontiers"][str(cap)][kind] = policy.tolist()
                selected[kind] = per_question
            gap = selected["oracle"] - selected["independent"]
            report["frontiers"]["oracle"][-1].update(
                {"accuracy_gain": float(gap.mean()), "gain_ci": ci(gap, weights)})
        if not report["frontiers"]["oracle"]:
            raise ValueError("All requested cost caps are infeasible for measured NFE")
        for s in sorted(set(cfg["allocation"]["est_sizes"])):
            if s > rollouts["est"].shape[2]:
                continue
            utility = rollouts["est"][:, :, :s].mean(axis=2)
            for cap in cfg["allocation"]["budgets"]:
                if cap < min(costs) - 1e-9:
                    continue
                independent = optimize(utility, costs, cap, "independent")
                oracle = optimize(utility, costs, cap, "oracle")
                delta = np.sum((oracle - independent) * test, axis=1)
                report["sensitivity"].append({"est_samples": s, "budget_cap": cap,
                                               "accuracy_gain": float(delta.mean()), "gain_ci": ci(delta, weights)})
        # Marginal utility differences remain noisy; independent-half covariance
        # estimates heterogeneity without adding Bernoulli variance in expectation.
        report["marginal_gains"] = []
        for j in range(m - 1):
            item = {"K_low": ks[j], "K_high": ks[j + 1],
                    "est_gains": (est[:, j + 1] - est[:, j]).tolist(),
                    "eval_gains": (test[:, j + 1] - test[:, j]).tolist()}
            s = rollouts["est"].shape[2] // 2
            if s and n > 1:
                first = rollouts["est"][:, :, :s].mean(axis=2)
                second = rollouts["est"][:, :, s:2*s].mean(axis=2)
                item["independent_half_gain_covariance"] = float(np.cov(
                    first[:, j + 1] - first[:, j], second[:, j + 1] - second[:, j], ddof=1)[0, 1])
            report["marginal_gains"].append(item)
        families = {kind: report["fixed"] + points for kind, points in report["frontiers"].items()}
        low = min(p["accuracy"] for points in families.values() for p in points)
        high = min(max(p["accuracy"] for p in points) for points in families.values())
        inverse = []
        for target in np.linspace(low, high, 101):
            independent = minimum_compute(families["independent"], target)
            oracle = minimum_compute(families["oracle"], target)
            if independent is None or oracle is None:
                continue
            inverse.append({"accuracy": float(target), "independent_compute": independent,
                            "oracle_compute": oracle, "compute_savings": 1 - oracle / independent,
                            "speedup": independent / oracle})
        report["compute_for_accuracy"] = inverse
        report["analysis_config"] = cfg["allocation"]
        report["analysis_environment"] = environment()
        report["scorer_id"] = read_json(output / "scoring.json")["scorer_id"]
        atomic_json(output / "policies.json", policies)
        atomic_json(output / "analysis.json", report)
        fields = ["family", "budget_cap", "mean_nfe", "accuracy", "accuracy_lo", "accuracy_hi"]
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for family, points in report["frontiers"].items():
            for point in points:
                writer.writerow({"family": family, "budget_cap": point["budget_cap"],
                                 "mean_nfe": point["mean_nfe"], "accuracy": point["accuracy"],
                                 "accuracy_lo": point["accuracy_ci"][0], "accuracy_hi": point["accuracy_ci"][1]})
        atomic_text(output / "frontier.csv", stream.getvalue())
        from .plots import plot_report
        plot_report(report, output / "plots")
        gaps = report["frontiers"]["oracle"]
        best = max(gaps, key=lambda p: p["accuracy_gain"])
        text = (f"# Text oracle experiment\n\nBackend: {report['backend']}; questions: {n}.\n\n"
                f"K: {ks}; measured NFE: {costs.tolist()}.\n\n"
                f"Largest exploratory measured gain: {100*best['accuracy_gain']:.2f} percentage points "
                f"at cost cap {best['budget_cap']}. This is not a preselected headline.\n\n"
                "Policies selected on est; quality measured on independent eval rollouts. "
                "Oracle is a finite-sample approximation, not a certified upper bound. "
                "Confidence intervals condition on selection samples.\n\n"
                "Compute-for-accuracy is a descriptive eval envelope. Router/scorer overhead "
                "is not counted as DLM NFE. No learned router is trained.\n\n")
        if report["backend"] == "mock":
            text += "**MOCK DATA: pipeline check only; no scientific model result.**\n"
        atomic_text(output / "report.md", text)
        return report
