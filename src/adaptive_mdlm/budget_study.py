"""Nested budget grids from one frozen-model evaluation, with paired estimates."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from . import config
from .allocation import expected, optimize
from .checkpoints import initialize
from .experiment import cell_path, evaluate, evaluation_identity, prepare
from .io import atomic_json, digest, rng


def validate_study(cfg):
    config.validate(cfg)
    study, ev = cfg["budget_study"], cfg["evaluation"]
    if cfg["target"]["mode"] != "chain" or ev["samplers"] != ["standard"]:
        raise ValueError("Budget study uses chain and samplers=[standard]; ideal_standard is added by the backend runner")
    for key in ["permutation_seeds", "training_seeds"]:
        seeds = study[key]
        if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, int) or s < 0 for s in seeds):
            raise ValueError(f"Invalid budget_study.{key}")
    if not study["backends"] or len(set(study["backends"])) != len(study["backends"]) or not set(study["backends"]) <= {"learned", "exact"}:
        raise ValueError("Budget-study backends must be learned and/or exact")
    grids = study["grids"]
    names, previous = set(), set()
    if len(grids) < 2:
        raise ValueError("At least two nested grids are required")
    for grid in grids:
        name, ks = grid["name"], grid["budgets"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Grid names must be nonempty and unique")
        if (not ks or ks != sorted(set(ks)) or any(not isinstance(k, int) or k < 1 for k in ks)
                or not set(ks) <= set(ev["budgets"]) or not previous <= set(ks)):
            raise ValueError("Grids must be sorted positive subsets of evaluated K and nested in the listed order")
        names.add(name)
        previous = set(ks)
    if previous != set(ev["budgets"]):
        raise ValueError("Last grid must include every evaluated K")


def relative_gain(oracle, independent):
    baseline = float(np.mean(independent))
    return None if baseline <= 0 else float(1 - np.mean(oracle) / baseline)


def bootstrap_stat(function, vectors, indices):
    samples = [function(*(np.asarray(v)[i] for v in vectors)) for i in indices]
    valid = [s for s in samples if s is not None and np.isfinite(s)]
    return None if len(indices[0]) < 2 or len(valid) != len(samples) else np.quantile(valid, [.025, .975]).tolist()


def solve_grids(selection, final, costs, cfg, auxiliary=None, mixture=None):
    """Pure allocation: policies depend only on selection, never on final.

    final: [replicate,x,K]. auxiliary has arrays of that same shape. mixture,
    when provided, maps a full [x,K] policy to per-replicate mixture-distribution D.
    """
    selection, final, costs = np.asarray(selection), np.asarray(final), np.asarray(costs)
    ev = cfg["evaluation"]
    weights = np.asarray(ev["x_weights"])
    bs = sorted(set(np.linspace(costs[0], costs[-1], ev["frontier_points"]).tolist() + ev["mean_budgets"]))
    boot = {b: rng(ev["seed"], "budget-study-bootstrap", b).integers(
        len(final), size=(ev["bootstrap_samples"], len(final))) for b in bs}
    result = {"grids": {}, "comparisons": []}
    for grid in cfg["budget_study"]["grids"]:
        subset = np.array([list(costs).index(k) for k in grid["budgets"]])
        ks = costs[subset]
        entries, caps = [], []
        for b in bs:
            if not ks[0] <= b <= ks[-1]:
                continue
            families = {}
            for kind in ["oracle", "independent", "monotone"]:
                partial = optimize(selection[:, subset], ks, b, kind, weights)
                policy = np.zeros_like(selection, dtype=float)
                policy[:, subset] = partial
                values = np.einsum("x,xk,rxk->r", weights, policy, final)
                actual = expected(np.broadcast_to(costs, selection.shape), policy, weights)
                if not np.isclose(actual, b, atol=1e-7):
                    raise AssertionError("Matched-budget policy does not attain its requested cost")
                record = {"policy": partial.tolist(), "actual_cost": actual,
                          "budget_fractions": (weights @ partial).tolist(),
                          "selection_D": expected(selection, policy, weights), "final_D": float(values.mean()),
                          "replicates": values.tolist(),
                          "ci95": bootstrap_stat(lambda v: float(v.mean()), [values], boot[b]),
                          "auxiliary": {key: np.einsum("x,xk,rxk->r", weights, policy, array).tolist()
                                        for key, array in (auxiliary or {}).items()}}
                if mixture is not None:
                    mixed = mixture(policy)
                    record.update(mixture_D=float(np.mean(mixed)), mixture_replicates=np.asarray(mixed).tolist())
                families[kind] = record
            oracle = families["oracle"]["replicates"]
            independent = families["independent"]["replicates"]
            gap = np.array(independent) - oracle
            entries.append({"B": b, "policies": families, "absolute_gap": float(gap.mean()),
                            "gap_ci95": bootstrap_stat(lambda v: float(v.mean()), [gap], boot[b]),
                            "relative_gain": relative_gain(oracle, independent),
                            "relative_gain_ci95": bootstrap_stat(relative_gain, [oracle, independent], boot[b])})
            if b in ev["mean_budgets"]:
                policy = optimize(selection[:, subset], ks, b, weights=weights, exact=False)
                caps.append({"B_cap": b, "policy": policy.tolist(),
                             "actual_cost": expected(np.broadcast_to(ks, policy.shape), policy, weights),
                             "final_D": float(np.einsum("x,xk,rxk->r", weights, policy, final[:, :, subset]).mean())})
        result["grids"][grid["name"]] = {"budgets": ks.tolist(), "frontier": entries, "cap_oracle": caps}
    names = list(result["grids"])
    comparisons = list(zip(names, names[1:]))
    if (names[0], names[-1]) not in comparisons:
        comparisons.append((names[0], names[-1]))
    for old_name, new_name in comparisons:
        newer = {entry["B"]: entry for entry in result["grids"][new_name]["frontier"]}
        for old in result["grids"][old_name]["frontier"]:
            b = old["B"]
            if b not in newer:
                continue
            new = newer[b]
            old_o, old_i = [old["policies"][p]["replicates"] for p in ["oracle", "independent"]]
            new_o, new_i = [new["policies"][p]["replicates"] for p in ["oracle", "independent"]]
            delta = {p: np.array(old["policies"][p]["replicates"]) - new["policies"][p]["replicates"]
                     for p in ["oracle", "independent"]}

            def change(a, b, c, d):
                left, right = relative_gain(a, b), relative_gain(c, d)
                return None if left is None or right is None else 100 * (right - left)

            result["comparisons"].append({"from": old_name, "to": new_name, "B": b,
                "delta_oracle": float(delta["oracle"].mean()), "delta_independent": float(delta["independent"].mean()),
                "delta_oracle_ci95": bootstrap_stat(lambda v: float(v.mean()), [delta["oracle"]], boot[b]),
                "delta_independent_ci95": bootstrap_stat(lambda v: float(v.mean()), [delta["independent"]], boot[b]),
                "delta_relative_gain_pp": change(old_o, old_i, new_o, new_i),
                "delta_relative_gain_pp_ci95": bootstrap_stat(change, [old_o, old_i, new_o, new_i], boot[b])})
    return result


def analyze_run(cfg, run):
    run, target = prepare(cfg, run)
    ev = cfg["evaluation"]
    complete = json.loads((run / "evaluation/complete.json").read_text())
    identity = evaluation_identity(cfg, run)
    if identity != complete["checkpoint_sha256"]:
        raise ValueError("Budget-study evaluation/checkpoint mismatch")
    result = {"checkpoint_identity": identity, "evaluation_manifest": complete,
              "grid_definition": cfg["budget_study"]["grids"], "cost_convention": "exact matched mean cost; <= cap oracle is separate",
              "objective": "expected conditional D; mixture_D is separate",
              "uncertainty": "paired final-sampling-replicate bootstrap conditional on selection policies; no model-seed uncertainty",
              "target": cfg["target"], "training_seed": None if identity.startswith("exact-target:") else cfg["training"]["seed"],
              "samplers": {}}
    floors = []
    for rep in range(ev["replicates"]):
        values = []
        for i in range(len(ev["x_grid"])):
            with np.load(run / "evaluation/final/target" / f"r{rep}_x{i}.npz", allow_pickle=False) as cell:
                values.append(json.loads(cell["scores_json"].item()))
        floors.append(values)
    result["target_sampling_floor"] = {
        key: [[cell[key] for cell in row] for row in floors]
        for key in ["D", "window_tv_mean", "target_vs_target_D"]}
    for sampler in ev["samplers"]:
        phases = {}
        auxiliary = {}
        pairs = {lag: [] for lag in ev["lags"]}
        for phase in ["selection", "final"]:
            rows = []
            for rep in range(ev["replicates"]):
                conditions = []
                rep_pairs = {lag: [] for lag in pairs}
                for i in range(len(ev["x_grid"])):
                    scores = []
                    condition_pairs = {lag: [] for lag in pairs}
                    for k in ev["budgets"]:
                        with np.load(cell_path(run, phase, sampler, rep, i, k), allow_pickle=False) as cell:
                            if cell["checkpoint_sha256"].item() != identity:
                                raise ValueError("Cell belongs to another checkpoint")
                            scores.append(json.loads(cell["scores_json"].item()))
                            if phase == "final":
                                for lag in pairs:
                                    counts = cell[f"pair_{lag}"].astype(float)
                                    condition_pairs[lag].append(counts / counts.sum(axis=(-1, -2), keepdims=True))
                    conditions.append(scores)
                    if phase == "final":
                        for lag in pairs:
                            rep_pairs[lag].append(condition_pairs[lag])
                rows.append(conditions)
                if phase == "final":
                    for lag in pairs:
                        pairs[lag].append(rep_pairs[lag])
            phases[phase] = np.array([[[s["D"] for s in x] for x in r] for r in rows])
            if phase == "final":
                for key in rows[0][0][0]:
                    if key != "D":
                        auxiliary[key] = np.array([[[s[key] for s in x] for x in r] for r in rows])
        pairs = {lag: np.asarray(array) for lag, array in pairs.items()}
        targets = {lag: np.array([[target.pair_pmf(x, j, lag) for j in range(target.length - lag)]
                                  for x in ev["x_grid"]]) for lag in pairs}

        def mixture(policy):
            values = np.zeros(ev["replicates"])
            for lag, weight in zip(ev["lags"], ev["lag_weights"]):
                mixed = np.einsum("xk,rxkpab->rxpab", policy, pairs[lag], optimize=True)
                errors = 0.5 * np.abs(mixed - targets[lag][None]).sum(axis=(-1, -2)).mean(axis=-1)
                values += weight * (errors @ np.array(ev["x_weights"]))
            return values

        analysis = solve_grids(phases["selection"].mean(axis=0), phases["final"], ev["budgets"], cfg, auxiliary, mixture)
        analysis.update(cost_unit="conditioning rounds (not neural FLOPs)" if sampler.startswith("ideal_") else "neural NFE",
                        selection_D=phases["selection"].mean(axis=0).tolist(),
                        final_D_replicates=phases["final"].tolist(),
                        fixed=[{"K": k, "D": float((phases["final"][:, :, j] @ np.array(ev["x_weights"])).mean()),
                                "D_x1": float(phases["final"][:, ev["x_grid"].index(1.0), j].mean()) if 1.0 in ev["x_grid"] else None,
                                "window_TV": float((auxiliary["window_tv_mean"][:, :, j] @ np.array(ev["x_weights"])).mean())}
                               for j, k in enumerate(ev["budgets"])])
        result["samplers"][sampler] = analysis
    atomic_json(run / "budget_study.json", result)
    print(f"Nested-grid analysis complete: {run}", flush=True)


def run_study(cfg, output, source_root, backend="all"):
    validate_study(cfg)
    output, source_root = Path(output), Path(source_root)
    requested = cfg["budget_study"]["backends"] if backend == "all" else [backend]
    if not set(requested) <= set(cfg["budget_study"]["backends"]):
        raise ValueError("Requested backend is disabled in budget_study.backends")
    learned = []
    if "learned" in requested:
        # Preflight the entire source set before starting a long evaluation.
        for p in cfg["budget_study"]["permutation_seeds"]:
            for t in cfg["budget_study"]["training_seeds"]:
                source = source_root / cfg["budget_study"]["source_variant"] / f"p{p}_t{t}"
                c = config.load(source / "config.yaml")
                expected_target = {**cfg["target"], "permutation_seed": p}
                if c["target"] != expected_target or c["training"]["seed"] != t:
                    raise ValueError(f"Source target/seed differs: {source}")
                if cfg["evaluation"]["seed"] == c["evaluation"]["seed"]:
                    raise ValueError("Choose a fresh evaluation seed for the dense-grid study")
                completion = json.loads((source / "training_complete.json").read_text())
                if completion["best_sha256"] != digest(source / "best.pt"):
                    raise ValueError(f"Invalid source checkpoint: {source}")
                for key in ["evaluation", "budget_study"]:
                    c[key] = deepcopy(cfg[key])
                for key in ["device", "threads"]:
                    c[key] = cfg[key]
                learned.append((source, c, output / "learned" / f"p{p}_t{t}"))
    output.mkdir(parents=True, exist_ok=True)
    for source, c, run in learned:
        initialize(c, run, source)
        evaluate(c, run)
        analyze_run(c, run)
        report_study(output)
    if "exact" in requested:
        for p in cfg["budget_study"]["permutation_seeds"]:
            c = deepcopy(cfg)
            c["target"]["permutation_seed"] = p
            c["evaluation"]["samplers"] = ["ideal_standard"]
            run = output / "exact" / f"p{p}"
            evaluate(c, run)
            analyze_run(c, run)
            report_study(output)


def report_study(output):
    """Offline report from completed study JSONs only; no model or raw NPZ needed."""
    output = Path(output)
    paths = sorted(output.glob("*/*/budget_study.json"))
    grouped = {}
    settings = {}
    for path in paths:
        data = json.loads(path.read_text())
        c = config.load(path.parent / "config.yaml")
        for sampler, analysis in data["samplers"].items():
            analysis["target_floor_D"] = float((np.array(data["target_sampling_floor"]["D"]) @ np.array(c["evaluation"]["x_weights"])).mean())
            grouped.setdefault(sampler, []).append((data["target"]["permutation_seed"], analysis))
            settings[sampler] = c
    if not grouped:
        raise ValueError("No completed budget_study.json files found")
    summary, changes = [], []
    for sampler, models in grouped.items():
        cfg = settings[sampler]
        for grid in cfg["budget_study"]["grids"]:
            by_budget = {}
            for p, analysis in models:
                for entry in analysis["grids"][grid["name"]]["frontier"]:
                    by_budget.setdefault(entry["B"], []).append((p, entry))
            for b, records in by_budget.items():
                o = np.array([e["policies"]["oracle"]["final_D"] for _, e in records])
                i = np.array([e["policies"]["independent"]["final_D"] for _, e in records])
                clusters = sorted(set(p for p, _ in records))
                ci = None
                draws = []
                if len(records) > 1:
                    generator = rng(cfg["evaluation"]["seed"], "grid-seed-bootstrap", sampler, grid["name"], b)
                    for _ in range(cfg["evaluation"]["bootstrap_samples"]):
                        ids = []
                        for p in generator.choice(clusters, len(clusters), replace=True):
                            possible = [idx for idx, (seed, _) in enumerate(records) if seed == p]
                            ids.extend(generator.choice(possible, len(possible), replace=True))
                        draws.append(relative_gain(o[ids], i[ids]))
                    if all(d is not None for d in draws):
                        ci = np.quantile(draws, [.025, .975]).tolist()
                summary.append({"sampler": sampler, "grid": grid["name"], "B": b, "runs": len(records),
                                "oracle_D": float(o.mean()), "independent_D": float(i.mean()),
                                "monotone_D": float(np.mean([e["policies"]["monotone"]["final_D"] for _, e in records])),
                                "absolute_gap": float((i - o).mean()), "relative_gain": relative_gain(o, i),
                                "relative_gain_seed_ci95": ci})
        for old, new in dict.fromkeys((c["from"], c["to"]) for _, a in models for c in a["comparisons"]):
            for b in sorted(set(row["B"] for row in summary if row["sampler"] == sampler and row["grid"] == old)):
                before = next(row for row in summary if row["sampler"] == sampler and row["grid"] == old and row["B"] == b)
                after = next((row for row in summary if row["sampler"] == sampler and row["grid"] == new and row["B"] == b), None)
                if after:
                    paired = []
                    for p, analysis in models:
                        left = next(e for e in analysis["grids"][old]["frontier"] if e["B"] == b)
                        right = next(e for e in analysis["grids"][new]["frontier"] if e["B"] == b)
                        paired.append((p, [left["policies"]["oracle"]["final_D"], left["policies"]["independent"]["final_D"],
                                           right["policies"]["oracle"]["final_D"], right["policies"]["independent"]["final_D"]]))
                    intervals = {}
                    if len(paired) > 1:
                        generator = rng(cfg["evaluation"]["seed"], "paired-grid-seed-bootstrap", sampler, old, new, b)
                        clusters = sorted(set(p for p, _ in paired))
                        draws = {key: [] for key in ["delta_oracle", "delta_independent", "delta_relative_gain_pp"]}
                        for _ in range(cfg["evaluation"]["bootstrap_samples"]):
                            records = []
                            for p in generator.choice(clusters, len(clusters), replace=True):
                                possible = [v for seed, v in paired if seed == p]
                                records.extend(np.asarray(possible)[generator.integers(len(possible), size=len(possible))])
                            matrix = np.asarray(records)
                            draws["delta_oracle"].append(float(np.mean(matrix[:, 0] - matrix[:, 2])))
                            draws["delta_independent"].append(float(np.mean(matrix[:, 1] - matrix[:, 3])))
                            g0, g1 = relative_gain(matrix[:, 0], matrix[:, 1]), relative_gain(matrix[:, 2], matrix[:, 3])
                            draws["delta_relative_gain_pp"].append(None if g0 is None or g1 is None else 100 * (g1 - g0))
                        intervals = {key + "_seed_ci95": np.quantile(values, [.025, .975]).tolist()
                                     if all(v is not None for v in values) else None for key, values in draws.items()}
                    changes.append({"sampler": sampler, "from": old, "to": new, "B": b,
                                    "delta_oracle": before["oracle_D"] - after["oracle_D"],
                                    "delta_independent": before["independent_D"] - after["independent_D"],
                                    "delta_relative_gain_pp": None if before["relative_gain"] is None or after["relative_gain"] is None
                                    else 100 * (after["relative_gain"] - before["relative_gain"]), **intervals})
    atomic_json(output / "summary.json", {"frontiers": summary, "grid_changes": changes,
        "relative_gain_definition": "1 - mean_model_oracle_D / mean_model_independent_D",
        "uncertainty": "permutation-cluster then paired-model-seed bootstrap; within-model selection/sampling uncertainty not separately resampled"})
    lines = ["# Dense-budget study", "", "Expected conditional pair-TV proxy D; lower is better.",
             "Policies selected on selection samples; independent final evaluation. Exact references count conditioning rounds, not neural compute.",
             "Relative gain is error reduction vs the reoptimized independent allocation at identical mean cost.", "",
             "| Backend | Grid | B | Runs | Oracle D | Independent D | Gain | Seed interval |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for row in summary:
        if row["B"] not in settings[row["sampler"]]["evaluation"]["mean_budgets"]:
            continue
        gain = "undefined" if row["relative_gain"] is None else f"{100 * row['relative_gain']:.2f}%"
        ci = row["relative_gain_seed_ci95"]
        interval = "unavailable" if ci is None else f"[{100*ci[0]:.2f}%, {100*ci[1]:.2f}%]"
        lines.append(f"| {row['sampler']} | {row['grid']} | {row['B']:g} | {row['runs']} | {row['oracle_D']:.5f} | {row['independent_D']:.5f} | {gain} | {interval} |")
    lines += ["", "## Nested-grid effects", "", "Positive delta D means improvement. Delta gain is in percentage points; it may be negative.", "",
              "| Backend | From → to | B | Delta oracle D | Delta independent D | Delta gain, pp |", "|---|---|---:|---:|---:|---:|"]
    for row in changes:
        if row["B"] not in settings[row["sampler"]]["evaluation"]["mean_budgets"]:
            continue
        gain = "undefined" if row["delta_relative_gain_pp"] is None else f"{row['delta_relative_gain_pp']:.2f}"
        lines.append(f"| {row['sampler']} | {row['from']} → {row['to']} | {row['B']:g} | {row['delta_oracle']:.5f} | {row['delta_independent']:.5f} | {gain} |")
    (output / "README.md").write_text("\n".join(lines) + "\n")
    plot_study(output, grouped, summary)


def plot_study(output, grouped, summary):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(output).resolve() / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for sampler, models in grouped.items():
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        names = list(models[0][1]["grids"])
        for name in names:
            rows = sorted([s for s in summary if s["sampler"] == sampler and s["grid"] == name], key=lambda r: r["B"])
            axes[0].plot([r["B"] for r in rows], [r["oracle_D"] for r in rows], label=name)
            axes[1].plot([r["B"] for r in rows], [r["independent_D"] for r in rows], label=name)
            axes[2].plot([r["B"] for r in rows], [np.nan if r["relative_gain"] is None else 100*r["relative_gain"] for r in rows], label=name)
        for ax in axes[:2]:
            ax.axhline(np.mean([a["target_floor_D"] for _, a in models]), color="gray", linestyle="--", label="target sampling floor")
        unit = "Conditioning rounds" if sampler.startswith("ideal_") else "Mean NFE"
        for ax, title, ylabel in zip(axes, ["Oracle", "Independent baseline", "Relative oracle gain"], ["D", "D", "Error reduction, %"]):
            ax.set(title=title, xlabel=unit, ylabel=ylabel)
            ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(output / f"{sampler}_grids.png", dpi=150); plt.close(fig)
        costs = [r["K"] for r in models[0][1]["fixed"]]
        matrix = np.mean([np.mean(a["final_D_replicates"], axis=0) for _, a in models], axis=0)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        image = axes[0].imshow(matrix.T, origin="lower", aspect="auto")
        axes[0].set(xlabel="x-grid index", ylabel="K", title="Mean conditional D")
        axes[0].set_yticks(range(len(costs)), costs)
        fig.colorbar(image, ax=axes[0])
        for j in sorted(set([0, len(matrix)//2, len(matrix)-1])):
            axes[1].plot(costs, matrix[j], "o-", label=f"x-grid index {j}")
        axes[1].set(xlabel="K", ylabel="D", title="Conditional quality vs K")
        axes[1].legend()
        fig.tight_layout(); fig.savefig(output / f"{sampler}_conditional.png", dpi=150); plt.close(fig)
