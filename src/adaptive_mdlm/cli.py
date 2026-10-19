"""Command-line experiment lifecycle and resumable single-GPU suites."""

import argparse
from copy import deepcopy
from pathlib import Path
import json
import os

import numpy as np

from . import config
from .analysis import allocate, report
from .experiment import evaluate, train, validate_target
from .io import atomic_json, rng


def run_all(cfg, output):
    validate_target(cfg, output)
    if not all(s.startswith("ideal_") for s in cfg["evaluation"]["samplers"]):
        train(cfg, output)
    evaluate(cfg, output)
    allocate(cfg, output)
    report(cfg, output)


def board_config(cfg):
    result = deepcopy(cfg)
    result["target"].update(mode="board", length=2)
    result["training"]["updates"] = 10000
    result["evaluation"].update(budgets=[1, 2], lags=[1], lag_weights=[1.0],
                                 mean_budgets=[1.25, 1.5, 1.75], frontier_points=21)
    return result


def suite_configs(base, kind):
    if kind == "smoke":
        for mode in ["board", "chain"]:
            cfg = deepcopy(base)
            cfg["target"].update(mode=mode, n=3, length=2 if mode == "board" else 5)
            cfg["device"] = "cpu"
            cfg["model"].update(width=16, depth=1, heads=2)
            cfg["training"].update(updates=6, batch_size=16, warmup=2, validate_every=3, validation_samples=32)
            cfg["evaluation"].update(x_grid=[0.0, 0.5, 1.0], x_weights=None,
                                     samples=128, replicates=2, batch_size=64,
                                     fresh_x_count=2, lags=[1] if mode == "board" else [1, 2, 4],
                                     lag_weights=[1.0] if mode == "board" else [1 / 3] * 3,
                                     budgets=[1, 2] if mode == "board" else [1, 2, 4, 8],
                                     mean_budgets=[1.5] if mode == "board" else [2, 3, 4, 6],
                                     frontier_points=5, bootstrap_samples=100,
                                     lambda_values=[0.0, 0.01, 0.1, 1.0])
            yield mode, cfg
        return
    variants = [("board", board_config(base)), ("chain", deepcopy(base))]
    if kind == "ablations":
        for key, values in [("n", [4, 16]), ("length", [8, 32]), ("rho_max", [0.5, 0.99]),
                            ("permutation_kind", ["identity"])]:
            for value in values:
                cfg = deepcopy(base)
                cfg["target"][key] = value
                variants.append((f"chain_{key}_{value}", cfg))
        large = deepcopy(base)
        large["model"].update(depth=8, width=256)
        variants.append(("chain_capacity", large))
        # Alphabet and identity checks on the board too.
        for key, value in [("n", 4), ("n", 16), ("permutation_kind", "identity")]:
            cfg = board_config(base)
            cfg["target"][key] = value
            variants.append((f"board_{key}_{value}", cfg))
    for name, cfg in variants:
        permutation_seeds = [11] if cfg["target"]["permutation_kind"] == "identity" else [11, 23, 37]
        for permutation_seed in permutation_seeds:
            for training_seed in [101, 202]:
                run_cfg = deepcopy(cfg)
                run_cfg["target"]["permutation_seed"] = permutation_seed
                run_cfg["training"]["seed"] = training_seed
                yield f"{name}/p{permutation_seed}_t{training_seed}", run_cfg


def summarize_suite(output, cfg, runs):
    groups = {}
    for name, run in runs:
        result = json.loads((run / "allocation.json").read_text())
        for sampler, data in result["samplers"].items():
            for budget in config.load(run / "config.yaml")["evaluation"]["mean_budgets"]:
                entry = next(e for e in data["frontiers"]["oracle"] if np.isclose(e["budget"], budget))
                key = f"{name.split('/')[0]}:{sampler}:B={budget:g}"
                groups.setdefault(key, []).append({"run": str(run), "gap": entry["gap_vs_independent"],
                                                   "permutation_seed": config.load(run / "config.yaml")["target"]["permutation_seed"]})
    summaries = {}
    for key, rows in groups.items():
        # Resample permutation clusters, then training seeds within each cluster.
        clusters = sorted(set(row["permutation_seed"] for row in rows))
        ci = None
        uncertainty = "hierarchical permutation/training-seed bootstrap of run mean gaps"
        if len(clusters) > 1:
            generator = rng(cfg["evaluation"]["seed"], "suite-bootstrap", key)
            draws = []
            for _ in range(cfg["evaluation"]["bootstrap_samples"]):
                values = []
                for cluster in generator.choice(clusters, len(clusters), replace=True):
                    cluster_values = [row["gap"] for row in rows if row["permutation_seed"] == cluster]
                    values.append(generator.choice(cluster_values, len(cluster_values), replace=True).mean())
                draws.append(np.mean(values))
            ci = np.quantile(draws, [0.025, 0.975]).tolist()
        elif len(rows) > 1:
            # Identity mappings have one genuine permutation configuration;
            # only training seeds vary. Repeating mapping seeds isn't evidence.
            generator = rng(cfg["evaluation"]["seed"], "training-seed-bootstrap", key)
            values = np.array([row["gap"] for row in rows])
            draws = generator.choice(values, (cfg["evaluation"]["bootstrap_samples"], len(values)), replace=True).mean(axis=1)
            ci = np.quantile(draws, [0.025, 0.975]).tolist()
            uncertainty = "training-seed bootstrap with one fixed permutation configuration"
        summaries[key] = {"mean_gap": float(np.mean([r["gap"] for r in rows])), "ci95": ci, "runs": rows,
                          "uncertainty": "permutation/sampling-run bootstrap; no trained model" if ":ideal_" in key else uncertainty}
    atomic_json(Path(output) / "suite_summary.json", summaries)


def report_suite(output, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(output) / "suite_report"
    directory.mkdir(exist_ok=True)
    summary = json.loads((Path(output) / "suite_summary.json").read_text())
    lines = ["# Seed and ablation summary", "",
             "Intervals resample permutation clusters and training seeds; identity variants use only training-seed uncertainty. Tiny smoke runs provide no scientific evidence.", "",
             "| Variant / sampler / budget | Mean gap vs independent | 95% seed interval |",
             "|---|---:|---|"]
    for key, entry in summary.items():
        ci = entry["ci95"]
        interval_label = "unavailable" if ci is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"
        lines.append(f"| {key} | {entry['mean_gap']:.4f} | {interval_label} |")
    grouped = {}
    for name, run in runs:
        data = json.loads((run / "allocation.json").read_text())
        for sampler, values in data["samplers"].items():
            grouped.setdefault((name.split('/')[0], sampler), []).append(values)
    for (variant, sampler), entries in grouped.items():
        fig, ax = plt.subplots()
        for family in ["oracle", "independent", "monotone"]:
            budgets = [e["actual_nfe"] for e in entries[0]["frontiers"][family]]
            scores = np.array([[e["final_D"] for e in entry["frontiers"][family]] for entry in entries])
            ax.plot(budgets, scores.mean(axis=0), label=family)
            # Show individual run curves, preserving seed variability.
            for row in scores:
                ax.plot(budgets, row, alpha=0.12)
        ax.set(title=f"{variant} / {sampler}",
               xlabel="Exact-conditioning rounds" if sampler.startswith("ideal_") else "Mean NFE",
               ylabel="Held-out expected conditional D")
        ax.legend()
        fig.tight_layout()
        figure = f"{variant}_{sampler}.png"
        fig.savefig(directory / figure, dpi=150)
        plt.close(fig)
        lines.extend(["", f"![{variant} / {sampler}]({figure})"])
    (directory / "README.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate-target", "train", "evaluate", "allocate", "report", "run", "run-suite",
                                            "continue-training", "evaluate-checkpoint", "diagnose", "run-followups", "report-followups",
                                            "run-budget-study", "report-budget-study", "run-router-study", "report-router-study", "route", "sample-routed"])
    parser.add_argument("--config", default="configs/chain.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--suite", choices=["smoke", "main", "ablations"], default="main")
    parser.add_argument("--source-run", help="Completed source run; read only")
    parser.add_argument("--checkpoint", default="best.pt", help="Path within source run, e.g. last.pt or checkpoints/step_60000.pt")
    parser.add_argument("--source-root", help="Source suite root: outputs/main for follow-ups, outputs/followup for budget study, outputs/dense16 for routers")
    parser.add_argument("--backend", choices=["all", "learned", "exact"], default="all", help="Budget/router study backend")
    parser.add_argument("--stage", choices=["all", "convergence", "sampler", "ablations", "prepare", "train", "evaluate", "report"], default="all")
    parser.add_argument("--evaluation-root", help="Read-only completed router-study evaluation root, for predeclared ablations")
    parser.add_argument("--x", type=float, nargs="+", help="Conditions for route")
    parser.add_argument("--budget", type=float, help="Mean population budget for route")
    parser.add_argument("--router-seed", type=int, default=301)
    parser.add_argument("--router-method", choices=["mlp", "interpolation"], default="mlp")
    parser.add_argument("--grid", help="Saved action-grid name for route; defaults to the full grid")
    parser.add_argument("--population", choices=["grid", "unseen"], default="grid")
    parser.add_argument("--count", type=int, default=128, help="Sequences per condition for sample-routed")
    parser.add_argument("--sampling-seed", type=int, default=15001, help="Routed inference RNG seed")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Runtime device for sample-routed")
    args = parser.parse_args(argv)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(args.output).resolve() / ".matplotlib"))
    cfg = config.load(args.config, args.set)
    if args.command == "run-router-study":
        from .router_study import run_router_study
        run_router_study(cfg, args.output, args.source_root or "outputs/dense16", args.backend, args.stage, args.evaluation_root)
    elif args.command == "report-router-study":
        from .router_study import report_router_study
        report_router_study(args.output)
    elif args.command in {"route", "sample-routed"}:
        if args.source_run is None or args.x is None or args.budget is None:
            parser.error("route requires --source-run, --x and --budget")
        from .router_study import generate_routed, route_from_run
        if args.command == "sample-routed":
            result = generate_routed(args.source_run,args.output,args.x,args.budget,args.router_seed,args.count,
                                     args.sampling_seed,args.grid,args.population,args.router_method,args.device)
        else:
            result = route_from_run(args.source_run, args.x, args.budget, args.router_seed, args.grid, args.population, args.router_method)
            Path(args.output).mkdir(parents=True, exist_ok=True)
            atomic_json(Path(args.output)/"routing.json", result)
        print(json.dumps(result, indent=2))
    elif args.command == "run-budget-study":
        from .budget_study import run_study
        run_study(cfg, args.output, args.source_root or "outputs/followup", args.backend)
    elif args.command == "report-budget-study":
        from .budget_study import report_study
        report_study(args.output)
    elif args.command == "run-followups":
        if args.stage not in {"all", "convergence", "sampler", "ablations"}:
            parser.error("Follow-up stage must be all/convergence/sampler/ablations")
        from .followups import run_followups
        run_followups(cfg, args.output, args.source_root or "outputs/main", args.stage)
    elif args.command == "report-followups":
        from .followups import comparison_report
        comparison_report(args.output)
    elif args.command in {"continue-training", "evaluate-checkpoint"}:
        if args.source_run is None:
            parser.error("--source-run is required for this command")
        from .checkpoints import initialize
        initialize(cfg, args.output, args.source_run, args.checkpoint, continuation=args.command == "continue-training")
        if args.command == "continue-training":
            train(cfg, args.output)
        else:
            from .followups import finish
            finish(cfg, args.output)
    elif args.command == "diagnose":
        from .diagnostics import diagnose
        diagnose(cfg, args.output)
    elif args.command == "run-suite":
        completed = []
        for name, run_cfg in suite_configs(cfg, args.suite):
            config.validate(run_cfg)
            output = Path(args.output) / name
            print(f"Starting {name}", flush=True)
            run_all(run_cfg, output)
            completed.append((name, output))
            summarize_suite(args.output, cfg, completed)
        report_suite(args.output, completed)
    else:
        commands = {"validate-target": validate_target, "train": train, "evaluate": evaluate,
                    "allocate": allocate, "report": report, "run": run_all}
        commands[args.command](cfg, args.output)


if __name__ == "__main__":
    main()
