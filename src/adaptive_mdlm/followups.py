"""Focused second-stage experiments, preserving the first-stage run directories."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from . import config
from .analysis import allocate, report
from .checkpoints import initialize, compatible
from .diagnostics import diagnose
from .experiment import evaluate, train, validate_target
from .io import atomic_json, rng


def seeds(cfg):
    for p in cfg["followup"]["permutation_seeds"]:
        for t in cfg["followup"]["training_seeds"]:
            c = deepcopy(cfg)
            c["target"]["permutation_seed"] = p
            c["training"]["seed"] = t
            yield f"p{p}_t{t}", c


def view_cfg(source, template):
    cfg = config.load(Path(source) / "config.yaml")
    for section in ["evaluation", "diagnostics", "followup"]:
        cfg[section] = deepcopy(template[section])
    for key in ["device", "threads"]:
        cfg[key] = template[key]
    config.validate(cfg)
    return cfg


def finish(cfg, run, diagnostic=True):
    evaluate(cfg, run)
    allocate(cfg, run)
    report(cfg, run)
    if diagnostic:
        diagnose(cfg, run)


def variant_cfg(cfg, variant):
    c = deepcopy(cfg)
    if variant == "capacity":
        c["model"].update(depth=8, width=256)
    elif variant.startswith("length_"):
        c["target"]["length"] = int(variant.split("_")[1])
    elif variant.startswith("rho_"):
        c["target"]["rho_max"] = float(variant.split("_")[1])
    else:
        raise ValueError("Unknown variant")
    config.validate(c)
    return c


def run_followups(cfg, output, source_root, stage):
    # Import after cli has finished defining its helpers to avoid a cycle.
    from .cli import report_suite, summarize_suite
    output, source_root = Path(output), Path(source_root)
    if cfg["target"]["mode"] != "chain":
        raise ValueError("Focused follow-ups use the stochastic chain")
    if any(s.startswith("ideal_") for s in cfg["evaluation"]["samplers"]):
        raise ValueError("Follow-up model comparisons need neural samplers; use ideal_chain.yaml with run for reference-only experiments")
    selected = list(seeds(cfg))
    if stage in {"all", "convergence", "sampler"}:
        for name, c in selected:
            source = source_root / "chain" / name
            original = config.load(source / "config.yaml")
            if original["training"]["updates"] != cfg["followup"]["source_updates"]:
                raise ValueError(f"Unexpected source training age: {source}")
            if stage in {"all", "convergence"}:
                compatible(original, c, continuation=True)
            if not (source / "last.pt").exists() or not (source / "training_complete.json").exists():
                raise ValueError(f"Incomplete source run: {source}")
    if stage in {"all", "convergence"}:
        if cfg["training"]["updates"] <= cfg["followup"]["source_updates"]:
            raise ValueError("Follow-up training age must exceed source age")
        if any(s < cfg["followup"]["source_updates"] or s > cfg["training"]["updates"]
               for s in cfg["followup"]["milestones"]):
            raise ValueError("Milestones must be available in the continuation interval")
        if not set(cfg["followup"]["milestones"]) <= set(cfg["training"]["checkpoint_steps"]):
            raise ValueError("Every evaluation milestone must be saved in checkpoint_steps")
        runs = []
        for name, c in selected:
            source = source_root / "chain" / name
            training_run = output / "training" / "continuation" / name
            initialize(c, training_run, source, continuation=True)
            train(c, training_run)
            views = [(f"step_{s}", f"checkpoints/step_{s}.pt") for s in c["followup"]["milestones"]]
            views += [("best_final", "best.pt")]
            for label, checkpoint in views:
                view = output / "convergence" / label / name
                vc = view_cfg(training_run, c)
                initialize(vc, view, training_run, checkpoint)
                finish(vc, view)
                runs.append((f"{label}/{name}", view))
                summarize_suite(output / "convergence", cfg, runs)
        report_suite(output / "convergence", runs)
    if stage in {"all", "sampler"}:
        runs = []
        for name, c in selected:
            source = source_root / "chain" / name
            vc = view_cfg(source, c)
            view = output / "sampler" / "learned_original_best" / name
            initialize(vc, view, source)
            finish(vc, view)
            runs.append((f"learned_original_best/{name}", view))
            summarize_suite(output / "sampler", cfg, runs)
        # Exact backend has no training seed or trained checkpoint. Run each
        # permutation once, never duplicate it as independent model training.
        for p in cfg["followup"]["permutation_seeds"]:
            c = deepcopy(cfg)
            c["target"]["permutation_seed"] = p
            c["evaluation"]["samplers"] = ["ideal_standard", "ideal_controlled"]
            view = output / "sampler" / "exact_target" / f"p{p}"
            validate_target(c, view)
            finish(c, view, diagnostic=False)
            runs.append((f"exact_target/p{p}", view))
            summarize_suite(output / "sampler", cfg, runs)
        report_suite(output / "sampler", runs)
    if stage in {"all", "ablations"}:
        runs = []
        for name, c in selected:
            reference = output / "convergence" / "best_final" / name
            if not (reference / "allocation.json").exists():
                raise ValueError("Run convergence first: ablations require best_final reference at the same training age")
            reference_cfg = config.load(reference / "config.yaml")
            compatible(reference_cfg, c)
            if reference_cfg["training"]["updates"] != c["training"]["updates"]:
                raise ValueError("Ablation reference and new runs must have the same training age")
            if reference_cfg["evaluation"] != c["evaluation"] or reference_cfg["diagnostics"] != c["diagnostics"]:
                raise ValueError("Ablation reference and new runs must use the same evaluation and diagnostic protocol")
            runs.append((f"reference/{name}", reference))
        for variant in cfg["followup"]["variants"]:
            for name, c in selected:
                vc = variant_cfg(c, variant)
                run = output / "ablations" / variant / name
                validate_target(vc, run)
                train(vc, run)
                finish(vc, run)
                runs.append((f"{variant}/{name}", run))
                summarize_suite(output / "ablations", cfg, runs)
        report_suite(output / "ablations", runs)
    comparison_report(output)


def comparison_report(output):
    """Paired model-seed comparisons of fits, gaps, and exact-denoising errors."""
    output = Path(output)
    rows = []
    bootstrap_count, report_seed = 2000, 5001
    for group in ["convergence", "sampler", "ablations"]:
        for path in sorted((output / group).glob("*/*/allocation.json")):
            run = path.parent
            cfg = config.load(run / "config.yaml")
            bootstrap_count, report_seed = cfg["evaluation"]["bootstrap_samples"], cfg["evaluation"]["seed"]
            allocation = json.loads(path.read_text())
            diagnostics = json.loads((run / "diagnostics.json").read_text()) if (run / "diagnostics.json").exists() else None
            for sampler, data in allocation["samplers"].items():
                for fixed in data["fixed"]:
                    k = fixed["K"]
                    values = []
                    for i in range(len(cfg["evaluation"]["x_grid"])):
                        from .analysis import load_cell
                        from .experiment import cell_path
                        values.append([load_cell(cell_path(run, "final", sampler, r, i, k))[0]
                                       for r in range(cfg["evaluation"]["replicates"])])
                    def metric(key, index=None):
                        if index is not None:
                            return float(np.mean([v[key] for v in values[index]]))
                        return float(sum(w * np.mean([v[key] for v in cell])
                                         for w, cell in zip(cfg["evaluation"]["x_weights"], values)))
                    endpoint = cfg["evaluation"]["x_grid"].index(1.0) if 1.0 in cfg["evaluation"]["x_grid"] else None
                    uniform_probes = ([p for p in diagnostics["random_mask_probes"] if p["condition"] == "uniform"]
                                      if diagnostics else [])
                    rows.append({"group": group, "variant": run.parent.name, "seed_pair": run.name,
                                 "permutation_seed": cfg["target"]["permutation_seed"],
                                 "training_seed": None if sampler.startswith("ideal_") else cfg["training"]["seed"],
                                 "cost_unit": "exact_conditioning_rounds" if sampler.startswith("ideal_") else "neural_nfe",
                                 "sampler": sampler, "K": k, "D": fixed["final_D"],
                                 "D_x1": metric("D", endpoint) if endpoint is not None else None,
                                 "window_TV": metric("window_tv_mean"),
                                 "window_TV_x1": metric("window_tv_mean", endpoint) if endpoint is not None else None,
                                 "weighted_KL": float(np.mean([p["weighted_KL"] for p in uniform_probes])) if uniform_probes else None,
                                 "checkpoint_step": diagnostics["checkpoint_step"] if diagnostics else None})
    atomic_json(output / "comparison.json", rows)
    lines = ["# Follow-up comparison", "",
             "D is a pair-TV proxy. Exact-target costs are conditioning rounds, not neural compute.",
             "Fixed training-age views and validation-selected best_final views are separate.", "",
             "| Group / variant | Sampler | K | Mean D | D at x=1 | Window TV | Window TV at x=1 | Weighted KL |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    keys = sorted(set((r["group"], r["variant"], r["sampler"], r["K"]) for r in rows))
    for group, variant, sampler, k in keys:
        selected = [r for r in rows if (r["group"], r["variant"], r["sampler"], r["K"]) == (group, variant, sampler, k)]
        fields = []
        for name in ["D", "D_x1", "window_TV", "window_TV_x1", "weighted_KL"]:
            values = [r[name] for r in selected if r[name] is not None]
            fields.append(f"{np.mean(values):.5f}" if values else "—")
        lines.append(f"| {group}/{variant} | {sampler} | {k} | " + " | ".join(fields) + " |")
    # Explicit paired differences for the fixed-age convergence comparison.
    milestones = sorted(set(r["variant"] for r in rows if r["group"] == "convergence" and r["variant"].startswith("step_")),
                        key=lambda s: int(s.split("_")[1]))
    paired = []
    if len(milestones) >= 2:
        first, last = milestones[0], milestones[-1]
        for old in rows:
            if old["group"] != "convergence" or old["variant"] != first:
                continue
            matches = [r for r in rows if r["group"] == "convergence" and r["variant"] == last
                       and (r["seed_pair"], r["sampler"], r["K"]) == (old["seed_pair"], old["sampler"], old["K"])]
            if not matches:
                continue
            new = matches[0]
            paired.append({"from": first, "to": last, "seed_pair": old["seed_pair"],
                           "permutation_seed": old["permutation_seed"], "training_seed": old["training_seed"],
                           "sampler": old["sampler"], "K": old["K"],
                           **{f"improvement_{key}": old[key] - new[key] for key in
                              ["D", "D_x1", "window_TV", "window_TV_x1", "weighted_KL"] if old[key] is not None and new[key] is not None}})
    atomic_json(output / "paired_convergence.json", paired)
    aggregate = []
    if paired:
        lines += ["", "## Paired convergence: positive means improvement", "",
                  "Seed intervals resample permutation clusters, then paired training seeds; sampling noise is not separately bootstrapped.", "",
                  "| Sampler | K | Metric | Mean improvement | 95% seed interval |", "|---|---:|---|---:|---|"]
        for sampler, k in sorted(set((r["sampler"], r["K"]) for r in paired)):
            subset = [r for r in paired if (r["sampler"], r["K"]) == (sampler, k)]
            for metric in ["D", "D_x1", "window_TV", "window_TV_x1", "weighted_KL"]:
                field = f"improvement_{metric}"
                usable = [r for r in subset if field in r]
                if not usable:
                    continue
                ci = None
                if len(usable) > 1:
                    generator = rng(report_seed, "paired-convergence-bootstrap", sampler, k, metric)
                    clusters = sorted(set(r["permutation_seed"] for r in usable))
                    draws = []
                    for _ in range(bootstrap_count):
                        cluster_means = []
                        for cluster in generator.choice(clusters, len(clusters), replace=True):
                            values = [r[field] for r in usable if r["permutation_seed"] == cluster]
                            cluster_means.append(generator.choice(values, len(values), replace=True).mean())
                        draws.append(np.mean(cluster_means))
                    ci = np.quantile(draws, [0.025, 0.975]).tolist()
                mean = float(np.mean([r[field] for r in usable]))
                aggregate.append({"sampler": sampler, "K": k, "metric": metric, "mean_improvement": mean,
                                  "ci95": ci, "runs": len(usable)})
                interval = "unavailable" if ci is None else f"[{ci[0]:.5f}, {ci[1]:.5f}]"
                lines.append(f"| {sampler} | {k} | {metric} | {mean:.5f} | {interval} |")
    atomic_json(output / "paired_convergence_summary.json", aggregate)
    (output / "README.md").write_text("\n".join(lines) + "\n")
