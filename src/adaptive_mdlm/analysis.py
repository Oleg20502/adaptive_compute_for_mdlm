"""Select policies once, evaluate independently, and reconstruct plots from artifacts."""

from pathlib import Path
import json
import os

import numpy as np

from .allocation import expected, lagrangian, optimize
from .experiment import cell_path, prepare, evaluation_identity
from .io import atomic_json, digest, rng
from .metrics import mixture_score


def load_cell(path):
    with np.load(path, allow_pickle=False) as data:
        scores = json.loads(data["scores_json"].item())
        counts = {key: data[key] for key in data.files if key in {"marginal", "window"} or key.startswith("pair_")}
    return scores, counts


def interval(values, cfg, label):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    generator = rng(cfg["evaluation"]["seed"], "bootstrap", label)
    indices = generator.integers(len(values), size=(cfg["evaluation"]["bootstrap_samples"], len(values)))
    return np.quantile(values[indices].mean(axis=1), [0.025, 0.975]).tolist()


def allocate(cfg, run):
    run, target = prepare(cfg, run)
    ev, weights = cfg["evaluation"], np.array(cfg["evaluation"]["x_weights"])
    manifest = json.loads((run / "evaluation" / "complete.json").read_text())
    if manifest["checkpoint_sha256"] != evaluation_identity(cfg, run):
        raise ValueError("Evaluation does not match current checkpoint")
    ks, xs = ev["budgets"], ev["x_grid"]
    mean_budgets = sorted(set(np.linspace(ks[0], ks[-1], ev["frontier_points"]).tolist() + ev["mean_budgets"]))
    result = {"objective": "expected conditional D (not D of mixture)",
              "exact_reference": manifest["checkpoint_sha256"].startswith("exact-target:"),
              "budget_convention": ("exact expected conditioning rounds; not matched neural compute"
                                    if manifest["checkpoint_sha256"].startswith("exact-target:") else
                                    "exact expected NFE for matched-cost frontiers; cap frontier also reported"),
              "uncertainty": "bootstrap of independent final sampling replicates, conditional on fixed selected policies; x grid is fixed",
              "samplers": {}}
    for sampler in ev["samplers"]:
        arrays, cells = {}, {}
        for phase in ["selection", "final"]:
            values, phase_cells = [], []
            for rep in range(ev["replicates"]):
                row = [[load_cell(cell_path(run, phase, sampler, rep, i, k)) for k in ks] for i in range(len(xs))]
                phase_cells.append(row)
                values.append([[cell[0]["D"] for cell in xrow] for xrow in row])
            arrays[phase] = np.array(values)
            cells[phase] = phase_cells
        selection = arrays["selection"].mean(axis=0)
        final = arrays["final"]
        curves = {kind: [] for kind in ["oracle", "independent", "monotone"]}
        for budget in mean_budgets:
            policies = {kind: optimize(selection, ks, budget, kind, weights) for kind in curves}
            evaluated = {kind: [expected(values, policy, weights) for values in final]
                         for kind, policy in policies.items()}
            for kind, policy in policies.items():
                mixture_values = []
                diagnostics = []
                for rep in range(ev["replicates"]):
                    metrics = [mixture_score(target, x, [c[1] for c in cells["final"][rep][i]],
                                              policy[i], ev["lags"], ev["lag_weights"])
                               for i, x in enumerate(xs)]
                    mixture_values.append(float(sum(w * m["D"] for w, m in zip(weights, metrics))))
                    # Keep action-conditional auxiliary metrics alongside mixture diagnostics.
                    names = cells["final"][rep][0][0][0].keys()
                    diagnostics.append({name: float(sum(
                        weights[i] * policy[i, j] * cells["final"][rep][i][j][0][name]
                        for i in range(len(xs)) for j in range(len(ks)))) for name in names})
                values = evaluated[kind]
                entry = {"budget": budget, "actual_nfe": expected(np.broadcast_to(ks, policy.shape), policy, weights),
                         "policy": policy.tolist(), "budget_fractions": (weights @ policy).tolist(),
                         "selection_D": expected(selection, policy, weights),
                         "final_D": float(np.mean(values)), "final_replicates": values,
                         "ci95": interval(values, cfg, f"{sampler}-{kind}-{budget}"),
                         "mixture_D": float(np.mean(mixture_values)), "mixture_replicates": mixture_values,
                         "conditional_diagnostics": diagnostics}
                if kind == "oracle":
                    gains = np.array(evaluated["independent"]) - np.array(values)
                    entry["gap_vs_independent"] = float(gains.mean())
                    entry["gap_replicates"] = gains.tolist()
                    entry["gap_ci95"] = interval(gains, cfg, f"gap-{sampler}-{budget}")
                curves[kind].append(entry)
        actions = lagrangian(selection, ks, ev["lambda_values"])
        lagrange = []
        for lam, action in zip(ev["lambda_values"], actions):
            policy = np.eye(len(ks))[action]
            lagrange.append({"lambda": lam, "K_by_x": np.array(ks)[action].tolist(),
                             "actual_nfe": expected(np.broadcast_to(ks, policy.shape), policy, weights),
                             "final_D": float(np.mean([expected(d, policy, weights) for d in final]))})
        cap = []
        for budget in ev["mean_budgets"]:
            policy = optimize(selection, ks, budget, weights=weights, exact=False)
            cap.append({"budget_cap": budget, "actual_nfe": expected(np.broadcast_to(ks, policy.shape), policy, weights),
                        "policy": policy.tolist(), "final_D": float(np.mean([expected(d, policy, weights) for d in final]))})
        fixed = [{"K": k, "final_D": float((final[:, :, j] @ weights).mean()),
                  "replicates": (final[:, :, j] @ weights).tolist()} for j, k in enumerate(ks)]
        result["samplers"][sampler] = {"frontiers": curves, "fixed": fixed, "lagrangian": lagrange,
                                          "budget_cap_oracle": cap, "selection_D": selection.tolist(),
                                          "final_D_per_replicate": final.tolist()}
    atomic_json(run / "allocation.json", result)
    print(f"Policies selected and evaluated: {run}", flush=True)


def report(cfg, run):
    run, target = prepare(cfg, run)
    os.environ.setdefault("MPLCONFIGDIR", str(run.resolve() / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = cfg["evaluation"]
    result = json.loads((run / "allocation.json").read_text())
    output = run / "report"
    output.mkdir(exist_ok=True)
    xs, ks = np.array(ev["x_grid"]), ev["budgets"]

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=150)
        plt.close(fig)

    if (run / "training.json").exists():
        history = json.loads((run / "training.json").read_text())
        fig, ax = plt.subplots()
        ax.plot([h["step"] for h in history], [h["train_loss"] for h in history], alpha=0.5, label="train")
        valid = [h for h in history if "validation_loss" in h]
        ax.plot([h["step"] for h in valid], [h["validation_loss"] for h in valid], label="validation")
        ax.set(xlabel="Updates", ylabel="Denoising loss")
        ax.legend()
        finish(fig, "training")
    lines = [f"# Phase-0 report: {target.mode}", "",
             "D is full-grid TV for board and a pair-TV proxy for chain. Lower is better.",
             "Policies were selected on independent selection samples and frozen for final evaluation.",
             "Sampling intervals condition on the selected policy; they do not include retraining/permutation uncertainty.",
             "Smoke/pilot runs verify software and do not establish a scientific result. With one replicate, sampling intervals are unavailable.", "",
             "Exact-cost frontiers and <= budget-cap oracle are recorded separately in allocation.json.", "",
             "| Sampler | Mean rounds | Oracle D | Independent D | Gap | Gap 95% sampling interval |"
             if result.get("exact_reference") else
             "| Sampler | Mean NFE | Oracle D | Independent D | Gap | Gap 95% sampling interval |",
             "|---|---:|---:|---:|---:|---|"]
    if result.get("exact_reference"):
        lines[0:0] = ["**Exact-target reference: budgets count conditional reveal rounds, not neural NFE or matched FLOPs.**", ""]
    for sampler, data in result["samplers"].items():
        final = np.array(data["final_D_per_replicate"])
        mean = final.mean(axis=0)
        fig, ax = plt.subplots()
        for j, k in enumerate(ks):
            ax.plot(xs, mean[:, j], label=f"K={k}")
            if len(final) > 1:
                cis = np.array([interval(final[:, i, j], cfg, f"x-{sampler}-{i}-{j}") for i in range(len(xs))])
                ax.fill_between(xs, cis[:, 0], cis[:, 1], alpha=0.15)
        floors, empirical_floors = [], []
        for i in range(len(xs)):
            entries = [load_cell(run / "evaluation" / "final" / "target" / f"r{r}_x{i}.npz")[0]
                       for r in range(ev["replicates"])]
            floors.append(np.mean([e["D"] for e in entries]))
            empirical_floors.append(np.mean([e["target_vs_target_D"] for e in entries]))
        ax.plot(xs, floors, "--", label="target samples vs exact target")
        ax.plot(xs, empirical_floors, ":", label="target samples vs target samples")
        if target.mode == "board":
            ax.plot(xs, xs * (1 - 1 / target.n), "k:", label="ideal K=1")
            ax.axhline(0, color="gray", linestyle="--", label="ideal K=2")
        ax.set(xlabel="Condition x", ylabel="D")
        ax.legend(fontsize=8)
        finish(fig, f"{sampler}_quality_x")
        fig, ax = plt.subplots()
        image = ax.imshow(mean.T, origin="lower", aspect="auto", extent=[xs[0], xs[-1], -0.5, len(ks) - 0.5])
        ax.set_yticks(range(len(ks)), ks)
        ax.set(xlabel="x", ylabel="K")
        fig.colorbar(image, ax=ax, label="D")
        finish(fig, f"{sampler}_heatmap")
        fig, ax = plt.subplots()
        for j in range(len(ks) - 1):
            ax.plot(xs, mean[:, j] - mean[:, j + 1], label=f"{ks[j]} → {ks[j+1]}")
        ax.axhline(0, color="gray")
        ax.set(xlabel="x", ylabel="Marginal quality gain")
        ax.legend()
        finish(fig, f"{sampler}_gains")
        fig, ax = plt.subplots()
        for kind, entries in data["frontiers"].items():
            ax.plot([e["actual_nfe"] for e in entries], [e["final_D"] for e in entries], label=kind)
            if ev["replicates"] > 1:
                ax.fill_between([e["actual_nfe"] for e in entries], [e["ci95"][0] for e in entries],
                                [e["ci95"][1] for e in entries], alpha=0.12)
        ax.scatter(ks, [f["final_D"] for f in data["fixed"]], color="black", label="fixed K")
        ax.set(xlabel="Exact-conditioning rounds" if sampler.startswith("ideal_") else "Expected NFE",
               ylabel="Held-out expected conditional D")
        ax.legend()
        finish(fig, f"{sampler}_frontier")
        oracle = data["frontiers"]["oracle"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        policies = np.array([e["policy"] for e in oracle])
        image = axes[0].imshow(policies @ np.array(ks), origin="lower", aspect="auto",
                               extent=[xs[0], xs[-1], ks[0], ks[-1]])
        axes[0].set(xlabel="x", ylabel="Mean budget", title="E[K | x]")
        fig.colorbar(image, ax=axes[0])
        fractions = np.array([e["budget_fractions"] for e in oracle])
        axes[1].stackplot([e["budget"] for e in oracle], fractions.T, labels=[f"K={k}" for k in ks])
        axes[1].set(xlabel="Mean budget", ylabel="Allocation fraction")
        axes[1].legend()
        finish(fig, f"{sampler}_policies")
        fig, ax = plt.subplots()
        chosen = np.linspace(0, len(data["lagrangian"]) - 1, min(6, len(data["lagrangian"])), dtype=int)
        for i in chosen:
            entry = data["lagrangian"][i]
            ax.step(xs, entry["K_by_x"], where="mid", label=f"lambda={entry['lambda']:.3g}")
        ax.set(xlabel="x", ylabel="Lagrangian K*(x)")
        ax.legend(fontsize=8)
        finish(fig, f"{sampler}_lambda_policies")
        # Detailed per-condition diagnostics; do not average away heterogeneity.
        names = [f"pair_tv_{r}" for r in ev["lags"]] + ["marginal_mean", "marginal_max", "window_tv_mean"]
        rows = (len(names) + 2) // 3
        fig, axes = plt.subplots(rows, 3, figsize=(13, 3.5 * rows), squeeze=False)
        for ax, name in zip(axes.flat, names):
            for k in ks:
                values = [np.mean([load_cell(cell_path(run, "final", sampler, r, i, k))[0][name]
                                   for r in range(ev["replicates"])]) for i in range(len(xs))]
                ax.plot(xs, values, label=f"K={k}")
            ax.set(xlabel="x", ylabel=name)
            ax.legend(fontsize=7)
        for ax in list(axes.flat)[len(names):]:
            ax.set_visible(False)
        finish(fig, f"{sampler}_diagnostics")
        fig, axes = plt.subplots(1, len(ev["lags"]), figsize=(4 * len(ev["lags"]), 3), squeeze=False)
        for ax, lag in zip(axes.flat, ev["lags"]):
            for k in ks:
                values = [np.mean([load_cell(cell_path(run, "final", sampler, r, i, k))[0][f"hit_{lag}"]
                                   for r in range(ev["replicates"])]) for i in range(len(xs))]
                ax.plot(xs, values, label=f"K={k}")
            ax.plot(xs, target.hit_rate(xs, lag), "k--", label="exact target")
            ax.set(xlabel="x", ylabel=f"Hit rate, lag={lag}")
            ax.legend(fontsize=7)
        finish(fig, f"{sampler}_hits")
        manifest = json.loads((run / "evaluation" / "manifest.json").read_text())
        fresh = np.array(manifest["fresh_x"])
        if len(fresh):
            order = np.argsort(fresh)
            fig, axes = plt.subplots(1, 2, figsize=(9, 3))
            for k in ks:
                quality, hits = [], []
                for i in range(len(fresh)):
                    entries = [load_cell(cell_path(run, "fresh", sampler, r, i, k))[0]
                               for r in range(ev["replicates"])]
                    quality.append(np.mean([e["D"] for e in entries]))
                    hits.append(np.mean([e["hit_1"] for e in entries]))
                axes[0].plot(fresh[order], np.array(quality)[order], "o-", label=f"K={k}")
                axes[1].plot(fresh[order], np.array(hits)[order], "o-", label=f"K={k}")
            axes[1].plot(fresh[order], target.hit_rate(fresh[order]), "k--", label="exact target")
            axes[0].set(xlabel="Fresh continuous x", ylabel="D")
            axes[1].set(xlabel="Fresh continuous x", ylabel="Adjacent hit rate")
            for ax in axes:
                ax.legend(fontsize=7)
            finish(fig, f"{sampler}_fresh_conditioning")
        timing = []
        for k in ks:
            seconds, empty, count = 0.0, 0, 0
            for rep in range(ev["replicates"]):
                for i in range(len(xs)):
                    with np.load(cell_path(run, "final", sampler, rep, i, k)) as cell:
                        seconds += float(cell["latency_seconds"])
                        empty += int((cell["revealed"] == 0).sum())
                        count += len(cell["samples"])
            timing.append({"K": k, "seconds_per_sample": seconds / count,
                           "empty_pass_fraction": empty / (count * k)})
        atomic_json(output / f"{sampler}_compute.json", timing)
        for ix in [0, len(xs) // 2, len(xs) - 1]:
            fig, axes = plt.subplots(1, len(ks) + 1, figsize=(3 * (len(ks) + 1), 3))
            pmfs = [target.pair_pmf(xs[ix])]
            for k in ks:
                counts = [load_cell(cell_path(run, "final", sampler, r, ix, k))[1]["pair_1"][0]
                          for r in range(ev["replicates"])]
                pmfs.append(sum(counts) / sum(c.sum() for c in counts))
            vmax = max(p.max() for p in pmfs)
            for ax, pmf, title in zip(axes, pmfs, ["target"] + [f"K={k}" for k in ks]):
                ax.imshow(pmf, vmin=0, vmax=vmax)
                ax.set_title(f"{title}, x={xs[ix]:g}")
            finish(fig, f"{sampler}_pair_x{ix}")
        for budget in ev["mean_budgets"]:
            entry = next(e for e in oracle if np.isclose(e["budget"], budget))
            baseline = next(e for e in data["frontiers"]["independent"] if np.isclose(e["budget"], budget))
            ci = entry["gap_ci95"]
            label = "unavailable" if ci is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"
            lines.append(f"| {sampler} | {budget:g} | {entry['final_D']:.4f} | {baseline['final_D']:.4f} | {entry['gap_vs_independent']:.4f} | {label} |")
    lines += ["", "## Interpretation", "",
              "Inspect maximum-budget fit, target sampling noise, conditioning, marginals and window TV before interpreting a routing gap.",
              "Larger K is not assumed to improve quality. Empty controlled-reveal passes are charged and saved in evaluation trajectories.",
              "Negative or inconclusive gaps are valid outcomes; no numerical scientific acceptance threshold is imposed.",
              "Raw samples, histograms, per-replicate scores and policies are retained; report generation requires no new sampling."]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Report written: {output}", flush=True)
