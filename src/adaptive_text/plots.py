"""Plot exclusively from saved aggregate artifacts."""

import os
from pathlib import Path
import tempfile

import numpy as np


def plot_report(report, output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "adaptive-text-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    label = " [MOCK]" if report["backend"] == "mock" else ""

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / name, dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for kind, points in report["frontiers"].items():
        x = [p["mean_nfe"] for p in points]
        y = np.array([p["accuracy"] for p in points]) * 100
        ax.plot(x, y, ".-", label=kind)
        ax.fill_between(x, [100*p["accuracy_ci"][0] for p in points],
                        [100*p["accuracy_ci"][1] for p in points], alpha=0.15)
    ax.scatter([p["mean_nfe"] for p in report["fixed"]],
               [100*p["accuracy"] for p in report["fixed"]], c="black", marker="x", label="fixed K")
    ax.set(xlabel="Mean actual NFE", ylabel="Accuracy (%)", title="Independent evaluation" + label)
    ax.legend()
    save(fig, "frontier.png")

    inverse = report["compute_for_accuracy"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for kind in ["independent", "oracle"]:
        ax.plot([100*p["accuracy"] for p in inverse], [p[f"{kind}_compute"] for p in inverse], label=kind)
    ax.set(xlabel="Accuracy (%)", ylabel="Minimum mean NFE", title="Descriptive eval envelope" + label)
    ax.legend()
    save(fig, "compute_for_accuracy.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = [100*p["accuracy"] for p in inverse]
    axes[0].plot(x, [100*p["compute_savings"] for p in inverse])
    axes[1].plot(x, [p["speedup"] for p in inverse])
    for ax in axes:
        ax.set_xlabel("Accuracy (%)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Compute savings (%)")
    axes[1].set_ylabel("Speedup (independent / oracle)")
    fig.suptitle("Descriptive compute gain" + label)
    save(fig, "compute_gain.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    points = report["frontiers"]["oracle"]
    axes[0].plot([p["budget_cap"] for p in points], [100*p["accuracy_gain"] for p in points])
    axes[0].fill_between([p["budget_cap"] for p in points],
                         [100*p["gain_ci"][0] for p in points],
                         [100*p["gain_ci"][1] for p in points], alpha=0.2)
    axes[0].set(xlabel="Mean NFE cap", ylabel="Accuracy gain (pp)")
    caps = sorted(set(p["budget_cap"] for p in report["sensitivity"]))
    # Three representative caps keep this diagnostic readable.
    for cap in sorted(set(caps[i] for i in [0, len(caps)//2, len(caps)-1])) if caps else []:
        subset = [p for p in report["sensitivity"] if p["budget_cap"] == cap]
        axes[1].plot([p["est_samples"] for p in subset],
                     [100*p["accuracy_gain"] for p in subset], ".-", label=f"B={cap:g}")
    axes[1].set(xlabel="Est rollouts per question/K", ylabel="Eval accuracy gain (pp)")
    if caps:
        axes[1].legend()
    fig.suptitle("Finite-sample oracle" + label)
    save(fig, "oracle_stability.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for item in report["marginal_gains"]:
        axes[0].hist(item["est_gains"], bins=15, alpha=0.4, label=f"{item['K_low']}->{item['K_high']}")
    axes[0].set(xlabel="Estimated marginal accuracy gain", ylabel="Questions")
    if report["marginal_gains"]:
        axes[0].legend()
    for j, k in enumerate(report["K"]):
        axes[1].plot([p["budget_cap"] for p in points], [p["allocation"][j] for p in points], label=f"K={k}")
    axes[1].set(xlabel="Mean NFE cap", ylabel="Oracle allocation fraction")
    axes[1].legend()
    axes[2].bar(list(report["statuses"]), list(report["statuses"].values()))
    axes[2].tick_params(axis="x", labelrotation=65)
    axes[2].set_ylabel("Completions")
    fig.suptitle("Diagnostics (marginal histogram includes sampling noise)" + label)
    save(fig, "diagnostics.png")
