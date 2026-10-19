"""Resolved, validated configuration; every Open choice remains explicit."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml


DEFAULTS = {
    "device": "cuda", "threads": 1, "deterministic": True,
    "target": {"mode": "chain", "n": 8, "length": 16, "rho_max": 0.9,
               "permutation_kind": "random", "permutation_seed": 11},
    "model": {"width": 128, "depth": 4, "heads": 4, "ff_multiplier": 4, "dropout": 0.0},
    "diffusion": {"noise_eps": 1e-3, "time_eps": 1e-5},
    "training": {"seed": 101, "x_distribution": "uniform", "updates": 30000, "batch_size": 256, "lr": 3e-4,
                 "weight_decay": 0.01, "warmup": 500, "clip": 1.0,
                 "validate_every": 500, "validation_samples": 4096, "checkpoint_steps": []},
    "diagnostics": {"seed": 7001, "samples": 4096, "replicates": 3,
                    "batch_size": 256, "x_values": [0.0, 0.5, 1.0], "trajectory_samples": 512},
    "followup": {"source_updates": 30000, "permutation_seeds": [11, 23, 37],
                 "training_seeds": [101, 202], "milestones": [30000, 60000],
                 "variants": ["capacity", "length_8", "length_32", "rho_0.5", "rho_0.99"]},
    "budget_study": {
        "source_variant": "convergence/best_final", "permutation_seeds": [11, 23, 37],
        "training_seeds": [101, 202], "backends": ["learned", "exact"],
        "grids": [
            {"name": "sparse8", "budgets": [1, 2, 4, 5, 8]},
            {"name": "sparse16", "budgets": [1, 2, 4, 5, 8, 16]},
            {"name": "dense8_plus16", "budgets": list(range(1, 9)) + [16]},
            {"name": "dense16", "budgets": list(range(1, 17))},
        ],
    },
    "router": {
        "seeds": [301, 302, 303], "hidden": [32, 32], "steps": 3000,
        "validate_every": 100, "patience": 10, "lr": 0.003, "weight_decay": 0.0001,
        "loss": "curve", "train_replicates": [0, 1, 2], "validation_replicates": [3, 4],
        "train_x_count": None, "validation_budgets": [2, 3, 4, 5, 6, 8],
        "test_midpoints": True, "device": "cpu",
    },
    "evaluation": {"seed": 1001, "x_grid": [round(i / 20, 3) for i in range(21)],
                   "x_weights": None, "fresh_x_count": 8, "budgets": [1, 2, 4, 8],
                   "samplers": ["standard", "controlled"], "samples": 20000,
                   "replicates": 5, "batch_size": 512, "lags": [1, 2, 4],
                   "lag_weights": [1 / 3] * 3, "window_size": 3,
                   "mean_budgets": [2, 3, 4, 6], "frontier_points": 29,
                   "lambda_values": [0.0] + np.geomspace(1e-4, 10, 61).tolist(),
                   "bootstrap_samples": 2000},
}


def merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        if key not in result:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected mapping for {key}")
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def load(path, overrides=()):
    with open(path) as f:
        cfg = merge(DEFAULTS, yaml.safe_load(f) or {})
    for override in overrides:
        key, raw = override.split("=", 1)
        parts = key.split(".")
        node = cfg
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise ValueError(f"Unknown override: {key}")
        node[parts[-1]] = yaml.safe_load(raw)
    validate(cfg)
    return cfg


def validate(cfg):
    from .targets import Target
    target = Target.create(cfg["target"])
    model, ev, tr = cfg["model"], cfg["evaluation"], cfg["training"]
    if min(model["width"], model["depth"], model["heads"], model["ff_multiplier"]) < 1 or model["width"] % model["heads"]:
        raise ValueError("Invalid model dimensions")
    if tr["x_distribution"] != "uniform":
        raise ValueError("Only uniform training x is implemented; other p(x) are an explicit future ablation")
    steps = tr["checkpoint_steps"]
    if steps != sorted(set(steps)) or any(not isinstance(s, int) or not 1 <= s <= tr["updates"] for s in steps):
        raise ValueError("checkpoint_steps must be sorted unique integer updates inside training range")
    if model["dropout"] != 0:
        raise ValueError("Phase-0 implementation uses dropout=0 for explicit RNG reproducibility")
    for key in ["updates", "batch_size", "validate_every", "validation_samples"]:
        if tr[key] < 1:
            raise ValueError(f"training.{key} must be positive")
    if tr["warmup"] < 0 or tr["lr"] <= 0 or tr["clip"] <= 0 or tr["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    if not 0 < cfg["diffusion"]["noise_eps"] < 1 or not 0 < cfg["diffusion"]["time_eps"] < 1:
        raise ValueError("Diffusion epsilons must be in (0,1)")
    x, ks, lags = np.array(ev["x_grid"]), ev["budgets"], ev["lags"]
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0) or x[0] < 0 or x[-1] > 1:
        raise ValueError("x_grid must be sorted, unique and inside [0,1]")
    if ev["x_weights"] is None:
        ev["x_weights"] = (np.ones(len(x)) / len(x)).tolist()
    weights = np.array(ev["x_weights"])
    if weights.shape != x.shape or np.any(weights <= 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Invalid x weights")
    if not ks or ks != sorted(set(ks)) or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("Budgets must be positive sorted unique integers")
    if target.mode == "board" and ks != [1, 2]:
        raise ValueError("Board protocol requires budgets [1,2]")
    if not lags or 1 not in lags or len(set(lags)) != len(lags) or any(r < 1 or r >= target.length for r in lags):
        raise ValueError("Lags must be unique, include 1 and be shorter than the output")
    lw = np.array(ev["lag_weights"])
    if len(lw) != len(lags) or np.any(lw < 0) or not np.isclose(lw.sum(), 1):
        raise ValueError("Invalid lag weights")
    if ev["window_size"] < (3 if target.mode == "chain" and target.length >= 3 else 2):
        raise ValueError("Higher-order window diagnostic must cover at least three chain tokens")
    if target.n**min(ev["window_size"], target.length) > 65536:
        raise ValueError("Window histogram exceeds safety limit")
    for key in ["samples", "replicates", "batch_size", "frontier_points", "bootstrap_samples"]:
        if ev[key] < 1:
            raise ValueError(f"evaluation.{key} must be positive")
    if ev["fresh_x_count"] < 0 or any(b < ks[0] or b > ks[-1] for b in ev["mean_budgets"]):
        raise ValueError("Invalid fresh x count or mean budgets")
    if not ev["samplers"] or not set(ev["samplers"]) <= {"standard", "controlled", "ideal_standard", "ideal_controlled"} or len(set(ev["samplers"])) != len(ev["samplers"]):
        raise ValueError("Unknown or repeated sampler")
    dg = cfg["diagnostics"]
    if any(dg[key] < 1 for key in ["samples", "replicates", "batch_size", "trajectory_samples"]):
        raise ValueError("Diagnostic sample counts must be positive")
    if not dg["x_values"] or any(not 0 <= x <= 1 for x in dg["x_values"]):
        raise ValueError("Diagnostic x values must lie in [0,1]")
    fu = cfg["followup"]
    if any(not isinstance(seed, int) or seed < 0 for seed in fu["permutation_seeds"] + fu["training_seeds"]):
        raise ValueError("Follow-up seeds must be nonnegative integers")
    for key in ["permutation_seeds", "training_seeds"]:
        if not fu[key] or len(set(fu[key])) != len(fu[key]):
            raise ValueError(f"Follow-up {key} must be nonempty and unique")
    if (not fu["milestones"] or fu["milestones"] != sorted(set(fu["milestones"]))
            or any(not isinstance(s, int) or s < 1 for s in fu["milestones"])):
        raise ValueError("Follow-up milestones must be positive sorted integer steps")
    if not set(fu["variants"]) <= {"capacity", "length_8", "length_32", "rho_0.5", "rho_0.99"}:
        raise ValueError("Unknown follow-up variant")
    if not ev["lambda_values"] or any(lam < 0 for lam in ev["lambda_values"]):
        raise ValueError("Nonnegative lambda values required")
    if cfg["device"] not in {"cpu", "cuda"} or cfg["threads"] < 1:
        raise ValueError("Use cpu or cuda and positive thread count")


def save(cfg, path):
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=True))
