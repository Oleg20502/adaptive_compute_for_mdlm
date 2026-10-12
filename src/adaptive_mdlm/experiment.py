"""Training and independent frozen-checkpoint evaluations."""

from pathlib import Path
import json
import hashlib

import numpy as np
import torch

from . import config
from .io import (atomic_json, atomic_npz, atomic_torch, configure_runtime, digest,
                 environment, rng, seed_for, torch_rng)
from .metrics import measure, tv
from .model import Denoiser, denoising_loss
from .sampling import sample
from .targets import Target
from .exact import ExactDenoiser


def evaluation_identity(cfg, run):
    if all(s.startswith("ideal_") for s in cfg["evaluation"]["samplers"]):
        key = json.dumps(cfg["target"], sort_keys=True).encode()
        return "exact-target:" + hashlib.sha256(key).hexdigest()
    return digest(Path(run) / "best.pt")


def prepare(cfg, run):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    resolved = run / "config.yaml"
    if resolved.exists():
        previous = config.load(resolved)
        # Runtime placement can change when copying a run between CPU and GPU.
        for key in ["device", "threads"]:
            previous[key] = cfg[key]
        if previous != cfg:
            raise ValueError("Run config differs from saved config; choose a new output directory")
    else:
        config.save(cfg, resolved)
        atomic_json(run / "environment.json", environment())
    target = Target.create(cfg["target"])
    permutations = run / "permutations.npy"
    if permutations.exists():
        if not np.array_equal(np.load(permutations), target.permutations):
            raise ValueError("Saved permutations do not match config")
    else:
        np.save(permutations, target.permutations)
    return run, target


def make_model(cfg):
    torch.manual_seed(seed_for(cfg["training"]["seed"], "model"))
    return Denoiser(cfg["target"]["n"], cfg["target"]["length"], **cfg["model"]).to(cfg["device"])


def validate_target(cfg, run):
    run, target = prepare(cfg, run)
    ev = cfg["evaluation"]
    records = []
    for x in ev["x_grid"]:
        y = target.sample(x, rng(ev["seed"], "target-validation", x), ev["samples"])
        scores, counts = measure(target, x, y, ev["lags"], ev["lag_weights"], ev["window_size"])
        marginal_tolerance = 6 * np.sqrt((1 / target.n) * (1 - 1 / target.n) / len(y)) + 1 / len(y)
        if np.any(np.abs(counts["marginal"] / len(y) - 1 / target.n) > marginal_tolerance):
            raise AssertionError(f"Target marginal uniformity failed at x={x}")
        for lag in ev["lags"]:
            expected = float(target.hit_rate(x, lag))
            # Per-edge hit checks have a binomial standard error, unlike the
            # averaged edge statistic whose within-sequence correlation varies.
            for j in range(target.length - lag):
                hit = y[:, j + lag] == target.composition(j, lag)[y[:, j]]
                tolerance = 6 * np.sqrt(expected * (1 - expected) / len(y)) + 1 / len(y)
                if abs(hit.mean() - expected) > tolerance:
                    raise AssertionError(f"Target hit identity failed at x={x}, lag={lag}, edge={j}")
        if target.n**target.length <= 65536:
            _, pmf = target.enumerate_joint(x)
            if not np.isclose(pmf.sum(), 1):
                raise AssertionError("Target joint is not normalized")
        for lag in ev["lags"]:
            if not np.isclose(target.pair_pmf(x, 0, lag).sum(), 1):
                raise AssertionError("Target pair PMF is not normalized")
        records.append({"x": x, **scores})
    atomic_json(run / "target_validation.json", records)
    if target.mode == "board":
        atomic_json(run / "ideal_board.json", [
            {"x": x, "D_1": x * (1 - 1 / target.n), "D_2": 0.0}
            for x in ev["x_grid"]
        ])
    print(f"Target validated: {target.mode}, {len(records)} conditions", flush=True)


def validation_loss(model, target, cfg):
    tr, diffusion = cfg["training"], cfg["diffusion"]
    data_rng = rng(tr["seed"], "validation-data")
    x = data_rng.random(tr["validation_samples"])
    y = target.sample(x, data_rng)
    generator = torch_rng(cfg["device"], tr["seed"], "validation-corruption")
    total = 0.0
    model.eval()
    with torch.inference_mode():
        for lo in range(0, len(y), tr["batch_size"]):
            xx = torch.tensor(x[lo:lo + tr["batch_size"]], dtype=torch.float32, device=cfg["device"])
            yy = torch.tensor(y[lo:lo + tr["batch_size"]], device=cfg["device"])
            loss = denoising_loss(model, yy, xx, generator, **diffusion)
            total += loss.item() * len(yy)
    return total / len(y)


def train(cfg, run):
    configure_runtime(cfg)
    run, target = prepare(cfg, run)
    provenance = run / "provenance.json"
    if provenance.exists() and json.loads(provenance.read_text())["kind"] == "frozen-view":
        raise ValueError("Frozen evaluation views cannot be trained; continue the parent training run")
    tr = cfg["training"]
    model = make_model(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    start, best, history = 0, float("inf"), []
    last_path = run / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=cfg["device"], weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, best, history = checkpoint["step"], checkpoint["best_loss"], checkpoint["history"]
    if start >= tr["updates"]:
        # Recover an interruption after last.pt was written but before the
        # completion marker was atomically installed.
        completion_path = run / "training_complete.json"
        completion = {"updates": tr["updates"], "best_sha256": digest(run / "best.pt")}
        if completion_path.exists() and json.loads(completion_path.read_text()) != completion:
            raise ValueError("Completed training checkpoint was modified")
        atomic_json(completion_path, completion)
        print(f"Training already complete: {run}", flush=True)
        return
    atomic_json(run / "training_environment.json", environment())
    for step in range(start + 1, tr["updates"] + 1):
        data_rng = rng(tr["seed"], "train-data", step)
        x = data_rng.random(tr["batch_size"])
        clean = target.sample(x, data_rng)
        xx = torch.tensor(x, dtype=torch.float32, device=cfg["device"])
        yy = torch.tensor(clean, device=cfg["device"])
        generator = torch_rng(cfg["device"], tr["seed"], "train-corruption", step)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = denoising_loss(model, yy, xx, generator, **cfg["diffusion"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tr["clip"], error_if_nonfinite=True)
        lr = tr["lr"] * min(1.0, step / max(1, tr["warmup"]))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        history.append({"step": step, "train_loss": loss.item(), "lr": lr})
        if step % tr["validate_every"] == 0 or step == tr["updates"] or step in tr["checkpoint_steps"]:
            val = validation_loss(model, target, cfg)
            if not np.isfinite(val):
                raise FloatingPointError("Nonfinite validation loss")
            history[-1]["validation_loss"] = val
            if val < best:
                best = val
                atomic_torch(run / "best.pt", {"model": model.state_dict(), "step": step,
                                               "validation_loss": val, "config": cfg})
            atomic_torch(last_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                    "step": step, "best_loss": best, "history": history})
            if step in tr["checkpoint_steps"]:
                snapshots = run / "checkpoints"
                snapshots.mkdir(exist_ok=True)
                atomic_torch(snapshots / f"step_{step}.pt", {"model": model.state_dict(), "step": step,
                                                          "validation_loss": val, "config": cfg})
            atomic_json(run / "training.json", history)
            print(f"{run.name}: step={step} train={loss.item():.4f} val={val:.4f} best={best:.4f}", flush=True)
    atomic_json(run / "training_complete.json", {"updates": tr["updates"], "best_sha256": digest(run / "best.pt")})


def cell_path(run, phase, sampler, replicate, ix, k):
    return Path(run) / "evaluation" / phase / sampler / f"r{replicate}_x{ix}_k{k}.npz"


def evaluate(cfg, run):
    configure_runtime(cfg)
    run, target = prepare(cfg, run)
    ev = cfg["evaluation"]
    checkpoint_path = run / "best.pt"
    checkpoint_hash = evaluation_identity(cfg, run)
    model = None
    if not checkpoint_hash.startswith("exact-target:"):
        completed = json.loads((run / "training_complete.json").read_text())
        if completed["best_sha256"] != checkpoint_hash:
            raise ValueError("Best checkpoint changed after training completed")
        model = make_model(cfg)
        checkpoint = torch.load(checkpoint_path, map_location=cfg["device"], weights_only=False)
        model.load_state_dict(checkpoint["model"])
        model.eval().requires_grad_(False)
    exact = ExactDenoiser(target)
    root = run / "evaluation"
    root.mkdir(exist_ok=True)
    manifest_path = root / "manifest.json"
    fresh = rng(ev["seed"], "fresh-x").random(ev["fresh_x_count"]).tolist()
    manifest = {"checkpoint_sha256": checkpoint_hash, "x_grid": ev["x_grid"], "fresh_x": fresh,
                "samples": ev["samples"], "replicates": ev["replicates"],
                "batch_size": ev["batch_size"], "seed": ev["seed"]}
    # Existing manifests remain compatible; units are recorded in each cell.
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Evaluation manifest changed")
    atomic_json(manifest_path, manifest)
    atomic_json(root / "environment.json", environment())
    for phase in ["selection", "final", "fresh"]:
        conditions = fresh if phase == "fresh" else ev["x_grid"]
        for replicate in range(ev["replicates"]):
            for ix, x in enumerate(conditions):
                baseline = root / phase / "target" / f"r{replicate}_x{ix}.npz"
                baseline.parent.mkdir(parents=True, exist_ok=True)
                if not baseline.exists():
                    a = target.sample(x, rng(ev["seed"], phase, "target-a", replicate, ix), ev["samples"])
                    b = target.sample(x, rng(ev["seed"], phase, "target-b", replicate, ix), ev["samples"])
                    scores, counts_a = measure(target, x, a, ev["lags"], ev["lag_weights"], ev["window_size"])
                    _, counts_b = measure(target, x, b, ev["lags"], ev["lag_weights"], ev["window_size"])
                    empirical_pairs = {}
                    for lag in ev["lags"]:
                        empirical_pairs[lag] = float(np.mean([
                            tv(ca / ca.sum(), cb / cb.sum())
                            for ca, cb in zip(counts_a[f"pair_{lag}"], counts_b[f"pair_{lag}"])
                        ]))
                    scores["target_vs_target_D"] = (empirical_pairs[1] if target.mode == "board" else
                        sum(w * empirical_pairs[r] for r, w in zip(ev["lags"], ev["lag_weights"])))
                    atomic_npz(baseline, scores_json=json.dumps(scores), samples=a, samples_b=b,
                               **counts_a, **{f"second_{key}": value for key, value in counts_b.items()})
                for sampler in ev["samplers"]:
                    for k in ev["budgets"]:
                        path = cell_path(run, phase, sampler, replicate, ix, k)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        if path.exists():
                            continue
                        generator = torch_rng(cfg["device"], ev["seed"], phase, sampler, replicate, ix, k)
                        batches, trajectory, latency = [], [], 0.0
                        for lo in range(0, ev["samples"], ev["batch_size"]):
                            count = min(ev["batch_size"], ev["samples"] - lo)
                            xx = torch.full((count,), x, dtype=torch.float32, device=cfg["device"])
                            ideal = sampler.startswith("ideal_")
                            result = sample(exact if ideal else model, xx, k, sampler.removeprefix("ideal_"),
                                            generator, cfg["diffusion"]["noise_eps"])
                            if result.nfe != k:
                                raise AssertionError("Actual NFE differs from requested budget")
                            batches.append(result.samples.cpu().numpy())
                            trajectory.append(np.array(result.revealed_per_pass).T)
                            latency += result.latency_seconds
                        y = np.concatenate(batches)
                        scores, counts = measure(target, x, y, ev["lags"], ev["lag_weights"], ev["window_size"])
                        atomic_npz(path, samples=y, revealed=np.concatenate(trajectory),
                                   scores_json=json.dumps(scores), x=x, nfe=k,
                                   latency_seconds=latency, batch_size=ev["batch_size"],
                                   sampling_seed=seed_for(ev["seed"], phase, sampler, replicate, ix, k),
                                   neural_nfe=0 if ideal else k, exact_conditioning_calls=k if ideal else 0,
                                   cost_unit="exact_conditioning_rounds" if ideal else "neural_nfe",
                                   device=cfg["device"], checkpoint_sha256=checkpoint_hash, **counts)
                        # nfe is the interface call count; exact-target calls are
                        # conditioning rounds, not neural NFE or matched FLOPs.
            print(f"Evaluation {phase} replicate {replicate + 1}/{ev['replicates']} complete", flush=True)
    if evaluation_identity(cfg, run) != checkpoint_hash:
        raise RuntimeError("Frozen checkpoint changed during evaluation")
    atomic_json(root / "complete.json", manifest)
