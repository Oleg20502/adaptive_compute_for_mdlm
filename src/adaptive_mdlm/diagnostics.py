"""Paired, independent denoising probes against exact Markov conditionals."""

import json
from pathlib import Path

import numpy as np
import torch

from .exact import posterior
from .experiment import cell_path, make_model, prepare
from .io import atomic_json, configure_runtime, digest, rng, torch_rng
from .model import noise
from .sampling import reveal_groups


def diagnose(cfg, run):
    configure_runtime(cfg)
    run, target = prepare(cfg, run)
    checkpoint_hash = digest(run / "best.pt")
    complete = json.loads((run / "training_complete.json").read_text())
    if complete["best_sha256"] != checkpoint_hash:
        raise ValueError("Denoising probe checkpoint does not match completion marker")
    dg, ev = cfg["diagnostics"], cfg["evaluation"]
    manifest = {"checkpoint_sha256": checkpoint_hash, "settings": dg,
                "target": cfg["target"], "device": cfg["device"]}
    output = run / "diagnostics.json"
    if output.exists() and json.loads(output.read_text())["manifest"] == manifest:
        return
    model = make_model(cfg)
    cp = torch.load(run / "best.pt", map_location=cfg["device"], weights_only=False)
    model.load_state_dict(cp["model"])
    model.eval().requires_grad_(False)
    probes = []
    with torch.inference_mode():
        for condition in ["uniform", *dg["x_values"]]:
            for replicate in range(dg["replicates"]):
                # No checkpoint/variant name in seeds: comparison checkpoints
                # share target examples and corruption draws within a seed pair.
                data_rng = rng(dg["seed"], "denoise-data", cfg["training"]["seed"], condition, replicate)
                x = data_rng.random(dg["samples"]) if condition == "uniform" else np.full(dg["samples"], condition)
                y = target.sample(x, data_rng)
                generator = torch_rng(cfg["device"], dg["seed"], "denoise-mask", cfg["training"]["seed"], condition, replicate)
                sums = {key: 0.0 for key in ["weighted_KL", "bayes_entropy", "model_nll", "bayes_nll", "masked_TV"]}
                mask_count = 0
                for lo in range(0, len(y), dg["batch_size"]):
                    xx = torch.tensor(x[lo:lo + dg["batch_size"]], device=cfg["device"], dtype=torch.float32)
                    yy = torch.tensor(y[lo:lo + dg["batch_size"]], device=cfg["device"])
                    t = cfg["diffusion"]["time_eps"] + (1 - cfg["diffusion"]["time_eps"]) * torch.rand(len(xx), device=xx.device, generator=generator)
                    sigma, derivative = noise(t, cfg["diffusion"]["noise_eps"])
                    mask = torch.rand(yy.shape, device=xx.device, generator=generator) < (-torch.expm1(-sigma))[:, None]
                    noisy = torch.where(mask, target.n, yy)
                    exact = posterior(target, xx, noisy)
                    log_exact = exact.clamp_min(1e-300).log()
                    log_model = model(noisy, sigma, xx).to(torch.float64)
                    kl = torch.zeros_like(t[:, None].expand_as(yy), dtype=torch.float64)
                    kl[mask] = (exact[mask] * (log_exact[mask] - log_model[mask])).sum(dim=-1)
                    entropy = -(exact * log_exact).sum(dim=-1) * mask
                    weight = (derivative / torch.expm1(sigma))[:, None]
                    model_nll = -log_model.gather(-1, yy[..., None]).squeeze(-1)
                    bayes_nll = -log_exact.gather(-1, yy[..., None]).squeeze(-1) * mask
                    for key, value in [("weighted_KL", kl), ("bayes_entropy", entropy),
                                       ("model_nll", model_nll), ("bayes_nll", bayes_nll)]:
                        sums[key] += float((value * weight).sum())
                    sums["masked_TV"] += float((0.5 * (exact[mask] - log_model[mask].exp()).abs().sum(dim=-1)).sum())
                    mask_count += int(mask.sum())
                values = {key: (value / mask_count if mask_count else None) if key == "masked_TV"
                          else value / (len(y) * target.length) for key, value in sums.items()}
                probes.append({"condition": condition, "replicate": replicate, **values})
    trajectory = []
    if "controlled" in ev["samplers"]:
        with torch.inference_mode():
            for condition in dg["x_values"]:
                if condition not in ev["x_grid"]:
                    continue
                ix = ev["x_grid"].index(condition)
                for k in ev["budgets"]:
                    path = cell_path(run, "final", "controlled", 0, ix, k)
                    if not path.exists():
                        continue
                    with np.load(path) as data:
                        if data["checkpoint_sha256"].item() != checkpoint_hash:
                            raise ValueError("Trajectory samples belong to another checkpoint")
                        y = data["samples"][:dg["trajectory_samples"]]
                    yy = torch.tensor(y, device=cfg["device"])
                    noisy = torch.full_like(yy, target.n)
                    xx = torch.full((len(y),), condition, dtype=torch.float32, device=cfg["device"])
                    for step, group in enumerate(reveal_groups(target.mode, target.length, k)):
                        if not group:
                            continue
                        sigma = noise(torch.full_like(xx, 1 - step / k), cfg["diffusion"]["noise_eps"])[0]
                        exact = posterior(target, xx, noisy)[:, group]
                        predicted = model(noisy, sigma, xx)[:, group].to(torch.float64)
                        positive = exact > 0
                        divergence = torch.where(positive, exact * (exact.clamp_min(1e-300).log() - predicted), 0).sum(dim=-1)
                        trajectory.append({"x": condition, "K": k, "pass": step + 1, "positions": group,
                                           "samples": len(y), "TV": float((0.5 * (exact - predicted.exp()).abs().sum(dim=-1)).mean()),
                                           "KL": float(divergence.mean())})
                        noisy[:, group] = yy[:, group]
    atomic_json(output, {"manifest": manifest, "checkpoint_step": cp["step"], "random_mask_probes": probes,
                         "controlled_trajectory_probes": trajectory,
                         "normalization": "weighted_KL is normalized by all output positions; masked_TV by masked positions"})
    print(f"Exact-conditional denoising diagnostics: {run}", flush=True)
