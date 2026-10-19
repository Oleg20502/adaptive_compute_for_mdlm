"""Learn a curve router from selection data; evaluate frozen policies on fresh tables."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch

from . import config
from .allocation import expected, optimize
from .checkpoints import initialize
from .experiment import cell_path, evaluate, evaluation_identity, prepare
from .io import atomic_json, atomic_npz, atomic_torch, configure_runtime, digest, rng, seed_for
from .router import CurveRouter, PricePolicy, calibrate, interpolate, recovered_gap


def validate_router(cfg):
    config.validate(cfg)
    r, ev, study = cfg["router"], cfg["evaluation"], cfg["budget_study"]
    if cfg["target"]["mode"] != "chain":
        raise ValueError("Router study currently implements the chain protocol")
    if len(ev["budgets"]) < 2:
        raise ValueError("Router study needs at least two operating points")
    for key in ["seeds", "train_replicates", "validation_replicates"]:
        values = r[key]
        if not values or len(set(values)) != len(values) or any(not isinstance(v, int) or v < 0 for v in values):
            raise ValueError(f"Invalid router.{key}")
    if set(r["train_replicates"]) & set(r["validation_replicates"]):
        raise ValueError("Router training and validation replicates must be disjoint")
    if (not r["hidden"] or any(not isinstance(v, int) or v < 1 for v in r["hidden"])
            or any(not isinstance(r[k], int) or r[k] < 1 for k in ["steps", "validate_every", "patience"])
            or not np.isfinite([r["lr"],r["weight_decay"]]).all()
            or r["lr"] <= 0 or r["weight_decay"] < 0 or r["loss"] not in {"curve", "marginal"}
            or r["device"] not in {"cpu", "cuda"} or not isinstance(r["test_midpoints"], bool)):
        raise ValueError("Invalid router architecture/optimizer/loss settings")
    if r["train_x_count"] is not None and (not isinstance(r["train_x_count"], int) or r["train_x_count"] < 2):
        raise ValueError("train_x_count must be None or an integer >= 2")
    if not r["validation_budgets"] or any(not ev["budgets"][0] <= b <= ev["budgets"][-1] for b in r["validation_budgets"]):
        raise ValueError("Validation budgets must be inside the evaluated K range")
    previous, names = set(), set()
    for grid in study["grids"]:
        ks = grid["budgets"]
        if (not grid["name"] or grid["name"] in names or ks != sorted(set(ks)) or not ks
                or not previous <= set(ks) or not set(ks) <= set(ev["budgets"])):
            raise ValueError("Router grids must be named nested subsets of evaluated K")
        previous = set(ks)
        names.add(grid["name"])
    if previous != set(ev["budgets"]):
        raise ValueError("Last router grid must contain every evaluated K")
    for key in ["permutation_seeds", "training_seeds"]:
        values = study[key]
        if not values or len(set(values)) != len(values) or any(not isinstance(v, int) or v < 0 for v in values):
            raise ValueError(f"Invalid budget_study.{key}")
    if not study["backends"] or not set(study["backends"]) <= {"learned", "exact"}:
        raise ValueError("Router backends must be learned and/or exact")


def score_table(cfg, run, phase, identity):
    """Only requested phase is opened; router fitting never opens final cells."""
    ev = cfg["evaluation"]
    rows, names = [], None
    for rep in range(ev["replicates"]):
        conditions = []
        for i in range(len(ev["x_grid"])):
            actions = []
            for k in ev["budgets"]:
                path = cell_path(run, phase, ev["samplers"][0], rep, i, k)
                # Check N without decompressing millions of generated tokens.
                with ZipFile(path) as archive, archive.open("samples.npy") as stream:
                    version = np.lib.format.read_magic(stream)
                    header = np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
                    shape, _, _ = header(stream)
                with np.load(path, allow_pickle=False) as cell:
                    if (cell["checkpoint_sha256"].item() != identity or shape[0] != ev["samples"]
                            or not np.isclose(cell["x"].item(),ev["x_grid"][i],atol=1e-10,rtol=0)
                            or cell["nfe"].item() != k):
                        raise ValueError("Evaluation cell identity/sample count differs")
                    scores = json.loads(cell["scores_json"].item())
                    if names is None:
                        names = sorted(scores)
                    if sorted(scores) != names:
                        raise ValueError("Inconsistent metric names in score table")
                    actions.append([scores[key] for key in names])
            conditions.append(actions)
        rows.append(conditions)
    values = np.asarray(rows)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite evaluation metrics")
    return values, names


def selection_data(source, cfg):
    source = Path(source)
    c = config.load(source / "config.yaml")
    ev, r = c["evaluation"], cfg["router"]
    if len(ev["samplers"]) != 1 or ev["samplers"][0] not in {"standard", "ideal_standard"}:
        raise ValueError("Router sources must be standard-only or ideal_standard-only budget studies")
    complete = json.loads((source / "evaluation/complete.json").read_text())
    identity = evaluation_identity(c, source)
    if identity != complete["checkpoint_sha256"]:
        raise ValueError("Source checkpoint changed after evaluation")
    for key in ["x_grid", "samples", "replicates", "seed", "batch_size"]:
        if complete[key] != ev[key]:
            raise ValueError(f"Source evaluation manifest/config {key} mismatch")
    if cfg["evaluation"]["seed"] == ev["seed"]:
        raise ValueError("Router evaluation must use a fresh seed")
    for key in ["budgets", "samples", "lags", "lag_weights", "window_size"]:
        if cfg["evaluation"][key] != ev[key]:
            raise ValueError(f"Router evaluation must preserve source {key}; keep finite-sample TV definitions matched")
    if max(r["train_replicates"] + r["validation_replicates"]) >= ev["replicates"]:
        raise ValueError("Router replicate split exceeds source replicate count")
    indices = np.arange(len(ev["x_grid"]))
    if r["train_x_count"] is not None:
        if r["train_x_count"] > len(indices):
            raise ValueError("train_x_count exceeds available conditions")
        indices = np.round(np.linspace(0, len(indices)-1, r["train_x_count"])).astype(int)
    values, names = score_table(c, source, "selection", identity)
    d = values[..., names.index("D")]
    train = d[np.asarray(r["train_replicates"])][:, indices].mean(axis=0)
    validation = d[np.asarray(r["validation_replicates"])][:, indices].mean(axis=0)
    weights = np.asarray(ev["x_weights"])[indices]
    weights /= weights.sum()
    fingerprint = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
    return c, {"xs": np.asarray(ev["x_grid"])[indices], "costs": np.asarray(ev["budgets"]),
               "train": train, "validation": validation, "weights": weights,
               "source_selection": values, "metric_names": np.asarray(names), "source_indices": indices,
               "source_identity": identity, "selection_scores_sha256": fingerprint}


def load_router(directory):
    directory = Path(directory)
    if (directory/"complete.json").exists() and json.loads((directory/"complete.json").read_text())["best_sha256"] != digest(directory/"best.pt"):
        raise ValueError("Router checkpoint differs from completion marker")
    cp = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    model = CurveRouter(len(cp["costs"]), cp["hidden"])
    model.load_state_dict(cp["model"])
    # Stable price ties when the same x is queried singly or in another batch.
    return model.eval().double()


def train_router(cfg, run, table, seed):
    directory = Path(run) / "routers" / f"r{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    r = cfg["router"]
    completion = directory / "complete.json"
    if completion.exists():
        saved = json.loads(completion.read_text())
        if saved["best_sha256"] != digest(directory / "best.pt"):
            raise ValueError("Router checkpoint differs from completion marker")
        return
    configure_runtime({**cfg, "device": r["device"]})
    torch.manual_seed(seed_for(seed, "curve-router"))
    scale = max(float(np.std(table["train"])), 1e-3)
    model = CurveRouter(len(table["costs"]), r["hidden"], table["train"].mean(axis=0), scale).to(r["device"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=r["lr"], weight_decay=r["weight_decay"])
    x = torch.as_tensor(table["xs"], dtype=torch.float32, device=r["device"])
    labels = torch.as_tensor(table["train"], dtype=torch.float32, device=r["device"])
    weights = torch.as_tensor(table["weights"], dtype=torch.float32, device=r["device"])
    start, best, stale, history = 0, float("inf"), 0, []
    last = directory / "last.pt"
    if last.exists():
        cp = torch.load(last, map_location=r["device"], weights_only=False)
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        start, best, stale, history = cp["step"], cp["best"], cp["stale"], cp["history"]
    for step in range(start+1, r["steps"]+1):
        if stale >= r["patience"]:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        residual = (model(x) - labels) / scale
        if r["loss"] == "curve":
            loss = (weights[:, None] * residual.square()).sum(dim=0).mean()
        else:
            # Adjacent differences determine the whole relative utility curve;
            # an anchor fixes the unidentifiable common per-x offset.
            differences = residual[:, 1:] - residual[:, :-1]
            loss = (weights[:, None] * differences.square()).sum(dim=0).mean() + .1 * (weights * residual[:, 0].square()).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite router loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % r["validate_every"] != 0 and step != r["steps"]:
            continue
        model.eval()
        predictions = model.predict(table["xs"])
        scores = []
        for b in r["validation_budgets"]:
            policy = optimize(predictions, table["costs"], b, weights=table["weights"])
            scores.append(expected(table["validation"], policy, table["weights"]))
        validation = float(np.mean(scores))
        history.append({"step": step, "train_loss": float(loss.item()), "validation_policy_D": validation,
                        "validation_mse": float(np.mean((predictions-table["validation"])**2))})
        if validation < best - 1e-12:
            best, stale = validation, 0
            atomic_torch(directory / "best.pt", {"model": model.state_dict(), "step": step, "seed": seed,
                "hidden": r["hidden"], "costs": table["costs"].tolist(), "validation_policy_D": best,
                "selection_scores_sha256": table["selection_scores_sha256"]})
        else:
            stale += 1
        atomic_torch(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                            "best": best, "stale": stale, "history": history})
        atomic_json(directory / "history.json", history)
        print(f"{Path(run).name}/r{seed}: step={step} val_policy_D={validation:.6f}", flush=True)
    # CPU predictor-only timing; this is not total deployed latency or speedup.
    fitted = load_router(directory)
    batch = np.tile(table["xs"], int(np.ceil(256/len(table["xs"]))))[:256]
    for _ in range(10):
        fitted.predict(batch)
    times = []
    for _ in range(50):
        start_time = time.perf_counter()
        fitted.predict(batch)
        times.append(time.perf_counter()-start_time)
    atomic_json(directory / "overhead.json", {"device": "cpu", "batch_size": len(batch),
        "dtype": str(next(fitted.parameters()).dtype),
        "median_batch_seconds": float(np.median(times)), "parameters": sum(p.numel() for p in fitted.parameters()),
        "scope": "predictor forward only; excludes policy dispatch, transfer and denoising"})
    atomic_json(completion, {"best_sha256": digest(directory / "best.pt"), "steps_completed": history[-1]["step"],
                            "early_stopped": stale >= r["patience"], "seed": seed})


def populations(source_cfg, eval_cfg):
    original = np.asarray(source_cfg["evaluation"]["x_grid"])
    xs = np.asarray(eval_cfg["evaluation"]["x_grid"])
    on_grid = np.isin(xs, original)
    result = {"grid": (np.flatnonzero(on_grid), np.asarray(source_cfg["evaluation"]["x_weights"]))}
    if (~on_grid).any():
        result["unseen"] = (np.flatnonzero(~on_grid), np.ones((~on_grid).sum())/(~on_grid).sum())
    return result


def evaluate_policies(cfg, run, table, source_cfg, eval_cfg, eval_run):
    identity = evaluation_identity(eval_cfg, eval_run)
    complete = json.loads((Path(eval_run) / "evaluation/complete.json").read_text())
    if complete["checkpoint_sha256"] != identity:
        raise ValueError("Fresh evaluation checkpoint mismatch")
    final, names = score_table(eval_cfg, eval_run, "final", identity)
    construction, construction_names = score_table(eval_cfg, eval_run, "selection", identity)
    if names != construction_names:
        raise ValueError("Selection/final metric names differ")
    xs = np.asarray(eval_cfg["evaluation"]["x_grid"])
    costs = table["costs"]
    predictors = {"interpolation": interpolate(table["xs"], table["train"], xs)}
    for seed in cfg["router"]["seeds"]:
        predictors[f"mlp_r{seed}"] = load_router(Path(run)/"routers"/f"r{seed}").predict(xs)
    result = {"sampler": eval_cfg["evaluation"]["samplers"][0], "target": cfg["target"],
              "base_training_seed": cfg["training"]["seed"], "router_seeds": cfg["router"]["seeds"],
              "evaluation_identity": identity, "evaluation_run": str(Path(eval_run).resolve()),
              "source_identity": table["source_identity"], "source_selection_scores_sha256": table["selection_scores_sha256"],
              "selection_table_sha256": digest(Path(run)/"selection_table.npz"),
              "router_checkpoint_sha256": {str(seed):digest(Path(run)/"routers"/f"r{seed}"/"best.pt") for seed in cfg["router"]["seeds"]},
              "training_x": table["xs"].tolist(), "populations": {},
              "objective": "expected conditional D; not D of the output mixture", "metric_names": names,
              "calibration": "unlabeled population x and predicted curves only; exact expected cost on that population",
              "uncertainty": "per-policy final replicates; report seed intervals average router seeds within each frozen model"}
    all_budgets = sorted(set(np.linspace(costs[0], costs[-1], cfg["evaluation"]["frontier_points"]).tolist()+cfg["evaluation"]["mean_budgets"]))
    di = names.index("D")
    for population, (indices, weights) in populations(source_cfg, eval_cfg).items():
        selections = construction[..., di][:, indices].mean(axis=0)
        values = final[:, indices]
        grids = {}
        for grid in cfg["budget_study"]["grids"]:
            subset = np.array([list(costs).index(k) for k in grid["budgets"]])
            ks = costs[subset]
            entries = []
            for b in all_budgets:
                if not ks[0] <= b <= ks[-1]:
                    continue
                methods = {}
                for kind in ["oracle", "independent", "monotone", *predictors]:
                    deployment = None
                    if kind in predictors:
                        predictions = predictors[kind][indices][:, subset]
                        deployment = calibrate(predictions, ks, b, weights)
                        policy = deployment.probabilities(predictions)
                    else:
                        policy = optimize(selections[:, subset], ks, b, kind, weights)
                    actual_cost = float(weights @ policy @ ks)
                    if not np.isclose(actual_cost, b, atol=1e-7, rtol=0):
                        raise AssertionError("Router comparison budget is not matched")
                    metrics = np.einsum("x,xk,rxkm->rm", weights, policy, values[:, :, subset, :])
                    methods[kind] = {"D": float(metrics[:, di].mean()), "replicates": metrics[:, di].tolist(),
                                     "actual_cost": actual_cost, "policy": policy.tolist(),
                                     "auxiliary": {name: metrics[:, j].tolist() for j, name in enumerate(names) if name != "D"}}
                    if deployment is not None:
                        methods[kind]["deployment"] = deployment.as_dict()
                o, i = methods["oracle"]["D"], methods["independent"]["D"]
                for method in methods.values():
                    method["error_gain_vs_independent"] = None if i <= 0 else float(1-method["D"]/i)
                    method["recovered_oracle_gap"] = recovered_gap(method["D"], o, i)
                entries.append({"B": float(b), "methods": methods})
            grids[grid["name"]] = {"budgets": ks.tolist(), "frontier": entries}
        fixed = [{"K": int(k), "D": float((values[:, :, j, di] @ weights).mean())} for j,k in enumerate(costs)]
        floors = []
        for rep in range(eval_cfg["evaluation"]["replicates"]):
            row = []
            for index in indices:
                with np.load(Path(eval_run)/"evaluation/final/target"/f"r{rep}_x{index}.npz", allow_pickle=False) as cell:
                    scores = json.loads(cell["scores_json"].item())
                    row.append([scores[name] for name in names])
            floors.append(row)
        floors = np.asarray(floors)
        result["populations"][population] = {"x": xs[indices].tolist(), "weights": weights.tolist(), "grids": grids,
            "fixed": fixed, "target_floor_D": float((floors[...,di] @ weights).mean()),
            "target_floor_auxiliary": {name:float((floors[...,j] @ weights).mean()) for j,name in enumerate(names) if name != "D"},
            "predictions": {key: value[indices].tolist() for key,value in predictors.items()},
            "final_D_replicates": values[..., di].tolist(),
            "curve_diagnostics": {key: {"final_mse": float(np.mean((value[indices]-values[..., di].mean(axis=0))**2)),
                "final_adjacent_gain_mse": float(np.mean(np.diff(value[indices]-values[..., di].mean(axis=0), axis=1)**2))}
                for key,value in predictors.items()}}
    atomic_json(Path(run)/"router_results.json", result)


def run_router_study(cfg, output, source_root, backend="all", stage="all", evaluation_root=None):
    validate_router(cfg)
    if stage not in {"all", "prepare", "train", "evaluate", "report"}:
        raise ValueError("Router stage must be all/prepare/train/evaluate/report")
    if stage == "report":
        report_router_study(output)
        return
    requested = cfg["budget_study"]["backends"] if backend == "all" else [backend]
    if not set(requested) <= set(cfg["budget_study"]["backends"]):
        raise ValueError("Requested router backend is disabled")
    output, source_root = Path(output).resolve(), Path(source_root).resolve()
    protected = [source_root] + ([Path(evaluation_root).resolve()] if evaluation_root is not None else [])
    if any(output == root or output in root.parents or root in output.parents for root in protected):
        raise ValueError("Output must be disjoint from read-only source/evaluation roots")
    # Preflight all inputs before training/evaluation and never train the MDLM.
    runs = []
    for kind in requested:
        for p in cfg["budget_study"]["permutation_seeds"]:
            seeds = cfg["budget_study"]["training_seeds"] if kind == "learned" else [None]
            for t in seeds:
                name = f"p{p}_t{t}" if t is not None else f"p{p}"
                source = source_root/kind/name
                c, table = selection_data(source, cfg)
                if c["target"] != {**cfg["target"], "permutation_seed": p} or (t is not None and c["training"]["seed"] != t):
                    raise ValueError("Router source target/seed mismatch")
                sampler = c["evaluation"]["samplers"]
                for section in ["evaluation", "router", "budget_study"]:
                    c[section] = deepcopy(cfg[section])
                c["evaluation"]["samplers"] = sampler
                original = config.load(source/"config.yaml")
                xs = original["evaluation"]["x_grid"]
                midpoints = [(a+b)/2 for a,b in zip(xs,xs[1:])] if cfg["router"]["test_midpoints"] else []
                c["evaluation"].update(x_grid=sorted(xs+midpoints), x_weights=None, fresh_x_count=0)
                for key in ["device", "threads", "deterministic"]:
                    c[key] = cfg[key]
                config.validate(c)
                runs.append((source, output/kind/name, c, table, original))
    prepare(cfg, output)
    for source, run, c, table, source_cfg in runs:
        prepare(c, run)
        provenance = {"source_run": str(source.resolve()), "source_identity": table["source_identity"],
                      "selection_scores_sha256": table["selection_scores_sha256"],
                      "train_replicates": c["router"]["train_replicates"], "validation_replicates": c["router"]["validation_replicates"],
                      "source_indices": table["source_indices"].tolist(), "source_config_sha256": digest(source/"config.yaml")}
        path = run/"router_input.json"
        if path.exists() and json.loads(path.read_text()) != provenance:
            raise ValueError("Router source data/provenance changed")
        atomic_json(path, provenance)
        training_table = run/"selection_table.npz"
        if not training_table.exists():
            atomic_npz(training_table, **table)
        if stage == "prepare":
            continue
        if stage in {"all", "train"}:
            for seed in c["router"]["seeds"]:
                train_router(c, run, table, seed)
        if stage == "train":
            continue
        for seed in c["router"]["seeds"]:
            completion = run/"routers"/f"r{seed}"/"complete.json"
            if not completion.exists():
                raise ValueError("Train routers first with --stage train")
            if json.loads(completion.read_text())["best_sha256"] != digest(completion.parent/"best.pt"):
                raise ValueError("Router checkpoint changed")
        if evaluation_root is None:
            eval_run = run/"frozen_evaluation"
            if not c["evaluation"]["samplers"][0].startswith("ideal_"):
                initialize(c, eval_run, source)
            evaluate(c, eval_run)
        else:
            eval_run = Path(evaluation_root)/run.relative_to(output)/"frozen_evaluation"
            existing = config.load(eval_run/"config.yaml")
            for section in ["target", "model", "diffusion", "training", "evaluation"]:
                if existing[section] != c[section]:
                    raise ValueError(f"Shared evaluation {section} mismatch")
            if not c["evaluation"]["samplers"][0].startswith("ideal_"):
                old = json.loads((eval_run/"provenance.json").read_text())
                if old["source_sha256"] != table["source_identity"]:
                    raise ValueError("Shared evaluation uses another source model")
            if not (eval_run/"evaluation/complete.json").exists():
                raise ValueError("Shared evaluation is incomplete")
        evaluate_policies(c, run, table, source_cfg, c, eval_run)
        report_router_study(output)


def route_from_run(run, x, budget, seed, grid=None, population="grid", method="mlp"):
    """Load a frozen predictor and its pre-calibrated policy for arbitrary x."""
    x = np.asarray(x,float)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Routing needs nonempty finite x inside [0,1]")
    run = Path(run)
    data = json.loads((run/"router_results.json").read_text())
    if population not in data["populations"] or (method == "mlp" and seed not in data["router_seeds"]):
        raise ValueError("Requested population/router seed is not available in this run")
    if digest(run/"selection_table.npz") != data["selection_table_sha256"]:
        raise ValueError("Router training table changed after policy evaluation")
    if method == "mlp" and digest(run/"routers"/f"r{seed}"/"best.pt") != data["router_checkpoint_sha256"][str(seed)]:
        raise ValueError("Router checkpoint changed after policy calibration")
    grids = data["populations"][population]["grids"]
    grid = grid or list(grids)[-1]
    if grid not in grids:
        raise ValueError("Requested action grid is not available in this run")
    entry = next((e for e in grids[grid]["frontier"] if np.isclose(e["B"], budget,atol=1e-10,rtol=0)), None)
    key = f"mlp_r{seed}" if method == "mlp" else "interpolation"
    ks = np.asarray(grids[grid]["budgets"])
    if not ks[0] <= budget <= ks[-1]:
        raise ValueError("Budget is outside this action grid")
    with np.load(run/"selection_table.npz", allow_pickle=False) as table:
        costs = table["costs"]
        subset = [list(costs).index(k) for k in ks]
        if method == "mlp":
            model = load_router(run/"routers"/f"r{seed}")
            predictions = model.predict(x)
            calibration = model.predict(data["populations"][population]["x"]) if entry is None else None
        else:
            predictions = interpolate(table["xs"], table["train"], x)
            calibration = interpolate(table["xs"],table["train"],data["populations"][population]["x"]) if entry is None else None
    deployment = (PricePolicy.from_dict(entry["methods"][key]["deployment"]) if entry is not None else
                  calibrate(calibration[:,subset],ks,budget,data["populations"][population]["weights"]))
    probabilities = deployment.probabilities(predictions[:, subset])
    return {"x": x.tolist(), "requested_population_budget":budget,"costs": deployment.costs.tolist(), "probabilities": probabilities.tolist(),
            "expected_K": (probabilities @ deployment.costs).tolist(), "deployment": deployment.as_dict(),
            "note": "B is calibrated on the saved population, not guaranteed on a different input distribution"}


def generate_routed(run, output, x, budget, seed=301, count=128, sampling_seed=15001,
                    grid=None, population="grid", method="mlp", device=None):
    """Deployment demonstration; its mixture metrics do not replace action-conditional evaluation."""
    from .exact import ExactDenoiser
    from .experiment import make_model
    from .io import torch_rng
    from .metrics import measure
    from .router import sample_routed
    from .targets import Target

    run, output = Path(run), Path(output)
    if not isinstance(count, int) or count < 1:
        raise ValueError("Use a positive count")
    if (output/"samples.npz").exists() or (output/"sampling.json").exists():
        raise ValueError("Routed sample output already exists; use a new output directory")
    routed = route_from_run(run,x,budget,seed,grid,population,method)
    x = routed["x"]
    if len(set(x)) != len(x):
        raise ValueError("Use distinct conditions for routed generation")
    data = json.loads((run/"router_results.json").read_text())
    eval_run = Path(data["evaluation_run"])
    if not eval_run.exists():
        eval_run = run/"frozen_evaluation"
    c = config.load(eval_run/"config.yaml")
    if device is not None:
        c["device"] = device
    configure_runtime(c)
    identity = evaluation_identity(c,eval_run)
    if identity != data["evaluation_identity"]:
        raise ValueError("Routed generation checkpoint changed")
    target = Target.create(c["target"])
    sampler = c["evaluation"]["samplers"][0]
    if sampler.startswith("ideal_"):
        denoiser = ExactDenoiser(target)
    else:
        denoiser = make_model(c)
        checkpoint = torch.load(eval_run/"best.pt",map_location=c["device"],weights_only=False)
        denoiser.load_state_dict(checkpoint["model"])
        denoiser.eval().requires_grad_(False)
    policy = PricePolicy.from_dict(routed["deployment"])
    if c["device"] == "cuda":
        torch.cuda.synchronize()
    inference_started = time.perf_counter()
    xx = np.repeat(np.asarray(x,float),count)
    with np.load(run/"selection_table.npz",allow_pickle=False) as table:
        costs = table["costs"]
        started = time.perf_counter()
        if method == "mlp":
            predictions = load_router(run/"routers"/f"r{seed}").predict(xx)
        else:
            predictions = interpolate(table["xs"],table["train"],xx)
        # This deliberately includes predictor loading; the training overhead
        # benchmark separately measures only a warmed predictor forward.
        prediction_seconds = time.perf_counter()-started
    subset = [list(costs).index(k) for k in policy.costs]
    result = sample_routed(denoiser,torch.as_tensor(xx,dtype=torch.float32,device=c["device"]),
        predictions[:,subset],policy,torch_rng(c["device"],sampling_seed,"routed-diffusion"),
        rng(sampling_seed,"routed-actions"),sampler.removeprefix("ideal_"),c["diffusion"]["noise_eps"])
    output.mkdir(parents=True,exist_ok=True)
    samples = result["samples"].cpu().numpy()
    inference_seconds = time.perf_counter()-inference_started
    atomic_npz(output/"samples.npz",samples=samples,x=xx,budgets=result["budgets"],
               probabilities=policy.probabilities(predictions[:,subset]),checkpoint_identity=identity)
    metrics = []
    for i,condition in enumerate(x):
        scores,_ = measure(target,condition,samples[i*count:(i+1)*count],c["evaluation"]["lags"],
                           c["evaluation"]["lag_weights"],c["evaluation"]["window_size"])
        metrics.append({"x":condition,"mixture_scores":scores})
    atomic_json(output/"sampling.json",{"router_run":str(run.resolve()),"sampler":sampler,"method":method,
        "router_seed":seed,"sampling_seed":sampling_seed,"count_per_x":count,"routing":routed,
        "checkpoint_identity":identity,"router_checkpoint_sha256":digest(run/"routers"/f"r{seed}"/"best.pt") if method=="mlp" else None,
        "actual_mean_cost":result["mean_cost"],"expected_mean_cost_on_supplied_x":result["expected_mean_cost"],
        "denoising_latency_seconds":result["denoising_latency_seconds"],
        "routing_and_generation_seconds":inference_seconds,
        "predictor_load_and_forward_seconds":prediction_seconds,"cost_unit":"conditioning_rounds" if sampler.startswith("ideal_") else "neural_nfe",
        "metrics":metrics,"metric_convention":"D of the sampled mixture; distinct from expected action-conditional D in router study",
        "config":c})
    return {"actual_mean_cost":result["mean_cost"],"expected_mean_cost":result["expected_mean_cost"],"samples":str(output/"samples.npz")}


def minimum_compute(budgets, errors, targets):
    """Invert the measured frontier, interpolating adjacent frozen policies only."""
    budgets, errors, targets = map(np.asarray, (budgets, errors, targets))
    result = np.full(targets.shape, np.inf)
    for b, d in zip(budgets, errors):
        result = np.where(targets >= d, np.minimum(result, b), result)
    for b0, b1, d0, d1 in zip(budgets[:-1], budgets[1:], errors[:-1], errors[1:]):
        if d0 == d1:
            continue
        mask = (targets >= min(d0,d1)) & (targets <= max(d0,d1))
        value = b0 + (targets-d0)*(b1-b0)/(d1-d0)
        result = np.where(mask, np.minimum(result, value), result)
    return np.where(np.isfinite(result), result, np.nan)


def report_router_study(output):
    """Metadata-only report. Router seeds are not independent MDLM replicates."""
    output = Path(output)
    cfg = config.load(output/"config.yaml")
    paths = sorted(output.glob("*/*/router_results.json"))
    if not paths:
        raise ValueError("No completed router_results.json files")
    groups = {}
    individual = []
    # First average router seeds within each frozen model, then average models.
    for path in paths:
        data = json.loads(path.read_text())
        for population, pop in data["populations"].items():
            groups.setdefault((data["sampler"], population), []).append((data, pop))
            for grid, grid_data in pop["grids"].items():
                for entry in grid_data["frontier"]:
                    methods = entry["methods"]
                    families = [key for key in methods if not key.startswith("mlp_")] + ["learned"]
                    for family in families:
                        members = [v for key,v in methods.items() if key.startswith("mlp_")] if family == "learned" else [methods[family]]
                        d = float(np.mean([v["D"] for v in members]))
                        o, i = methods["oracle"]["D"], methods["independent"]["D"]
                        individual.append({"run": str(path.parent.relative_to(output)), "sampler": data["sampler"],
                            "population": population, "grid": grid, "B": entry["B"], "family": family,
                            "permutation_seed": data["target"]["permutation_seed"], "D": d, "oracle_D": o, "independent_D": i,
                            "router_seed_D_std": float(np.std([v["D"] for v in members])) if family == "learned" else None,
                            "auxiliary": {name: float(np.mean([v["auxiliary"][name] for v in members])) for name in members[0]["auxiliary"]}})
    buckets = {}
    for row in individual:
        key = tuple(row[k] for k in ["sampler", "population", "grid", "B", "family"])
        buckets.setdefault(key, []).append(row)
    records, bootstrap_cache = [], {}
    for (sampler, population, grid, b, family), rows in buckets.items():
        matrix = np.array([[row[k] for k in ["D", "oracle_D", "independent_D"]] for row in rows])
        means = matrix.mean(axis=0)
        gap_ci, gain_ci = None, None
        if len(rows) > 1:
            # Reuse paired resamples across all B/grids/methods; constructing
            # millions of identical Python resampling loops dominates reporting.
            key = tuple((row["run"],row["permutation_seed"]) for row in rows)
            if key not in bootstrap_cache:
                generator = rng(cfg["evaluation"]["seed"],"router-seed-bootstrap",key)
                clusters = sorted(set(row["permutation_seed"] for row in rows))
                sampling_weights = np.zeros((cfg["evaluation"]["bootstrap_samples"],len(rows)))
                for draw in sampling_weights:
                    ids = []
                    for p in generator.choice(clusters,len(clusters),replace=True):
                        candidates = [j for j,row in enumerate(rows) if row["permutation_seed"] == p]
                        ids.extend(generator.choice(candidates,len(candidates),replace=True))
                    draw[:] = np.bincount(ids,minlength=len(rows))/len(ids)
                bootstrap_cache[key] = sampling_weights
            samples = bootstrap_cache[key] @ matrix
            gap_ci = np.quantile(samples[:,2]-samples[:,0],[.025,.975]).tolist()
            if (samples[:,2] > 0).all():
                gain_ci = np.quantile(1-samples[:,0]/samples[:,2],[.025,.975]).tolist()
        records.append({"sampler": sampler, "population": population, "grid": grid, "B": b, "family": family,
            "models": len(rows), "D": float(means[0]), "oracle_D": float(means[1]), "independent_D": float(means[2]),
            "gap_vs_independent": float(means[2]-means[0]), "gap_seed_ci95": gap_ci,
            "error_gain": None if means[2] <= 0 else float(1-means[0]/means[2]), "error_gain_seed_ci95": gain_ci,
            "recovered_oracle_gap": recovered_gap(*means),
            "auxiliary": {name: float(np.mean([r["auxiliary"][name] for r in rows])) for name in rows[0]["auxiliary"]}})
    atomic_json(output/"router_summary.json", {"frontiers": records, "per_model": individual,
        "aggregation": "router seeds averaged within each frozen model; ratios calculated from mean D",
        "uncertainty": "permutation-cluster then frozen-model bootstrap; excludes within-model label/sampling and router-seed uncertainty"})
    lines = ["# Learned curve-router study", "", "Frozen MDLM; training and validation use disjoint source selection replicates.",
             "Fresh construction samples define oracle/independent; separate final samples evaluate frozen policies.",
             "Calibration uses predicted curves and unlabeled population x; exact matched expected cost, not exact cost of every finite sample batch.",
             "D is expected conditional pair-TV proxy, not output-mixture D or full-joint TV. Lower is better.",
             "Router seeds are averaged within each frozen model; seed intervals do not include label/sampling or router-seed uncertainty.",
             "Recovered oracle gap is undefined if independent does not beat oracle by more than 1e-8. It is not clipped to [0,1].", "",
             "| Sampler | Population | Grid | B | Method | Models | D | Error reduction vs independent | Recovered oracle gap |", "|---|---|---|---:|---|---:|---:|---:|---:|"]
    last_grid = cfg["budget_study"]["grids"][-1]["name"]
    for row in records:
        if row["grid"] != last_grid or row["B"] not in cfg["evaluation"]["mean_budgets"]:
            continue
        gain = "undefined" if row["error_gain"] is None else f"{100*row['error_gain']:.2f}%"
        recovered = "undefined" if row["recovered_oracle_gap"] is None else f"{100*row['recovered_oracle_gap']:.2f}%"
        lines.append(f"| {row['sampler']} | {row['population']} | {row['grid']} | {row['B']:g} | {row['family']} | {row['models']} | {row['D']:.6f} | {gain} | {recovered} |")
    plot_router_study(output, groups, records)
    for sampler, population in groups:
        lines += ["", f"![{sampler}/{population}]({sampler}_{population}_frontier.png)"]
    lines += ["", "Inverse frontiers interpolate neighboring measured policies; compute gains are descriptive, without extrapolation or uncertainty bands.",
              "Predictor-only CPU overhead is recorded separately under routers/r*/overhead.json; no wall-clock speedup is claimed."]
    (output/"README.md").write_text("\n".join(lines)+"\n")


def plot_router_study(output, groups, records):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(output).resolve()/".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"oracle": "black", "independent": "gray", "monotone": "tab:purple", "interpolation": "tab:green", "learned": "tab:red"}
    for (sampler, population), models in groups.items():
        grids = list(models[0][1]["grids"])
        for mode in ["frontier", "error_gain", "compute_for_quality", "compute_gain"]:
            fig, axes = plt.subplots(1,len(grids),figsize=(5*len(grids),4),squeeze=False)
            for ax, grid in zip(axes.flat, grids):
                curves = {}
                for family in colors:
                    rows = sorted([r for r in records if r["sampler"] == sampler and r["population"] == population
                                   and r["grid"] == grid and r["family"] == family],key=lambda r:r["B"])
                    curves[family] = (np.array([r["B"] for r in rows]), np.array([r["D"] for r in rows]))
                    if mode == "frontier":
                        ax.plot(*curves[family], color=colors[family], label=family)
                    elif mode == "error_gain" and family in {"oracle", "interpolation", "learned"}:
                        ax.plot([r["B"] for r in rows], [np.nan if r["error_gain"] is None else 100*r["error_gain"] for r in rows], color=colors[family], label=family)
                if mode in {"compute_for_quality", "compute_gain"}:
                    targets = np.unique(np.r_[np.linspace(min(v[1].min() for v in curves.values()), max(v[1].max() for v in curves.values()),500),
                                                *[v[1] for v in curves.values()]])
                    baseline = minimum_compute(*curves["independent"], targets)
                    for family in ["oracle", "independent", "interpolation", "learned"]:
                        cost = minimum_compute(*curves[family],targets)
                        if mode == "compute_for_quality":
                            ax.plot(targets,cost,color=colors[family],label=family)
                        elif family != "independent":
                            ax.plot(targets,100*(1-cost/baseline),color=colors[family],label=family)
                labels = {"frontier": ("Mean budget B", "Expected conditional D"), "error_gain": ("Mean budget B", "Error reduction vs independent, %"),
                          "compute_for_quality": ("Target D", "Minimum mean budget"), "compute_gain": ("Target D", "Compute reduction vs independent, %")}
                ax.set(title=grid, xlabel=labels[mode][0], ylabel=labels[mode][1])
                ax.legend(fontsize=7)
                ax.grid(alpha=.2)
                if mode == "frontier":
                    ax.axhline(np.mean([pop["target_floor_D"] for _,pop in models]),color="gray",ls=":")
                    fixed_k = models[0][1]["grids"][grid]["budgets"]
                    fixed_d = [np.mean([next(r["D"] for r in pop["fixed"] if r["K"] == k) for _,pop in models]) for k in fixed_k]
                    ax.scatter(fixed_k,fixed_d,color="black",s=13,label="fixed K",zorder=4)
                    ax.legend(fontsize=7)
            fig.suptitle(f"{sampler} / {population}")
            fig.tight_layout()
            fig.savefig(output/f"{sampler}_{population}_{mode}.png",dpi=160)
            plt.close(fig)
        # Budget allocation and predicted quality curves for the full action set.
        available = [e["B"] for e in models[0][1]["grids"][grids[-1]]["frontier"]]
        chosen = [b for b in [3,6,8] if b in available] or available[:2]
        fig, axes = plt.subplots(1,len(chosen),figsize=(5*len(chosen),4),squeeze=False)
        for ax,b in zip(axes.flat,chosen):
            for family in ["oracle", "interpolation", "learned"]:
                values = []
                for data,pop in models:
                    entry = next(e for e in pop["grids"][grids[-1]]["frontier"] if e["B"] == b)
                    keys = [k for k in entry["methods"] if k.startswith("mlp_")] if family == "learned" else [family]
                    values.append(np.mean([np.asarray(entry["methods"][k]["policy"]) @ np.asarray(pop["grids"][grids[-1]]["budgets"]) for k in keys],axis=0))
                ax.plot(models[0][1]["x"],np.mean(values,axis=0),label=family,color=colors[family])
            ax.set(title=f"B={b:g}",xlabel="x",ylabel="Expected K given x")
            ax.legend()
        fig.tight_layout()
        fig.savefig(output/f"{sampler}_{population}_allocation.png",dpi=160)
        plt.close(fig)
        costs = models[0][1]["grids"][grids[-1]]["budgets"]
        chosen_k = [k for k in [1,4,8,16] if k in costs]
        if len(chosen_k) < 2:
            chosen_k = [costs[0],costs[-1]]
        fig, axes = plt.subplots(1,len(chosen_k),figsize=(4.5*len(chosen_k),4),squeeze=False)
        for ax,k in zip(axes.flat,chosen_k):
            j = costs.index(k)
            observed = np.mean([np.mean(pop["final_D_replicates"],axis=0)[:,j] for _,pop in models],axis=0)
            ax.plot(models[0][1]["x"],observed,color="black",label="observed final D")
            for family in ["interpolation","learned"]:
                predictions = []
                for _,pop in models:
                    keys = [key for key in pop["predictions"] if key.startswith("mlp_")] if family == "learned" else [family]
                    predictions.append(np.mean([np.asarray(pop["predictions"][key])[:,j] for key in keys],axis=0))
                ax.plot(models[0][1]["x"],np.mean(predictions,axis=0),color=colors[family],label=family)
            ax.set(title=f"K={k}",xlabel="x",ylabel="Pair-TV proxy D")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output/f"{sampler}_{population}_quality_x.png",dpi=160)
        plt.close(fig)
        available_metrics = next(r["auxiliary"] for r in records if r["sampler"] == sampler and r["population"] == population)
        metrics = [name for name in ["pair_tv_1","pair_tv_2","pair_tv_4","marginal_mean","marginal_max","window_tv_mean"] if name in available_metrics]
        fig, axes = plt.subplots(2,3,figsize=(13,7))
        for ax,name in zip(axes.flat,metrics):
            for family in colors:
                rows = sorted([r for r in records if r["sampler"] == sampler and r["population"] == population
                               and r["grid"] == grids[-1] and r["family"] == family],key=lambda r:r["B"])
                ax.plot([r["B"] for r in rows],[r["auxiliary"][name] for r in rows],color=colors[family],label=family)
            floors = [pop.get("target_floor_auxiliary",{}).get(name) for _,pop in models]
            if all(value is not None for value in floors):
                ax.axhline(np.mean(floors),color="gray",ls=":",label="target sampling floor")
            ax.set(xlabel="Mean budget B",ylabel=name)
            ax.legend(fontsize=6)
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(metrics):]:
            ax.set_visible(False)
        fig.suptitle(f"{sampler} / {population}: {grids[-1]}")
        fig.tight_layout()
        fig.savefig(output/f"{sampler}_{population}_diagnostics.png",dpi=160)
        plt.close(fig)
