"""Read-only source runs, new continuation runs and frozen evaluation views."""

from copy import deepcopy
import json
from pathlib import Path

import torch

from .config import load
from .experiment import prepare
from .io import atomic_json, atomic_torch, digest


def compatible(source_cfg, cfg, continuation=False):
    for section in ["target", "model", "diffusion"]:
        if source_cfg[section] != cfg[section]:
            raise ValueError(f"Source {section} differs; weights cannot be reused")
    old, new = deepcopy(source_cfg["training"]), deepcopy(cfg["training"])
    for key in ["updates", "checkpoint_steps"]:
        old.pop(key)
        new.pop(key)
    if old != new or source_cfg["deterministic"] != cfg["deterministic"]:
        raise ValueError("Checkpoint reuse must preserve data/optimizer/validation/seed settings")


def initialize(cfg, output, source, checkpoint="best.pt", continuation=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output in source.parents:
        raise ValueError("Source and destination must be distinct; destination cannot contain source")
    source_cfg = load(source / "config.yaml")
    compatible(source_cfg, cfg, continuation)
    cp_path = (source / checkpoint).resolve()
    if cp_path.parent != source and source not in cp_path.parents:
        raise ValueError("Checkpoint must be inside the source run")
    source_completion = json.loads((source / "training_complete.json").read_text())
    if source_completion["best_sha256"] != digest(source / "best.pt"):
        raise ValueError("Source best checkpoint no longer matches completion marker")
    if continuation:
        cp_path = source / "last.pt"
    cp = torch.load(cp_path, map_location="cpu", weights_only=False)
    if continuation:
        if "optimizer" not in cp or cp["step"] != source_cfg["training"]["updates"]:
            raise ValueError("Continuation needs a completed source last.pt with optimizer state")
        if cfg["training"]["updates"] <= cp["step"]:
            raise ValueError("Continuation must increase total training updates")
        if any(s < cp["step"] for s in cfg["training"]["checkpoint_steps"]):
            raise ValueError("Historical snapshots before source last.pt are unavailable")
    metadata = {"kind": "continuation" if continuation else "frozen-view",
                "source_run": str(source), "source_checkpoint": str(cp_path),
                "source_sha256": digest(cp_path), "source_step": cp["step"],
                "source_best_sha256": digest(source / "best.pt"),
                "source_training_updates": source_cfg["training"]["updates"]}
    provenance = output / "provenance.json"
    if provenance.exists():
        saved = json.loads(provenance.read_text())
        if {k: v for k, v in saved.items() if k != "initialized"} != metadata:
            raise ValueError("Destination provenance differs from requested source checkpoint")
        prepare(cfg, output)
        if saved["initialized"]:
            return
    else:
        if (output / "best.pt").exists() or (output / "last.pt").exists():
            raise ValueError("Destination already has checkpoints without this provenance")
        prepare(cfg, output)
        atomic_json(provenance, {**metadata, "initialized": False})
    if continuation:
        atomic_torch(output / "last.pt", cp)
        best = torch.load(source / "best.pt", map_location="cpu", weights_only=False)
        atomic_torch(output / "best.pt", best)
        atomic_json(output / "training.json", cp["history"])
        if cp["step"] in cfg["training"]["checkpoint_steps"]:
            snapshots = output / "checkpoints"
            snapshots.mkdir(exist_ok=True)
            atomic_torch(snapshots / f"step_{cp['step']}.pt", {
                "model": cp["model"], "step": cp["step"], "config": cfg,
                "validation_loss": cp["history"][-1]["validation_loss"]})
    else:
        payload = {"model": cp["model"], "step": cp["step"], "config": cfg,
                   "validation_loss": cp.get("validation_loss", cp.get("best_loss"))}
        atomic_torch(output / "best.pt", payload)
        history = json.loads((source / "training.json").read_text())
        atomic_json(output / "training.json", [h for h in history if h["step"] <= cp["step"]])
        atomic_json(output / "training_complete.json", {
            "updates": cp["step"], "best_sha256": digest(output / "best.pt"), "frozen_view": True})
    atomic_json(provenance, {**metadata, "initialized": True})
