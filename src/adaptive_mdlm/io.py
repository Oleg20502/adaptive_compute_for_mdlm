"""Atomic artifacts and named random streams stable across restarts."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch


def seed_for(seed, *parts):
    key = json.dumps([int(seed), *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)


def rng(seed, *parts):
    return np.random.default_rng(seed_for(seed, *parts))


def torch_rng(device, seed, *parts):
    return torch.Generator(device=device).manual_seed(seed_for(seed, *parts))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_npz(path, **values):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **values)
    os.replace(temporary, path)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def configure_runtime(cfg):
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --set device=cpu for local checks.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(cfg["deterministic"])


def environment():
    import scipy
    import matplotlib
    import yaml
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    sources = {path.name: digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))}
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "yaml": yaml.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
            "git_status": status.stdout.strip(),
            "source_sha256": sources,
            "mdlm_reference": "c112c526d193436838c98d81455ee51f90309470"}
