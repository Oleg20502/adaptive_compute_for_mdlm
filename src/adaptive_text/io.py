"""Small, standalone artifact and reproducibility helpers."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def seed_for(seed, *parts):
    return int(fingerprint([seed, *parts])[:15], 16)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def atomic_jsonl(path, rows):
    atomic_text(path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def git_state(root):
    def run(*args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--porcelain")}


def environment():
    from importlib.metadata import PackageNotFoundError, version
    packages = {}
    for name in ["numpy", "scipy", "matplotlib", "PyYAML", "torch", "datasets"]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages,
            "sources": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
            "git": git_state(Path(__file__).resolve().parents[2])}
