"""Read-only readiness audit and throughput benchmark orchestration."""

import json
from pathlib import Path
import subprocess

from .collection import backend_identity, exclusive, worker_request
from .data import generation_view, selected
from .io import atomic_json, environment, read_json


def audit(cfg, output):
    report = {"environment": environment(), "checks": {}, "ready_generation": True,
              "ready_scoring": True}
    if cfg["backend"]["kind"] == "sflm":
        try:
            report["backend"] = backend_identity(cfg)
            source = """import importlib,json
names=['torch','lightning','hydra','omegaconf','transformers']
result={'import_errors':{}}
for name in names:
 try:
  importlib.import_module(name)
  result[name]=True
 except Exception as exc:
  result[name]=False
  result['import_errors'][name]=str(exc)
if result['torch']:
 import torch
 result['cuda_available']=torch.cuda.is_available()
 result['torch_version']=torch.__version__
 result['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print(json.dumps(result))
"""
            # Install exactly the selected compatibility layer in this disposable
            # interpreter too; a broken installed FA2 is irrelevant for SDPA.
            source = ("import sys,json\nfrom adaptive_text.attention import install\n"
                      + "attention=install(" + repr(cfg["backend"]["attention"]) + ", "
                      + repr(cfg["backend"]["fa3_path"]) + ")\n" + source)
            import os
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            result = subprocess.run([cfg["backend"]["python"], "-c", source], capture_output=True,
                                    text=True, timeout=60, env=env)
            if result.returncode:
                raise RuntimeError(result.stderr.strip())
            checks = json.loads(result.stdout.strip().splitlines()[-1])
            report["checks"]["backend_python"] = checks
            report["ready_generation"] = all(checks.get(n, False) for n in
                ["torch", "lightning", "hydra", "omegaconf", "transformers", "cuda_available"])
            expected = cfg["backend"]["upstream_commit"]
            if expected and report["backend"]["upstream_state"]["commit"] != expected:
                raise ValueError("Configured upstream commit differs from checkout")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            report["checks"]["generation_error"] = str(exc)
            report["ready_generation"] = False
    if cfg["scoring"]["executor"] == "docker":
        try:
            from .scoring import docker_identity
            report["checks"]["scorer"] = docker_identity(cfg)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            report["checks"]["scoring_error"] = str(exc)
            report["ready_scoring"] = False
    elif cfg["scoring"]["executor"] == "landlock":
        try:
            from .scoring import landlock_identity
            report["checks"]["scorer"] = landlock_identity(cfg)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            report["checks"]["scoring_error"] = str(exc)
            report["ready_scoring"] = False
    atomic_json(Path(output) / "audit.json", report)
    return report


def benchmark(cfg, output):
    with exclusive(output):
        if (Path(output) / "collection.json").exists():
            raise ValueError("Benchmark needs a separate output directory; collection metadata is immutable")
        rows, _ = selected(cfg, output)
        payload = {"operation": "benchmark", "backend": cfg["backend"],
                   "generation": cfg["generation"], "benchmark": cfg["benchmark"],
                   "seed": cfg["sampling"]["seed"], "prompts": generation_view(rows),
                   "output": str(Path(output).resolve())}
        if cfg["backend"]["kind"] == "mock":
            from .backends import MockBackend
            from .worker import benchmark_backend
            atomic_json(Path(output) / "benchmark.json", benchmark_backend(
                MockBackend(cfg["backend"], cfg["generation"]), payload))
        else:
            worker_request(cfg, output, payload)
        return read_json(Path(output) / "benchmark.json")
