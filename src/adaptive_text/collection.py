"""Immutable batches, independent pools and atomic resumable sample shards."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import subprocess

from .data import generation_view, selected
from .io import (atomic_json, atomic_jsonl, environment, file_hash, fingerprint,
                 git_state, read_json, read_jsonl, seed_for)


@contextmanager
def exclusive(output):
    Path(output).mkdir(parents=True, exist_ok=True)
    with open(Path(output) / ".writer.lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another text writer is using this output directory") from exc
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def backend_identity(cfg):
    b = deepcopy(cfg["backend"])
    if b["kind"] == "sflm":
        if not b["checkpoint"] or not b["upstream_root"]:
            raise ValueError("S-FLM requires backend.checkpoint and backend.upstream_root")
        b["checkpoint"] = str(Path(b["checkpoint"]).resolve())
        b["upstream_root"] = str(Path(b["upstream_root"]).resolve())
        if b.get('checkpoint_manifest'):
            from .mdlm_checkpoint import verify_checkpoint
            b['checkpoint_identity'] = verify_checkpoint(b)
            b['checkpoint_sha256'] = b['checkpoint_identity']['sha256']
        else:
            b['checkpoint_sha256'] = file_hash(b['checkpoint'])
        b["upstream_state"] = git_state(b["upstream_root"])
        b["upstream_sources"] = {str(p.relative_to(b["upstream_root"])): file_hash(p)
                                 for p in Path(b["upstream_root"]).rglob("*.py")
                                 if ".git" not in p.parts and ".venv" not in p.parts}
    return b


def plan(cfg, output):
    output = Path(output)
    rows, data_manifest = selected(cfg, output)
    identity = {"backend": backend_identity(cfg), "generation": cfg["generation"],
                "data_manifest": data_manifest, "split": cfg["data"]["split"],
                "sampling_seed": cfg["sampling"]["seed"],
                "sources": {name: file_hash(Path(__file__).parent / name) for name in
                            ["backends.py", "attention.py", "worker.py", "collection.py", "io.py", "data.py"]}}
    deterministic = cfg['sampling'].get('protocol', 'stochastic') == 'deterministic'
    pools = {'deterministic': 1} if deterministic else {p: cfg['sampling'][p] for p in ['est', 'eval']}
    if deterministic:
        identity['protocol'] = 'deterministic'
        for name in ['confidence.py', 'mdlm_checkpoint.py', 'mdlm_data.py', 'mdlm_checks.py']:
            identity['sources'][name] = file_hash(Path(__file__).with_name(name))
    if cfg['generation'].get('sampler')=='confidence_categorical':
        identity['protocol']='stochastic'
        for name in ['stochastic_confidence.py','mdlm_checkpoint.py']:
            identity['sources'][name]=file_hash(Path(__file__).with_name(name))
    experiment_id = fingerprint(identity)
    path = output / "collection.json"
    if path.exists():
        manifest = read_json(path)
        if manifest["experiment_id"] != experiment_id:
            raise ValueError("Incompatible collection settings, weights or code; use a new output")
        if deterministic and manifest.get('jobs_sha256') != fingerprint(manifest['jobs']):
            raise ValueError('Frozen deterministic batch jobs changed')
        if cfg["data"]["questions"] < len(manifest["example_ids"]):
            raise ValueError("Cannot shrink the collected question set")
        if manifest["example_ids"] != [r["example_id"] for r in rows[:len(manifest["example_ids"])]]:
            raise ValueError("Selected question order changed")
        if set(manifest['rollouts']) != set(pools):
            raise ValueError('Incompatible collection protocol')
        if any(pools[pool] < manifest["rollouts"][pool] for pool in pools):
            raise ValueError("Cannot reduce rollout counts in an existing run")
    else:
        manifest = {"experiment_id": experiment_id, "identity": identity, "jobs": [],
                    "example_ids": [], "rollouts": {p: 0 for p in pools},
                    "environment": environment()}
    existing = {(p["example_id"], j["K"], j["pool"], j["rollout_id"])
                for j in manifest["jobs"] for p in j["prompts"]}
    batch_size = cfg["generation"]["batch_size"]
    for k in cfg["generation"]["budgets"]:
        for pool in pools:
            for rollout in range(pools[pool]):
                pending = [r for r in rows if (r["example_id"], k, pool, rollout) not in existing]
                for start in range(0, len(pending), batch_size):
                    prompts = generation_view(pending[start:start + batch_size])
                    job = {"K": k, "pool": pool, "rollout_id": rollout, "prompts": prompts}
                    job["job_id"] = fingerprint(job)
                    job["seed"] = seed_for(cfg["sampling"]["seed"], experiment_id, job["job_id"])
                    manifest["jobs"].append(job)
    manifest["example_ids"] = [r["example_id"] for r in rows]
    manifest["rollouts"] = pools
    if deterministic:
        manifest['jobs_sha256'] = fingerprint(manifest['jobs'])
    atomic_json(path, manifest)
    atomic_json(output / "config.resolved.json", cfg)
    return manifest


def shard_rows(output, job, experiment_id):
    path = Path(output) / "samples" / f"{job['job_id']}.jsonl"
    if not path.exists():
        return None
    rows = read_jsonl(path)
    expected = [p["example_id"] for p in job["prompts"]]
    if [r.get("example_id") for r in rows] != expected:
        raise ValueError(f"Corrupt sample shard: {path}")
    for row in rows:
        if any(row.get(key) != value for key, value in
               {"job_id": job["job_id"], "K": job["K"], "pool": job["pool"],
                "rollout_id": job["rollout_id"], "seed": job["seed"],
                "experiment_id": experiment_id}.items()):
            raise ValueError(f"Sample shard identity mismatch: {path}")
        if not isinstance(row.get("output"), str) or type(row.get("actual_nfe")) is not int or row["actual_nfe"] < 1:
            raise ValueError(f"Invalid output or NFE in {path}")
    return rows


def execute_jobs(backend, jobs, output, experiment_id, kind):
    for job in jobs:
        if shard_rows(output, job, experiment_id) is not None:
            continue
        generated, timing = backend.generate(job["prompts"], job["K"], job["seed"])
        if len(generated) != len(job["prompts"]):
            raise ValueError("Backend returned the wrong number of outputs")
        records = []
        for prompt, sample in zip(job["prompts"], generated):
            records.append({**sample, **timing, "example_id": prompt["example_id"],
                            "job_id": job["job_id"], "experiment_id": experiment_id,
                            "backend": kind, "K": job["K"], "pool": job["pool"],
                            "rollout_id": job["rollout_id"], "seed": job["seed"],
                            "batch_size": len(job["prompts"])})
        path = Path(output) / "samples" / f"{job['job_id']}.jsonl"
        atomic_jsonl(path, records)
        shard_rows(output, job, experiment_id)
        print(f"collected K={job['K']} {job['pool']} rollout={job['rollout_id']} n={len(records)}", flush=True)


def worker_request(cfg, output, payload):
    output = Path(output).resolve()
    request = output / "worker_request.json"
    atomic_json(request, payload)
    env = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = source_root + os.pathsep + env.get("PYTHONPATH", "")
    with open(output / "worker.log", "a") as log:
        result = subprocess.run([cfg["backend"]["python"], "-u", "-m", "adaptive_text.worker",
                                 str(request)], env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Backend worker failed ({result.returncode}); see {output / 'worker.log'}")


def collect(cfg, output, resume=False):
    with exclusive(output):
        if (Path(output) / "collection.json").exists() and not resume:
            raise ValueError("Collection exists; pass --resume or choose a new output")
        manifest = plan(cfg, output)
        jobs = [j for j in manifest["jobs"] if shard_rows(output, j, manifest["experiment_id"]) is None]
        if jobs:
            if cfg["backend"]["kind"] == "mock":
                from .backends import MockBackend
                backend = MockBackend(cfg["backend"], cfg["generation"])
                if cfg['backend'].get('probe_determinism') and cfg['generation'].get('sampler') == 'confidence_argmax':
                    from .mdlm_checks import probe
                    atomic_json(Path(output)/'reproducibility.json', probe(backend, jobs[0]['prompts'], cfg['generation']['budgets']))
                execute_jobs(backend, jobs, output, manifest["experiment_id"], "mock")
                atomic_json(Path(output) / "backend.json", backend.metadata)
            else:
                worker_request(cfg, output, {"operation": "collect", "backend": cfg["backend"],
                               "generation": cfg["generation"], "jobs": jobs,
                               "output": str(Path(output).resolve()),
                               "experiment_id": manifest["experiment_id"]})
        for job in manifest["jobs"]:
            if shard_rows(output, job, manifest["experiment_id"]) is None:
                raise RuntimeError("Collection incomplete")
        return manifest
