"""Separate, resumable scoring. Real model code never executes in the host."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import json
import os
from copy import deepcopy

from .collection import exclusive, shard_rows
from .data import selected
from .io import atomic_json, atomic_jsonl, file_hash, fingerprint, read_json, read_jsonl


STATUSES = {"correct", "wrong_answer", "invalid_code", "missing_function", "timeout", "execution_error"}


def semantic_identity(identity):
    """Concurrency changes scheduling, not scoring semantics or confinement."""
    result=deepcopy(identity)
    for key in ['scorer_id','gold_hash']:result.pop(key,None)
    if 'settings' in result:result['settings'].pop('workers',None)
    return result


def worker_count(cfg):
    """Explicit scheduling override, logged separately from scorer identity."""
    value=os.environ.get('MDLM_SCORING_WORKERS',cfg['scoring']['workers'])
    try:count=int(value)
    except (ValueError,TypeError):raise ValueError('MDLM_SCORING_WORKERS must be a positive integer') from None
    if count<1 or str(count)!=str(value):raise ValueError('Scoring workers must be a positive integer')
    return count


def mock_score(output, gold):
    """Literal-only mock fixture checker; never execs/compiles generated programs."""
    try:
        tree = ast.parse(output)
        fn = tree.body[0]
        if (len(tree.body) != 1 or not isinstance(fn, ast.FunctionDef)
                or fn.name != "simple_math_problem" or len(fn.body) != 1
                or not isinstance(fn.body[0], ast.Return)):
            raise ValueError("Not a mock fixture")
        answer = ast.literal_eval(fn.body[0].value)
        if type(answer) not in {int, float}:
            raise ValueError("Not numeric")
        text = str(gold).split("####")[-1]
        match = re.search(r"[-+]?\$?\d[\d,]*\.?\d*", text)
        gold_value = float(match.group().replace(",", "").replace("$", ""))
        correct = abs(answer - gold_value) <= 1e-3
        return {"status": "correct" if correct else "wrong_answer", "correct": correct,
                "parsed_answer": answer}
    except (SyntaxError, ValueError, AttributeError, IndexError, TypeError):
        return {"status": "invalid_code", "correct": False, "parsed_answer": None}


def scorer_path(cfg):
    path = cfg["scoring"]["upstream_scorer"]
    if not path and cfg["backend"]["upstream_root"]:
        path = str(Path(cfg["backend"]["upstream_root"]) / "sandbox_gsm8k.py")
    if not path or not Path(path).is_file():
        raise ValueError("Set scoring.upstream_scorer to the official sandbox_gsm8k.py")
    return Path(path).resolve()


def docker_identity(cfg):
    sc = cfg["scoring"]
    result = subprocess.run([sc["runtime"], "image", "inspect", sc["image"], "--format", "{{.Id}}"],
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError("Scorer container/image unavailable: " + result.stderr.strip())
    return {"image_id": result.stdout.strip(), "scorer_sha256": file_hash(scorer_path(cfg)),
            "runner_sha256": file_hash(Path(__file__).with_name("container_runner.py")),
            "settings": sc}


def docker_score(cfg, samples, gold, image_id):
    sc = cfg["scoring"]
    runner = Path(__file__).with_name("container_runner.py").resolve()
    command = [sc["runtime"], "run", "--rm", "-i", "--network=none", "--read-only",
               "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
               "--pids-limit=32", "--cpus=1", f"--memory={sc['memory']}",
               "--tmpfs=/tmp:rw,noexec,nosuid,size=16m,mode=1777",
               "-e", "ADAPTIVE_TEXT_CONTAINER=1", "-e", "OPENBLAS_NUM_THREADS=1",
               "--mount", f"type=bind,src={runner},dst=/opt/runner.py,readonly",
               "--mount", f"type=bind,src={scorer_path(cfg)},dst=/opt/upstream_scorer.py,readonly",
               image_id, "python", "-u", "/opt/runner.py"]
    requests = [{"output": s["output"], "gold_answer": gold[s["example_id"]],
                 "timeout": sc["timeout"]} for s in samples]
    result = subprocess.run(command, input="".join(json.dumps(r) + "\n" for r in requests),
                            capture_output=True, text=True,
                            timeout=len(samples) * (sc["timeout"] + 3) + 30)
    if result.returncode:
        raise RuntimeError("Container scorer failed; samples retained: " + result.stderr[-2000:])
    outputs = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    if len(outputs) != len(samples):
        raise RuntimeError("Scorer returned wrong number of results")
    return outputs


def landlock_identity(cfg):
    from .scoring_runtime import run
    result, protection = run(cfg, {}, probe=True)
    if not result["correct"]:
        raise RuntimeError("Sandbox probe failed")
    return {"protection": protection, "scorer_sha256": file_hash(scorer_path(cfg)),
            "settings": cfg["scoring"], "sources": {
                name: file_hash(Path(__file__).with_name(name)) for name in
                ["sandbox.py", "sandbox_runner.py", "sandbox_client.py", "sandbox_checks.py", "container_runner.py"]}}


def landlock_score(cfg, samples, gold, protection, stop=None):
    from .scoring_runtime import run
    results = []
    official = scorer_path(cfg)
    for sample in samples:
        if stop is not None and stop.is_set():
            raise RuntimeError("Scoring cancelled; unfinished shard retained for resume")
        result, actual = run(cfg, {"output": sample["output"],
                            "gold_answer": gold[sample["example_id"]]}, official)
        if actual != protection:
            raise RuntimeError("Sandbox protection differs from the audit")
        results.append(result)
    return results


def validate_scores(rows, samples, identity):
    if len(rows) != len(samples):
        raise ValueError("Scoring shard has the wrong length")
    for row, sample in zip(rows, samples):
        if (row.get("sample_hash") != fingerprint(sample) or row.get("scorer_id") != identity
                or row.get("status") not in STATUSES or type(row.get("correct")) is not bool
                or row["correct"] != (row["status"] == "correct")):
            raise ValueError("Scoring shard identity or status mismatch")


class ScoringSession:
    """Prepared identity and read-only gold; caller owns the writer lock.

    process() handles one atomic sample shard, never waits for generation and
    can be called by a bounded set of threads. Real scorer identity is unchanged.
    """

    def __init__(self, cfg, output, manifest):
        self.cfg, self.output, self.manifest = cfg, Path(output), manifest
        rows, _ = selected(cfg, output)
        if [r["example_id"] for r in rows] != manifest["example_ids"]:
            raise ValueError("Scoring selection differs from collected questions")
        gold = {r["example_id"]: r["gold_answer"] for r in rows}
        kind = manifest["identity"]["backend"]["kind"]
        if cfg["scoring"]["executor"] == "mock":
            if kind != "mock":
                raise ValueError("Refusing mock scoring for real outputs")
            identity = {"kind": "mock", "source": file_hash(__file__)}
        elif cfg["scoring"]["executor"] == "docker":
            identity = {"kind": "docker", **docker_identity(cfg)}
        else:
            identity = {"kind": "landlock", **landlock_identity(cfg)}
        identity=semantic_identity(identity)
        scorer_id=fingerprint(identity)
        metadata_path = self.output / "scoring.json"
        if metadata_path.exists():
            saved=read_json(metadata_path)
            saved_base={k:v for k,v in saved.items() if k not in {'scorer_id','gold_hash'}}
            if fingerprint(saved_base)!=saved['scorer_id']:
                raise ValueError('Corrupt scorer identity')
            if semantic_identity(saved)!=identity:
                raise ValueError("Scorer changed; use a new output directory or explicitly archive old scores")
            # Preserve legacy IDs (which included workers) and their metadata.
            # Existing score shards remain valid without relabeling or rescoring.
            identity=saved_base;scorer_id=saved['scorer_id']
        identity['gold_hash']=fingerprint(gold)
        atomic_json(metadata_path, {"scorer_id": scorer_id, **identity})
        local_runtime = None
        if cfg['scoring']['executor'] == 'landlock':
            from .scoring_runtime import enabled, get
            if enabled():
                runtime = get(cfg['scoring'], scorer_path(cfg))
                local_runtime = runtime.metadata
        atomic_json(self.output/'scoring_runtime.json',dict(workers=worker_count(cfg),
            local_runtime=local_runtime,
            dispatch='threads',execution='one confined process per completion' if cfg['scoring']['executor']=='landlock' else cfg['scoring']['executor'],
            scorer_id=scorer_id))
        self.gold, self.identity, self.scorer_id = gold, identity, scorer_id

    def process(self, job, stop=None):
        cfg, output = self.cfg, self.output
        samples = shard_rows(output, job, self.manifest["experiment_id"])
        if samples is None:
            raise ValueError("Collection incomplete; collect missing shards first")
        path = output / "scores" / f"{job['job_id']}.jsonl"
        if path.exists():
            validate_scores(read_jsonl(path), samples, self.scorer_id)
            return 0  # Existing scores have still been validated.
        if stop is not None and stop.is_set():
            raise RuntimeError("Scoring cancelled; unfinished shard retained for resume")
        if cfg["scoring"]["executor"] == "mock":
            results = [mock_score(s["output"], self.gold[s["example_id"]]) for s in samples]
        elif cfg["scoring"]["executor"] == "docker":
            results = docker_score(cfg, samples, self.gold, self.identity["image_id"])
        else:
            results = landlock_score(cfg, samples, self.gold, self.identity["protection"], stop)
        scored = [{**r, "example_id": s["example_id"], "K": s["K"], "pool": s["pool"],
                   "rollout_id": s["rollout_id"], "sample_hash": fingerprint(s),
                   "scorer_id": self.scorer_id} for s, r in zip(samples, results)]
        validate_scores(scored, samples, self.scorer_id)
        atomic_jsonl(path, scored)
        return len(samples)


def score(cfg, output):
    output = Path(output)
    with exclusive(output):
        manifest = read_json(output / "collection.json")
        session = ScoringSession(cfg, output, manifest)
        with ThreadPoolExecutor(max_workers=worker_count(cfg)) as executor:
            list(executor.map(session.process, manifest["jobs"]))
        return read_json(output / "scoring.json")
