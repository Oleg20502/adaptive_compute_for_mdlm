"""One locked writer, a persistent generation process and bounded CPU scorers.

Generation-source hashes define the experiment ID and stochastic RNG streams.
Scheduling never enters that identity. Atomic sample files are the
producer/consumer handoff; deterministic analysis uses its own finalizer.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
from threading import Event, current_thread, main_thread
import time

from .analysis import analyze
from .collection import collect, exclusive, plan, shard_rows
from .io import atomic_json, file_hash
from .scoring import ScoringSession, score, worker_count


def _start_generator(cfg, output, jobs, experiment_id):
    if not jobs:
        return None  # A scoring-only resume must not load the model.
    output = output.resolve()
    request = output / "worker_request.json"
    atomic_json(request, {"operation": "collect", "backend": cfg["backend"],
                         "generation": cfg["generation"], "jobs": jobs,
                         "output": str(output), "experiment_id": experiment_id})
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    with (output / "worker.log").open("a") as log:
        return subprocess.Popen([cfg["backend"]["python"], "-u", "-m", "adaptive_text.worker", str(request)],
                                stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)


def _stop_generator(process):
    if process is None:
        return
    if hasattr(process, "stop"):
        process.stop()
        return
    if process.poll() is None:
        # This process owns a dedicated session. Never signal by UID/name.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    process.wait()


@contextmanager
def _termination_handler():
    # Convert a normal scheduler SIGTERM into cleanup, so an independently
    # sessioned producer is not left running after its orchestrator exits.
    if current_thread() is not main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)
    def terminate(signum, frame):
        raise InterruptedError("Pipeline interrupted by SIGTERM")
    signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_oracle_study(cfg, output, resume=False):
    if cfg['sampling'].get('protocol', 'stochastic') == 'deterministic':
        from .deterministic_analysis import analyze
        return run_collection(cfg, output, resume=resume, finalize=analyze)
    if min(cfg["sampling"][p] for p in ["est", "eval"]) < 1:
        raise ValueError("Oracle analysis requires positive est and eval pools")
    return run_collection(cfg, output, resume=resume)


def run_collection(cfg, output, resume=False, finalize=None, generator_launcher=None, collection_planner=None):
    """Shared collect/score engine; a finalizer runs under the writer lock."""
    if not cfg["pipeline"]["parallel_scoring"]:
        if generator_launcher is not None or collection_planner is not None:
            raise ValueError("A custom generator requires parallel_scoring=true")
        collect(cfg, output, resume=resume)
        score(cfg, output)
        if finalize is None:
            return analyze(cfg, output)
        with exclusive(output):
            return finalize(cfg, output, _locked=True)
    with _termination_handler():
        return _run_streaming(cfg, output, resume, finalize, generator_launcher, collection_planner)


def _run_streaming(cfg, output, resume, finalize=None, generator_launcher=None, collection_planner=None):
    output = Path(output)
    with exclusive(output):
        if (output / "collection.json").exists() and not resume:
            raise ValueError("Collection exists; pass --resume or choose a new output")
        manifest = (collection_planner or plan)(cfg, output)
        jobs = {j["job_id"]: j for j in manifest["jobs"]}
        sizes = {key: len(job["prompts"]) for key, job in jobs.items()}
        started = time.monotonic()
        workers=worker_count(cfg)
        state = {"experiment_id": manifest["experiment_id"],
                 "started_at": datetime.now(timezone.utc).isoformat(),
                 "settings": cfg["pipeline"], "workers": workers,
                 "orchestrator_sha256": file_hash(__file__),
                 "phase": "preparing", "generation": "pending", "scoring": "pending",
                 "total_shards": len(jobs), "total_outputs": sum(sizes.values()), "errors": []}
        process, executor = None, None
        stop = Event()
        generated, scored, submitted = set(), set(), set()
        active = {}
        newly_scored = 0

        def progress():
            elapsed = max(time.monotonic() - started, 1e-9)
            backlog = generated - scored
            rate = newly_scored / elapsed
            state.update(updated_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=elapsed,
                         generated_shards=len(generated), scored_shards=len(scored),
                         generated_outputs=sum(sizes[key] for key in generated),
                         scored_outputs=sum(sizes[key] for key in scored),
                         backlog_shards=len(backlog), backlog_outputs=sum(sizes[key] for key in backlog),
                         active_scoring_shards=len(active), newly_scored_outputs=newly_scored,
                         new_scoring_outputs_per_second=rate,
                         backlog_eta_seconds=(sum(sizes[key] for key in backlog) / rate if rate else None))
            atomic_json(output / "pipeline.json", state)
            print(f"pipeline {state['phase']}: generated {len(generated)}/{len(jobs)}, "
                  f"scored {len(scored)}/{len(jobs)}, backlog {len(backlog)} shards; "
                  f"generation={state['generation']}, scoring={state['scoring']}", flush=True)

        try:
            progress()
            # Probe isolation and scorer identity before admitting generation.
            session = ScoringSession(cfg, output, manifest)
            missing = [j for j in jobs.values() if shard_rows(output, j, manifest["experiment_id"]) is None]
            process = (generator_launcher or _start_generator)(cfg, output, missing, manifest["experiment_id"])
            executor = ThreadPoolExecutor(max_workers=workers)
            state.update(phase="collecting-and-scoring", generation="running" if process else "complete",
                         scoring="running")
            next_progress = 0
            generation_error = None
            scoring_error = None
            while True:
                # Directory names only: avoid opening/stat-ing every large shard
                # each tick. Atomic temp files do not end in .jsonl.
                generated = {p.stem for p in (output / "samples").glob("*.jsonl")} & jobs.keys()
                done = [future for future in active if future.done()]
                for future in done:
                    key = active.pop(future)
                    try:
                        newly_scored += future.result()
                        scored.add(key)
                    except Exception as exc:
                        if scoring_error is None:
                            scoring_error = exc
                            state["errors"].append({"stage": "scoring", "job_id": key,
                                                    "message": str(exc)})
                            state["scoring"] = "failed"
                            stop.set()
                            print(f"Scoring failed: {exc}. Generation continues; use resume for saved outputs.",
                                  flush=True)
                code = process.poll() if process else 0
                if code is not None:
                    # The last atomic rename may follow the snapshot above and
                    # precede poll(): refresh before declaring missing outputs.
                    generated = {p.stem for p in (output / "samples").glob("*.jsonl")} & jobs.keys()
                    state["generation"] = "complete" if code == 0 and generation_error is None else "failed"
                    if code != 0 and generation_error is None:
                        generation_error = RuntimeError(f"Backend worker failed ({code}); see "
                            f"{getattr(process, 'log_path', output / 'worker.log')}")
                        state["errors"].append({"stage": "generation", "message": str(generation_error)})
                    if code == 0 and generated != jobs.keys() and generation_error is None:
                        generation_error = RuntimeError("Backend exited successfully with missing sample shards")
                        state["generation"] = "failed"
                        state["errors"].append({"stage": "generation", "message": str(generation_error)})
                ready = [key for key in jobs if key in generated and key not in submitted]
                if scoring_error is None:
                    for key in ready[:workers - len(active)]:
                        future = executor.submit(session.process, jobs[key], stop)
                        active[future] = key
                        submitted.add(key)
                if time.monotonic() >= next_progress:
                    progress()
                    next_progress = time.monotonic() + cfg["pipeline"]["progress_seconds"]
                if code is not None and not active and (scoring_error is not None or not ready):
                    break
                if active:
                    wait(active, timeout=cfg["pipeline"]["poll_seconds"], return_when=FIRST_COMPLETED)
                else:
                    time.sleep(cfg["pipeline"]["poll_seconds"])
            if generation_error or scoring_error:
                raise RuntimeError("; ".join(str(exc) for exc in [generation_error, scoring_error] if exc))
            if scored != jobs.keys():
                raise RuntimeError("Scoring incomplete; analysis was not run")
            state.update(phase="analyzing", scoring="complete")
            progress()
            # Same lock is held: external collect/score/analyze cannot race us.
            result = (finalize or analyze)(cfg, output, _locked=True)
            state["phase"] = "complete"
            progress()
            return result
        except BaseException as exc:
            stop.set()
            state["phase"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else "failed"
            if process is not None and process.poll() is None:
                state["generation"] = "stopping"
            if state["scoring"] == "running":
                state["scoring"] = "stopping"
            state["errors"].append({"stage": "pipeline", "message": f"{type(exc).__name__}: {exc}"})
            progress()
            raise
        finally:
            stop.set()
            _stop_generator(process)
            if executor:
                executor.shutdown(wait=True, cancel_futures=True)
            if state["generation"] == "stopping" or state["scoring"] == "stopping":
                if state["generation"] == "stopping":
                    state["generation"] = "stopped"
                if state["scoring"] == "stopping":
                    state["scoring"] = "stopped"
                progress()
