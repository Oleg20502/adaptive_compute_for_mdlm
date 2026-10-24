"""Unconfined orchestration: bounded pipes and an independent wall watchdog."""

import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time


def run(scoring, request, scorer=None, probe=False):
    root = Path(__file__).resolve().parents[1]
    command = [scoring["python"], "-B", "-s", "-u", "-m", "adaptive_text.sandbox_runner"]
    command += ["--probe"] if probe else ["--scorer", str(scorer)]
    env = {"PATH": os.defpath, "PYTHONPATH": str(root), "LANG": "C.UTF-8",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    payload = {**request, "memory_mb": scoring["memory_mb"], "timeout": scoring["timeout"]}
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env, close_fds=True, start_new_session=True)
    ready, lines, error, count = None, bytearray(), bytearray(), 0
    deadline = time.monotonic() + scoring["startup_timeout"]
    selector = selectors.DefaultSelector()
    try:
        process.stdin.write(json.dumps(payload).encode())
        process.stdin.close()
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if ready is None:
                    raise RuntimeError("Sandbox startup timeout; no generated code was admitted")
                return {"status": "timeout", "correct": False, "parsed_answer": None}, ready
            for key, _ in selector.select(min(remaining, .2)):
                block = os.read(key.fileobj.fileno(), 4096)
                if not block:
                    selector.unregister(key.fileobj)
                    continue
                count += len(block)
                if key.data == "stderr":
                    error.extend(block)
                else:
                    lines.extend(block)
                if ready is None and b"\n" in lines:
                    first, _, rest = lines.partition(b"\n")
                    lines[:] = rest
                    event = json.loads(first)
                    if "sandbox_ready" not in event:
                        raise RuntimeError("Sandbox setup failed: " + str(event))
                    ready = event["sandbox_ready"]
                    deadline = time.monotonic() + scoring["timeout"]
                if count > scoring["output_bytes"]:
                    if ready is None:
                        raise RuntimeError("Sandbox setup output limit exceeded")
                    return {"status": "execution_error", "correct": False, "parsed_answer": None}, ready
        try:
            process.wait(timeout=max(.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            if ready is None:
                raise RuntimeError("Sandbox startup timeout")
            return {"status": "timeout", "correct": False, "parsed_answer": None}, ready
        if ready is None:
            raise RuntimeError("Sandbox did not confirm confinement: " + error.decode(errors="replace")[-2000:])
        if process.returncode:
            return {"status": "execution_error", "correct": False, "parsed_answer": None}, ready
        try:
            result = json.loads(lines)["result"]
        except (ValueError, KeyError, TypeError):
            return {"status": "execution_error", "correct": False, "parsed_answer": None}, ready
        return result, ready
    finally:
        selector.close()
        if process.poll() is None:
            # Dedicated session, fork/clone denied: never signal by UID or name.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()
        for stream in [process.stdout, process.stderr]:
            stream.close()
