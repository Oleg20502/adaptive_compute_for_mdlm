"""Standalone backend interpreter entry point; no gold answers in requests."""

import sys
from pathlib import Path
import statistics

from .backends import make_backend
from .collection import execute_jobs
from .io import atomic_json, read_json, seed_for


def benchmark_backend(backend, request):
    rows = []
    settings = request["benchmark"]
    for size in settings["batch_sizes"]:
        prompts = [request["prompts"][i % len(request["prompts"])] for i in range(size)]
        for k in request["generation"]["budgets"]:
            try:
                for repeat in range(settings["warmup"]):
                    backend.generate(prompts, k, seed_for(request["seed"], "warmup", size, k, repeat))
                timings, memories, nfes = [], [], []
                for repeat in range(settings["repeats"]):
                    samples, timing = backend.generate(
                        prompts, k, seed_for(request["seed"], "benchmark", size, k, repeat))
                    timings.append(timing["batch_seconds"])
                    memories.append(timing["peak_memory_bytes"])
                    nfes.extend(s["actual_nfe"] for s in samples)
                rows.append({"batch_size": size, "K": k, "batch_seconds": statistics.mean(timings),
                             "samples_per_second": size / statistics.mean(timings),
                             "peak_memory_bytes": max(memories), "actual_nfe": statistics.mean(nfes),
                             "status": "ok"})
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                rows.append({"batch_size": size, "K": k, "status": "oom"})
                import torch
                torch.cuda.empty_cache()
    return {"backend": backend.metadata, "measurements": rows,
            "note": "Warmup/model loading excluded. Batch throughput is not request latency."}


def main():
    request = read_json(sys.argv[1])
    backend = make_backend(request["backend"], request["generation"])
    output = Path(request["output"])
    if request["operation"] == "collect" and (output / "backend.json").exists():
        if read_json(output / "backend.json") != backend.metadata:
            raise RuntimeError("Loaded backend environment/config differs from the original collection")
    atomic_json(output / "backend.json", backend.metadata)
    if request["operation"] == "collect":
        execute_jobs(backend, request["jobs"], output, request["experiment_id"], request["backend"]["kind"])
    elif request["operation"] == "benchmark":
        atomic_json(output / "benchmark.json", benchmark_backend(backend, request))
    else:
        raise ValueError("Unknown worker operation")


if __name__ == "__main__":
    main()
