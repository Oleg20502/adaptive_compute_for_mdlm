# Text pilot: H100 timings, 2026-10-25

Environment: H100 80GB HBM3, Torch 2.11.0+cu130, frozen IDLM-MDLM TinyGSM,
context 512, torch RoPE + SDPA (`flash_math`), float64 ancestral sampler.
GPU was idle before the benchmark. CPU cgroup quota: 12 cores.

Generation benchmark used one warmup and two timed batches per (batch size,K),
with K=32/64/128 and actual NFE=K throughout. Model loading and warmup are
excluded. Peak memory is allocated memory, not CUDA allocator reserved memory.

| Batch | Samples/s, K=32 | K=64 | K=128 | Peak GiB | Estimated pilot generation, min |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6.71 | 3.36 | 1.69 | 2.00 | 35.40 |
| 4 | 12.22 | 6.11 | 3.07 | 2.73 | 19.50 |
| 8 | 16.78 | 8.29 | 4.15 | 4.18 | 14.38 |
| 16 | 17.96 | 8.99 | 4.49 | 7.10 | 13.29 |
| 32 | 18.90 | 9.45 | 4.72 | 12.91 | 12.64 |
| 64 | 19.59 | 9.81 | 4.90 | 24.54 | 12.18 |
| 128 | 19.86 | 9.92 | 4.96 | 48.07 | 12.04 |

The pilot has 256 questions * (4 est + 4 eval) = 2,048 completions per K,
6,144 overall. Generation estimate:

`T_gen = 2048 * sum_K(1 / samples_per_second_K)`.

The second sweep added batches 64/128 with the same warmup/repeat settings.
No OOM occurred. Batch 128 is the fastest measured but saves only about 8 s
over batch 64 for the full pilot, while doubling allocated memory. Batch 64
is the recommended balance: about 27 s faster than batch 32 with substantial
headroom on an 80GB H100. Batches above 128 have not been measured.
This benchmark measures generation time, not total pipeline time.

Scoring was measured on 48 saved smoke outputs (24 outputs repeated twice),
with separate warmup. Each completion starts a fresh confined Python process
and loads the original scorer; this overhead is included. No GPU is used.

| Landlock workers | Wall time for 48 outputs, s | Outputs/s | Pilot scoring estimate, min |
| ---: | ---: | ---: | ---: |
| 2 | 7.19 | 6.68 | 15.33 |
| 4 | 4.25 | 11.30 | 9.06 |

These estimates describe the original sequential runner. For batch
64 / workers 4 the measured components predict about 21.2 minutes. Allow
**25–30 minutes** for the complete pilot, including imports, loading, writes,
analysis and variation. The old batch 2 / workers 2 setup predicts about
50.7 minutes before those extras, approximately **50–60 minutes** overall.

The runner now overlaps generation and scoring by default (see
[pipeline documentation](text_pipeline.md#параллельная-работа-в-run-oracle-study)).
Its ideal duration is approximately the slower stage plus startup/drain time;
the throughput under concurrent CPU/GPU load has not yet been benchmarked.
Use `pipeline.parallel_scoring=false` to reproduce the sequential scheduling.

This is an extrapolation, not a measured full-pilot duration. Scoring uses a
small sample of outputs; many long-running programs/timeouts, shared-filesystem
load or other GPU jobs can increase runtime. There is no accuracy/oracle-gap
claim from these timings. The selected batch changes sampling RNG grouping;
use a new output directory if an old collection already exists. Scorer worker
changes also change its recorded identity and must not be mixed mid-run.

The measured defaults are saved in `configs/text_mlspace_pilot.yaml`. The
existing pilot directory had not been started when updating these defaults.

Raw local artifacts: `outputs/text_performance_20261025/generation.json`,
`generation_large_batches.json`, `scoring_workers2.json`, `scoring_workers4.json`.
Server artifacts live under
`outputs/text_backend_validation/benchmark_pilot_20261025/`,
`benchmark_large_batch_20261025/` and the adjacent
`scoring_benchmark*_20261025.json` files. Benchmark/scoring scripts and outputs
are separate from experiment collection directories.

To repeat the GPU measurement after syncing the project:

```sh
PYTHONPATH=src python -m adaptive_text benchmark \
  --config configs/text_mlspace_pilot.yaml --output outputs/text_benchmark \
  --set 'benchmark.batch_sizes=[2,4,8,16,32,64,128]' \
  --set benchmark.warmup=1 --set benchmark.repeats=2
```
