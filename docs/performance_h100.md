# H100 configuration and measurements

Measured on 2026-10-19 via `ssh mlspace`: NVIDIA H100 80GB HBM3, initially idle.
`cloud` shares files with `mlspace` but has no GPU. Python environment:
`/home/jovyan/.mlspace/envs/ammarchenko_looplm/bin/python`, PyTorch 2.11.0+cu130.

The benchmark loaded the existing frozen checkpoint
`outputs/dense16/learned/p11_t101/best.pt`: n=8, L=16, four Transformer layers,
width 128, standard sampler, x=.8, K=8. It retained FP32, matmul precision
`highest`, deterministic algorithms and one CPU Torch thread. Measurements are
medians of three repetitions after a warm-up. No server files or weights changed.

Each row below generates a complete evaluation cell of N=20000, calculates
the configured metrics and compresses samples/trajectories/histograms with
`numpy.savez_compressed` into memory. Filesystem writes are excluded.

| Batch size | Sampling and transfer, s | Metrics, s | Compression, s | Total, s | Peak allocated GPU GiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.0443 | 0.0191 | 0.1016 | 1.1646 | 0.071 |
| 2048 | 0.3227 | 0.0179 | 0.1022 | 0.4435 | 0.179 |
| 8192 | 0.2688 | 0.0185 | 0.1001 | 0.3873 | 0.609 |
| 20000 | 0.2476 | 0.0184 | 0.1008 | 0.3667 | 1.438 |

Column medians need not sum exactly to the median total. Compared with 512,
batch 20000 improves sampling time by about 4.2x and the measured cell pipeline
by about 3.2x. These measurements do not establish full-suite wall time: source
reading, router training, reporting and shared-filesystem I/O are not included.
The peak is allocated tensor memory, not total reserved CUDA/process memory.

## Recommended launch

`configs/router_h100.yaml` matches `router.yaml` except for
`evaluation.batch_size=20000`. It processes each cell in one batch, retains
N=20000, five replicates, both evaluation phases, all x/K and the original
precision/determinism settings. Router fitting stays on CPU.

On `mlspace`, from the project root in the existing conda environment:

```sh
python -m adaptive_mdlm run-router-study --config configs/router_h100.yaml \
  --source-root outputs/dense16 --output outputs/router_h100
```

For a single-model pilot with the same batch size:

```sh
python -m adaptive_mdlm run-router-study --config configs/router_pilot.yaml \
  --set evaluation.batch_size=20000 \
  --source-root outputs/dense16 --output outputs/router_pilot_h100
```

Batch size is logged as part of reproducible evaluation. It changes RNG
consumption order and the particular generated samples. A previously started
512-batch run cannot resume into the same output with this changed config;
use a new output directory. Target, weights, sampler equations and metrics stay
the same, and every method is evaluated on the same new held-out table.

For predeclared CPU-fit ablations, use the H100 config and
`--evaluation-root outputs/router_h100` to reuse completed generation read-only.
This saves substantially more work than parallelizing tiny router fits.

GPU router fitting is available with `--set router.device=cuda`, but remains
sequential. Each router has only 1648 parameters and 21 training conditions;
validation LPs run on CPU. Parallel GPU ensemble training is not implemented.
The benchmark above measures the expensive MDLM-generation stage, not router fit.
