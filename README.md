# Adaptive compute for toy MDLMs

The independent text-DLM pipeline is documented in
[text_pipeline.md](docs/text_pipeline.md); its CLI is `mdlm-text` and its package
is `adaptive_text`. It does not import or require the toy experiment package.
The OWT-MDLM continuation screen and oracle study, including 1/2/4/8 GPU
commands and GPT-2/Qwen scoring, are documented in [text_owt.md](docs/text_owt.md).
The [text oracle results](docs/text_oracle_results.md) summarize accuracy and
compute gains, est/eval sensitivity, and confidence intervals.

Phase 0 implements both permutation-board and stochastic permutation-chain
experiments from [the protocol](docs/toy_experiment.md). Train once per target/run,
freeze the checkpoint, and compare oracle allocation with matched-average-NFE
baselines. The Phase-0 commands do not train a router. The subsequent
[learned-router study](docs/router_experiments.md) trains a small predictor on
frozen-model selection scores and evaluates it against oracle and independent.

## Local CPU checks (existing conda environment `llm`)

```sh
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m pytest -q
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m adaptive_mdlm run-suite --config configs/smoke.yaml --suite smoke --output outputs/smoke
```

The smoke suite trains tiny models and exercises both complete pipelines. Its
scores are not research evidence. The existing environment needs no installation
for these commands. For installed CLI usage: `python -m pip install -e '.[test]'`.

## One-GPU server

Create an environment from `environment.yml`, install a CUDA-enabled PyTorch build
appropriate for the server, then install the package. Start with the pilot:

```sh
python -m adaptive_mdlm run --config configs/pilot_chain.yaml --output outputs/pilot_chain
python -m adaptive_mdlm run --config configs/board.yaml --output outputs/board
python -m adaptive_mdlm run --config configs/chain.yaml --output outputs/chain
```

Main series (board and chain, 3 permutation seeds × 2 training seeds each):

```sh
python -m adaptive_mdlm run-suite --config configs/chain.yaml --suite main --output outputs/main
```

Full series including alphabet, length, dependence, identity and capacity ablations
(70 runs, sequential on one GPU; main variants included):

```sh
python -m adaptive_mdlm run-suite --config configs/chain.yaml --suite ablations --output outputs/ablations
```

Run a command again to resume. Training resumes from the last validation checkpoint;
evaluation skips completed `(phase,sampler,replicate,x,K)` cells. Changing scientific
parameters requires a new output directory. CPU/GPU runtime placement can change,
but cross-device results need not be bit-identical.

Individual commands are `validate-target`, `train`, `evaluate`, `allocate`, `report`.
Use `--set key=value` for explicit overrides, for example:

```sh
python -m adaptive_mdlm run --config configs/pilot_chain.yaml --output outputs/cpu_pilot --set device=cpu --set training.updates=20 --set evaluation.samples=256
python -m adaptive_mdlm report --config configs/chain.yaml --output outputs/chain
```

`allocate` and `report` do not call the denoiser or require a GPU. They must use the
same scientific config as the completed run; `--config outputs/chain/config.yaml`
is the safest way to reconstruct reports with overrides.

## Artifacts and safeguards

Each run includes resolved config, actual permutations, environment versions,
best/last checkpoints, training history, independent selection/final samples and
fresh-x diagnostics, histogram counts, NFE/latency/reveal trajectories, selected
policy probabilities and report figures. `allocation.json` stores held-out scores,
sampling intervals, fixed-K points, independent mixtures, monotone policies,
lambda policies, mixture-distribution diagnostics and the separate <= budget-cap
oracle. Suite summaries add permutation/training-seed uncertainty.
`suite_report/README.md` compares variants with seed-averaged frontiers and
individual run curves; `suite_summary.json` retains their numerical gaps.
Identity variants use one permutation configuration × two training seeds, since
different mapping seeds would reproduce identical data and models.

See [implementation decisions](docs/implementation.md) for MDLM provenance,
endpoint adaptation, default metric choices and uncertainty limitations. All
numerical defaults for Open protocol items remain configuration choices. Large
output artifacts are ignored by git; archive the complete run directories for
reproducibility.

## Follow-up series (30k to 60k, K=5, exact conditionals, capacity/L/rho)

The focused second stage reuses original chain `last.pt` checkpoints in new
directories, preserves AdamW state, and leaves `outputs/main` intact:

```sh
python -m adaptive_mdlm run-followups --config configs/followup.yaml --source-root outputs/main --output outputs/followup --stage convergence
python -m adaptive_mdlm run-followups --config configs/followup.yaml --source-root outputs/main --output outputs/followup --stage sampler
python -m adaptive_mdlm run-followups --config configs/followup.yaml --source-root outputs/main --output outputs/followup --stage ablations
```

Use `--stage all` to run the stages sequentially. Start with convergence and
sampler; ablations train 30 additional models. Exact-target references count
conditioning rounds, not matched neural compute. See [follow-up instructions](docs/followup_experiments.md)
for checkpoint selection, fresh evaluation streams, diagnostics, outputs and controls.

## Dense K up to 16 (frozen standard sampler)

```sh
python -m adaptive_mdlm run-budget-study --config configs/dense16.yaml --source-root outputs/followup --output outputs/dense16
```

Evaluates K=1,...,16 once, then compares sparse/dense nested grids with reoptimized
oracle, independent and monotone policies on independent selection/final samples.
Uses six selected 60k checkpoints plus three `ideal_standard` references, without
training. See [dense-budget protocol](docs/dense_budget_experiment.md) for costs,
relative gain definitions, resume and report commands.

## Learned router on frozen toy models

```sh
python -m adaptive_mdlm run-router-study --config configs/router_pilot.yaml --source-root outputs/dense16 --output outputs/router_pilot
python -m adaptive_mdlm run-router-study --config configs/router.yaml --source-root outputs/dense16 --output outputs/router
```

Trains small x-to-D(K) predictors on disjoint source selection splits, then
compares them with interpolation, oracle, monotone and independent using fresh
construction/final samples and exactly matched mean budgets. The main run also
tests unseen midpoint x values. One trained predictor serves all four K grids.
See [router instructions](docs/router_experiments.md) for staged/resumable runs,
read-only evaluation reuse in ablations, actual routed generation and reports.

On the H100 host (`ssh mlspace`), use `configs/router_h100.yaml` with output
`outputs/router_h100`. It uses one 20000-sequence batch per evaluation cell;
see [measured H100 performance](docs/performance_h100.md).
