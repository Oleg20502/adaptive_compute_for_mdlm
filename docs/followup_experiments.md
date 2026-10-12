# Follow-up experiments after the first main suite

These are proposed second-stage configuration choices following inspection of the
first main series. The target definitions, primary scores, frozen-model budget
comparisons, and independent selection/final phases remain unchanged. No learned
router is trained. No numerical convergence threshold is introduced.

## Prepare the server

Update the repository. If it is already installed editable, no reinstall or new
dependency is required. Otherwise, inside the existing conda environment:

```sh
python -m pip install --no-deps --no-build-isolation -e .
```

Keep the original suite available at `outputs/main`, including `config.yaml`,
`best.pt`, **`last.pt` with optimizer state**, training history, permutations, and
completion markers for all six chain runs. Follow-up outputs use a separate root.
The original runs are read-only sources and are not extended in place.

## 1. Convergence: continue 30k to 60k

```sh
python -m adaptive_mdlm run-followups --config configs/followup.yaml \
  --source-root outputs/main --output outputs/followup --stage convergence
```

Six runs continue from source **last.pt at step 30000**, preserving weights,
AdamW state, LR/warmup, batch size, target, conditioning, validation criterion and
training seed. This adds 30000 updates per run, not 60000 new updates. Source best
is retained as the initial validation-selected incumbent. There is no fresh warmup.
Historical validation records remain part of checkpoint selection.

Training snapshots are archived at 30000, 45000, 60000. The 30000 snapshot comes
from source last.pt; source best.pt may be older. The default stage evaluates:

- `step_30000`: fixed-age baseline, not the old validation-selected checkpoint;
- `step_60000`: fixed-age endpoint;
- `best_final`: lowest validation loss over the full inherited 0–60k history.

Each of these 18 frozen views gets full selection/final/fresh evaluation and
denoising diagnostics. Using fixed-age views avoids confusing training duration
with validation checkpoint selection. `best_final` evaluates the operational
selection rule separately; it may coincide with an earlier snapshot.

All new views use evaluation seed **5001**, independent of the first suite's
seed 1001. Views within a model seed pair use the same generation random streams
for paired comparison, while selection and final streams remain independent.
Do not tune checkpoints or metric weights on these new final results.

## 2. Sampling schedule and exact-conditionals reference

```sh
python -m adaptive_mdlm run-followups --config configs/followup.yaml \
  --source-root outputs/main --output outputs/followup --stage sampler
```

No new neural training. The six original validation-selected best models are
reevaluated at **K={1,2,4,5,8}** under both standard and controlled schedules.
This is a fresh evaluation, not reuse of the inspected old final histograms.

Three exact-target runs, one per permutation seed, use `ideal_standard` and
`ideal_controlled`. Forward-backward computes exact arbitrary-mask conditionals;
the same reveal schedules sample tokens from these conditionals. The algorithm
uses the known target permutations, is not a learned model, and is a diagnostic
reference only. Its K counts exact-conditioning rounds, **not matched neural NFE,
FLOPs or latency**. Histograms and sampling floors use the same sample counts.
Exact runs are not duplicated over training seeds because no training occurs.

For L=16, a complete separator tree has five levels. K=5 tests completion without
the three empty calls in K=8. The time grid differs at K=5 and K=8, so learned
distributions need not coincide. Exact conditionals are independent of time.
Ideal controlled K=5 should match the target up to sampling error; a larger
discrepancy would indicate a reference/schedule/metric implementation problem.

## 3. Capacity and target-structure ablations

Run after convergence, which supplies a reference at the same training age:

```sh
python -m adaptive_mdlm run-followups --config configs/followup.yaml \
  --source-root outputs/main --output outputs/followup --stage ablations
```

Five one-factor variants: 8 layers/width 256, L=8, L=32, rho_max=0.5, rho_max=0.99.
Every variant trains from scratch for 60000 updates with 3 permutation seeds ×
2 training seeds (30 new trained models). Other factors stay fixed. Each final
model is selected by validation loss and evaluated/diagnosed independently.
The comparison includes convergence `best_final` reference runs; changing L/rho
changes the target and should be interpreted as sensitivity, not improvement on
an identical task. Compare each variant with its own target sampling floor.

All three stages can be launched sequentially in one command:

```sh
python -m adaptive_mdlm run-followups --config configs/followup.yaml \
  --source-root outputs/main --output outputs/followup --stage all
```

These are full-size experiments: each learned evaluation view generates about
50 million sequences with the default 21-point grid, 8 fresh x values, two
samplers, five K values, five replicates, and 20000 samples per cell. Stages can
be run separately; convergence and sampler address the immediate questions.

## Diagnostics and outputs

`diagnostics.json` contains three fresh random-mask replicates, each with 4096
uniform-x examples and separate endpoint probes at x=0,0.5,1. Exact target
conditionals provide the Bayes reference. `weighted_KL` is excess denoising loss
normalized over all output positions; `masked_TV` averages TV over masked
positions. Actual model and Bayes NLLs use identical draws within the probe.
These probes share draws across checkpoint views and are independent of
training, validation, selection and final samples. GPU and CPU RNGs need not agree.

Controlled-trajectory probes reconstruct pre-reveal states from saved final
samples and deterministic reveal groups, then compare predictions with exact
conditionals only at revealed positions. They use the first 512 samples of final
replicate 0 at the configured diagnostic x values. They diagnose generated-state
errors; they are not additional policy selection data.

Main outputs:

- `training/continuation/p*_t*`: resumed optimizer/checkpoints and full history;
- `convergence`, `sampler`, `ablations`: frozen evaluations and per-stage reports;
- root `README.md`, `comparison.json`: D, endpoint D, window-TV, exact-denoising KL;
- `paired_convergence.json`: 30k-minus-60k differences for each model seed pair;
- `paired_convergence_summary.json`: paired mean improvements and seed-bootstrap
  intervals (permutation clusters, then training seeds). Positive means better at
  60k. These intervals do not separately bootstrap final sampling uncertainty;
- per-stage `suite_summary.json`: matched-budget oracle gaps and seed intervals.

Evaluate convergence using several signals together: validation trend, paired
excess KL, high-budget D and window-TV, especially at x=1. Low denoising loss alone
does not prove joint-distribution fidelity. Router training remains outside scope.

## Resume and controls

Repeat the same command to resume. Initialization provenance prevents recopying
source weights over progressed destination checkpoints. Evaluation resumes at
the missing cell. Keep the same source/destination layout when resuming; reports
can be reconstructed after copying outputs without revisiting source directories.

`followup.permutation_seeds`, `followup.training_seeds`, `followup.milestones`
and `followup.variants` control which jobs run. `training.checkpoint_steps` must
include all milestones. Scientific settings are immutable within each output
run; changing settings requires another output root. For a single seed-pair run:

```sh
python -m adaptive_mdlm run-followups --config configs/followup.yaml \
  --source-root outputs/main --output outputs/followup_one --stage convergence \
  --set 'followup.permutation_seeds=[11]' --set 'followup.training_seeds=[101]'
```

Inspect the archived 45k snapshot without retraining:

```sh
python -m adaptive_mdlm evaluate-checkpoint --config configs/followup.yaml \
  --source-run outputs/followup/training/continuation/p11_t101 \
  --checkpoint checkpoints/step_45000.pt --output outputs/followup_45k/p11_t101
```

Individual commands `continue-training`, `evaluate-checkpoint`, `diagnose` are
available for custom experiments. `evaluate-checkpoint` creates a protected
frozen view; it cannot accidentally be trained. An ideal-only `run` with
`configs/ideal_chain.yaml` skips neural training entirely.

Rebuild the cross-run comparison locally, with no model inference:

```sh
python -m adaptive_mdlm report-followups --output outputs/followup
```

The new lifecycle can also be checked locally in `llm`, without any installation:

```sh
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m pytest -q
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m adaptive_mdlm train --config configs/followup_smoke.yaml --output outputs/followup_smoke_source/chain/p11_t101 --set training.updates=6 --set 'training.checkpoint_steps=[]'
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m adaptive_mdlm run-followups --config configs/followup_smoke.yaml --source-root outputs/followup_smoke_source --output outputs/followup_smoke --stage all
```
