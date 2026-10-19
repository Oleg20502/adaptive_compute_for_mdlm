# Learned router after Phase 0

This is the next toy stage authorized after the oracle headroom study. Phase-0
training, target distributions, samplers and metric definitions remain the same.
No MDLM is trained or selected by these commands. The sources are the completed
`outputs/dense16/{learned,exact}/p*` runs. Defaults below are experiment choices,
not assumptions about what the router will learn.

## Server commands

Use the existing `ammarchenko_looplm` environment. No dependencies need to change.
With an editable install, updating the source is sufficient. Otherwise prefix the
commands with `PYTHONPATH=src` from the project root.

For the available H100 80GB, use `ssh mlspace` and
`configs/router_h100.yaml`: a measured batch-size adjustment accelerates the
sampling stage while retaining statistical settings. See
[H100 measurements and commands](performance_h100.md). `ssh cloud` accesses the
same files but has no GPU.

First, a single-model pilot (20k samples per cell, two fresh replicates, original
21 x values, seed 12001):

```sh
python -m adaptive_mdlm run-router-study --config configs/router_pilot.yaml \
  --source-root outputs/dense16 --output outputs/router_pilot
```

The main series uses all six frozen models, three router initializations each,
the original 21 x values plus 20 midpoints, five fresh replicates and seed 13001:

```sh
python -m adaptive_mdlm run-router-study --config configs/router.yaml \
  --source-root outputs/dense16 --output outputs/router
```

This is a substantial generation job: 131.2 million sequences per MDLM across
construction/final phases, 1.1152 billion sequence-level neural NFE per MDLM.
Router fitting itself uses CPU and existing source selection scores. The pilot
is smaller (26.88 million sequences for one MDLM) but still uses 20k per cell to
preserve the finite-sample TV definition. The software smoke preset is much cheaper.

Stages can be run separately; `all` is the default:

```sh
python -m adaptive_mdlm run-router-study --config configs/router.yaml \
  --source-root outputs/dense16 --output outputs/router --stage train
python -m adaptive_mdlm run-router-study --config configs/router.yaml \
  --source-root outputs/dense16 --output outputs/router --stage evaluate
python -m adaptive_mdlm report-router-study --output outputs/router
```

`--stage prepare` exports selection tables/provenance only. `train` trains only
routers. `evaluate` requires completed routers, generates fresh frozen-MDLM
tables, evaluates all policies and reports. `report`/`report-router-study` reads
only configs and `router_results.json`, without source runs, models, NPZ or GPU.
Repeat the same command to resume. Router optimizer checkpoints are saved at
validation intervals; completed sampling cells are reused. Scientific config or
source-data changes require a new output. Source files are read-only.

## Predictor and training

The predictor sees only scalar x and emits 16 predicted D values. The default is
`1 -> 32 -> 32 -> 16`, SiLU, 1648 trainable parameters. Input is transformed to
`2*x-1`. Outputs use per-action training means and one global training standard
deviation for numerical scaling. They are linear, with no forced positivity or
monotonicity in x/K. Neither a permutation nor generator states/outputs are input
features. Each MDLM and sampler gets its own predictor.
Training uses float32; deployed CPU prediction uses float64 arithmetic over the
trained parameters so price ties remain stable when batch sizes change.

Source selection replicates `[0,1,2]` provide training labels; `[3,4]` provide
validation labels. Labels are averages of per-replicate D, not pooled histograms.
N=20000 is retained in every label/evaluation cell: finite-sample TV is biased,
so silently changing N would change the supervised target. The source `final`
phase is never opened by router fitting. Sources must have one sampler,
`standard` or `ideal_standard`, matching target/metric/K definitions and sample N.

The default `curve` loss is x-weighted MSE over all actions, divided by the global
training variance for stable optimization. `marginal` instead fits adjacent
differences `D(K_next)-D(K)` plus `0.1 * MSE(D(K_min))` to anchor the otherwise
unidentifiable per-x offset. Differences are not cost-normalized in this ablation.

AdamW, lr .003, weight decay .0001, at most 3000 full-batch updates, validation
every 100 updates, early stopping after 10 validation checks without improvement.
Each checkpoint is scored by the mean **validation policy D** over B={2,3,4,5,6,8}:
policies are constructed from predicted curves and evaluated using validation
labels. Validation labels never construct these policies. MSE is diagnostic.
Router seeds 301/302/303 are explicit and never selected by final quality.

`router.train_x_count=null` uses all source x. Counts 5/11/21 select evenly spaced
source points including endpoints. Both training and validation labels are limited
to those points: this is an ablation of measured conditions, not just input rows.
The midpoint test concerns router generalization; the base MDLM was trained on
continuous uniform x and these are not held-out conditions for MDLM training.

## Policies, calibration and inference

For each of the four nested action grids and each B, the learned/interpolation
predictors define a constrained allocation problem using only predicted errors
and the known unlabeled x population. A small LP gives its dual price lambda.
Inference uses `argmin_K [predicted_D(x,K) + lambda*K]` before diffusion begins.
The same predictor supports every B and every subset of available K.

At price ties, a calibrated common probability mixes the cheapest and most
expensive tied actions. This reproduces the LP optimum at exactly the requested
expected cost on that population. Saved policies include lambda, tie probability,
tolerance and K. Exact-budget equality follows existing experiments; it can
require negative lambda at high B where forced compute would not improve the
predicted objective. This is distinct from an inequality-budget cap optimum.

Main evaluation assumes the unlabeled deployment population is known: original
grid and midpoint grid are calibrated and reported **separately**, each at matched
expected B. No new x quality labels enter router calibration. This is not a claim
that calibration on a finite independent draw guarantees exact B on any other
population. For arbitrary continuous deployment inputs, the saved price rule is
well defined, but distribution shift can change its mean cost.

Inspect decisions for arbitrary x (`--grid` defaults to the full action set).
Saved frontier points reuse frozen prices; any other feasible B is calibrated
from the saved predictor and unlabeled population x, without new quality labels:

```sh
python -m adaptive_mdlm route --source-run outputs/router/learned/p11_t101 \
  --x 0.1 0.5 0.95 --budget 6 --router-seed 301 \
  --population grid --output outputs/router_decisions
```

Use `--router-method interpolation` for the table-interpolation baseline;
`--population unseen` uses calibration on the midpoint distribution. `route`
writes probabilities/expected K without running diffusion. To actually generate:

```sh
python -m adaptive_mdlm sample-routed --source-run outputs/router/learned/p11_t101 \
  --x 0.1 0.5 0.95 --budget 6 --router-seed 301 --count 256 \
  --sampling-seed 15001 --device cuda --output outputs/router_samples
```

This chooses K separately for each sequence, groups equal K for generation and
preserves sequence order. Independent named RNG streams handle action selection
and diffusion. It saves tokens, x, actual budgets, probabilities, seeds, model and
router identities, timings and **mixture-distribution** metrics. Those mixture
metrics differ from the study's expected action-conditional D. Realized finite
batch mean K can deviate from B, and these three selected x need not have the same
distribution as calibration. `--count` is sequences per x. Use a fresh output.

The Python API is `router.sample_routed(...)`; `PricePolicy` and
`CurveRouter.predict(...)` can be loaded once and reused. The predictor-only
overhead benchmark reports warmed CPU batches separately. Demo timing includes
predictor loading/forward and denoising, plus total routing-through-token-transfer
time (excluding MDLM loading, export and metrics); neither establishes a
wall-clock speedup.

## Independent evaluation and baselines

Generation evaluates every available K on all evaluation x with fresh seed 13001.
New `selection` samples are used **only** to construct oracle, monotone oracle
and independent baselines. New `final` samples score every frozen policy. Router
and interpolation never consume new selection labels. They use training labels
plus unlabeled x, making oracle a privileged reference rather than an equally
informed learned method. Independent is also constructed from new selection
scores, preserving the strongest existing baseline definition.

Methods:

- Fixed K operating points.
- Independent: one optimized q(K) for every x.
- Oracle and monotone oracle: measured new selection D(x,K).
- Interpolation: linear interpolation of source training D curves, then budget
  allocation from predictions. No extrapolation outside training x endpoints.
- MLP router: learned D curves, same budget allocation procedure.

Reported D is `E_x sum_K pi(K|x) D_K(x)`, estimated on shared independent final
tables. It can be reconstructed without rerunning every stochastic policy: this
is exactly the expected action-conditional objective. No D of the mixed output
distribution is substituted. Raw samples/histograms remain in frozen evaluation
views for reconstruction and other diagnostics.

Report error reduction at fixed B, and recovered oracle gap:

`(D_independent - D_router)/(D_independent - D_oracle)`.

The latter is undefined for a denominator <=1e-8 and is not clipped to [0,1].
Higher-order window TV, marginal TVs, lagged pair TVs/hits, actual expected costs,
curve MSE and adjacent-difference MSE are retained. Predictor-only CPU timing and
parameter count are logged. Minimum-compute plots invert measured mean frontiers,
linearly interpolate neighboring policies and never extrapolate unreachable D.
Compute gain is `1-B_method(D)/B_independent(D)`; it is not measured latency gain.

Reports average router seeds within each frozen MDLM before averaging models.
Seed intervals resample permutation clusters and MDLM seeds, excluding uncertainty
from router seeds, source labels and final sampling. Within-model router-seed
variation and final replicate vectors are retained separately. Reported gaps are
ratios of means; router seeds do not multiply the number of independent MDLMs.

## Predeclared ablations without regenerating evaluation

Once the main run is complete, reuse its evaluation tables read-only. Both the
source model and evaluation definitions are checked before reuse. This is useful
for planned comparisons, not for choosing a winner by repeatedly tuning on final.

Marginal-loss comparison:

```sh
python -m adaptive_mdlm run-router-study --config configs/router.yaml \
  --source-root outputs/dense16 --output outputs/router_marginal \
  --set router.loss=marginal --evaluation-root outputs/router
```

Training-condition ablation (run counts 5,11; the main run already uses 21):

```sh
python -m adaptive_mdlm run-router-study --config configs/router.yaml \
  --source-root outputs/dense16 --output outputs/router_x5 \
  --set router.train_x_count=5 --evaluation-root outputs/router
```

The exact backend tests `ideal_standard` using the three existing exact sources,
without MDLM weights or training:

```sh
python -m adaptive_mdlm run-router-study --config configs/router.yaml \
  --source-root outputs/dense16 --output outputs/router_ideal \
  --set 'budget_study.backends=[exact]' --backend exact
```

All four K-grid comparisons reuse one trained predictor and one generated table.
Architecture, replicate splits, router seeds, train-x count, loss, optimization,
validation budgets and midpoint testing are configurable under `router`.
MDLM/permutation seeds, backends and action grids use `budget_study`; generation
N/R, fresh seed, B values and frontier resolution use `evaluation`. The x support
is inherited from source runs and optionally augmented with midpoints, not the
top-level evaluation x grid. Sampling N and metric/K definitions must match source.

## Outputs and CPU validation

- `config.yaml`, environments and immutable per-run source provenance.
- `{learned,exact}/p*/selection_table.npz`: source selection metrics and split labels.
- `routers/r*/{best.pt,last.pt,complete.json,history.json,overhead.json}` under each run.
- Per-run `frozen_evaluation/`: frozen checkpoint view, configs, raw NPZ and completion.
- Per-run `router_results.json`: frozen policies, deployable prices, predictions,
  final per-x/per-K D replicates, diagnostics and identity hashes.
- Root `router_summary.json`, `README.md`: comparisons and seed intervals.
- `{sampler}_{grid,unseen}_{frontier,error_gain,compute_for_quality,compute_gain,allocation,quality_x,diagnostics}.png`.

```sh
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m pytest -q
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m adaptive_mdlm run-router-study --config configs/router_smoke.yaml --source-root outputs/dense16_smoke --output outputs/router_smoke
```

The smoke expects the earlier `dense16_smoke` fixture. It evaluates both backends
on CPU with tiny models/N, proving software behavior only. Tests also construct
their own isolated source models. No new package dependencies are introduced.
