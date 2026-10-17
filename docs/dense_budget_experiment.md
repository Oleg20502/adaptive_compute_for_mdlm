# Standard sampler: dense K=1,...,16 study

This experiment tests whether the *relative* oracle gap grows when increasing
K_max and adding intermediate operating points. No training or checkpoint
selection is performed. The default sources are the six validation-selected
60k-horizon checkpoints in `outputs/followup/convergence/best_final/p*_t*`.
The primary metric and target distribution remain those of the chain protocol.

## Server launch

Update the project code and use the existing `ammarchenko_looplm` conda environment.
No new dependencies or package upgrades are needed. For an editable installation,
no reinstall is needed; alternatively prefix commands with `PYTHONPATH=src`.

From `/home/jovyan/ovkashurin/adaptive_compute_for_mdlm`:

```sh
python -m adaptive_mdlm run-budget-study --config configs/dense16.yaml \
  --source-root outputs/followup --output outputs/dense16
```

This sequentially evaluates six frozen neural checkpoints using `standard` and
three exact-target references using `ideal_standard`, one per permutation seed.
Exact budgets count conditioning rounds, not matched neural NFE or FLOPs.
Existing source runs are read-only; frozen evaluation views use a new directory.

Run the backends separately if desired (same config and output):

```sh
python -m adaptive_mdlm run-budget-study --config configs/dense16.yaml \
  --source-root outputs/followup --output outputs/dense16 --backend learned
python -m adaptive_mdlm run-budget-study --config configs/dense16.yaml \
  --output outputs/dense16 --backend exact
```

Repeat the same command after interruption. Completed evaluation cells are reused.
All source configs/checkpoints are checked before neural generation starts.

## Predeclared comparisons

Every K from 1 through 16 is evaluated once per `(x,replicate,phase,backend)`.
All nested-grid comparisons reuse that same table:

| Grid | Available K | Purpose |
|---|---|---|
| sparse8 | 1,2,4,5,8 | Reevaluate previous operating-point set |
| sparse16 | 1,2,4,5,8,16 | Increase maximum K only |
| dense8_plus16 | 1,2,3,4,5,6,7,8,16 | Fill the lower range |
| dense16 | 1,2,...,16 | Fill the entire range |

Comparisons are adjacent grids and sparse8 vs dense16. For every grid, independently
reoptimize oracle, independent and monotone policies on **selection** scores.
Use **final** scores only to evaluate frozen policies. Report matched *exact mean*
compute B; a grid is never extrapolated beyond its minimum/maximum K. Thus sparse8
is compared only at B<=8. Supplementary <=B oracle results are saved separately
with their attained costs, not substituted for the matched-cost comparison.

Core B values are 2,3,4,5,6,8; extended grids also report 10,12,14,16. A 31-point
continuous frontier includes these explicit points. All grids share the same
B coordinates and, for overlapping K, exactly the same generated samples.

Selection/final generation uses a fresh evaluation seed **9001**, distinct from
both prior series. Defaults retain 21 equally weighted x values, 20000 samples
per cell, five sampling replicates, pair-TV lags [1,2,4] with equal weights, and
three-token window diagnostics. Fresh continuous-x generation and denoising
probes are skipped: this study changes only sampling budget options, not training.

This is a full evaluation: 67.2 million generated sequences per neural checkpoint
and 571.2 million sequence-level NFE per checkpoint with default settings.
Root settings are proposed implementation defaults and can be changed before
launch. Changing a scientific config requires a new output directory.

## Measures of improvement

For each grid and B, primary reported relative gain is:

`G = 1 - mean(D_oracle) / mean(D_independent)`.

It is a reduction in the expected conditional pair-TV proxy, not accuracy gain,
full-joint fidelity, or TV of the mixture. `mixture_D` is calculated separately
from normalized pair histograms for each stochastic policy.

For old to new grids report:

- `delta_oracle = D_oracle_old - D_oracle_new`;
- `delta_independent = D_independent_old - D_independent_new`;
- `delta_relative_gain_pp = 100 * (G_new - G_old)` in **percentage points**.

Both policies can benefit, and G need not increase. No monotonic smoothing of D(K)
or clipping of negative held-out gains is performed. If the baseline error is
zero, relative gain is undefined and saved as null, not infinity.

Per-run intervals use paired bootstrap indices over final sampling replicates,
holding selection policies fixed. Root intervals resample permutation clusters
then paired model seeds. Grid-change intervals pair the *same model* across
grids. Root intervals do not separately resample within-model selection/sampling
uncertainty. Reported percentages are ratios of mean errors, not means of ratios.
Target-vs-exact and target-vs-target sampling floors are retained without subtraction.

## Outputs and analysis

- `learned/p*_t*`: frozen checkpoint copies, configs/provenance and raw NPZ cells;
- `exact/p*`: exact-reference cells, no learned checkpoints;
- per-run `budget_study.json`: fixed-K metrics, per-x/per-K final D replicates,
  policies, costs, auxiliary metrics, mixture scores and paired-grid comparisons;
- root `summary.json`: mean oracle/independent/monotone frontiers, relative gaps,
  seed intervals, and separate effects on the oracle and independent baseline;
- root `README.md`: tables at the predeclared B values;
- `standard_grids.png`, `ideal_standard_grids.png`: oracle/baseline/G frontiers;
- `*_conditional.png`: D(x,K) heatmaps and conditional D-versus-K curves.

Inspect the change at the same B, especially B=3,4,6,8, and verify whether K>8
improves high-x conditions preferentially. Report monotone policy quality as well:
a larger oracle gap still need not justify a more complex learned router.

The report can be rebuilt on this laptop from copied configs and
`budget_study.json` files, without raw samples, weights or GPU inference:

```sh
python -m adaptive_mdlm report-budget-study --output outputs/dense16
```

Controls are under `budget_study`: source variant, permutation/training seeds,
backends and ordered nested `grids`. To evaluate the larger architecture instead,
use a new output root and `--set budget_study.source_variant=ablations/capacity`.
Architecture and training metadata are inherited from each source checkpoint.
`evaluation` controls samples, replicates, B points and all measured K.

For a single seed pair, use a separate output directory:

```sh
python -m adaptive_mdlm run-budget-study --config configs/dense16.yaml \
  --source-root outputs/followup --output outputs/dense16_one --backend learned \
  --set 'budget_study.permutation_seeds=[11]' --set 'budget_study.training_seeds=[101]'
```

## Local CPU verification

```sh
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m pytest -q
conda run -n llm env PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib python -m adaptive_mdlm run-budget-study --config configs/dense16_smoke.yaml --source-root outputs/followup_smoke --output outputs/dense16_smoke
```

The second command expects the earlier follow-up smoke fixture to exist. Its
tiny samples/models check software only; they do not establish a scientific gain.
