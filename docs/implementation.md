# Phase-0 implementation decisions

The research definitions in research.md and toy_experiment.md are authoritative.
All numerical configuration defaults here are proposed implementation choices for
the documents' **Open** items, not new agreed scientific decisions. No router is
trained by Phase-0 commands. Both board and chain are supported from the first implementation.

## MDLM provenance and adaptations

Reference: https://github.com/kuleshov-group/mdlm/tree/c112c526d193436838c98d81455ee51f90309470
(Apache-2.0), especially `_subs_parameterization`, `_forward_pass_diffusion`,
`_ddpm_update` in diffusion.py and `LogLinearNoise` in noise_schedule.py.
The toy implementation independently expresses these mathematical formulas and
does not import the upstream Lightning/tokenizer/language-model infrastructure.

Use continuous-time SUBS, loglinear noise
`sigma(t) = -log(1-(1-eps)*t)`, mask probability `1-exp(-sigma(t))`, and weight
`sigma'(t)/expm1(sigma(t))`. Predict clean tokens only and carry visible tokens
through with probability one. The loss is averaged over all positions, including
zero contributions from visible tokens, **not** normalized by mask count.
Training time is uniform on `[time_eps,1)` (the numerical lower cutoff is logged).
Both scalar x and sigma condition the bidirectional Transformer; positions identify
distinct fixed edge permutations. AdamW betas are PyTorch defaults `(0.9,0.999)`.

**Explicit endpoint adaptation:** the uncached ancestral sampler uses K uniform
transitions from t=1 to t=0. A masked token is revealed with probability
`(m(t)-m(s))/m(t)` and sampled categorically from its clean prediction. The final
transition reveals every remaining MASK, with no additional denoiser call or
argmax cleanup. Upstream's positive sampling endpoint and optional separate final
denoising pass are not used. The all-MASK initialization approximates the
loglinear endpoint, whose forward mask probability is `1-noise_eps`, as in the
reference prior. These endpoint conventions are fixed across all K and logged.

Controlled sampling is a separate scheduler, with the same model and time grid.
Board reveals I then J; chain reveals midpoints of unsampled intervals by tree
level (left midpoint for even interval length). The final pass reveals all remaining
tokens. For K exceeding tree depth some passes are empty; they still call the
denoiser and are charged. This saturation is observable, not assumed improvement.
No remasking, token revision, confidence-dependent order or caching is used.

## Evaluation and allocation

Each setup/configuration trains its own checkpoint. Validation is a fixed independent
set of x/y/time/mask draws and selects the minimum denoising-loss checkpoint only.
Samples are online iid draws; separation refers to RNG streams, not disjoint support.
Named RNG seeds derive from SHA256, including phase, sampler, replicate, x index,
K and training step. CUDA and CPU do not promise bit-identical samples to each other.
Batch size is part of the immutable run config. Training restarts at the last saved
validation boundary with optimizer state; steps after it are deterministically replayed.

Board D is full-grid TV. Chain D is a weighted average of mean per-position pair-TV
over predeclared lags; raw per-lag counts and all coordinate marginals are retained.
Higher-order diagnostic is mean/max contiguous window TV against exact Markov
window PMFs (default width three). It is not full-chain TV. Target log-probability
is available for diagnostics but not used as the primary metric.

Policy selection uses the mean of selection replicate scores only. Final selection
and evaluation have independent generated samples. The finite deployment population
is the configured x grid with configured positive weights, by default uniform.
Fresh continuous x values are a separate conditioning diagnostic, not inputs to
the grid oracle. Both target-sample-vs-exact and target-sample-vs-target-sample noise
floors use the same sample count as the generated samples; no bias subtraction.

Matched-cost frontiers use LPs with **equality** in expected NFE, including random
budget mixtures independent of x. This allows exact comparison even with
nonmonotonic D. The original **<= B** oracle is additionally saved as
`budget_cap_oracle`; its attained cost may be smaller than B. The two conventions
are labeled separately. Lagrangian policies use lambda>=0 and lower K on ties.
The monotone baseline uses ordered CDF constraints; its fractional policy is a
mixture of monotone step functions via common-uniform coupling. All baselines are
selected on selection data and frozen. Per-run intervals bootstrap final sampling
replicates conditional on these policies; suite intervals resample permutation
clusters and then training seeds. They are different sources of uncertainty.
Identity ablations have only one permutation configuration and two training seeds;
duplicate identity mapping seeds are not counted as independent repetitions.

The primary stochastic policy objective is expected **conditional** D. TV of the
mixture of budget-dependent output PMFs is computed separately from normalized
histograms and never substituted for that objective. Latency is synchronized CUDA
wall time for denoising/sampling including trajectory recording, excluding histogram
evaluation and I/O. NFE is the primary compute measure; empty calls remain charged.

## Scientific interpretation

No threshold for acceptable fit or effect size has been invented. Inspect the
maximum-budget model, target sampling floors, validation loss, marginals, per-lag
pair-TV and higher-order diagnostics before drawing conclusions about headroom.
The tiny CPU smoke configs verify software only. Positive or negative Phase-0
conclusions require the server series and seed/capacity/schedule ablations.

## Second-stage follow-ups

See followup_experiments.md for the proposed follow-up protocol. New `checkpoint_steps`
archives fixed training-age models. Explicit initialization creates new continuation
runs from completed source last.pt with optimizer state; immutable source configs
are never edited. Frozen checkpoint views record source hashes and cannot be trained.
The inherited validation best is retained, so best_final is chosen over the full
training history rather than just the continuation interval.

Exact arbitrary-mask conditionals use normalized forward-backward messages with
uniform-plus-permutation transitions in O(batch*L*n), in float64. `ideal_standard`
and `ideal_controlled` are diagnostic reference backends; their call counts are
not neural NFE or matched FLOPs. Every raw cell records cost_unit, neural_nfe and
exact_conditioning_calls. Fully visible impossible board states are carried through
without invoking undefined target conditionals; genuine masked states with zero
target probability fail explicitly. Higher-order and primary metric definitions
are unchanged.

## Dense-grid study

`budget_study.py` reuses one evaluation table across ordered nested K grids, with
fresh seed 9001 and frozen source checkpoints. The ordinary training/sampling
code is unchanged. Active study validation is separate from general config
validation so older board/chain configs remain valid. Source architecture and
training metadata are inherited rather than silently applying template weights.
Each grid refits oracle, independent and monotone allocation on selection errors;
final errors never affect policies. Comparisons use exact matched B on the common
feasible domain and separately save <=B oracle diagnostics. Histograms provide
vectorized mixture-distribution D as a separate diagnostic. JSON reports retain
target sampling floors, auxiliary window/marginal/hit metrics and paired changes
in both oracle and baseline errors, not only changes in relative gain.

## Subsequent learned-router stage

`router.py` provides a small curve predictor, deployable dual-price policies and
ex-ante routed sampling. `router_study.py` fits predictors using only disjoint
source selection train/validation replicates and evaluates on fresh frozen-model
tables. Original/midpoint x populations are calibrated separately using no quality
labels. A shared price-tie randomization attains exact expected cost; arbitrary
deployment distributions are not promised the same mean budget. Oracle and
independent references use new construction samples, never final samples.
Architecture/loss choices, data splits, early stopping, sample-N constraints,
baseline definitions, uncertainty and CLI are documented in
[router_experiments.md](router_experiments.md). This stage changes neither the
Phase-0 mathematical targets nor the base MDLM weights/sampling algorithms.
