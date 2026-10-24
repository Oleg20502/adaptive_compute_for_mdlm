# Text Experiments: From Toy MDLMs to Real Diffusion Language Models

**Role:** implementation and evaluation roadmap for the next stages of the adaptive-compute project.  
**Read first:** [`research.md`](research.md) for the scientific formulation and [`toy_experiment.md`](toy_experiment.md) for the established toy infrastructure.  
**Status:** research plan, not a claim that any real-text experiment has already succeeded.  
**Scope:** prompt-level selection of the inference step budget for a frozen, multi-budget DLM. No new DLM training is planned initially.

This document intentionally does **not** recap the toy results or repeat the full research motivation and theory. Reuse existing evaluation, oracle-allocation, router and plotting infrastructure where applicable, but do not assume that toy-specific assumptions carry over to text.

## Conventions: fixed decisions vs unresolved choices

- **Agreed:** the primary problem is choosing a step count **before** sampling, from the input alone, under an **expected compute** constraint. This is not a per-request hard cap.
- **Agreed:** first evaluate *oracle headroom* on a real conditional diffusion language model; only then train a router. Keep the DLM frozen.
- **Agreed:** use a few-step-capable model with released code/checkpoints to minimize reproduction work. **IDLM** is the initial candidate, not a restriction on the general research claim.
- **Agreed:** use exact, verifiable task correctness for the initial text evaluations, not an LLM-as-a-judge score.
- **Open:** exact checkpoints, step grids, number of stochastic samples, train/validation/test sizes, hardware budget and the larger second backend. These must be documented after a pilot, not silently invented.
- **Suggested:** start with the released conditional **IDLM-MDLM TinyGSM** checkpoint; consider IDLM-Duo as a within-family replication.

## Phase 0 — Real-DLM oracle experiment (primary immediate task)

### 0.1. Implementation feasibility and reproduction gate

Inspect these sources before integrating anything:

- IDLM repository: <https://github.com/David-cripto/IDLM>
- Conditional IDLM-MDLM checkpoint: <https://huggingface.co/kekchpek/idlm-mdlm-tynigsm>
- IDLM paper: <https://proceedings.mlr.press/v306/li26az.html>
- S-FLM repository and TinyGSM/GSM8K evaluation: <https://github.com/jdeschena/s-flm>

**Important implementation detail:** the current IDLM README directs users to **S-FLM's evaluation code** for its conditional TinyGSM checkpoints. Do not assume that the unconditional `mode=sample_eval` command in IDLM is the required conditional evaluator. The training distribution is TinyGSM; the published conditional reasoning evaluation is on **GSM8K test**. Confirm all interfaces against the checked-out code and record repository commit hashes.

Initial implementation tasks:

1. Check GPU/software requirements, model/checkpoint loading, tokenizer, generation length, prompt clamping and masking. Confirm that the conditional checkpoint can actually be evaluated end-to-end with the official scorer.
2. Identify the sampler argument that changes the **number of model evaluations**. Audit the schedule, special final cleanup/noise-removal pass and any hidden extra forward passes. `sampling.steps=K` is not automatically identical to measured NFE.
3. Verify that **the same checkpoint** works at several values of `K`. Do not compare independently trained models and interpret the result as a pure allocation effect.
4. Run a small deterministic smoke test across two or more budgets. Check that generated completions belong to the *solution region*, the input question remains fixed, and the scorer produces a valid correctness flag.
5. Reproduce a published accuracy-vs-step trend before making any changes to sampling logic. The IDLM-MDLM TinyGSM model card reports evaluation points at `K = 32, 64, 128`; treat these as *reference operating points*, not guaranteed final choices or acceptance thresholds. Investigate any substantial discrepancy (prompt formatting, tokenizer, scorer, EMA weights, sampler configuration, seed, sampling lengths).
6. Write down the exact configuration and sample output schema. Prefer a narrow adapter around upstream code over a fork/reimplementation of the DLM.

**Deliverable:** a reproducible conditional-generation evaluator with records `(example_id, checkpoint, sampler_config, K, seed, output, parsed_answer, is_correct, measured_nfe, elapsed_time, metadata)`.

**Stop condition:** if the available checkpoint and evaluation pathway cannot be reproduced reliably, document the blocker and evaluate another released multi-budget DLM instead. Do not train a new diffusion model to solve a tooling problem without a separate decision.

### 0.2. Evaluation data and non-leakage protocol

Define input `x` as the **problem statement/prompt available at deployment**, not the gold solution. For an example `(x, y)`, `y` is the reference answer used by the evaluator, never an input to the router.

Separate datasets/purposes:

| Partition | Purpose | May use correctness labels? |
| --- | --- | --- |
| Router-training pool | Later supervised utility-curve targets | Yes, offline labels only |
| Development/analysis split | Step-grid pilot, diagnostics and exploratory oracle analysis | Yes, explicitly diagnostic |
| Calibration split | Select global compute price `\lambda` and any hyperparameters | Yes for model selection; no access during held-out testing |
| Final held-out test | Once-only reporting of frozen allocations and quality | Only for final scoring; no tuning or router training |

**Do not use GSM8K test questions/answers to train the router or choose its architecture.** In particular, do not use per-test-example ground truth to choose deployment budgets. If synthetic TinyGSM data are used for router training and GSM8K test for evaluation, measure and discuss the distribution shift. Whether an additional distinct GSM8K-train split is needed is **open**; check provenance/overlap before using it.

For the offline oracle diagnostic, gold labels are permitted *only* to estimate the potential benefit of ideal allocation. This is not a deployable policy. Always label such curves explicitly as oracle diagnostics.

### 0.3. Multi-budget sampling data

Let `\mathcal K=\{K_1,\ldots,K_M\}` be the available step counts. For each held-out analysis problem `x_i` and budget `K`, generate `S` stochastic completions using the **same frozen checkpoint and the same output/scoring protocol**.

Define

$$
\hat u_K(x_i) = \frac{1}{S}\sum_{s=1}^{S}\mathbf 1\big[\hat y_{i,K,s}=y_i\big],
$$

which estimates

$$
u_K(x)=\mathbb E\big[R(\hat y_K,y)\mid x\big], \qquad R=\mathbf 1[\hat y=y].
$$

For the loss convention used in some earlier toy code, `R_K(x)=1-u_K(x)`; **do not confuse utility and loss signs**. The learned-router policy later maximizes utility minus compute price; a loss predictor equivalently minimizes predicted loss plus compute price.

Practical rules:

- Store every completion, not only aggregated accuracy. Include `K`, `seed`, checkpoint hash/config, prompt length, generation length, parsing failures and actual model-forward count.
- Control stochasticity: use repeatable seeds. If comparing two budgets with a common random seed, note that trajectories still may not be directly comparable because the sampling schedules differ.
- Choose `\mathcal K` only after a pilot shows that the checkpoint yields nontrivial and nonidentical quality across budgets. `\{32,64,128\}` is a documented *candidate starting grid* for IDLM-MDLM TinyGSM, not a mandated universal grid; test neighboring values if justified.
- More than one stochastic draw per `(x,K)` is highly desirable: with single Bernoulli outcomes, a hindsight oracle can exploit sampling luck rather than predictable input-level compute value.
- Preserve the exact scorer from the original benchmark when feasible. Generated programs/text must be treated as untrusted input: any execution-based scoring must run under the benchmark's controlled/sandboxed evaluation mechanism, not arbitrary unrestricted local execution.

**Deliverable:** a queryable sample table and utility estimates with per-budget and per-example uncertainty information.

### 0.4. Cost model and matched-budget baselines

**Primary initial cost:** number of DLM forward evaluations, `c(K)` measured from the actual sampling path. Report the nominal number of steps separately. If `c(K)\approx K`, this simplification may be used for oracle plots after checking it.

**Secondary cost:** wall-clock latency, token lengths and, if practical, estimated FLOPs. NFE and latency can rank policies differently because batching and sequence length matter. In Phase 1, count router overhead as well.

For each target average budget `B`, compare:

1. **Fixed-step baselines:** run a constant `K` on all examples for every available `K`.
2. **Input-independent randomized allocation:** choose `K` independently of the input, optimizing the *average* quality subject to the same expected cost. This may mix non-adjacent step counts; do not assume that interpolation between neighboring `K` is the strongest nonadaptive baseline.
3. **Oracle prompt-level allocation:** with known conditional utilities `u_K(x_i)`, choose

$$
K^*(x_i;\lambda)\in\arg\max_{K\in\mathcal K}\big[u_K(x_i)-\lambda c(K)\big],
$$

with `\lambda` (and, if needed, tie/boundary randomization) chosen to match the target mean budget.

The oracle is an **expected-utility oracle**: it chooses a *single budget per input* before sampling; it is not permitted to inspect a generated answer and then retroactively choose the best `K`. A per-realization hindsight oracle is possible as an illustrative upper reference but is **not** an acceptable headline comparison.

**Crucial finite-sample bias control:** choosing `K` from the same noisy sampled outcomes on which quality is reported gives an optimistically biased oracle gap. Whenever possible, split independent rollouts into `S_est` (estimate `\hat u_K(x_i)` and select `K`) and `S_eval` (evaluate the selected policy). Report both noisy estimates and independently evaluated results, with uncertainty. For small `S`, describe the result as a *finite-sample oracle approximation*, not a certified true upper bound.

If access to some `(x,K)` trajectories is expensive, select a representative diagnostic subset *before* seeing per-budget correctness and use it consistently across budgets.

### 0.5. Figures and decision gate

Minimum plots/tables:

- Accuracy versus actual mean NFE for every fixed `K`.
- Best input-independent quality–compute frontier, compared with the independently evaluated oracle frontier.
- Distribution of per-example changes in estimated correctness/utility when increasing `K` (e.g. `u_{64}(x)-u_{32}(x)`); indicate estimation noise.
- Estimated per-input oracle budget assignments versus prompt properties (length and any cheaply measured difficulty proxies): **exploratory**, not proof of causality.
- Confidence intervals from resampling **questions** (rather than treating all stochastic rollouts as independent new questions); use replicate seeds where affordable.
- Reproduction reference numbers/configuration and a clear accounting of any deviation.

**Phase-0 go/no-go questions:**

1. Can the conditional DLM and its scorer be reproduced without significant new model training?
2. Is there a nontrivial, statistically stable *expected-utility* allocation gap over the strongest input-independent baseline at comparable average compute?
3. Is the gain robust across reasonable budget ranges, random seeds and the oracle estimation protocol, rather than concentrated in a handful of noisy examples?
4. Is that gap large enough, relative to sampling and router overhead, to motivate training a predictor?

No numerical success threshold has been agreed. Report uncertainty and make a go/no-go recommendation based on the observed results; do not fabricate a minimum percentage gain.

## Phase 1 — Learned prompt-level compute router

**Start only if Phase 0 shows usable oracle headroom.** The student DLM remains frozen.

### 1.1. Target and policy

Train a lightweight model from the prompt alone:

$$
g_\psi(x)\longrightarrow \big(\hat u_{K_1}(x),\ldots,\hat u_{K_M}(x)\big).
$$

Select the budget using

$$
\hat K(x;\lambda)=\arg\max_{K\in\mathcal K}\big[\hat u_K(x)-\lambda c(K)\big].
$$

The **same** router should be usable at multiple target average budgets by calibrating `\lambda` on a separate calibration split. For discrete budgets, exact cost matching may require a randomized tie/boundary policy; report the actual achieved mean cost, not just the requested `B`.

The *scientific target* is predicting **which inputs benefit from additional steps**, not generic difficulty. A problem can be hard but fail to improve with more denoising.

### 1.2. Minimal training strategy and baselines

Reuse any model-agnostic pieces of the toy router, but replace its analytic distribution-distance labels with stochastic correctness-utility estimates. Compare at least:

- **Constant/random allocation** (from Phase 0).
- **Cheap input heuristics**, such as prompt length.
- **Generic difficulty estimator**, if one can be constructed without leaking gold answers.
- **Budget-specific direct oracle-action classifier**, trained separately for a chosen budget (a strong practical baseline).
- **One shared utility-curve predictor + dual-variable calibration** (main method).

Suggested first router: a small supervised head on frozen prompt embeddings, or another cheap prompt-only model. The encoder, loss (regression/BCE vs marginal-gain prediction), number of seeds, and target smoothing are **open**; choose using development data and report inference overhead. Do not assume more sophisticated models are better.

A predicted full utility curve can be compared against a model predicting only adjacent gains

$$
\Delta_{K\to K'}(x)=u_{K'}(x)-u_K(x).
$$

Do not impose monotonicity in `K` without checking the empirical curves; additional sampling steps can change correctness non-monotonically.

### 1.3. Training/evaluation hygiene

- Train on disjoint router-training prompts; tune on development; calibrate `\lambda` on calibration prompts; freeze all design choices before held-out evaluation.
- Gold answers may be used to produce **training targets** but must never be model features. The held-out test gold must not determine the routed `K`.
- Reuse independently sampled completions for offline policy evaluation where appropriate, or perform fresh routed runs; account for finite sampling variance and potential reuse bias.
- Compare across a *range* of `B`, not just one selected operating point. Measure the share of oracle improvement recovered:

$$
\frac{A_{\mathrm{router}}(B)-A_{\mathrm{independent}}(B)}{A_{\mathrm{oracle}}(B)-A_{\mathrm{independent}}(B)},
$$

only where the denominator is reliably positive; display uncertainty.
- Report model cost of the router and test whether quality/compute conclusions survive using end-to-end latency/FLOPs.

**Phase-1 result:** a held-out quality-versus-average-compute frontier, a calibration/overhead analysis, and a clear comparison with matched independent and oracle policies. Near-oracle toy performance is not assumed to transfer.

## Phase 2 — Scaling and generalization (conditional on Phase 1)

TinyGSM-trained IDLM is a controlled first backend, **not** automatically sufficient evidence for a general reasoning-DLM claim. Expand only after Phase 0/1 justify the cost.

Candidate follow-ups (not selected yet):

1. Test another conditional IDLM backend/checkpoint (for instance IDLM-Duo TinyGSM) to distinguish routing effects from a particular denoising family.
2. Select a stronger open DLM with working conditional sampling and measurable multi-budget quality; evaluate GSM8K, MATH500 and possibly code tasks when the backend supports them. Check *current* availability of official checkpoints and benchmark evaluators before committing.
3. Test budget generalization (one router across several `B`), difficulty shift and transfer across datasets or models **as distinct ablations**. Do not assume a single router transfers between different model families.
4. Examine whether allocation is complementary to existing acceleration/distillation techniques, rather than claiming to have invented adaptive DLM inference. Relevant comparison points include IDLM, T3D, Prophet, CD4LM, and earlier constrained compute allocation for autoregressive reasoning (see `research.md`).

If larger models exhibit little heterogeneity, document the negative result rather than introducing state-aware stopping or retraining a DLM automatically to manufacture a gain.

## Experimental methodology, risks, and reporting standards

**Main confounders to actively check**

- **Noisy oracle:** selecting a winning `K` from a single correct/incorrect sample per problem greatly exaggerates headroom.
- **Model quality floor:** the IDLM TinyGSM checkpoint may have low absolute accuracy; differences can be hard to estimate and a large oracle gap does not guarantee a good learnable router.
- **Dataset mismatch:** synthetic TinyGSM router training versus held-out GSM8K questions may create a distribution shift.
- **Non-monotone quality:** no assumption that a larger `K` is always better for every input or in expectation.
- **Hidden compute:** different numbers of model forwards, padding, conditional prompt lengths, scorer overhead, and router inference can distort nominal `K` comparisons.
- **Parser/scorer failures:** distinguish invalid output, unparseable solution and correct/incorrect numeric answer. Never change evaluation rules midway.
- **Backend-specific effects:** changing predictor/sampler/noise schedule together with `K` invalidates a controlled allocation study; keep other generation settings fixed unless explicitly ablated.
- **Oracle vs deployable policy:** evaluation-only access to gold labels is not evidence that the router can predict those oracle decisions.

**Reproducibility deliverables**

- Environment and upstream repository commit hashes, checkpoint references/hashes, tokenizer and sampler/scorer configurations.
- Exact dataset provenance, prompt/template and split definition; no test leakage.
- Per-example, per-budget stochastic outputs/correctness with measured NFE and seeds.
- Scripts/configs to reconstruct fixed, randomized, oracle and learned-router frontiers.
- Error bars/confidence intervals and a concise written conclusion for every phase, including negative results.

### Milestone sequence for the agent

1. **P0-M1:** audit the released IDLM/S-FLM conditional evaluation path; produce a reproducible smoke test and a reproducibility report.
2. **P0-M2:** reproduce several IDLM-MDLM TinyGSM/GSM8K quality-vs-step points with verified NFE accounting.
3. **P0-M3:** collect multi-budget stochastic outputs on a predetermined analysis split and implement unbiased/less-biased oracle evaluation through independent rollouts.
4. **P0-M4:** compare strong nonadaptive allocations with the oracle; produce plots, uncertainty estimates, and a documented go/no-go decision.
5. **P1:** only after approval, build and evaluate a lightweight prompt-only router across several average budgets.
6. **P2:** only after approval and empirical justification, scale to another DLM/checkpoint/benchmark.

**Do not silently expand scope.** Online stopping based on intermediate diffusion states, within-trajectory adaptive schedules, shared-batch scheduling, jointly training the DLM and router, or designing a new distillation objective are *separate future research extensions*, not the current execution plan.
