# Adaptive Compute Allocation for Few-Step Diffusion Language Models

## Status legend

This document separates statements into three categories:

- **Agreed** — part of the current research direction and should be treated as the default specification.
- **Open** — deliberately unresolved; do not silently choose an answer when implementing experiments.
- **Suggested** — a reasonable next choice, but not yet a research decision.

---

## 1. Scope

**Agreed.** The project studies **instance-adaptive inference compute for diffusion language models (DLMs)**. The core setting is a pretrained or distilled DLM that can be run with several valid inference-step budgets

\[
K\in\mathcal K=\{K_1,\ldots,K_M\}.
\]

Instead of using the same number of denoising/refinement steps for every input, we want to allocate different budgets to different inputs while satisfying a constraint on **average inference compute**.

The main problem is therefore not to invent a new diffusion distillation method. It is to use a multi-budget DLM more efficiently.

**Agreed.** IDLM is a convenient future real-model testbed because it already provides few-step DLM operating points. The research question and theory are not specific to IDLM.

**Agreed.** The first implementation stage should be a toy experiment, not a large language model experiment.

---

## 2. Motivation

Few-step DLM methods address the question

\[
\text{How can a DLM remain useful when }K\text{ is small?}
\]

but typically use a globally fixed inference budget

\[
K(x)=K_0 \qquad \forall x.
\]

This is potentially inefficient if the value of additional denoising steps is heterogeneous across inputs.

Consider three inputs with two possible budgets, \(K_L<K_H\):

\[
u_{K_L}(x_1)=0.95,\qquad u_{K_H}(x_1)=0.97,
\]

\[
u_{K_L}(x_2)=0.40,\qquad u_{K_H}(x_2)=0.85,
\]

\[
u_{K_L}(x_3)=0.10,\qquad u_{K_H}(x_3)=0.12.
\]

The extra compute has little value for \(x_1\), large value for \(x_2\), and little value for \(x_3\), even though \(x_3\) may be the hardest problem in an absolute sense.

Therefore the quantity of interest is not generic difficulty. It is the **conditional value of additional compute**.

---

## 3. Final scientific hypothesis

### Primary hypothesis

**Agreed.** For a multi-budget diffusion language model, the marginal benefit of additional denoising computation varies substantially across inputs. Consequently, allocating different numbers of diffusion steps to different inputs can improve expected task quality under the same average inference-compute budget.

In compact form:

\[
\boxed{
\text{Distill/train once}
\; + \;
\text{allocate inference steps adaptively}
\; > \;
\text{use the same }K\text{ everywhere}
}
\]

under a matched average compute constraint.

### Stronger hypothesis

**Agreed as a research target, not an assumption.** A useful router should estimate the **utility-vs-compute curve** or marginal value of compute, rather than a scalar notion of input difficulty.

### What is *not* assumed

- More steps are not assumed to help every individual sample monotonically.
- Harder inputs are not assumed to deserve more compute.
- The optimal budget is not assumed to be monotone in any hand-designed difficulty variable.
- The first-stage method is not an online stopping policy; it chooses a budget from the input before diffusion starts.

---

## 4. Mathematical formulation

### 4.1 Inputs, outputs, and budgets

Let

\[
x\sim p(x)
\]

be an input or conditioning variable, and let \(y\) denote the desired output.

A fixed DLM can be run with several inference-step budgets

\[
\mathcal K=\{K_1,\ldots,K_M\}.
\]

Running the model with budget \(K_k\) defines an inference distribution

\[
\hat y_k\sim p_\theta^{(K_k)}(y\mid x).
\]

The underlying model parameters \(\theta\) are fixed during the basic adaptive-allocation experiment.

### 4.2 Task utility

Let

\[
R(\hat y,y)
\]

denote a task-specific reward or quality measure.

For example, for exact-answer reasoning,

\[
R(\hat y,y)=\mathbf 1[\hat y=y].
\]

Define the conditional utility of budget \(K_k\) as

\[
\boxed{
u_k(x)
=
\mathbb E\!\left[
R(\hat y_k,y)\mid x
\right]
}
\]

where the expectation includes sampling randomness and, when appropriate, randomness in the target conditional distribution.

For distribution-generation toy experiments it is natural to use a negative distributional error, e.g.

\[
u_k(x)=-D_k(x),
\]

where \(D_k(x)\) measures the discrepancy between the target conditional distribution and the distribution generated with \(K_k\) steps.

### 4.3 Compute cost

Let

\[
c_k=c(K_k)
\]

denote the inference cost of operating point \(K_k\).

For the first experiments,

\[
c_k=K_k
\]

is the natural NFE-based cost.

For larger models, FLOPs or measured latency may replace NFE.

### 4.4 Routing policy

A router chooses an inference budget from the input:

\[
\pi(k\mid x).
\]

A deterministic router is a special case

\[
K(x)\in\mathcal K.
\]

The constrained optimization problem is

\[
\boxed{
\max_\pi
\mathbb E_x
\left[
\sum_k \pi(k\mid x)u_k(x)
\right]
}
\]

subject to

\[
\boxed{
\mathbb E_x
\left[
\sum_k \pi(k\mid x)c_k
\right]
\le B
}
\]

where \(B\) is an average deployment budget.

Individual inputs may receive more than \(B\) compute as long as the population average respects the constraint.

### 4.5 Lagrangian form

For dual variable \(\lambda\ge 0\),

\[
\mathcal L(\pi,\lambda)
=
\mathbb E_x
\left[
\sum_k \pi(k\mid x)
\left(u_k(x)-\lambda c_k\right)
\right]
+\lambda B.
\]

For fixed \(\lambda\), the optimal deterministic action is

\[
\boxed{
K^*(x;\lambda)
\in
\arg\max_k
\left[
u_k(x)-\lambda c_k
\right].
}
\]

The dual variable \(\lambda\) can be interpreted as the price of computation.

### 4.6 Marginal value of compute

For two budgets \(K_k<K_{k'}\), define

\[
\boxed{
\Delta_{k\rightarrow k'}(x)
=
u_{k'}(x)-u_k(x).
}
\]

A cost-normalized version is

\[
\boxed{
\widetilde\Delta_{k\rightarrow k'}(x)
=
\frac{
u_{k'}(x)-u_k(x)
}{
c_{k'}-c_k
}.
}
\]

These quantities, rather than absolute difficulty, determine where additional compute is useful.

### 4.7 Two-budget special case

For \(K_L<K_H\), define

\[
\Delta(x)=u_H(x)-u_L(x).
\]

If only a fraction \(\rho\) of inputs may use \(K_H\), the oracle allocation gives the expensive budget to the inputs with the largest \(\Delta(x)\).

This provides the cleanest first test of adaptive allocation.

---

## 5. Intended learned router for the later full project

**Agreed direction; not part of the first toy Phase 0.** Rather than train a separate classifier for each deployment budget, estimate the entire conditional utility curve

\[
g_\psi(x)
=
\left(
\hat u_1(x),\ldots,\hat u_M(x)
\right).
\]

Then choose

\[
\boxed{
\hat K(x;\lambda)
=
\arg\max_k
\left[
\hat u_k(x)-\lambda c_k
\right].
}
\]

A single predictor can therefore support several average budgets by changing \(\lambda\).

**Open.** Whether predicting absolute utilities \(u_k(x)\) or marginal gains \(\Delta_{k\to k'}(x)\) is statistically preferable.

**Open.** Whether the router should use only the input \(x\), or later be extended to revise the budget after observing an intermediate diffusion state.

**Agreed.** Online/state-aware stopping is an optional extension, not the core first method.

---

## 6. Prior work and relation to this project

### MDLM

Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (NeurIPS 2024), introduced the MDLM framework used as the base model family for the toy experiment. MDLM uses masked discrete diffusion and a simplified training objective that is closely related to masked language modeling.

Relation: this project does not modify the basic MDLM training objective in Phase 0. It studies inference compute allocation on top of an MDLM that can be sampled with different step counts.

Reference: https://arxiv.org/abs/2406.07524

### IDLM

Li et al., *IDLM: Inverse-distilled Diffusion Language Models* (2026), distill many-step DLMs into few-step generators and report large reductions in inference steps.

Relation: IDLM answers how to construct strong few-step operating points. This project asks which operating point should be used for each input under a population-average compute budget. IDLM is therefore a natural later backend, not the research definition.

Reference: https://arxiv.org/abs/2602.19066

### T3D

Zhang et al., *T3D: Few-Step Diffusion Language Models via Trajectory Self-Distillation with Direct Discriminative Optimization* (2026), improve quality under tight fixed few-step budgets.

Relation: T3D is another possible multi-budget backend. The present project is complementary: it allocates step budgets rather than improving the distillation objective itself.

Reference: https://arxiv.org/abs/2602.12262

### Prophet

Li et al., *Diffusion Language Models Know the Answer Before Decoding* (2025), introduce Prophet, a training-free early-commit method based on intermediate decoding confidence.

Relation: Prophet makes an online continue/commit decision from the current decoding state. The core project here makes an ex-ante allocation decision from the input and explicitly optimizes an average compute constraint. The two approaches may later be combined.

Reference: https://arxiv.org/abs/2508.19982

### CD4LM

Liang et al., *CD4LM: Consistency Distillation and aDaptive Decoding for Diffusion Language Models* (2026), combine few-step consistency distillation with confidence-adaptive decoding.

Relation: adaptive DLM decoding already exists; therefore this project must not claim novelty from the generic idea of using different amounts of compute. The intended contribution is **input-level value-of-compute estimation and allocation under an explicit average budget**, preferably using a single multi-budget model.

Reference: https://arxiv.org/abs/2601.02236

### OPTD

Lu et al., *OPTD: On-Policy Transition Distillation with Consistency-Guided Adaptive Compression for Few-Step Diffusion Language Models* (2026), adaptively determine how far individual student transitions can compress a teacher trajectory during few-step distillation.

Relation: OPTD adapts transition compression inside the distillation procedure. This project treats the trained generator as fixed and allocates inference budgets across inputs at deployment.

Reference: https://arxiv.org/abs/2608.02942

### Adaptive test-time compute allocation for autoregressive reasoning

Zhai et al., *Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization* (2026), explicitly formulate maximize-quality-under-average-compute for autoregressive reasoning and solve it via Lagrangian relaxation and learned oracle-action prediction.

Relation: the constrained optimization and Lagrangian decomposition are not novel by themselves. The DLM-specific scientific questions are whether denoising-step value is heterogeneous, whether it is predictable, and whether a single few-step DLM can expose useful instance-dependent operating points.

Reference: https://arxiv.org/abs/2604.14853

---

## 7. Research questions

### RQ1 — Is there adaptive-compute headroom?

Do inputs have substantially different utility-vs-step curves

\[
u_x(K)?
\]

Equivalently, is there meaningful variance in marginal gains

\[
\Delta_{k\rightarrow k'}(x)?
\]

### RQ2 — Does oracle allocation beat uniform allocation?

At matched average compute \(B\), is

\[
U_{\mathrm{oracle}}(B)
>
U_{\mathrm{uniform}}(B)
\]

by more than experimental noise?

This is the first go/no-go question.

### RQ3 — What determines the value of additional diffusion steps?

Is compute value correlated with interpretable structural properties of the target/input, or is it mostly idiosyncratic?

### RQ4 — Can a lightweight predictor recover the oracle gain?

Can

\[
x\mapsto \hat u_k(x)
\]

or

\[
x\mapsto \widehat\Delta_{k\rightarrow k'}(x)
\]

capture enough of the oracle allocation advantage to justify routing overhead?

### RQ5 — Does one utility predictor generalize across budgets?

Can one predictor support several target budgets by changing only \(\lambda\)?

### RQ6 — Does the phenomenon survive beyond toys?

If the toy Phase 0 shows strong headroom, does the same effect appear on real few-step DLMs such as IDLM or T3D?

---

## 8. Limitations and failure modes

### 8.1 No oracle headroom

If

\[
u_k(x)
\]

has nearly the same shape for all inputs, adaptive allocation cannot help much. This is a scientific negative result and should be detected before training a router.

### 8.2 Difficulty is not value of compute

A router that merely learns difficulty can be suboptimal. Very hard examples may not benefit from extra steps, while medium-difficulty examples may benefit strongly.

### 8.3 Non-monotonic realized outcomes

For stochastic generation, an individual rollout can become worse when \(K\) increases. The formal object is expected utility

\[
u_k(x)=\mathbb E[R\mid x,K_k],
\]

not single-rollout correctness.

### 8.4 Routing overhead

The router must be much cheaper than an extra DLM evaluation. Otherwise apparent compute savings are misleading.

### 8.5 Existing adaptive decoding work

The project cannot claim that adaptive computation for DLMs is itself new. Prophet, CD4LM, OPTD, and earlier adaptive-halting work already occupy that space. The intended claim must stay focused on **conditional utility of step budgets under an explicit population-average compute constraint**.

### 8.6 Existing constrained allocation theory

The Lagrangian formulation already has close precedent in autoregressive test-time compute allocation. The project needs a DLM-specific empirical phenomenon and, ideally, DLM-specific modeling insight beyond reusing the optimizer.

### 8.7 Toy-to-language gap

A synthetic conditional distribution can demonstrate the allocation phenomenon without establishing that the same mechanism matters for text. The toy is a go/no-go experiment, not evidence that the full language-model claim is already solved.

---

## 9. Current project decisions

Implementation note after the Phase-0 dense-budget study: the next authorized
toy stage is specified in [router_experiments.md](router_experiments.md).
It fits a small x-to-D(K) predictor on frozen-model selection data, compares it
with interpolation/oracle/independent on fresh final samples, and includes a
marginal-gain-loss ablation. These are configurable experimental choices, not
claims that a particular architecture/objective is scientifically preferable.

### Agreed

1. The core object is **instance-adaptive diffusion-step allocation under an average compute budget**.
2. The relevant signal is **value of additional compute**, not generic difficulty.
3. The first stage should estimate the **oracle adaptive-allocation gap** before training a router.
4. The first implementation should use a small conditional MDLM toy rather than a large DLM.
5. The main policy initially chooses \(K(x)\) before sampling begins.
6. State-aware/online stopping is an optional later extension.
7. IDLM is a convenient later real-model backend, not a requirement of the theory.

### Open

1. Which real DLM should be used after the toy stage.
2. Whether the learned router should predict utilities, marginal gains, or oracle actions.
3. Which architecture should be used for the router.
4. Which task-level utility should be used for open-ended text generation.
5. Whether a state-aware posterior revision of \(K\) is worth adding after prompt-level routing is established.

### Suggested

1. Use the toy experiment in `toy_experiment.md` as Phase 0.
2. Only proceed to router learning if the oracle quality-compute frontier shows a robust gap over matched-compute uniform baselines.
3. After a successful toy, reproduce a multi-budget few-step DLM such as IDLM before attempting new distillation work.
