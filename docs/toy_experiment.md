# Toy Experiment: Adaptive Compute on Conditional Permutation Distributions

## Status legend

- **Agreed** — decided research/experiment design; implement both dataset variants from the beginning.
- **Open** — value or implementation detail has not been decided; expose it as configuration and document the choice.
- **Suggested** — an implementation or evaluation default offered for convenience, not an agreed result or requirement.
- **Hypothesis** — an outcome to be tested, not a property to assume while implementing.

This document is standalone. Its purpose is to give a new researcher enough mathematical and experimental context to implement the toy study **without training a router or a large language model**.

The subsequent learned-router experiment, authorized after establishing the
Phase-0 oracle gap, is specified separately in
[router_experiments.md](router_experiments.md). It reuses this target, frozen MDLM,
samplers and metrics; router learning is not added to the Phase-0 commands.

---

## 1. Objective and implementation scope

**Agreed.** The goal is **Phase 0: oracle headroom analysis** for instance-adaptive compute in a conditional Masked Diffusion Language Model (MDLM). For each condition \(x\), compare the quality of samples generated with several reverse-process budgets \(K\), and test whether choosing different \(K\) for different \(x\) improves average quality at the same expected inference cost.

The central quantities are

\[
D_K(x),\qquad u_K(x)=-D_K(x),
\]

where \(D_K(x)\) is a **specified distributional error** between the true conditional data distribution and the frozen MDLM's output distribution when sampled with \(K\) model evaluations. Lower \(D_K\) is better. The oracle policy is

\[
\boxed{
K^*(x;\lambda)
=
\arg\min_{K\in\mathcal K}
\left[D_K(x)+\lambda c_K\right],
}
\]

subject to an induced average budget

\[
B(\lambda)=\mathbb E_x[c_{K^*(x;\lambda)}].
\]

For the initial study use \(c_K=K\) (number of denoiser evaluations, NFE), and additionally record actual inference cost. A stochastic, budget-matched policy is needed at budget points unattainable by a deterministic \(K(x)\).

**Agreed — implement both setups from the start:**

1. **Two-token permutation board**: \(Y=(I,J)\), with \(\mathcal K=\{1,2\}\). Use this **first as a correctness/smoke test** of target sampling, conditional MDLM training, the decoding interface, metrics, and oracle allocation.
2. **Stochastic permutation chain**: \(Y=(Y_1,\ldots,Y_L)\), with multiple nontrivial budgets such as \(\mathcal K=\{1,2,4,8\}\). This is the **main multi-step study**, not a deferred future project.

Both modes should use the same configurable experiment and evaluation pipeline where feasible. The initial two-token smoke test is not a go/no-go gate for *implementing* the chain; the user wants the chain included in the initial implementation.

**Agreed.** Freeze the trained MDLM before measuring budget curves; do **not** train a learned compute router in Phase 0. Do not move to pretrained language models yet.

---

## 2. Important distinction: learning complexity vs. inference steps

A random permutation \(\pi\) can be difficult for a neural network to learn or memorize. This is **different** from the number of conditional sampling stages needed by an ideal model.

For any two-variable joint distribution,

\[
p(I,J)=p(I)p(J\mid I).
\]

An ideal sampler can generate \(I\) and then \(J\mid I\) in **two successive reveal stages**. This remains true for a large, random \(\pi\). Therefore making \(n\) large does not, by itself, provide a principled \(K\in\{1,2,4,8\}\) experiment when the output has only two categorical tokens.

**Critical qualification:** two ideal *conditional reveal stages* do not mean an arbitrary vanilla MDLM sampler with \(K=2\) NFEs is exact. Correctness depends on the token-release schedule, whether token values can be revised/remasked, and whether the learned conditionals are accurate. The two-stage construction is a **representational / ideal-sampler upper bound**, not a guarantee about a trained denoiser.

For a longer stochastic Markov chain, dependencies remain after revealing one token; this creates a more meaningful setting for multiple rounds. However, a chain of length \(L\) need not require \(L\) rounds: with exact arbitrary-mask conditionals, revealing separator variables in parallel can exploit conditional independence and permit a logarithmic-depth sampling order. Thus \(L\) is **not** a lower bound on optimal NFE. The actual compute-quality curve must be measured.

---

## 3. Setup A: exact two-token permutation-board target

### 3.1 Variables and probability mass function

**Agreed.** Fix an integer

\[
n\ge 2.
\]

Let

\[
I,J\in\{0,1,\ldots,n-1\}.
\]

Fix one permutation

\[
\pi:\{0,\ldots,n-1\}\to\{0,\ldots,n-1\}.
\]

For scalar condition

\[
x\in[0,1],
\]

define the target joint distribution

\[
\boxed{
p_x(i,j)
=
\frac{1-x}{n^2}
+
\frac{x}{n}\mathbf 1[j=\pi(i)].
}
\]

Equivalently,

\[
p_x
=
(1-x)p_{\mathrm{uniform}}
+
x p_{\mathrm{perm}},
\]

where

\[
p_{\mathrm{uniform}}(i,j)=\frac1{n^2}
\]

and

\[
p_{\mathrm{perm}}(i,j)=\frac1n\mathbf 1[j=\pi(i)].
\]

### 3.2 Exact data sampler

1. Sample \(I\sim\mathrm{Uniform}\{0,\ldots,n-1\}\).
2. Sample \(B\sim\mathrm{Bernoulli}(x)\).
3. If \(B=1\), set \(J=\pi(I)\); otherwise sample \(J\sim\mathrm{Uniform}\{0,\ldots,n-1\}\).

This defines the ground-truth sampler; it is **not** the MDLM sampler.

### 3.3 Analytical properties and smoke-test identities

At \(x=0\),

\[
p_0(i,j)=\frac1{n^2},\qquad I\perp J.
\]

At \(x=1\),

\[
J=\pi(I)
\]

deterministically and

\[
I\sim\mathrm{Uniform}\{0,\ldots,n-1\}.
\]

The marginals remain uniform for all \(x\):

\[
\boxed{
p_x(I=i)=\frac1n,
\qquad
p_x(J=j)=\frac1n.
}
\]

Define the permutation hit statistic

\[
S(i,j)=\mathbf 1[j=\pi(i)].
\]

Its exact expectation is

\[
\boxed{
H^*(x)
=
\Pr_{p_x}[J=\pi(I)]
=
x+\frac{1-x}{n}
=
\frac1n+x\left(1-\frac1n\right).
}
\]

For a measured hit rate \(\hat H\), the corresponding effective dependence strength is

\[
\hat x=\frac{\hat H-1/n}{1-1/n}.
\]

Mutual information is analytically known:

\[
\boxed{
I_x(I;J)
=
\frac{1+x(n-1)}{n}
\log\!\left(1+x(n-1)\right)
+
\frac{(n-1)(1-x)}{n}
\log(1-x).
}
\]

At \(x=1\), interpret the \((1-x)\log(1-x)\) term by its continuous limit, zero. In particular,

\[
I_0(I;J)=0,
\qquad I_1(I;J)=\log n.
\]

A **perfect one-step all-at-once factorized masked-token sampler** outputs independent uniform marginals \(p_0\), and hence has error

\[
\boxed{
\operatorname{TV}(p_x,p_0)=x\left(1-\frac1n\right).
}
\]

A perfect sampler that first reveals \(I\), then samples \(J\) conditional on \(I\), recovers \(p_x\) exactly after two reveal stages. The ideal-sampler reference is therefore

\[
D_1(x)=x\left(1-\frac1n\right),\qquad D_2(x)=0,
\]

where these equations concern the **specified ideal samplers**, not empirical MDLM outputs. They make unit tests and theory-to-experiment plots possible.

### 3.4 Role and inference budgets

**Agreed.** Encode \(Y=(I,J)\) as **two categorical output positions** and initially compare

\[
\boxed{\mathcal K=\{1,2\}.}
\]

This is a correctness test for the larger pipeline; it is not the project's sole planned result. Compare standard MDLM decoding with a controlled \(I\)-then-\(J\) reveal order, or clearly state which one is used. If the sampler reveals both tokens at the first step, it cannot demonstrate the two-stage conditional advantage.

---

## 4. Setup B: stochastic permutation-chain target (implement from the beginning)

### 4.1 Variables and fixed permutations

**Agreed.** Let the clean output be a categorical sequence

\[
Y=(Y_1,\ldots,Y_L),
\qquad
Y_j\in\{0,\ldots,n-1\},
\]

with \(L\ge 2\). For each edge \(j=2,\ldots,L\), choose a fixed permutation

\[
\pi_j:\{0,\ldots,n-1\}\to\{0,\ldots,n-1\}.
\]

Use the same \(\pi_j\) throughout one training/evaluation run; fix and log all permutation seeds. In general the permutations can differ by edge.

Introduce a dependence-strength function

\[
\rho(x)=\rho_{\max}x,
\qquad 0<\rho_{\max}<1.
\]

Here \(x\in[0,1]\), and \(\rho_{\max}\) is **Open** (configurable). The strict inequality \(\rho_{\max}<1\) is **Agreed for the stochastic-chain experiment**: transitions should remain genuinely stochastic even at \(x=1\).

### 4.2 Exact conditional distribution

Sample

\[
Y_1\sim\mathrm{Uniform}\{0,\ldots,n-1\}.
\]

For \(j=2,\ldots,L\), define

\[
\boxed{
p_x(Y_j=b\mid Y_{j-1}=a)
=
\frac{1-\rho(x)}{n}
+
\rho(x)\mathbf 1[b=\pi_j(a)].
}
\]

Thus the complete sequence distribution is

\[
\boxed{
p_x(y_1,\ldots,y_L)
=
\frac1n
\prod_{j=2}^{L}
\left[
\frac{1-\rho(x)}{n}
+
\rho(x)\mathbf 1[y_j=\pi_j(y_{j-1})]
\right].
}
\]

This formula supplies exact target probabilities/log-probabilities for any sequence, without enumerating all \(n^L\) sequences.

### 4.3 Exact sampler

1. Sample \(Y_1\) uniformly.
2. For each \(j=2,\ldots,L\): sample \(B_j\sim\mathrm{Bernoulli}(\rho(x))\). If \(B_j=1\), set \(Y_j=\pi_j(Y_{j-1})\); otherwise sample \(Y_j\) uniformly from the alphabet.

These Bernoulli draws and uniform replacements are independent conditional on the preceding chain state. This sampler draws exactly from the specified Markov-chain target.

### 4.4 Endpoints and the relationship to Setup A

At \(x=0\),

\[
p_0(Y)=\prod_{j=1}^{L}p_0(Y_j),
\]

and every coordinate is independent uniform, matching the easy/factorized endpoint of the board.

At \(x=1\), the adjacent transitions remain stochastic:

\[
p_1(Y_j=b\mid Y_{j-1}=a)
=
\frac{1-\rho_{\max}}n
+
\rho_{\max}\mathbf 1[b=\pi_j(a)].
\]

**Important:** taking \(L=2\) in Setup B gives the same *functional form* as the board with dependence parameter \(\rho(x)\), **not** exactly the original \(p_x(i,j)\) at the same \(x\), because Setup A uses \(x\) and allows the deterministic \(x=1\) endpoint. Both modes must remain explicit; do not silently substitute \(\rho_{\max}=1\) in the stochastic chain.

If all transitions were deterministic (\(\rho_{\max}=1\)), a sequence could be generated by revealing \(Y_1\) and then computing every other token as a composition of permutations. That would again admit two ideal reveal stages. The \(\rho_{\max}<1\) choice avoids this particular degeneracy, **but does not prove any specific minimum number of NFE**.

### 4.5 Analytical properties for evaluation

Every marginal stays uniform:

\[
\boxed{
p_x(Y_j=a)=\frac1n
\qquad\text{for all }j,x.
}
\]

Let

\[
S_j(Y)=\mathbf 1[Y_j=\pi_j(Y_{j-1})],\qquad j\ge2.
\]

Then the target hit rate on any edge is

\[
\boxed{
H^*(x)=\Pr_{p_x}[Y_j=\pi_j(Y_{j-1})]
=
\frac1n+\rho(x)\left(1-\frac1n\right).
}
\]

Consequently the mean edge hit rate can be used as a low-variance diagnostic, though it is **not** a complete test of joint-distribution fidelity.

For longer-range checks, define

\[
\Pi_{j\to j+r}=\pi_{j+r}\circ\cdots\circ\pi_{j+1}.
\]

The \(r\)-step target conditional distribution is

\[
\boxed{
p_x(Y_{j+r}=b\mid Y_j=a)
=
\frac{1-\rho(x)^r}{n}
+
\rho(x)^r\mathbf 1[b=\Pi_{j\to j+r}(a)].
}
\]

Therefore

\[
\boxed{
H_r^*(x)
=
\Pr_{p_x}[Y_{j+r}=\Pi_{j\to j+r}(Y_j)]
=
\frac1n+\rho(x)^r\left(1-\frac1n\right).
}
\]

These identities give exact evaluation targets for local and nonlocal dependencies without exhaustive joint enumeration.

**Suggested analytical unit tests:** empirical uniform marginals, edge hits \(H^*(x)\), lag-\(r\) hits \(H_r^*(x)\), and consistency between exact conditional PMF and sampled frequencies for small \(n,L\).

### 4.6 Open difficulty questions (do not assume the result)

- How many MDLM NFEs yield a good approximation for a given \((x,n,L,\rho_{\max})\)?
- Does the value of further steps rise monotonically with \(x\), \(L\), or \(n\)? Not guaranteed.
- Is the limiting factor an insufficient conditional denoiser, an inefficient reveal schedule, finite-budget approximation, or the choice of distribution metric?
- Does a sampling schedule exploiting Markov conditional independence dominate a generic MDLM scheduler? This must be tested rather than assumed.

---

## 5. Data distribution and reproducibility

**Agreed.** Training examples have the form

\[
(x,y),\qquad y\sim p_x,
\]

with the mode-specific exact target sampler above. The condition \(x\) is never diffused. Draw fixed permutations at dataset/configuration initialization, not separately for each training example.

**Open:** sampling distribution \(p(x)\), \(n\), \(L\), \(\rho_{\max}\), permutation seeds, training sample count, and exact held-out \(x\) values.

**Suggested default:** use

\[
x\sim\mathrm{Uniform}[0,1]
\]

and evaluate at an equally weighted deterministic grid \(\mathcal G_x\subset[0,1]\), also checking generalization at fresh continuous \(x\) values.

Make dataset mode (board/chain), \(n\), \(L\), \(\rho_{\max}\), permutations, and all random seeds explicit config/log fields. For Setup A, \(L=2\) and its own exact definition of \(p_x\) apply; for Setup B, the Markov factorization and \(\rho(x)\) apply.

---

## 6. Conditional MDLM, tokenization and training objective

### 6.1 Model family

**Agreed.** Train small **conditional Masked Diffusion Language Models (MDLMs)** from scratch for these synthetic distributions. The same model family/implementation should support both output lengths, but different \(L,n\) settings can require distinct trained checkpoints. Do not assume one checkpoint generalizes to all \(L,n\) without an explicit experiment.

- Setup A: \(y_0=(I,J)\), two categorical output tokens.
- Setup B: \(y_0=(Y_1,\ldots,Y_L)\), \(L\) categorical output tokens.
- Each token has \(n\) clean categories plus the special \(\mathrm{MASK}\) state.
- Mask output tokens using an absorbing-state forward process; pass \(x\) as conditioning, not as a masked target.

**Open:** architectural details (Transformer vs. smaller sequence model, width/depth, positional embeddings), precise conditioning method, noise schedule and learned time conditioning.

**Suggested:** use an embedding/MLP for scalar \(x\), integrate it into time/token representations, and keep the same conditioning implementation across all \(K\) comparisons. Ensure each edge may have its own fixed \(\pi_j\); the model must have position information sufficient to represent that distinction.

### 6.2 Objective

**Agreed.** Use a standard MDLM denoising objective without a router or a new diffusion-specific distillation loss in Phase 0. Sample

\[
y_0\sim p_x,
\qquad
y_t\sim q(y_t\mid y_0,t).
\]

Train the model to predict clean tokens given

\[
(y_t,t,x).
\]

A schematic loss is

\[
\mathcal L_{\mathrm{MDLM}}
=
\mathbb E_{x,y_0,t,y_t}
\left[
 w(t)
 \sum_{\ell:\,y_{t,\ell}=\mathrm{MASK}}
 -\log p_\theta(y_{0,\ell}\mid y_t,t,x)
\right],
\]

where the exact weighting \(w(t)\), absorbing noise parameterization and substitution/Rao-Blackwellization should follow the selected MDLM implementation rather than be invented for this experiment.

References:

- MDLM paper: https://arxiv.org/abs/2406.07524
- Reference implementation: https://github.com/kuleshov-group/mdlm

### 6.3 Training protocol

**Agreed:**

1. Validate both exact target samplers against their analytical identities.
2. Train conditional MDLM(s) on \((x,y)\) pairs, keeping permutations fixed within a run.
3. Select checkpoints using a predefined **held-out denoising/likelihood or target-fit validation criterion**, not the size of the adaptive-allocation gain.
4. Freeze each trained MDLM for every evaluation at different \(K\).
5. Use exactly the same checkpoint, \(p(x)\), conditioning implementation, and target family when comparing budgets.
6. Keep oracle construction data/samples independent of final policy evaluation data/samples.
7. Do not train an adaptive router in Phase 0.

**Open:** architecture/parameter count, optimizer, learning rate, batch size, number of updates, stopping/checkpoint strategy, diffusion schedule, exact sampler and sample counts.

**Suggested:** run a small setup-A check first; once that verifies the pipeline, run the setup-B configurations. **Do not postpone implementing Setup B.** Save the frozen model artifacts and complete experiment configs so every plot can be reproduced.

---

## 7. Inference budgets and the role of the sampling schedule

Define \(K\) as the **actual number of denoiser forward evaluations per generated sample** (NFE), not the number of newly unmasked tokens. Count additional passes used to choose/revise a schedule if they invoke the denoiser; report non-NFE overhead separately when relevant.

### 7.1 Setup A: \(\mathcal K=\{1,2\}\)

**Agreed.** Compare the one- versus two-NFE operating points.

**Suggested controlled sampler:**

- \(K=1\): all-masked input \(\to\) sample both positions from the model's factorized categorical output.
- \(K=2\): all-masked \(\to\) reveal \(I\), then evaluate with \(I\) visible and reveal \(J\).

Record whether the chosen standard MDLM sampler uses the same reveal order. If using an alternative sampler, provide a comparable controlled-reveal baseline to distinguish **sampler scheduling** from **conditional-model quality**.

### 7.2 Setup B: multi-step budgets

**Agreed.** Support multiple \(K\) values on the chain. Candidate set:

\[
\mathcal K=\{1,2,4,8,\ldots\}.
\]

The final \(\mathcal K\), including the maximum value, is **Open** and should fit the chosen \(L\) and sampler. Do not assume that \(K=8\) must be better than \(K=4\), or that every extra NFE introduces new information.

**Suggested sampling protocols to implement as explicit, comparable variants:**

1. **Standard MDLM decoding:** a faithful implementation of the selected masked diffusion sampling schedule with configurable \(K\), including any remasking/substitution rules.
2. **Controlled conditional-reveal schedule:** a deterministic schedule chosen independently of the target samples and learned model outputs. Use a balanced/separator-based order on the chain: reveal some separator positions, then refine distinct conditionally independent chain segments; at the final pass sample all remaining masked positions (possibly not independently correct if earlier splitting was insufficient).

These are **different samplers**. Report their quality separately; do not quietly compare results at different \(K\) while also changing scheduling policy. A one-NFE all-mask baseline must emit all output positions and will be factorized under the ordinary MDLM categorical head.

A balanced reveal schedule with **exact arbitrary-mask conditionals** can exploit the Markov property to sample conditionally independent regions in parallel, potentially using \(O(\log L)\) reveal rounds. This is a useful theoretical reference, **not a guarantee for trained MDLM decoding**. Establish the actual schedule and NFE count experimentally, and verify no position is sampled twice or skipped unless the specified sampler intentionally remasks/revises it.

### 7.3 Compare equal costs

**Agreed.** Define \(c_K=K\) for the first frontier. Keep actual FLOPs/latency and batch behavior as secondary metrics. Any special sampler that uses an additional denoiser evaluation to select tokens must charge that call to \(K\).

---

## 8. Distribution-quality metrics

The known exact targets make toy evaluation tractable, but the correct primary metric differs between Setup A and Setup B because their state spaces are of size \(n^2\) and \(n^L\), respectively.

### 8.1 Setup A: exact full-grid TV (primary)

Estimate the model's generated conditional grid distribution \(\hat P_{x,K}(i,j)\) from samples or, when tractable, by exact sampler-state propagation. Define

\[
\boxed{
D_K(x)
=
\operatorname{TV}(\hat P_{x,K},P_x)
=
\frac12\sum_{i,j}
\left|\hat P_{x,K}(i,j)-P_x(i,j)\right|.
}
\]

For the adaptive-allocation formalism define

\[
\boxed{u_K(x)=-D_K(x).}
\]

Supplement with hit-rate error

\[
\boxed{
E^{\mathrm{hit}}_K(x)
=
|\hat H_K(x)-H^*(x)|,
}
\]

and marginal uniformity

\[
D_I(x,K)=\operatorname{TV}\left(\hat P_{x,K}(I),\mathrm{Uniform}_n\right)
\]

and

\[
D_J(x,K)=\operatorname{TV}\left(\hat P_{x,K}(J),\mathrm{Uniform}_n\right).
\]

Report JS divergence if useful. A high hit rate alone is not sufficient: mode collapse to one allowed cell can have excellent hit rate and terrible distribution quality.

### 8.2 Setup B: tractable joint-structure metrics

Enumerating the full \(n^L\)-point joint for large \(L\) is generally infeasible. Define empirical generated pair marginals

\[
\hat P^{(j,j+r)}_{x,K}(a,b)
\]

for selected lags \(r\). Their exact target is

\[
\boxed{
P_x^{(j,j+r)}(a,b)
=
\frac1n
\left[
\frac{1-\rho(x)^r}{n}
+
\rho(x)^r\mathbf 1[b=\Pi_{j\to j+r}(a)]
\right].
}
\]

For each lag, calculate

\[
D_K^{(r)}(x)
=
\frac{1}{L-r}
\sum_{j=1}^{L-r}
\operatorname{TV}\left(
\hat P_{x,K}^{(j,j+r)},P_x^{(j,j+r)}
\right).
\]

**Suggested scalable primary score for chain oracle routing:** choose a small predeclared set of lags \(\mathcal R\) including \(1\), and weights \(w_r\ge0\) summing to one, and define

\[
\boxed{
D_K(x)=\sum_{r\in\mathcal R}w_r D_K^{(r)}(x),
\qquad u_K(x)=-D_K(x).
}
\]

**Open:** choice of \(\mathcal R\) and \(w_r\). An example to test is lags \(1,2,4\) when \(r<L\), but this is a **suggestion**, not an agreed metric weighting. Predefine it before looking at oracle results, and report the separate \(D_K^{(r)}\) so the aggregate cannot hide failure modes.

Also report:

- Each coordinate's marginal TV to uniform (and the mean/max across coordinates).
- Mean adjacent hit rate \(\hat H_{K,1}(x)\) versus \(H^*(x)\).
- Mean lag-\(r\) hit rates \(\hat H_{K,r}(x)\) versus \(H_r^*(x)\), for multiple lags.
- At least one **higher-order/joint diagnostic** that is not determined solely by pairwise marginals (e.g. a tractable short-window distribution TV/JS for small alphabet/window, a held-out two-sample classifier, or exact joint TV on a deliberately small \(n,L\) validation configuration). The specific diagnostic is **Open**.
- A valid-sample check: generated tokens should always be in the clean alphabet with no remaining \(\mathrm{MASK}\) symbols at termination.

**Important limitation:** matching pairwise and long-range pair statistics does **not** prove that the complete \(L\)-token joint distribution is correct. The primary chain score is a *tractable proxy*, not full-joint TV. Avoid claims of full distributional fidelity based on pair metrics alone. Target log-probabilities can be calculated exactly from the Markov factorization, but average \(\log p_x(Y)\) over generated samples is **not by itself a divergence** and can reward mode collapse; do not use it alone as the main quality metric.

### 8.3 Sampling uncertainty

A finite-sample TV plug-in estimator has upward bias even when the generator equals the target, especially as the number of histogram cells grows. Run a **target-vs-target sampling baseline** with the same number of samples, use multiple independent sampling replicates or uncertainty intervals, and keep independent data for policy selection and final evaluation. For a small enough model/sampler state space, exact propagation can remove Monte Carlo error; it is optional, not required.

---

## 9. Oracle budget-allocation experiment (both setups)

**Agreed.** For every \(x\) on the evaluation grid and every \(K\in\mathcal K\), estimate the mode-specific, predeclared \(D_K(x)\) with the **same frozen MDLM** and **same decoding protocol**.

Define

\[
u_K(x)=-D_K(x),\qquad c_K=K.
\]

The marginal value between two budgets is

\[
\boxed{
\Delta_{K\to K'}(x)
=
u_{K'}(x)-\nu_K(x)
=D_K(x)-D_{K'}(x).
}
\]

The oracle decision is

\[
\boxed{
K^*(x;\lambda)
=
\arg\min_{K\in\mathcal K}
\left[D_K(x)+\lambda K\right].
}
\]

Sweep \(\lambda\), compute the resulting average budget

\[
B(\lambda)=\mathbb E_x[K^*(x;\lambda)],
\]

and report expected conditional quality \(\mathbb E_x[D_{K(x)}(x)]\) against budget. Use randomization between policies/actions if needed to target intermediate mean budgets. This is an **expected conditional quality** objective. It is generally *not the same as* the distance between the target distribution and the mixture of output distributions from randomly selected \(K\) at a fixed \(x\); if stochastic routing is used, report that mixture-distribution score as an additional diagnostic rather than silently equating the two.

**Evaluation hygiene:** construct the oracle selection rule on one set of generated samples and evaluate its performance on **independent generated samples** or exact probabilities. Otherwise optimization over noisy \(D_K\) estimates can spuriously create an apparent oracle advantage. Where possible report uncertainty from independent runs/permutations.

### 9.1 Two-token ideal benchmark

For the ideal factorized one-step sampler and exact two-stage reveal sampler,

\[
D_1(x)=x\left(1-\frac1n\right),\qquad D_2(x)=0.
\]

Thus

\[
\Delta_{1\to2}(x)=x\left(1-\frac1n\right).
\]

The ideal two-token oracle assigns \(K=2\) to the largest \(x\), so a monotone-by-\(x\) threshold already **matches the ideal oracle** at a given expected budget (up to boundary randomization). Do not require the learned-MDLM oracle to beat that monotone heuristic in order to call the two-token test successful.

---

## 10. Matched-budget baselines

1. **Fixed \(K\):** the same step budget for every \(x\), plotted at its exact cost.
2. **Random budget allocation independent of \(x\):** choose \(K\) from a distribution matching the target mean cost. For Setup A and \(B\in[1,2]\), assign \(K=2\) with probability \(B-1\) and \(K=1\) otherwise.
3. **Monotone-by-\(x\) heuristic:** allocate larger budgets to larger \(x\); use thresholds/quantiles chosen to match the target average budget. For multi-budget Setup B, use a monotone step-function policy. This is strong because \(x\) is explicitly available as conditioning.
4. **Oracle \(K^*(x;\lambda)\):** choose by held-out conditional distributional errors, including randomized interpolation where appropriate.
5. **Sampling-order baseline (Suggested):** compare standard MDLM schedule with a controlled/balanced conditional-reveal schedule at matched NFE, using a separate frontier per sampler.
6. **Exact-target / ideal-conditional sampler (Suggested diagnostic):** where tractable, evaluate how many reveal rounds suffice with oracle conditionals, to separate scheduler limitations from network training error.

Do not claim an advantage over "uniform inference" at an average budget where a deterministic fixed \(K\) does not exist without giving the proper random/mixed fixed-budget comparator.

---

## 11. Required evaluation plots and outputs

**Both setups:**

- Quality-versus-\(x\) curves for every \(K\), with uncertainty and held-out estimates.
- Heatmap of \(D_K(x)\) over \(x\) and \(K\).
- Adjacent-budget gains \(\Delta_{K\to K'}(x)\).
- Quality-versus-average-NFE oracle/frontier against all budget-matched baselines.
- Budget policy \(K^*(x;\lambda)\) and fraction of samples assigned each budget.
- Train/validation denoising diagnostics, seeds/configs, and quality of the maximum-budget frozen MDLM.

**Setup A:** joint \(n\times n\) target/generated heatmaps, full TV, hit-rate comparison with \(H^*(x)\), marginal-error curves, ideal \(D_1(x),D_2(x)\) reference.

**Setup B:** local pair heatmaps, per-lag pair TV curves, marginal errors, local and long-range hit rates against analytic formulas, at least one higher-order diagnostic, and sensitivity to \(L\), \(\rho_{\max}\), and reveal schedule.

Save raw per-\(x\), per-\(K\), per-run score estimates and underlying sample counts sufficient to reconstruct results. Avoid plots that average away conditions before showing per-condition heterogeneity.

---

## 12. Ablations (including chain from the start)

### High priority / agreed research factors

- **Multiple fixed permutation seeds:** repeat across independently sampled \(\pi\) / \(\pi_j\). The result should not hinge on a lucky mapping.
- **Alphabet size \(n\):** distinguish model memorization capacity from sampling-depth effects.
- **Identity versus random permutations:** test structured \(\pi(i)=i\) against random maps, and for chains choose identity vs random \(\pi_j\) consistently.
- **Sequence length \(L\):** chain-only core ablation; the first two-token setup fixes \(L=2\).
- **\(\rho_{\max}\):** chain-only ablation; determines stochastic dependency strength at \(x=1\).
- **Sampling schedule:** standard MDLM vs a specified controlled reveal order, keeping NFE matched.
- **Model fit/capacity:** verify full-budget model is not grossly underfitting the difficult endpoint.

### Suggested, secondary

- Different \(p(x)\) training distributions and held-out values of \(x\).
- Different aggregate lag metrics / higher-order diagnostics, specified before choosing the oracle.
- A checkerboard family as an extra sanity benchmark; not a replacement for either required permutation setup.
- Dependency on position (e.g. shared permutation versus different independent edge permutations) as a controlled extra factor.

**Open:** which exact hyperparameter values and seeds constitute the main reported grid; no values should be invented as if already agreed.

---

## 13. Hypotheses and interpretation

### Setup A: smoke test

**Hypothesis.** A trained two-token conditional MDLM can approximate the exact target under a correct conditional-reveal schedule. For smaller \(x\), one step should be competitive; for larger \(x\), a second appropriate reveal stage should have greater value. The ideal conditional benchmark provides an analytical reference but finite neural capacity/scheduling errors may change the curve.

### Setup B: main multi-step test

**Hypothesis.** For longer, genuinely stochastic permutation chains, some conditions and configurations obtain greater marginal improvements from additional denoiser evaluations than others. This produces a nonzero oracle allocation gap at matched mean NFE for \(\mathcal K\) containing more than two step counts.

Potential stronger observations, **not assumed**:

- More compute is useful on average for stronger dependence (larger \(x\) or \(\rho_{\max}\)).
- Longer \(L\) shifts the useful \(K\) range upward.
- A controlled balanced schedule reduces required NFE versus a naive schedule.
- The oracle beats a simple monotone-by-\(x\) policy, indicating that dependency strength alone does not determine marginal value.

None of these follows automatically from the target construction or mutual-information formulas. In particular, \(D_K(x)\) can be non-monotonic in \(K\) for a trained or approximate sampler.

---

## 14. Alternative explanations and failure modes

1. **Model underfitting:** poor high-budget samples can mean inadequate capacity/training rather than a need for adaptive inference. Validate high-budget target fit, vary capacity, and compare oracle conditional samplers when tractable.
2. **Conditioning failure:** the model may ignore continuous \(x\). Use analytic hit-rate curves at unseen \(x\).
3. **Permutation memorization bottleneck:** larger/random \(\pi_j\) may increase representational difficulty without increasing ideal sampling depth. Compare identity/random and multiple capacities.
4. **Sampler confounding:** a two-stage ideal sampler may succeed while a poorly designed MDLM \(K=2\) schedule fails; conversely an excellent balanced schedule may remove most need for extra K. Report schedule as an explicit experimental factor and count NFEs consistently.
5. **Deterministic-chain degeneracy:** setting \(\rho_{\max}=1\) can collapse the chain to a relation generated by one seed variable plus deterministic maps. Keep \(\rho_{\max}<1\) for the main chain experiment.
6. **Pairwise metrics miss higher-order errors:** chain samples can match all measured pairwise relations but have the wrong full joint. Include higher-order checks and label surrogate metrics accurately.
7. **Mode collapse:** edge hit rate alone may be excellent for a collapsed generator. Report uniform marginals and pair TVs as well.
8. **Finite-sample bias and noisy oracle selection:** use target-sampling noise floors and independent oracle-selection/final-evaluation replicates.
9. **Trivial threshold routing:** if value-of-compute is monotone in \(x\), the oracle may be approximated exactly by a simple threshold. This still validates heterogeneous allocation but is weaker evidence for a learned router's eventual novelty.
10. **Budget effect depends on metric:** a gain in edge TV may not correspond to higher-order fidelity. Show metrics separately and test robustness to a predeclared aggregation.
11. **Repeated or ineffective model evaluations:** extra diffusion steps are not automatically additional reasoning stages. Inspect actual masked-token trajectories and verify that sampling schedules use the budget as intended.

---

## 15. Success, no-go and scope limits

No numerical acceptance thresholds have been agreed; report effect sizes, uncertainty, compute budgets and sensitivity to seeds.

### Setup A — correctness gate, not the entire research result

- Exact target sampler passes marginal, hit-rate, and analytic identity tests.
- Conditional MDLM can generate usable two-token output, and the two-NFE controlled-reveal protocol is implemented correctly.
- Output metrics and budget accounting are validated against the ideal two-token references.
- A measurable heterogeneous gain between \(K=1\) and \(K=2\) can be examined without confusing sampling noise, conditioning failure, or model underfitting.

### Setup B — main Phase-0 success

- The stochastic chain's target sampler matches exact marginals and local/lagged relation statistics.
- A frozen conditional MDLM achieves meaningful chain-distribution quality at a sufficiently large budget across the evaluated \(x\) values.
- Multiple step counts produce different conditional distributional errors \(D_K(x)\), with **heterogeneous marginal gains** across \(x\) and/or configurations.
- At one or more *predeclared* nontrivial mean budgets, oracle adaptive allocation improves the held-out expected conditional quality relative to independent-of-\(x\) matched-budget allocation, with uncertainty estimates.
- Results are not explained solely by one permutation seed or by measurement noise. The evidence should include more than just edge hit rate.

### No-go interpretation

If the best-budget MDLM fails to learn the target, **do not infer a lack of compute heterogeneity**; fix/diagnose model fit first. If the trained sampler fits the target but all \(D_K(x)\) are effectively identical or all improvements are constant across \(x\), then this particular toy setting shows little oracle routing headroom. That does not refute the broader research hypothesis for all DLMs.

### Explicitly out of scope

- Training an adaptive \(\pi_\psi(K\mid x)\) router during Phase 0.
- Online/state-aware stopping or shared-batch scheduling.
- New distillation objectives, training IDLM/T3D, or large-scale language benchmarks.
- Claims that \(x\) is human reasoning difficulty or that Markov dependency strength is a universal measure of generative difficulty.

After reliable Phase-0 results on both setups, the next research stage is to train a cheap predictor of \(u_K(x)\) or \(\Delta_{K\to K'}(x)\), compare its learned policy to the oracle, and only then investigate real multi-budget diffusion language models.
