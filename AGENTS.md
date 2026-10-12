# AGENTS.md

This repository implements a research project on text diffusion. Read `research.md` and `toy_experiment.md` before making changes.

## Scientific context
- `docs/research.md`: research motivation, hypotheses, and mathematical definitions.
- `docs/toy_experiment.md`: protocol for the first experiment.

## Priorities

1. Implement the toy Phase-0 experiment first; do not start with large language models.
2. Preserve the mathematical target distribution and evaluation definitions exactly.
3. Treat items marked **Open** as configuration choices or explicit TODOs; do not silently convert them into research decisions.
4. Treat items marked **Suggested** as defaults only when a concrete implementation choice is required.
5. Do not train an adaptive router before establishing the oracle adaptive-allocation gap.
6. Keep the base MDLM frozen during Phase-0 inference-budget comparisons.
7. Use matched average compute for all adaptive-vs-baseline comparisons.

## Reproducibility

- Make random seeds explicit.
- Log model, data, sampler, budget, and metric configurations.
- Separate training, oracle-policy construction, and final evaluation data/samples.
- Save raw per-`x`, per-`K` metrics needed to reconstruct all plots.

## Research hygiene

If an implementation detail conflicts with the documents or exposes an unstated assumption, flag it rather than silently changing the experiment.
