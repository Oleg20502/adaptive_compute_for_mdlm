# OWT-MDLM: continuation Phase 0

This branch lives in `adaptive_text.owt` and does not use GSM8K scoring or
binary utility tables. It freezes `kuleshov-group/mdlm-owt` revision
`d0958fa851335ece6c15260ce0025f030673c0fb` and evaluates prefix-conditioned
continuations. This is a new conditional experiment, not a reproduction of
published unconditional GenPPL numbers.

## Server commands

Run from the repository root. Use the existing validation venv; no dependency
installation or environment replacement is needed on the current server.
Optional dependencies for a fresh environment are in the `text-owt` extra.

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
export PYTHON_BIN=outputs/text_backend_validation/venv/bin/python
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Smoke: 8 documents/source, independent est1/eval1, all configured K. Verifies
strict checkpoint load, fixed prefix, no remaining MASK and measured K+1 NFE.

```bash
STAGE=smoke DEVICES='[0,1,2,3,4,5,6,7]' bash scripts/run_owt_study.sh
```

Screen: 128 documents/source, est4/eval4, K32/64/128/256/512, 20,480 outputs.
First benchmarks generation and both evaluators on every selected GPU, then
collects and scores with GPT-2 Large and builds the oracle report.

```bash
STAGE=screen DEVICES='[0,1,2,3,4,5,6,7]' bash scripts/run_owt_study.sh
```

Use `[0]`, `[0,1]`, `[0,1,2,3]`, or eight devices. They are **indices within
CUDA_VISIBLE_DEVICES** when that environment variable is set. For example,
`CUDA_VISIBLE_DEVICES=4,5 DEVICES='[0,1]'` uses physical GPUs4 and5.
All GPUs must be on the same node. One model per GPU; no DDP/tensor parallelism.
Batch size is per GPU, not global.

Generation and scoring are sequential GPU phases. The scorer never executes
outputs. There is no Landlock/container dependency for this text-only metric.
Each phase loads its model once per worker; generation workers exit before
scoring workers start.

To benchmark without collecting, use a separate output. A benchmark freezes a
collection plan too, so choosing a different generation batch requires a new
output. Warmup1/repeats2, batch sizes8/16/32/64 plus configured batch; generation
benchmarks minimum and maximum K. Recommendations do not mutate settings.

```bash
STAGE=screen OUTPUT=outputs/text_owt_benchmark DEVICES='[0,1,2,3,4,5,6,7]' \
  bash scripts/run_owt_study.sh --benchmark-only
```

Choose another batch explicitly if needed:

```bash
STAGE=screen OUTPUT=outputs/text_owt_screen_b32 DEVICES='[0,1,2,3,4,5,6,7]' \
  bash scripts/run_owt_study.sh --set generation.batch_size=32
```

The wrapper always uses `--resume`. Interrupt normally with Ctrl-C/SIGTERM;
only this run's process groups are terminated. Completed atomic shards remain.
Restart the same command. You can change 8 GPUs to4/2/1 while resuming: jobs
and seeds stay unchanged. Changing generation batch, data, numerical recipe or
generation-source hashes is rejected. Increasing oracle est/eval adds jobs and
keeps existing seeds. Screen and smoke pool sizes are fixed by their stages.

Large oracle is a **separate explicit launch after screen analysis**. The
starting config has 512 documents/source (2048 total), est16/eval16; final K
and rollout counts should be chosen from screen variance and throughput.

```bash
STAGE=oracle DEVICES='[0,1,2,3,4,5,6,7]' bash scripts/run_owt_study.sh
# Example extension of the same oracle output:
STAGE=oracle DEVICES='[0,1,2,3]' bash scripts/run_owt_study.sh \
  --set sampling.est=32 --set sampling.eval=32
```

No shards are automatically imported from smoke/screen to oracle. To use an
explicit precomputed cohort, set `data.manifest_root` to its `data/` directory.
The imported cohort must contain enough documents/source for the chosen stage.
You can first prepare the full2048 cohort with `prepare-continuation-data`, then
use that same manifest for smaller smoke/screen subsets. No new splitting occurs.

## Evaluators and offline reconstruction

GPT-2 Large scores every suffix token, including EOS, conditioned on prefix.
Prefix loss is excluded; the first suffix token is included. Fixed512 GPT-2
tokens are generated and scored without EOS truncation. Padding is excluded by
position, not token ID. MASK is never silently removed or scored.

Per-output utility is mean suffix log-probability. Per-document/K utility is
its rollout mean. GenPPL = exp(-mean utility), not mean of output perplexities.
Natural continuations are also scored, as a control rather than an exact-match
target. Log-score does not establish factual accuracy and can reward repeats.

Qwen2.5-1.5B **base** separately encodes prefix and suffix without added special
tokens, concatenates them, and scores the suffix. Its native-token log-score is
stored separately. Never compare numerical PPL across tokenizers. No chat
prompt/template and no truncation are applied.

Rescore saved outputs with Qwen on any supported GPU count:

```bash
"$PYTHON_BIN" -m adaptive_text score-continuations --config configs/text_owt.yaml \
  --output outputs/text_owt_screen --evaluator qwen --resume \
  --set 'execution.devices=[0,1]'
"$PYTHON_BIN" -m adaptive_text analyze-continuation-oracle --config configs/text_owt.yaml \
  --output outputs/text_owt_screen --evaluator qwen
```

Qwen evaluates the **frozen GPT-2-selected policies** on the same independent
eval outputs. It does not optimize a new oracle or independent policy.
Repeat GPT-2 scoring with `--evaluator gpt2` if needed. Existing compatible
score shards are validated and skipped. Rescoring never loads MDLM.

Rebuild GPT-2 policies, tables and plots on CPU from complete stored scores:

```bash
mdlm-text analyze-continuation-oracle --config configs/text_owt.yaml \
  --output outputs/text_owt_screen
```

CPU mock smoke, without downloads:

```bash
mdlm-text run-owt-study --output /tmp/owt_mock --stage smoke \
  --set backend.kind=mock --set data.per_source=2 \
  --set generation.prefix_length=16 --set generation.suffix_length=16 \
  --set 'generation.budgets=[2,4]' --set analysis.bootstrap=20
```

## Data and identities

English C4, Wikipedia20231101, CNN/DailyMail3.0.0 articles and PubMed document
articles are sampled from train only. Source revisions and model/evaluator
revisions are resolved to immutable commits and saved. Official validation/test
splits are not loaded. Sources are streamed with a seeded10000-document shuffle
buffer. Documents must admit a1024-token window with lossless prefix/suffix
roundtrips; the window position is seeded. One window/document, equal source
weights, source-interleaved order.

Exact normalized duplicates are rejected. Five-word128-permutation MinHash
rejects near duplicates at estimated similarity>=0.8; the representative hash
is saved as the group ID. This is approximate filtering, not a guarantee of
complete deduplication or independence from base-model/evaluator training data.
PubMed markup statistics are logged; text is not substantively rewritten.

Local JSONL input is supported through `data.local_path`: each row needs
`source`, `text`, optionally `id`; source names match `data.sources`. The mock
backend uses byte tokenization and synthetic documents and is not scientific data.

Generation identity includes the checkpoint/tokenizer files, selected cohort,
sampler/numerical settings, batch size, seeds, relevant code hashes and package
versions. GPU count/assignment is excluded. Fixed jobs preserve batch composition
when migrating GPU counts. Bitwise agreement across different numerical stacks
is not promised; numerical/backend changes require a new collection.

Ancestral uses upstream loglinear noise (noise eps0.001), sampling endpoint1e-5,
K stochastic updates and one final argmax denoiser. Measured backbone forwards
must equal K+1. Caching is disabled. The HF FlashAttention calls are adapted to
SDPA with explicit flash/math kernels; installed packages/upstream code are not
modified. Parameters remain FP32; the published backbone's internal BF16
attention/MLP autocast is preserved. TF32 is disabled.

## Analysis and artifacts

- `models.json`, `evaluator_*.json`: resolved commits, hashes, metric identity.
- `data/`: immutable examples, provenance, duplicate/filter diagnostics.
- `collection.json`: immutable batch jobs and stable est/eval seeds.
- `samples/`, `scores/gpt2/<scorer_id>/`, `scores/qwen/<scorer_id>/`: atomic raw shards.
  Metric versions have separate namespaces; old scores are retained in place.
  `evaluators/` retains each metric manifest, while `evaluator_*.json` selects the current version.
- `workers/`, `schedule_*.json`: per-phase/rank logs and GPU assignments.
- `benchmark.json`: per-rank generation/scoring memory, throughput, recommendations
  and extrapolated generation duration; not a hard runtime limit.
- `analysis/gpt2/`: raw float `utility.npz`, `policies.json`, `report.json`, CSV,
  markdown and plots. `analysis/qwen/` evaluates the frozen policies.

The LP maximizes mean log-score under mean measured NFE<=B, allowing mixtures.
Baselines: fixed K, globally independent K mixture, domain-only K mixtures under
one global cap, and est-selected instance oracle approximation. More steps need
not help every document. A ceiling estimated with finite est is not a deployable
router and is not a perfect-information oracle.

Adaptive gains compare with est-selected independent at a cap equal to adaptive
actual mean NFE. Independent may itself spend less if extra compute is harmful;
its actual mean cost is also reported. This preserves the stronger <=cost
baseline rather than forcing wasteful independent computation.

Caps have step8 and include all fixed operating-point costs. Uncertainty is a
paired stratified document bootstrap,2000 repeats, seed6101, **conditional on
frozen est-selected policies**. Est-size sensitivity is separate. Inverse
compute curves are descriptive eval envelopes without extrapolation; NFE ratio
is not measured latency speedup.

Plots: log-score/GenPPL frontier, matched-cost gains, compute-for-quality,
compute savings/ratio, allocations, per-source frontiers and repetition
diagnostics. JSON additionally contains marginal-gain distributions/correlation,
rollout variance/SE versus S, source allocations and natural-continuation scores.

## Precision continuation: one approximately 10-hour run on eight H100

The completed512-document screen is extended in place to **est128/eval64**,
with the same five K, generation batch64 and scoring batch32. Existing rollouts
and seeds are retained. Targets are total counts, not additional counts.

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
bash scripts/run_owt_precision.sh
```

The wrapper reads the frozen screen config, verifies its generation identity,
and preserves the initial reports under `precision_followup/baseline/`. It then:

1. Adds missing generations to reach est128/eval64 using all eight GPUs.
2. Scores with GPT-2 and builds policies/frontiers and est-size sensitivity.
3. Scores with Qwen and evaluates **the same GPT-2-selected policies**, including
   policies selected with est1/2/4/8/16/32/64/128. Qwen does not refit policies.
4. Saves curves `oracle_gain_vs_est.png` and `gain_correlation_vs_est.png` for
   both evaluators, plus the existing frontier, compute and diagnostics plots.

For the original est4/eval4 screen, the extension adds471040 outputs; the final
collection contains491520 outputs. The measured forecast on2026-11-24 is8.32h
generation +0.20h GPT-2 scoring +0.70h Qwen scoring =9.22h steady state.
Allow roughly9–11h including model loads, storage/serialization and CPU analysis;
this is an estimate, not a deadline or hard termination limit.

Read-only compatibility check and runtime forecast, without planning new jobs
or loading a model:

```bash
bash scripts/run_owt_precision.sh --check-only
```

The same command resumes after interruption. `precision_followup/state.json`
marks completion only after both evaluators finish. The original `state.json`
marks the generation/GPT-2 phase, so use the precision state for this wrapper.
Final results are in `analysis/gpt2/` and `analysis/qwen/`, with raw arrays,
saved policies and numerical reports. Sensitivity bootstrap intervals remain
conditional on each frozen est-selected policy.

Optional settings: `OUTPUT`, `EST`, `EVAL_ROLLOUTS`, `DEVICES`, `PYTHON_BIN`.
Devices accept either comma-separated indices or a JSON list, for example
`DEVICES='[0,1,2,3]'`. Fewer GPUs change runtime, not the frozen batch jobs.
The script never installs packages or automatically changes the sampler,
batch sizes, question cohort or budget grid.

## OWT-only corpus control

Run the same oracle protocol on512 OpenWebText documents, with est256/eval96,
K32/64/128/256/512, prefix512/suffix512, generation batch64 and scoring batch32.
This changes the input corpus while keeping the mixed-domain study's frozen
model/tokenizer/evaluator file manifests and sampler. Pool sizes are larger
than the reference; est128 remains available for the corpus comparison.

```bash
cd /home/jovyan/ovkashurin/adaptive_compute_for_mdlm
bash scripts/run_owt_only.sh
```

The default uses8 GPUs and `outputs/text_owt_screen` as the reference. Results
are separate in `outputs/text_owt_only`. Expected work:901120 outputs,
approximately15.92h generation +0.37h GPT-2 scoring +1.28h Qwen scoring on8 H100
(17.57h steady state). Target elapsed time is roughly17–19h including normal
overheads; estimates are based on the mixed-corpus measurements. This is a forecast, not a hard time limit.
Use `DEVICES='[0]'`, `[0,1]`, `[0,1,2,3]`, or eight indices. The same command
resumes completed compatible shards; it does not install packages.

The runner first prepares/pins the new cohort, then collects and analyzes with
GPT-2, scores with Qwen and evaluates the same GPT-2-selected policies. It
compares backend, generation, scoring and sampling seed with the reference,
refusing recipe drift. Larger est/eval pools are allowed; shrinking below the
reference is rejected. The reference pool sizes are recorded in provenance. Reference manifests are copied, weights are not copied
or updated. OWT dataset revision is pinned to
`79d93d786212f7344586290adb811d4ae6a1762c`, config `plain_text`, field `text`.
Document filtering, shuffling and window selection are identical to the mixed
study. Domain-only must equal independent with one source. Est-size diagnostics include
1/2/4/8/16/32/64/128/256 and both fixed-K caps and adjacent-K midpoint caps.
For the domain-shift comparison use the est128 results against the mixed
reference at est128; est256 quantifies the additional benefit of more precise
policy selection. Eval96 improves precision without selecting policies on eval.

Data-only preparation, safe on the CPU node:

```bash
bash scripts/run_owt_only.sh --prepare-only
```

`corpus_control.json` records the resolved corpus revision, data hash,
reference identity, and scientific limitations. Final
`corpus_control_state.json` is complete only after both evaluators finish.
Reports and est-size diagnostics remain under `analysis/gpt2/` and
`analysis/qwen/`.

**Interpretation:** this is an in-corpus control, not a certified base-held-out
benchmark. The [upstream default OWT config](https://github.com/kuleshov-group/mdlm/blob/master/configs/data/openwebtext.yaml)
uses `train: openwebtext`, `valid: wikitext103`. Although its loader also offers
variants that reserve the last100000 OWT rows, that does not establish their
exclusion from this released checkpoint's training. Our sampled documents may
have been seen by the base model; no arbitrary OWT subset is relabeled held-out.
The experiment controls for a different evaluation corpus, but prefix-conditioned
single-document windows and the upstream training preprocessing can still
differ. This is not a claim that every possible distribution shift disappears.
