"""Retrospective binary oracle, with refitted paired question bootstrap."""

from collections import Counter
from contextlib import nullcontext
import csv
import io
import os
from pathlib import Path
import tempfile

import numpy as np

from .collection import exclusive, shard_rows
from .deterministic_allocation import independent_stats, minimum_stats, oracle_policy, oracle_stats
from .io import atomic_json, atomic_text, environment, file_hash, fingerprint, read_json, read_jsonl
from .scoring import validate_scores


def utility_table(output):
    output = Path(output)
    manifest, scorer = read_json(output/'collection.json'), read_json(output/'scoring.json')
    if manifest.get('identity', {}).get('protocol') != 'deterministic' or manifest['rollouts'] != {'deterministic': 1}:
        raise ValueError('Expected one deterministic pool, not duplicated est/eval')
    if manifest.get('jobs_sha256') != fingerprint(manifest['jobs']):
        raise ValueError('Frozen deterministic batch jobs changed')
    ids, ks = manifest['example_ids'], manifest['identity']['generation']['budgets']
    index = {key: i for i, key in enumerate(ids)}
    rewards = np.full((len(ids), len(ks)), -1, dtype=np.int8)
    statuses = np.full(rewards.shape, '', dtype='<U40')
    counts = Counter()
    for job in manifest['jobs']:
        if job['pool'] != 'deterministic' or job['rollout_id'] != 0:
            raise ValueError('Repeated/non-deterministic output in deterministic collection')
        samples = shard_rows(output, job, manifest['experiment_id'])
        path = output/'scores'/f"{job['job_id']}.jsonl"
        if samples is None or not path.exists():
            raise ValueError('Incomplete deterministic collection/scoring')
        scores = read_jsonl(path)
        validate_scores(scores, samples, scorer['scorer_id'])
        for sample, score in zip(samples, scores):
            i, j = index[sample['example_id']], ks.index(sample['K'])
            if rewards[i, j] != -1:
                raise ValueError('Duplicate deterministic reward cell')
            if sample['actual_nfe'] != sample['K']:
                raise ValueError('Deterministic actual NFE differs from K; variable costs unsupported')
            if sample.get('contains_mask') is not False or sample.get('prefix_preserved') is not True:
                raise ValueError('Deterministic prefix/MASK validation failed')
            rewards[i, j] = int(score['correct']); statuses[i, j] = score['status']
            counts[score['status']] += 1
    if np.any(rewards < 0):
        raise ValueError('Incomplete deterministic utility table')
    return manifest, rewards, np.asarray(ks, float), statuses, dict(counts)


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, **arrays);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def interval(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None


def cohort_report(rewards, costs, caps, repeats, seed):
    n = len(rewards)
    patterns, pattern_counts = np.unique(rewards, axis=0, return_counts=True)
    probability = pattern_counts/n
    rng = np.random.default_rng(seed)
    # Multinomial joint-pattern counts are exactly a paired question bootstrap
    # for every statistic here; no rollout/seed pseudoreplication.
    draws = rng.multinomial(n, probability, size=repeats)/n
    oa, oc, om = oracle_stats(patterns, probability, costs, caps)
    ia, ic, im = independent_stats((probability @ patterns)[None, :], costs, caps)
    ba, bc, _ = oracle_stats(patterns, draws, costs, caps)
    bi, bic, _ = independent_stats(draws @ patterns, costs, caps)
    matched, matched_cost, matched_mix = independent_stats((probability @ patterns)[None, :], costs, oc)
    bm, _, _ = independent_stats(draws @ patterns, costs, bc)
    gains, boot_gains = oa-matched, ba-bm
    report = {'questions': n, 'bootstrap_seed': seed, 'bootstrap_repeats': repeats,
              'fixed': [], 'frontiers': {'oracle': [], 'independent': []},
              'binary_patterns': [{'reward': p.tolist(), 'questions': int(v)} for p, v in zip(patterns, pattern_counts)]}
    policies = {}
    for j, cost in enumerate(costs):
        report['fixed'].append({'K': int(cost), 'mean_nfe': float(cost),
            'accuracy': float(rewards[:, j].mean()), 'accuracy_ci': interval((draws @ patterns)[:, j])})
    for j, cap in enumerate(caps):
        oracle = {'budget_cap': float(cap), 'accuracy': float(oa[0, j]), 'mean_nfe': float(oc[0, j]),
            'accuracy_ci': interval(ba[:, j]), 'mean_nfe_ci': interval(bc[:, j]), 'allocation': om[0, j].tolist(),
            'accuracy_gain': float(gains[0, j]), 'gain_ci': interval(boot_gains[:, j]),
            'matched_independent_accuracy': float(matched[0, j]),
            'matched_independent_nfe': float(matched_cost[0, j]),
            'matched_independent_mixture': matched_mix[0, j].tolist()}
        independent = {'budget_cap': float(cap), 'accuracy': float(ia[0, j]), 'mean_nfe': float(ic[0, j]),
            'accuracy_ci': interval(bi[:, j]), 'mean_nfe_ci': interval(bic[:, j]), 'allocation': im[0, j].tolist()}
        report['frontiers']['oracle'].append(oracle);report['frontiers']['independent'].append(independent)
        policy = oracle_policy(rewards, costs, cap)
        if (not np.allclose(policy.sum(1), 1) or np.mean(policy @ costs) > cap+1e-8
                or not np.isclose(np.mean(np.sum(policy*rewards, axis=1)), oa[0, j])):
            raise RuntimeError('Binary oracle policy/aggregate mismatch')
        policies[str(cap)] = {'oracle': policy.tolist(), 'independent_mixture': im[0, j].tolist()}
    primary = [j for j, cap in enumerate(caps) if cap in {48, 64, 80}]
    if primary:
        radius = float(np.quantile(np.max(np.abs(boot_gains[:, primary]-gains[:, primary]), axis=1), .95))
        report['primary_simultaneous_gain_ci'] = {str(caps[j]): [float(gains[0, j]-radius), float(gains[0, j]+radius)]
                                                 for j in primary}
    report['transitions'] = []
    for low in range(rewards.shape[1]):
        for high in range(low+1, rewards.shape[1]):
            delta = rewards[:, high]-rewards[:, low]
            report['transitions'].append({'K_low': int(costs[low]), 'K_high': int(costs[high]),
                'wrong_to_correct': int((delta == 1).sum()), 'correct_to_wrong': int((delta == -1).sum()),
                'unchanged': int((delta == 0).sum()), 'mean_gain': float(delta.mean())})
    # Exact inverse frontiers, including all binary-oracle breakpoints rather
    # than a discretized approximation through the requested plotting caps.
    targets = np.linspace(float(rewards.mean(0).min()), float(rewards.mean(0).max()), 101)
    targets = np.unique(targets)
    ind, ora = minimum_stats(patterns, probability, costs, targets)
    bind, bora = minimum_stats(patterns, draws, costs, targets)
    report['compute_for_accuracy'] = []
    for j, target in enumerate(targets):
        if not np.isfinite(ind[0, j]) or not np.isfinite(ora[0, j]):
            continue
        shared = np.isfinite(bind[:, j]) & np.isfinite(bora[:, j])
        savings = 1-bora[shared, j]/bind[shared, j]
        ratio = bind[shared, j]/bora[shared, j]
        report['compute_for_accuracy'].append({'accuracy': float(target),
            'independent_compute': float(ind[0, j]), 'oracle_compute': float(ora[0, j]),
            'compute_savings': float(1-ora[0, j]/ind[0, j]), 'nfe_ratio': float(ind[0, j]/ora[0, j]),
            'independent_compute_ci_conditional': interval(bind[:, j]),
            'oracle_compute_ci_conditional': interval(bora[:, j]),
            'savings_ci_conditional': interval(savings), 'nfe_ratio_ci_conditional': interval(ratio),
            'bootstrap_joint_attainment': float(shared.mean()),
            'bootstrap_independent_attainment': float(np.isfinite(bind[:, j]).mean()),
            'bootstrap_oracle_attainment': float(np.isfinite(bora[:, j]).mean())})
    return report, policies


def analyze(cfg, output, *, _locked=False):
    output = Path(output)
    with nullcontext() if _locked else exclusive(output):
        manifest, rewards, costs, statuses, counts = utility_table(output)
        ids = manifest['example_ids']
        cohorts = manifest['identity']['data_manifest'].get('cohort_ids', {})
        groups = {'combined': np.ones(len(ids), dtype=bool)}
        for name in ['legacy', 'new']:
            members = set(cohorts.get(name, []))
            mask = np.array([i in members for i in ids])
            if mask.any():
                groups[name] = mask
        caps = np.asarray(sorted(set(cfg['allocation']['budgets'])), float)
        caps = caps[(caps >= costs[0]) & (caps <= costs[-1])]
        if len(caps) == 0:
            raise ValueError('No feasible deterministic cost caps')
        report = {'protocol': 'deterministic', 'oracle_kind': 'retrospective_perfect_information',
            'backend': manifest['identity']['backend']['kind'], 'experiment_id': manifest['experiment_id'],
            'K': costs.astype(int).tolist(), 'questions': len(ids), 'statuses': counts,
            'uncertainty': 'Paired question bootstrap via joint binary patterns; refits independent and oracle in every replicate.',
            'interpretation': 'Empirical perfect-information ceiling on the same cohort, not heldout learned-policy performance or stochastic est/eval.',
            'inverse_frontier': 'Descriptive cohort envelopes; unreachable targets are not extrapolated. Inverse CIs condition on attainment.',
            'analysis_config': cfg['allocation'], 'analysis_environment': environment(),
            'scorer_id': read_json(output/'scoring.json')['scorer_id'], 'cohorts': {}}
        report['runtime_backend'] = read_json(output/'backend.json')
        policies = {'protocol': 'deterministic', 'K': report['K'], 'cohorts': {}}
        cached = {}
        for offset, (name, mask) in enumerate(groups.items()):
            print(f'Analyzing retrospective oracle: {name}, N={mask.sum()}, bootstrap={cfg["allocation"]["bootstrap"]}', flush=True)
            key = mask.tobytes()
            if key not in cached:
                result, selected = cohort_report(rewards[mask], costs, caps,
                    cfg['allocation']['bootstrap'], cfg['allocation']['seed']+offset)
                result['statuses'] = dict(Counter(statuses[mask].ravel()))
                cached[key] = result, selected
            result, selected = cached[key]
            report['cohorts'][name] = result
            policies['cohorts'][name] = {'example_ids': np.asarray(ids)[mask].tolist(), 'policies': selected}
        atomic_npz(output/'utility_table.npz', rewards=rewards, costs=costs,
                   ids=np.asarray(ids), K=costs.astype(int), statuses=statuses,
                   is_legacy=np.array([i in set(cohorts.get('legacy', [])) for i in ids]))
        atomic_json(output/'utility_table.json', {'protocol': 'deterministic', 'shape': list(rewards.shape),
            'sha256': file_hash(output/'utility_table.npz'), 'experiment_id': manifest['experiment_id'],
            'sources': manifest['identity'], 'scorer_id': report['scorer_id']})
        atomic_json(output/'policies.json', policies)
        atomic_json(output/'analysis.json', report)
        stream = io.StringIO(); writer = csv.DictWriter(stream, fieldnames=
            ['cohort', 'family', 'budget_cap', 'mean_nfe', 'accuracy', 'accuracy_gain'])
        writer.writeheader()
        for name, result in report['cohorts'].items():
            for family, points in result['frontiers'].items():
                for point in points:
                    writer.writerow({'cohort': name, 'family': family, **{k: point.get(k, '') for k in
                        ['budget_cap', 'mean_nfe', 'accuracy', 'accuracy_gain']}})
        atomic_text(output/'frontier.csv', stream.getvalue())
        from .deterministic_plots import plot_report
        plot_report(report, output/'plots')
        text = ['# MDLM deterministic confidence: Phase 0', '',
            '**Retrospective perfect-information ceiling.** Oracle and independent use outcomes from the same cohort. '
            'This is not heldout performance of a learned router and has no independent stochastic est/eval pools.', '',
            f"Backend: {report['backend']}; K={report['K']}; one output per question/K.", '',
            '| Cohort | N | Cap | Actual oracle NFE | Accuracy % | Matched gain pp | 95% gain CI pp |',
            '|---|---:|---:|---:|---:|---:|---|']
        for name, result in report['cohorts'].items():
            for p in result['frontiers']['oracle']:
                if p['budget_cap'] in {48, 64, 80}:
                    text.append(f"| {name} | {result['questions']} | {p['budget_cap']:g} | {p['mean_nfe']:.3f} | "
                        f"{100*p['accuracy']:.3f} | {100*p['accuracy_gain']:.3f} | "
                        f"[{100*p['gain_ci'][0]:.3f}, {100*p['gain_ci'][1]:.3f}] |")
        text += ['', report['uncertainty'], '',
            'Caps are upper bounds; spending is not forced. Gains compare against optimal independent '
            'at the actual oracle mean NFE. NFE savings/ratios are not measured latency speedups. '
            'Inverse intervals are conditional on target attainment; attainment fractions are saved.', '',
            'Saved: utility_table.npz/json, policies.json, analysis.json, frontier.csv, plots/. '
            'Re-analysis requires saved samples/scores and no model loading or GPU.', '']
        if report['backend'] == 'mock':
            text += ['**MOCK DATA: pipeline validation only, not a model result.**', '']
        atomic_text(output/'report.md', '\n'.join(text))
        return report
