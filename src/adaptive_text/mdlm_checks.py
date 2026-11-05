"""GPU smoke probes run inside the persistent generation interpreter."""

from .io import fingerprint


def probe(backend, prompts, budgets):
    prompts = prompts[:min(8, len(prompts))]
    report = {'same_jobs_seed_independent': True, 'measurements': [],
              'note': 'Batch-composition differences are recorded separately; not stochastic rollout data.'}
    def key(record):
        return fingerprint(record['generated_token_ids'] or record['output'])
    for k in budgets:
        first, _ = backend.generate(prompts, k, 123)
        second, _ = backend.generate(prompts, k, 456)
        repeated = [key(a) == key(b) for a, b in zip(first, second)]
        if not all(repeated):
            raise RuntimeError('Confidence changed outputs between identical jobs with different seeds')
        single, _ = backend.generate(prompts[:1], k, 789)
        reverse, _ = backend.generate(list(reversed(prompts)), k, 321)
        report['measurements'].append({'K': k, 'questions': len(prompts),
            'same_batch_repeat_identical': True, 'single_vs_batch_first_identical': key(first[0]) == key(single[0]),
            'reversed_batch_changed_outputs': sum(key(a) != key(b) for a, b in zip(first, reversed(reverse))),
            'output_hashes': [key(row) for row in first],
            'actual_nfe': [row['actual_nfe'] for row in first]})
    return report
