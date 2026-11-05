"""CPU length audit of saved GSM8K train partitions; never reads official test.

Run from repo root with conda llm Python after exporting tokenizer_export.json
from the already used server tokenizer. No model loading or code execution.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path.cwd()/'outputs/mdlm_length_audit/.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tokenizers import Tokenizer

ROOT = Path.cwd()
OUT = ROOT/'outputs/mdlm_length_audit'
INPUTS = []


def read(path, jsonl=False):
    path = ROOT/path
    INPUTS.append({'path': str(path.relative_to(ROOT)),
                   'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return ([json.loads(s) for s in path.read_text().splitlines() if s.strip()]
            if jsonl else json.loads(path.read_text()))


def stats(values):
    a = np.asarray(values)
    return {'n': len(a), 'min': int(a.min()), 'mean': float(a.mean()),
            **{f'p{p}': float(np.percentile(a, p)) for p in (1, 5, 25, 50, 75, 95, 99)},
            'max': int(a.max())}


def main():
    export = read('outputs/mdlm_length_audit/tokenizer_export.json')
    serialized, meta = export['tokenizer_json'], export['metadata']
    digest = hashlib.sha256(json.dumps(serialized, sort_keys=True,
        allow_nan=False, separators=(',', ':')).encode()).hexdigest()
    assert digest == meta['runtime_tokenizer_sha256']
    tokenizer = Tokenizer.from_str(serialized)
    cfg = read('outputs/text_train_factorial/config.resolved.json')
    generation = cfg['generation']
    length = generation['length']
    sep = tokenizer.encode(generation['separator'], add_special_tokens=False).ids
    saved_backend = read('outputs/text_train_factorial/new_questions/backend.json')
    assert digest == saved_backend['tokenizer_sha256']

    # These four files partition official TRAIN; official test is not opened.
    source = {}
    for name in ['train', 'calibration', 'dev', 'unused']:
        for row in read(f'outputs/text_pilot/data/{name}.jsonl', jsonl=True):
            assert row['example_id'] not in source
            source[row['example_id']] = row
    assert len(source) == 7473, len(source)
    factorial = read('outputs/text_train_factorial/questions.json')
    cohorts = read('outputs/text_dev2048_eval128/cohorts.json')
    active = {'train4096': factorial['train'], 'calibration512': factorial['calibration'],
              'dev_legacy512': cohorts['legacy'], 'dev_new1536': cohorts['new']}
    assert [len(v) for v in active.values()] == [4096, 512, 512, 1536]
    active_ids = set()
    role = {}
    for name, rows in active.items():
        for row in rows:
            key = row['example_id']
            assert key not in active_ids and key in source
            assert row['question'] == source[key]['question']
            assert row['gold_answer'] == source[key]['gold_answer']
            active_ids.add(key)
            role[key] = name
    assert len(active_ids) == 6656

    records, by_id = [], {}
    for key, row in source.items():
        question = tokenizer.encode(row['question'].strip(), add_special_tokens=False).ids
        prefix = [meta['bos_token_id']] + question + sep
        gold = tokenizer.encode(row['gold_answer'], add_special_tokens=False).ids
        entry = {'example_id': key, 'cohort': role.get(key, 'unused817'),
                 'question_tokens': len(question), 'prefix_tokens': len(prefix),
                 'masked_suffix_tokens': length-len(prefix),
                 'gold_solution_tokens_stored': len(gold),
                 'gold_solution_fits_suffix': int(len(gold) <= length-len(prefix))}
        assert entry['masked_suffix_tokens'] > 0
        records.append(entry)
        by_id[key] = (entry, prefix)
    with (OUT/'per_question.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)

    groups = {name: [r for r in records if r['cohort'] == name] for name in [*active, 'unused817']}
    groups['dev2048'] = [r for r in records if r['cohort'].startswith('dev_')]
    groups['active6656'] = [r for r in records if r['example_id'] in active_ids]
    groups['official_train7473'] = records
    summaries = {}
    for name, rows in groups.items():
        suffix = np.asarray([r['masked_suffix_tokens'] for r in rows])
        summaries[name] = {
            **{key: stats([r[key] for r in rows]) for key in
               ('question_tokens', 'prefix_tokens', 'masked_suffix_tokens', 'gold_solution_tokens_stored')},
            'gold_solution_longer_than_suffix': sum(not r['gold_solution_fits_suffix'] for r in rows),
            'n_suffix_less_than_K': {str(k): int((suffix < k).sum()) for k in [32, 64, 128, 192, 256, 320, 384, 448, 512]},
            'mean_effective_nfe': {str(k): float(np.minimum(k, suffix).mean()) for k in [32, 64, 128, 256, 512]}}

    # Independent tokenization check against actual saved backend inputs;
    # also describe existing IDLM outputs, not hypothetical MDLM outputs.
    manifest = read('outputs/text_pilot/collection.json')
    jobs = [j for j in manifest['jobs'] if j['pool'] == 'eval' and j['rollout_id'] == 0]
    sample_rows = []
    for job in jobs:
        for sample in read(f"outputs/text_pilot/samples/{job['job_id']}.jsonl", jsonl=True):
            entry, prefix = by_id[sample['example_id']]
            assert prefix == sample['prompt_token_ids']
            assert sample['prompt_length'] == len(prefix)
            generated = sample['generated_token_ids']
            assert len(generated) == entry['masked_suffix_tokens']
            eos = meta['eos_token_id']
            sample_rows.append({'example_id': sample['example_id'], 'K': sample['K'],
                'first_eos_prefix_tokens': generated.index(eos) if eos in generated else len(generated),
                'has_eos': int(eos in generated),
                'decoded_output_tokens': len(tokenizer.encode(sample['output'], add_special_tokens=False).ids),
                'masked_suffix_tokens': len(generated)})
    with (OUT/'idlm_output_lengths.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(sample_rows[0]))
        writer.writeheader();writer.writerows(sample_rows)
    outputs = {}
    for k in sorted({s['K'] for s in sample_rows}):
        rows = [s for s in sample_rows if s['K'] == k]
        outputs[str(k)] = {'samples': len(rows), 'unique_questions': len({s['example_id'] for s in rows}),
            'pool': 'eval', 'rollout_id': 0,
            'n_without_eos': sum(not s['has_eos'] for s in rows),
            'first_eos_prefix_tokens': stats([s['first_eos_prefix_tokens'] for s in rows]),
            'decoded_output_tokens': stats([s['decoded_output_tokens'] for s in rows])}

    result = {'date': '2026-11-05', 'context_length': length,
        'prefix_recipe': 'BOS + tokenizer(question.strip(), add_special_tokens=False) + tokenizer(separator, add_special_tokens=False)',
        'separator_repr': repr(generation['separator']), 'separator_token_ids': sep,
        'tokenizer': meta, 'cohorts': summaries, 'sources': INPUTS,
        'backend_prefix_checks': len(sample_rows),
        'existing_idlm_outputs': outputs,
        'notes': ['No official test read; no model loading, GPU, generation or code execution.',
                  'Suffix is fixed decode capacity, not emitted program or ground-truth solution length.',
                  'GSM8K gold is stored reasoning text, not a TinyGSM Python reference.',
                  'Existing IDLM outputs do not predict MDLM output lengths.',
                  'Greedy confidence needs one output per question/K; no independent stochastic rollout pools.']}
    (OUT/'summary.json').write_text(json.dumps(result, indent=2)+'\n')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, label in [('train4096', 'Train (4096)'), ('dev2048', 'Dev (2048)'), ('calibration512', 'Calibration (512)')]:
        rows = groups[name]
        for ax, metric in zip(axes, ['masked_suffix_tokens', 'gold_solution_tokens_stored']):
            a = np.sort([r[metric] for r in rows])
            ax.step(a, np.arange(1, len(a)+1)/len(a), where='post', label=label)
    for k in [32, 64, 128, 256, 512]:
        axes[0].axvline(k, color='gray', linewidth=.6, alpha=.5)
        axes[0].text(k, 1.025, str(k), ha='center', fontsize=8)
    axes[0].set_xlabel('Masked suffix capacity (tokens)'); axes[0].set_xlim(0, 525)
    axes[1].set_xlabel('Stored GSM8K reference reasoning (tokens)')
    axes[1].set_xlim(0, 600)
    for ax in axes:
        ax.set_ylim(0, 1.02);ax.set_ylabel('Cumulative question fraction')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('SmolLM tokenizer, context 512; official GSM8K train partitions')
    fig.tight_layout();fig.savefig(OUT/'lengths.png', dpi=180);plt.close(fig)

    lines = ['# Длины GSM8K перед MDLM confidence sampling', '',
        'CPU-аудит от 5 ноября 2026 года. Tokenizer точно совпал по content hash с сохранённым backend; '
        f'prefix IDs проверены на {len(sample_rows)} существующих генерациях IDLM. Official test не читался.', '',
        'L = 512 − (1 BOS + question tokens + separator tokens). '
        'Это ёмкость masked suffix, включая будущие EOS/PAD, а не длина полезного Python-кода.', '',
        '| Split | N | min L | p5 | median | mean | p95 | max L | L<128 | L<256 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['train4096', 'calibration512', 'dev_legacy512', 'dev_new1536', 'dev2048', 'unused817', 'official_train7473']:
        s = summaries[name]; a = s['masked_suffix_tokens']; c = s['n_suffix_less_than_K']
        lines.append(f"| {name} | {a['n']} | {a['min']} | {a['p5']:g} | {a['p50']:g} | {a['mean']:.2f} | {a['p95']:g} | {a['max']} | {c['128']} | {c['256']} |")
    lines += ['', '## Эталонные решения GSM8K', '',
        'Это сохранённые текстовые рассуждения GSM8K, не Python-решения TinyGSM. '
        'Длины измерены по строкам gold_answer как они хранятся, без добавления special tokens. '
        'Gold использован только в этом описательном CPU-анализе.', '',
        '| Split | Median | p95 | max | Длиннее suffix |', '|---|---:|---:|---:|---:|']
    for name in ['train4096', 'calibration512', 'dev2048', 'official_train7473']:
        s=summaries[name]; a=s['gold_solution_tokens_stored']
        lines.append(f"| {name} | {a['p50']:g} | {a['p95']:g} | {a['max']} | {s['gold_solution_longer_than_suffix']} / {a['n']} |")
    lines += ['', '## Сохранённые генерации IDLM', '',
        'Только eval rollout0 исходного text_pilot, до первого EOS (EOS не включён); '
        'без EOS длина цензурирована границей suffix. Это существующий standard IDLM, не MDLM и не confidence. '
        'Генерации не пересчитывались и программы не исполнялись.', '',
        '| K | Вопросов | Median до EOS | p95 | Без EOS |', '|---|---:|---:|---:|---:|']
    for k,s in outputs.items():
        a=s['first_eos_prefix_tokens'];lines.append(f"| {k} | {s['unique_questions']} | {a['p50']:g} | {a['p95']:g} | {s['n_without_eos']} |")
    lines += ['', '![Length distributions](lengths.png)', '',
        'Воспроизведение из корня репозитория: `python docs/analysis/audit_mdlm_lengths.py`. '
        'Нужны сохранённый tokenizer_export.json, исходные data/samples, NumPy, tokenizers и Matplotlib. '
        'Числа/hashes: summary.json; сырые длины без вопросов/gold: per_question.csv и idlm_output_lengths.csv.', '']
    (OUT/'report.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:18]))


if __name__ == '__main__':
    main()
