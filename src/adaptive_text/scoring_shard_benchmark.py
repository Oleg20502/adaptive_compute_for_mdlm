"""Measure real isolated shard scoring on copies of a completed screen only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from threading import Event

import numpy as np

from .collection import shard_rows
from .io import atomic_json, atomic_text, file_hash, read_json
from .scoring import ScoringSession, worker_count


def run(cfg, source, output, samples=2048):
    if type(samples) is not int or samples<1:raise ValueError('Positive benchmark sample count required')
    source, output = Path(source).resolve(), Path(output).resolve()
    if source==output or source in output.parents or output in source.parents:
        raise ValueError('Scoring benchmark requires separate source/output')
    result_path=output/'benchmark.json'
    manifest=read_json(source/'collection.json')
    groups={k:[] for k in cfg['generation']['budgets']}
    for job in manifest['jobs']:groups[job['K']].append(job)
    rng=np.random.default_rng(10203)
    groups={k:[v[i] for i in rng.permutation(len(v))] for k,v in groups.items()}
    jobs=[];count=0
    while count<samples and any(groups.values()):
        for k in sorted(groups):
            if groups[k] and count<samples:
                job=groups[k].pop();jobs.append(job);count+=len(job['prompts'])
    identity={'source_experiment_id':manifest['experiment_id'],'jobs':[j['job_id'] for j in jobs],
              'workers':worker_count(cfg),'module_sha256':file_hash(__file__)}
    if result_path.exists():
        saved=read_json(result_path)
        if saved['identity']!=identity:raise ValueError('Scoring benchmark changed')
        return saved
    output.mkdir(parents=True,exist_ok=True)
    (output/'samples').mkdir(exist_ok=True)
    # Resume a partially executed benchmark by verifying completed copied shards;
    # never delete/relabel scores from either source or destination.
    for job in jobs:
        if shard_rows(source,job,manifest['experiment_id']) is None:
            raise ValueError('Benchmark source incomplete')
        name=job['job_id']+'.jsonl'
        if not (source/'scores'/name).is_file():raise ValueError('Benchmark needs scored screen')
        if not (output/'samples'/name).exists():
            atomic_text(output/'samples'/name,(source/'samples'/name).read_text())
        if file_hash(source/'samples'/name)!=file_hash(output/'samples'/name):
            raise ValueError('Copied benchmark sample mismatch')
    session=ScoringSession(cfg,output,manifest)
    if session.scorer_id!=read_json(source/'scoring.json')['scorer_id']:
        raise ValueError('Benchmark scorer identity changed')
    started=time.monotonic()
    stop=Event()
    with ThreadPoolExecutor(max_workers=worker_count(cfg)) as executor:
        try:
            newly=sum(executor.map(lambda job:session.process(job,stop),jobs))
        except BaseException:
            stop.set()
            raise
    elapsed=time.monotonic()-started
    for job in jobs:
        name=job['job_id']+'.jsonl'
        if file_hash(source/'scores'/name)!=file_hash(output/'scores'/name):
            raise ValueError('Scoring benchmark differs from screen')
    # On interrupted benchmark resume, old shards are skipped. Dividing total
    # count by elapsed would invent an inflated rate; only newly scored count
    # contributes. The cap also avoids over-planning from a tiny warm sample.
    rate=newly/elapsed if newly else None
    result={'identity':identity,'outputs':count,'newly_scored_outputs':newly,'seconds':elapsed,
            'outputs_per_second':rate,'checks':'all score shards byte-identical',
            'note':'Fresh confined process per output; real shard NFS read/write included. Copies only, no source writes.'}
    atomic_json(result_path,result)
    return result
