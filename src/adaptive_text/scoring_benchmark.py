"""CPU-only throughput benchmark on saved outputs, always using confinement.

No generation, no writes to source shards, no local-exec fallback.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import fcntl
import os
import multiprocessing
from pathlib import Path
import resource
import threading
import time

import numpy as np

from .collection import exclusive,shard_rows
from .config import load
from .data import selected
from .io import atomic_json,atomic_text,file_hash,read_json,read_jsonl
from .scoring import landlock_identity,landlock_score,semantic_identity,validate_scores


def cpu_capacity():
    values=[float(os.cpu_count() or 1)]
    if hasattr(os,'sched_getaffinity'):values.append(float(len(os.sched_getaffinity(0))))
    path=Path('/sys/fs/cgroup/cpu.max')
    quota=None
    if path.exists():
        parts=path.read_text().split()
        if parts[0]!='max':quota=int(parts[0])/int(parts[1]);values.append(quota)
    return dict(effective_cores=min(values),reported_cpu_count=os.cpu_count(),cgroup_quota_cores=quota)


def select_samples(source,manifest,total,seed):
    rng=np.random.default_rng(seed);groups={}
    for job in manifest['jobs']:groups.setdefault(job['K'],[]).append(job)
    for key,group in groups.items():groups[key]=[group[i] for i in rng.permutation(len(group))]
    rows=[];expected=[];used=[]
    scorer=read_json(source/'scoring.json')
    while len(rows)<total:
        advanced=False
        for key in sorted(groups):
            if not groups[key]:continue
            job=groups[key].pop();samples=shard_rows(source,job,manifest['experiment_id'])
            if samples is None:continue
            scores=read_jsonl(source/'scores'/f"{job['job_id']}.jsonl")
            validate_scores(scores,samples,scorer['scorer_id'])
            count=min(len(samples),total-len(rows))
            rows.extend(samples[:count]);expected.extend(scores[:count]);used.append(job['job_id']);advanced=True
            if len(rows)==total:break
        if not advanced:raise ValueError('Not enough saved/scored samples')
    return rows,expected,used


_process_state=None


def process_setup(cfg,gold,protection):
    global _process_state
    _process_state=(cfg,gold,protection)


def process_sample(sample):
    cfg,gold,protection=_process_state
    return landlock_score(cfg,[sample],gold,protection)[0]


def measure(cfg,samples,gold,protection,workers,expected,dispatch='threads'):
    active=0;peak=0;lock=threading.Lock()
    def one(sample):
        nonlocal active,peak
        with lock:active+=1;peak=max(peak,active)
        try:return landlock_score(cfg,[sample],gold,protection)[0]
        finally:
            with lock:active-=1
    cpu_start=resource.getrusage(resource.RUSAGE_CHILDREN);parent_start=resource.getrusage(resource.RUSAGE_SELF);started=time.perf_counter()
    if dispatch=='processes':
        executor=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
            initializer=process_setup,initargs=(cfg,gold,protection))
        try:results=list(executor.map(process_sample,samples,chunksize=1))
        finally:executor.shutdown(wait=True,cancel_futures=True)
        peak=None
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:results=list(executor.map(one,samples))
    elapsed=time.perf_counter()-started;cpu_end=resource.getrusage(resource.RUSAGE_CHILDREN)
    mismatch=[i for i,(r,e) in enumerate(zip(results,expected)) if (r['status'],r['correct'])!=(e['status'],e['correct'])]
    cpu_seconds=cpu_end.ru_utime+cpu_end.ru_stime-cpu_start.ru_utime-cpu_start.ru_stime
    parent_end=resource.getrusage(resource.RUSAGE_SELF)
    parent_seconds=parent_end.ru_utime+parent_end.ru_stime-parent_start.ru_utime-parent_start.ru_stime
    return dict(workers=workers,dispatch=dispatch,samples=len(samples),seconds=elapsed,outputs_per_second=len(samples)/elapsed,
        child_cpu_seconds=cpu_seconds,parent_cpu_seconds=parent_seconds,parent_busy_cores=parent_seconds/elapsed,
        effective_busy_cores=cpu_seconds/elapsed,peak_active_slots=peak,
        statuses=dict(Counter(r['status'] for r in results)),mismatch_indices=mismatch)


def run(source,output,workers,samples=384,repeats=2,seed=6102,dispatch='threads'):
    source=Path(source).resolve();output=Path(output).resolve()
    if source==output or source in output.parents or output in source.parents:raise ValueError('Use separate benchmark output')
    if not workers or any(type(w)is not int or w<1 for w in workers) or samples<1 or repeats<1:raise ValueError('Positive workers/samples/repeats required')
    with exclusive(output),(source/'.writer.lock').open('r') as handle:
        fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
        cfg=load(source/'config.resolved.json')
        if cfg['scoring']['executor']!='landlock':raise ValueError('This benchmark requires the isolated Landlock scorer')
        manifest=read_json(source/'collection.json');rows,_=selected(cfg,source)
        if [r['example_id'] for r in rows]!=manifest['example_ids']:raise ValueError('Source IDs differ')
        gold={r['example_id']:r['gold_answer'] for r in rows}
        original=read_json(source/'scoring.json');actual={'kind':'landlock',**landlock_identity(cfg)}
        if semantic_identity(original)!=semantic_identity(actual):raise ValueError('Source/current scorer semantics differ')
        examples,expected,used=select_samples(source,manifest,samples,seed)
        # Each real completion still gets a fresh restricted interpreter.
        landlock_score(cfg,examples[:1],gold,actual['protection'])
        result=dict(source=str(source),cpu=cpu_capacity(),samples=samples,repeats=repeats,seed=seed,dispatch=dispatch,
            scorer_id=original['scorer_id'],source_jobs=used,
            sources={name:file_hash(source/name) for name in ['collection.json','scoring.json','config.resolved.json']},
            protection=actual['protection'],measurements=[],summary=[],
            note='Separate confined process for each completion, including under optional outer ProcessPool. Measures sandbox execution including startup and dispatcher pool creation, excludes shard read/write. Source outputs/scores unchanged.')
        # Rotate order each repeat so cache/system drift does not always favour
        # the largest worker count. Every candidate sees exactly the same outputs.
        rng=np.random.default_rng(seed+1)
        for repeat in range(repeats):
            for count in rng.permutation(workers):
                row=measure(cfg,examples,gold,actual['protection'],int(count),expected,dispatch);row['repeat']=repeat
                result['measurements'].append(row)
                atomic_json(output/'benchmark.json',result)
                print(f"workers={count} repeat={repeat}: {row['outputs_per_second']:.2f} outputs/s; "
                      f"busy cores={row['effective_busy_cores']:.1f}; mismatches={len(row['mismatch_indices'])}",flush=True)
        for count in workers:
            rows=[r for r in result['measurements'] if r['workers']==count]
            result['summary'].append(dict(workers=count,outputs_per_second=float(np.median([r['outputs_per_second'] for r in rows])),
                min_outputs_per_second=min(r['outputs_per_second'] for r in rows),max_outputs_per_second=max(r['outputs_per_second'] for r in rows),
                mismatches=sum(len(r['mismatch_indices']) for r in rows)))
        eligible=[r for r in result['summary'] if not r['mismatches']]
        if eligible:
            best=max(r['outputs_per_second'] for r in eligible)
            result['recommended_workers_scoring_only']=min(r['workers'] for r in eligible if r['outputs_per_second']>=.95*best)
        atomic_json(output/'benchmark.json',result)
        lines=['# Isolated scoring benchmark','',str(result['cpu']),'',result['note'],'',
               '| Workers | Median outputs/s | Status mismatches |','|---|---:|---:|']
        lines.extend(f"| {r['workers']} | {r['outputs_per_second']:.2f} | {r['mismatches']} |" for r in result['summary'])
        lines+=['','Recommendation is scoring-only; leave CPU capacity for generation and the coordinator during a GPU run.']
        atomic_text(output/'report.md','\n'.join(lines)+'\n')
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',default='4,8,12');p.add_argument('--samples',type=int,default=384)
    p.add_argument('--repeats',type=int,default=2);p.add_argument('--seed',type=int,default=6102)
    p.add_argument('--dispatch',choices=['threads','processes'],default='threads')
    args=p.parse_args();run(args.source,args.output,[int(v) for v in args.workers.split(',')],args.samples,args.repeats,args.seed,args.dispatch)


if __name__=='__main__':main()
