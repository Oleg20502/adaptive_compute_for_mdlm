"""Isolated persistent GPU workers. Only job ownership changes across GPU counts."""
from pathlib import Path
import time
import torch
from ..io import atomic_json, atomic_jsonl, read_json, fingerprint, read_jsonl
from .artifacts import valid_samples, sample_path, score_directory


def run(request):
    cfg, output, jobs = request['config'], Path(request['output']), request['jobs']
    if cfg['backend']['kind'] != 'mock' and not torch.cuda.is_available():
        raise RuntimeError('OWT HF workers require a visible CUDA GPU')
    if request.get('runtime_path'):
        import platform
        atomic_json(request['runtime_path'], {
            'python': platform.python_version(), 'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'gpu': None if cfg['backend']['kind']=='mock' else torch.cuda.get_device_name(0),
            'sdpa': 'flash_math', 'tf32': False,
        })
    operation = request['operation']
    if operation in {'generate','benchmark'}:
        from .backend import Backend
        backend = Backend(cfg,request['models'])
        if operation == 'benchmark':
            measurements = []
            prompts = request['prompts']
            for batch_size in sorted(set([*cfg['benchmark']['batch_sizes'],cfg['generation']['batch_size']])):
                batch = [prompts[i%len(prompts)] for i in range(batch_size)]
                for k in sorted(set([min(cfg['generation']['budgets']),max(cfg['generation']['budgets'])])):
                    try:
                        for repeat in range(cfg['benchmark']['warmup']): backend.generate(batch,k,7101+repeat)
                        timings = []
                        for repeat in range(cfg['benchmark']['repeats']):
                            rows, timing = backend.generate(batch,k,7201+repeat)
                            if any(r['actual_nfe'] != k+1 for r in rows): raise ValueError('NFE mismatch')
                            timings.append(timing['batch_seconds'])
                        measurements.append({'batch_size': batch_size,'K':k,'actual_nfe':k+1,'status':'ok',
                                             'seconds':sum(timings)/len(timings),'outputs_per_second':batch_size/(sum(timings)/len(timings)),
                                             'peak_memory_bytes':timing['peak_memory_bytes']})
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        measurements.append({'batch_size':batch_size,'K':k,'status':'oom'})
            atomic_json(request['result'],measurements)
            return
        for job in jobs:
            if valid_samples(output,job,request['experiment_id']) is not None: continue
            generated,timing = backend.generate(job['prompts'],job['K'],job['seed'])
            records = [{**sample,**timing,'example_id':prompt['example_id'], 'job_id':job['job_id'],
                        'experiment_id':request['experiment_id'],'K':job['K'],'pool':job['pool'],
                        'rollout_id':job['rollout_id'],'seed':job['seed']}
                       for prompt,sample in zip(job['prompts'],generated)]
            atomic_jsonl(sample_path(output,job),records)
            valid_samples(output,job,request['experiment_id'])
            print(f'generated {job["job_id"]} K={job["K"]} pool={job["pool"]} n={len(records)} seconds={timing["batch_seconds"]:.3f}',flush=True)
    else:
        from .scoring import Scorer, validate_scores
        examples = {r['example_id']:r for r in read_jsonl(output/'data/examples.jsonl')}
        scorer = Scorer(cfg,request['evaluator_pin'],request['models'],request['evaluator'])
        if operation == 'benchmark-score':
            measurements=[]
            samples=[{'example_id':r['example_id'],'suffix_ids':r['reference_ids'],'output':r['reference']} for r in examples.values()]
            for size in sorted(set([*cfg['benchmark']['batch_sizes'],cfg['scoring']['batch_size']])):
                batch=[samples[i%len(samples)] for i in range(size)]
                cfg['scoring']['batch_size']=size
                try:
                    for _ in range(cfg['benchmark']['warmup']): scorer.score(batch,examples)
                    timings=[]
                    for _ in range(cfg['benchmark']['repeats']):
                        if not scorer.mock: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                        start=time.perf_counter(); scorer.score(batch,examples)
                        if not scorer.mock: torch.cuda.synchronize()
                        timings.append(time.perf_counter()-start)
                    seconds=sum(timings)/len(timings)
                    measurements.append({'batch_size':size,'status':'ok','seconds':seconds,'outputs_per_second':size/seconds,
                        'peak_memory_bytes':0 if scorer.mock else torch.cuda.max_memory_allocated()})
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); measurements.append({'batch_size':size,'status':'oom'})
            atomic_json(request['result'],measurements)
            return
        for job in jobs:
            if job.get('reference'):
                samples=job['samples']
            else:
                samples=valid_samples(output,job,request['experiment_id'])
                if samples is None: raise ValueError('Scoring job lacks samples')
            path=score_directory(output,request['evaluator'],request['evaluator_pin'])/(job['job_id']+'.jsonl')
            if path.exists(): validate_scores(read_jsonl(path),samples,scorer.identity); continue
            scored=scorer.score(samples,examples)
            validate_scores(scored,samples,scorer.identity)
            atomic_jsonl(path,scored)
            print(f'scored {job["job_id"]} evaluator={request["evaluator"]} n={len(scored)}',flush=True)


if __name__ == '__main__':
    import sys
    run(read_json(sys.argv[1]))
