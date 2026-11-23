"""Lifecycle, parallel independent workers and bounded resumable GPU phases."""
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys
import time
from ..collection import exclusive
from ..pipeline import _stop_generator, _termination_handler
from ..io import atomic_json, read_json, read_jsonl, fingerprint, environment
from .artifacts import pins, generation_identity, plan_jobs, partition, valid_samples, score_directory
from .data import prepare, verify


def launch(cfg,output,operation,jobs,models,**extra):
    output=Path(output).resolve()
    devices=cfg['execution']['devices']
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    available=visible.split(',') if visible else None
    if available and any(d>=len(available) for d in devices):
        raise ValueError('execution.devices indexes CUDA_VISIBLE_DEVICES; requested index out of range')
    groups=partition(jobs,len(devices)) if operation in {'generate','score'} else [[] for _ in devices]
    processes=[]
    schedule=[]
    try:
        for rank,(device,group) in enumerate(zip(devices,groups)):
            if operation in {'generate','score'} and not group: continue
            folder=output/'workers'/operation/str(rank);folder.mkdir(parents=True,exist_ok=True)
            request={'config':cfg,'output':str(output),'operation':operation,'jobs':group,'models':models,**extra}
            request['runtime_path'] = str(folder/'runtime.json')
            if operation.startswith('benchmark'): request['result']=str(folder/'measurements.json')
            path=folder/'request.json';atomic_json(path,request)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=(available[device] if available else str(device)))
            env['PYTHONPATH']=str(Path(__file__).resolve().parents[2])+os.pathsep+env.get('PYTHONPATH','')
            env['TOKENIZERS_PARALLELISM']='false'
            env.setdefault('OMP_NUM_THREADS','1')
            env.setdefault('MKL_NUM_THREADS','1')
            with (folder/'worker.log').open('a') as log:
                process=subprocess.Popen([cfg['execution']['python'],'-u','-m','adaptive_text.owt.worker',str(path)],
                                         env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append(process)
            schedule.append({'rank':rank,'device':device,'pid':process.pid,'jobs':[j['job_id'] for j in group]})
        atomic_json(output/f'schedule_{operation}.json',schedule)
        last=0
        while processes and any(p.poll() is None for p in processes):
            failed=[p.returncode for p in processes if p.poll() not in (None,0)]
            if failed: raise RuntimeError(f'{operation} worker failed ({failed}); inspect {output}/workers/{operation}/*/worker.log')
            if time.monotonic()-last>30:
                print(f'{operation}: workers active={sum(p.poll() is None for p in processes)}/{len(processes)}; logs={output}/workers/{operation}',flush=True)
                last=time.monotonic()
            time.sleep(.5)
        if any(p.returncode for p in processes):
            raise RuntimeError(f'{operation} failed; inspect {output}/workers/{operation}/*/worker.log')
    finally:
        for process in processes: _stop_generator(process)
    return [read_json(output/'workers'/operation/str(rank)/'measurements.json') for rank in range(len(devices))] if operation.startswith('benchmark') else None


def score(cfg,output,evaluator='gpt2',models=None):
    from .scoring import validate_scores
    output=Path(output);models=models or read_json(output/'models.json')
    manifest=read_json(output/'collection.json')
    pin=pins(cfg,output,evaluator)
    scorer_id=fingerprint(pin)
    jobs=[]
    for job in manifest['jobs']:
        samples=valid_samples(output,job,manifest['experiment_id'])
        if samples is None: raise ValueError('Generation incomplete; resume run-owt-study first')
        path=score_directory(output,evaluator,pin)/(job['job_id']+'.jsonl')
        if path.exists(): validate_scores(read_jsonl(path),samples,scorer_id)
        else: jobs.append(job)
    # Reference jobs are separate and cannot enter generation pools.
    examples=read_jsonl(output/'data/examples.jsonl')
    for start in range(0,len(examples),cfg['generation']['batch_size']):
        samples=[{'example_id':r['example_id'],'suffix_ids':r['reference_ids'],'output':r['reference']} for r in examples[start:start+cfg['generation']['batch_size']]]
        job={'job_id':'reference-'+fingerprint(samples),'reference':True,'samples':samples}
        path=score_directory(output,evaluator,pin)/(job['job_id']+'.jsonl')
        if path.exists(): validate_scores(read_jsonl(path),samples,scorer_id)
        else: jobs.append(job)
    if jobs:
        launch(cfg,output,'score',jobs,models,evaluator=evaluator,evaluator_pin=pin,experiment_id=manifest['experiment_id'])
    return pin


def benchmark(cfg,output,rows,models):
    output=Path(output)
    prompts=[{'example_id':r['example_id'],'prefix_ids':r['prefix_ids']} for r in rows]
    measurements=launch(cfg,output,'benchmark',[],models,prompts=prompts)
    report={'devices':cfg['execution']['devices'],'generation':measurements,'scoring':{},'recommendation_only':True}
    for evaluator in ['gpt2','qwen']:
        pin=pins(cfg,output,evaluator)
        # Separate score benchmark folders prevent overwriting another evaluator's logs/results.
        score_root=output/'benchmark_scoring'/evaluator
        from ..io import atomic_jsonl
        atomic_jsonl(score_root/'data/examples.jsonl',rows)
        report['scoring'][evaluator]=launch(cfg,score_root,'benchmark-score',[],models,evaluator=evaluator,evaluator_pin=pin)
    recommendations=[]
    for rank,measured in enumerate(measurements):
        good=[r for r in measured if r['status']=='ok' and r['K']==max(cfg['generation']['budgets'])]
        recommendations.append(max(good,key=lambda r:r['outputs_per_second'])['batch_size'] if good else None)
    report['recommended_generation_batch_per_rank']=recommendations
    common = set.intersection(*[{r['batch_size'] for r in rank if r['status']=='ok'
                                and r['K']==max(cfg['generation']['budgets'])} for rank in measurements])
    report['recommended_common_generation_batch'] = max(common,key=lambda batch: min(
        r['outputs_per_second'] for rank in measurements for r in rank
        if r['status']=='ok' and r['batch_size']==batch and r['K']==max(cfg['generation']['budgets']))) if common else None
    # Estimate each K from the nearest measured K at configured batch size.
    gpu_seconds=0.
    for k in cfg['generation']['budgets']:
        candidates=[r for measured in measurements for r in measured if r['status']=='ok' and r['batch_size']==cfg['generation']['batch_size']]
        if not candidates: continue
        nearest=min(abs(r['K']-k) for r in candidates)
        per_output=max(r['seconds']/r['batch_size']*(k+1)/(r['K']+1) for r in candidates if abs(r['K']-k)==nearest)
        gpu_seconds+=per_output*len(rows)*(cfg['sampling']['est']+cfg['sampling']['eval'])
    report['generation_hours_estimate']=gpu_seconds/len(cfg['execution']['devices'])/3600
    outputs = len(rows)*(cfg['sampling']['est']+cfg['sampling']['eval'])*len(cfg['generation']['budgets'])+len(rows)
    report['scoring_hours_estimate'] = {}
    for evaluator,ranks in report['scoring'].items():
        rates = [r['outputs_per_second'] for rank in ranks for r in rank
                 if r['status']=='ok' and r['batch_size']==cfg['scoring']['batch_size']]
        report['scoring_hours_estimate'][evaluator] = outputs/min(rates)/len(ranks)/3600 if len(rates)==len(ranks) else None
    report['estimate_note'] = 'Steady-state extrapolation; excludes downloads, model loads, hashing, storage I/O and CPU analysis. Qwen full scoring is optional.'
    atomic_json(output/'benchmark.json',report)
    print(f'Benchmark: estimated generation hours={report["generation_hours_estimate"]:.3f}; configuration unchanged',flush=True)
    return report


def run(cfg,output,stage,resume=False,benchmark_only=False):
    cfg=deepcopy(cfg);output=Path(output)
    if stage=='smoke':
        cfg['data']['per_source']=min(8,cfg['data']['per_source']);cfg['sampling'].update(est=1,eval=1)
    elif stage=='screen':
        cfg['data']['per_source']=min(128,cfg['data']['per_source']);cfg['sampling'].update(est=4,eval=4)
    elif stage!='oracle': raise ValueError('Choose smoke,screen,oracle')
    with _termination_handler(),exclusive(output):
        if (output/'collection.json').exists() and not resume:
            raise ValueError('Output already contains a collection; use --resume')
        model_pins=pins(cfg,output)
        rows,manifest=prepare(cfg,output,model_pins)
        # Imported cohorts are frozen; stage chooses a balanced subset.
        counts={s['name']:0 for s in cfg['data']['sources']};selected=[]
        for row in rows:
            if row['source'] in counts and counts[row['source']]<cfg['data']['per_source']:
                counts[row['source']]+=1;selected.append(row)
        if any(v!=cfg['data']['per_source'] for v in counts.values()): raise ValueError('Imported cohort too small')
        if len(selected)!=len(rows):
            # Keep original imported manifest on disk; identity describes selected cohort.
            manifest={**manifest,'hash':fingerprint(selected)}
        rows=selected
        atomic_json(output/'config.resolved.json',cfg)
        atomic_json(output/'environment.json',environment())
        identity=generation_identity(cfg,model_pins,manifest)
        collection=plan_jobs(cfg,rows,output,identity)
        if benchmark_only or stage=='screen' and not (output/'benchmark.json').exists():
            benchmark(cfg,output,rows,model_pins)
            if benchmark_only: return {'phase':'benchmarked'}
        if stage == 'screen':
            measured = read_json(output/'benchmark.json')
            if any(not any(r['status']=='ok' and r['batch_size']==cfg['generation']['batch_size']
                           and r['K']==max(cfg['generation']['budgets']) for r in rank)
                   for rank in measured['generation']):
                raise ValueError('Configured generation batch failed benchmark; select a smaller batch in a new output')
            if any(not any(r['status']=='ok' and r['batch_size']==cfg['scoring']['batch_size'] for r in rank)
                   for ranks in measured['scoring'].values() for rank in ranks):
                raise ValueError('Configured scoring batch failed benchmark; select a smaller scoring batch')
        pending=[j for j in collection['jobs'] if valid_samples(output,j,collection['experiment_id']) is None]
        if pending: launch(cfg,output,'generate',pending,model_pins,experiment_id=collection['experiment_id'])
        score(cfg,output,'gpt2',model_pins)
        from .analysis import analyze
        result=analyze(cfg,output)
        atomic_json(output/'state.json',{'phase':'complete','stage':stage,'collection_id':collection['experiment_id']})
        return result
